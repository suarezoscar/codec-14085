"""GameCube RVZ and raw ISO/GCM disc image reader (FST + random access).

RVZ/WIA container parsing follows Dolphin's public WiaAndRvz.md format specification
and uses system libzstd via ctypes (no external binaries required).
"""

from __future__ import annotations

import ctypes
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

GC_SECTOR = 0x8000
GC_DISC_MAGIC = 0xC2339F3D
LFG_K = 521
LFG_J = 32
SEED_WORDS = 17

_ZSTD_CANDIDATES = [
    os.environ.get("MGS_DUB_ZSTD_LIB", ""),
    "libzstd.so.1",
    "libzstd.so",
    "libzstd.dylib",
    "libzstd.dll",
]
_zstd_lib = None


def _get_zstd():
    global _zstd_lib
    if _zstd_lib is not None:
        return _zstd_lib
    for candidate in _ZSTD_CANDIDATES:
        if not candidate:
            continue
        try:
            lib = ctypes.CDLL(candidate)
            lib.ZSTD_decompress.restype = ctypes.c_size_t
            lib.ZSTD_decompress.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            lib.ZSTD_isError.restype = ctypes.c_uint
            lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
            lib.ZSTD_getErrorName.restype = ctypes.c_char_p
            lib.ZSTD_getErrorName.argtypes = [ctypes.c_size_t]
            _zstd_lib = lib
            return lib
        except OSError:
            continue
    raise RuntimeError("libzstd shared library not found (install zstd or set MGS_DUB_ZSTD_LIB)")


_zstd_py_decompressor = None


def _zstd_decompress(src: bytes, capacity: int) -> bytes:
    global _zstd_py_decompressor
    if _zstd_py_decompressor is None:
        try:
            import zstandard

            _zstd_py_decompressor = zstandard.ZstdDecompressor()
        except ImportError:
            _zstd_py_decompressor = False
    if _zstd_py_decompressor:
        return _zstd_py_decompressor.decompress(src, max_output_size=capacity)
    lib = _get_zstd()
    dst = ctypes.create_string_buffer(capacity)
    n = lib.ZSTD_decompress(dst, capacity, src, len(src))
    if lib.ZSTD_isError(n):
        raise ValueError(f"zstd error: {lib.ZSTD_getErrorName(n).decode()}")
    return dst.raw[:n]


class _LfgPrng:
    """Dolphin/RVZ Lagged Fibonacci Generator used to reconstruct junk data."""

    def __init__(self, seed_bytes: bytes) -> None:
        buf = list(struct.unpack(f">{SEED_WORDS}I", seed_bytes))
        for i in range(SEED_WORDS, LFG_K):
            buf.append(((buf[i - 17] << 23) & 0xFFFFFFFF) ^ (buf[i - 16] >> 9) ^ buf[i - 1])
        self.buf = buf
        self.pos = 0
        self._block_bytes: bytes | None = None
        for _ in range(4):
            self._advance()

    def _advance(self) -> None:
        b = self.buf
        for i in range(LFG_J):
            b[i] ^= b[i + LFG_K - LFG_J]
        for i in range(LFG_J, LFG_K):
            b[i] ^= b[i - LFG_J]
        self._block_bytes = None

    def _block(self) -> bytes:
        if self._block_bytes is None:
            self._block_bytes = struct.pack(f">{LFG_K}I", *self.buf)
        return self._block_bytes

    def skip(self, n: int) -> None:
        self.pos += n
        while self.pos >= LFG_K * 4:
            self._advance()
            self.pos -= LFG_K * 4

    def generate(self, length: int) -> bytes:
        out = bytearray()
        while length > 0:
            blk = self._block()
            take = min(length, LFG_K * 4 - self.pos)
            out.extend(blk[self.pos : self.pos + take])
            self.pos += take
            length -= take
            if self.pos == LFG_K * 4:
                self._advance()
                self.pos = 0
        return bytes(out)


@dataclass(frozen=True)
class GcFileEntry:
    path: str
    offset: int
    size: int


class GcDisc:
    """Random-access GameCube RVZ / ISO / GCM image reader."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self._fp: BinaryIO = self.path.open("rb")
        self._fp.seek(0)
        magic = self._fp.read(4)
        self.is_rvz = magic in (b"RVZ\x01", b"WIA\x01")
        self._chunk_cache: dict[int, bytes] = {}
        if self.is_rvz:
            self._init_rvz()
        else:
            self._fp.seek(0, os.SEEK_END)
            self.disc_size = self._fp.tell()

        # Parse GameCube boot header
        hdr = self.read(0, 0x440)
        if struct.unpack_from(">I", hdr, 0x1C)[0] != GC_DISC_MAGIC:
            raise ValueError(f"Not a valid GameCube disc image: {self.path}")
        self.game_id = hdr[0:6].decode("ascii", errors="replace")
        self.disc_number = hdr[6] + 1
        self.revision = hdr[7]
        self.title = hdr[0x20:0x400].split(b"\x00", 1)[0].decode("ascii", errors="replace")
        self.dol_offset = struct.unpack_from(">I", hdr, 0x420)[0]
        self.fst_offset = struct.unpack_from(">I", hdr, 0x424)[0]
        self.fst_size = struct.unpack_from(">I", hdr, 0x428)[0]
        self._files: dict[str, GcFileEntry] = {}
        self._parse_fst()

    def close(self) -> None:
        self._fp.close()

    def __enter__(self) -> GcDisc:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _init_rvz(self) -> None:
        self._fp.seek(0)
        hdr1 = self._fp.read(0x48)
        magic = hdr1[0:4]
        self._is_rvz_pack = magic == b"RVZ\x01"
        h2_size = struct.unpack_from(">I", hdr1, 0x0C)[0]
        self.disc_size = struct.unpack_from(">Q", hdr1, 0x24)[0]
        self._fp.seek(0x48)
        hdr2 = self._fp.read(h2_size)
        self._compression = struct.unpack_from(">I", hdr2, 0x04)[0]
        self._chunk_size = struct.unpack_from(">I", hdr2, 0x0C)[0]
        self._dhead = hdr2[0x10 : 0x10 + 0x80]
        num_raw, raw_off, raw_size = struct.unpack_from(">IQI", hdr2, 0xB4)
        num_grp, grp_off, grp_size = struct.unpack_from(">IQI", hdr2, 0xC4)

        self._fp.seek(raw_off)
        raw_comp = self._fp.read(raw_size)
        raw_tbl = _zstd_decompress(raw_comp, num_raw * 24) if self._compression == 5 else raw_comp
        self._raw_entries: list[tuple[int, int, int, int]] = []
        for i in range(num_raw):
            r_off, r_sz, g_idx, g_cnt = struct.unpack_from(">QQII", raw_tbl, i * 24)
            self._raw_entries.append((r_off, r_sz, g_idx, g_cnt))

        self._fp.seek(grp_off)
        grp_comp = self._fp.read(grp_size)
        entry_sz = 12 if self._is_rvz_pack else 8
        grp_tbl = _zstd_decompress(grp_comp, num_grp * entry_sz) if self._compression == 5 else grp_comp
        self._groups: list[tuple[int, int, int]] = []
        for i in range(num_grp):
            if self._is_rvz_pack:
                d_off, d_sz, rvz_packed = struct.unpack_from(">III", grp_tbl, i * 12)
            else:
                d_off, d_sz = struct.unpack_from(">II", grp_tbl, i * 8)
                rvz_packed = 0
            self._groups.append((d_off << 2, d_sz, rvz_packed))

    def _unpack_rvz_group(self, packed: bytes, disc_off: int, out_size: int) -> bytes:
        out = bytearray()
        pos = 0
        while len(out) < out_size and pos < len(packed):
            seg_size = struct.unpack_from(">I", packed, pos)[0]
            pos += 4
            if seg_size & 0x80000000:
                junk_len = seg_size & 0x7FFFFFFF
                seed = packed[pos : pos + SEED_WORDS * 4]
                pos += SEED_WORDS * 4
                prng = _LfgPrng(seed)
                prng.skip((disc_off + len(out)) % GC_SECTOR)
                out.extend(prng.generate(junk_len))
            else:
                out.extend(packed[pos : pos + seg_size])
                pos += seg_size
        if len(out) < out_size:
            out.extend(b"\x00" * (out_size - len(out)))
        return bytes(out[:out_size])

    def _read_rvz_group(self, g_idx: int, disc_off: int, expected_size: int) -> bytes:
        cached = self._chunk_cache.get(g_idx)
        if cached is not None:
            return cached
        d_off, d_sz, rvz_packed = self._groups[g_idx]
        is_compressed = bool(d_sz & 0x80000000) if self._is_rvz_pack else (self._compression != 0)
        real_sz = d_sz & 0x7FFFFFFF if self._is_rvz_pack else d_sz
        if real_sz == 0:
            data = b"\x00" * expected_size
        else:
            self._fp.seek(d_off)
            raw = self._fp.read(real_sz)
            if is_compressed and self._compression == 5:
                decomp_cap = max(rvz_packed, expected_size) + 64
                raw = _zstd_decompress(raw, decomp_cap)
            if self._is_rvz_pack and rvz_packed:
                data = self._unpack_rvz_group(raw, disc_off, expected_size)
            else:
                data = raw[:expected_size]
                if len(data) < expected_size:
                    data = data + b"\x00" * (expected_size - len(data))
        if len(self._chunk_cache) > 64:
            self._chunk_cache.clear()
        self._chunk_cache[g_idx] = data
        return data

    def read(self, offset: int, size: int) -> bytes:
        if not self.is_rvz:
            self._fp.seek(offset)
            return self._fp.read(size)

        out = bytearray()
        cur = offset
        end = offset + size
        if cur < 0x80:
            take = min(end - cur, 0x80 - cur)
            out.extend(self._dhead[cur : cur + take])
            cur += take
        while cur < end:
            found = False
            for r_off, r_sz, g_idx, _g_cnt in self._raw_entries:
                base = r_off - (r_off % GC_SECTOR)
                r_end = r_off + r_sz
                if base <= cur < r_end:
                    local_g = (cur - base) // self._chunk_size
                    g_start = base + local_g * self._chunk_size
                    g_bytes = min(self._chunk_size, r_end - g_start)
                    chunk = self._read_rvz_group(g_idx + local_g, g_start, g_bytes)
                    in_g = cur - g_start
                    take = min(end - cur, g_bytes - in_g)
                    out.extend(chunk[in_g : in_g + take])
                    cur += take
                    found = True
                    break
            if not found:
                next_bases = [r_off - (r_off % GC_SECTOR) for r_off, _, _, _ in self._raw_entries if r_off - (r_off % GC_SECTOR) > cur]
                next_off = min(next_bases) if next_bases else end
                take = min(end - cur, next_off - cur)
                out.extend(b"\x00" * take)
                cur += take
        return bytes(out)

    def _parse_fst(self) -> None:
        fst = self.read(self.fst_offset, self.fst_size)
        num_entries = struct.unpack_from(">I", fst, 8)[0]
        str_table_off = num_entries * 12

        def get_name(name_off: int) -> str:
            start = str_table_off + name_off
            end = fst.index(b"\x00", start)
            return fst[start:end].decode("ascii", errors="replace")

        dir_stack: list[tuple[str, int]] = [("", num_entries)]
        for idx in range(1, num_entries):
            while dir_stack and idx >= dir_stack[-1][1]:
                dir_stack.pop()
            w0, w1, w2 = struct.unpack_from(">III", fst, idx * 12)
            is_dir = bool(w0 >> 24)
            name = get_name(w0 & 0xFFFFFF)
            prefix = dir_stack[-1][0]
            full_path = f"{prefix}/{name}" if prefix else name
            if is_dir:
                dir_stack.append((full_path, w2))
            else:
                self._files[full_path.lower()] = GcFileEntry(path=full_path, offset=w1, size=w2)

    def list_files(self) -> list[GcFileEntry]:
        return sorted(self._files.values(), key=lambda e: e.path)

    def get_entry(self, path: str) -> GcFileEntry:
        key = path.lstrip("/").lower()
        if key not in self._files:
            raise FileNotFoundError(f"File not found on GC disc {self.path.name}: {path}")
        return self._files[key]

    def read_file(self, path: str) -> bytes:
        entry = self.get_entry(path)
        return self.read(entry.offset, entry.size)
