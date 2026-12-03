"""ISO9660 reader for PlayStation 1 raw .bin (2352-byte sectors) and .iso (2048-byte) disc images."""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

SYNC_PATTERN = b"\x00\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\x00"
RAW_SECTOR_SIZE = 2352
USER_SECTOR_SIZE = 2048
MODE2_DATA_OFFSET = 24  # 12 sync + 4 header + 8 subheader (Mode 2 Form 1/2)


@dataclass(frozen=True)
class PsxFileEntry:
    path: str
    lba: int
    size: int
    is_dir: bool


class PsxDisc:
    """Random-access ISO9660 reader for PS1 BIN/ISO images."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self._fp: BinaryIO = self.path.open("rb")
        self._fp.seek(0)
        head = self._fp.read(16)
        self.is_raw_bin = head[:12] == SYNC_PATTERN
        self.sector_size = RAW_SECTOR_SIZE if self.is_raw_bin else USER_SECTOR_SIZE
        self.data_offset = MODE2_DATA_OFFSET if self.is_raw_bin else 0
        self.volume_id = ""
        self.product_id = ""
        self._files: dict[str, PsxFileEntry] = {}
        self._parse_iso9660()

    def close(self) -> None:
        self._fp.close()

    def __enter__(self) -> PsxDisc:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def read_sector_user(self, lba: int) -> bytes:
        """Read 2048 bytes of user data from Mode 2 Form 1 (or plain ISO) sector."""
        self._fp.seek(lba * self.sector_size + self.data_offset)
        return self._fp.read(USER_SECTOR_SIZE)

    def read_sector_raw(self, lba: int) -> bytes:
        """Read full 2352-byte raw sector (required for CD-XA / STR audio streams)."""
        if not self.is_raw_bin:
            raise ValueError(f"{self.path.name} is not a raw 2352-byte .bin image")
        self._fp.seek(lba * RAW_SECTOR_SIZE)
        return self._fp.read(RAW_SECTOR_SIZE)

    def read_sectors_user(self, lba: int, num_bytes: int) -> bytes:
        """Read contiguous Mode 2 Form 1 user data spanning multiple sectors."""
        n_sectors = (num_bytes + USER_SECTOR_SIZE - 1) // USER_SECTOR_SIZE
        chunks = bytearray()
        for i in range(n_sectors):
            chunks.extend(self.read_sector_user(lba + i))
        return bytes(chunks[:num_bytes])

    def _parse_iso9660(self) -> None:
        pvd = self.read_sector_user(16)
        if pvd[0] != 1 or pvd[1:6] != b"CD001":
            raise ValueError(f"Invalid ISO9660 Primary Volume Descriptor in {self.path}")
        self.volume_id = pvd[40:72].decode("ascii", errors="replace").strip()
        root_rec = pvd[156 : 156 + 34]
        root_lba = struct.unpack_from("<I", root_rec, 2)[0]
        root_size = struct.unpack_from("<I", root_rec, 10)[0]
        self._walk_dir("", root_lba, root_size)

        # Detect product ID from SYSTEM.CNF if present
        if "SYSTEM.CNF" in self._files:
            cnf = self.read_file("SYSTEM.CNF").decode("ascii", errors="replace")
            m = re.search(r"cdrom:\\+([A-Z]{4}_\d{3}\.\d{2})", cnf, re.IGNORECASE)
            if m:
                self.product_id = m.group(1).upper()

    def _walk_dir(self, prefix: str, lba: int, size: int) -> None:
        data = self.read_sectors_user(lba, size)
        pos = 0
        while pos < len(data):
            rec_len = data[pos]
            if rec_len == 0:
                # Advance to next 2048-byte sector boundary
                pos = ((pos // USER_SECTOR_SIZE) + 1) * USER_SECTOR_SIZE
                continue
            rec = data[pos : pos + rec_len]
            pos += rec_len
            entry_lba = struct.unpack_from("<I", rec, 2)[0]
            entry_size = struct.unpack_from("<I", rec, 10)[0]
            flags = rec[25]
            name_len = rec[32]
            raw_name = rec[33 : 33 + name_len]
            if raw_name in (b"\x00", b"\x01"):
                continue
            name = raw_name.decode("ascii", errors="replace").split(";")[0]
            full_path = f"{prefix}/{name}" if prefix else name
            is_dir = bool(flags & 0x02)
            entry = PsxFileEntry(path=full_path, lba=entry_lba, size=entry_size, is_dir=is_dir)
            if is_dir:
                self._walk_dir(full_path, entry_lba, entry_size)
            else:
                self._files[full_path.upper()] = entry

    def list_files(self) -> list[PsxFileEntry]:
        return sorted(self._files.values(), key=lambda e: e.path)

    def get_entry(self, path: str) -> PsxFileEntry:
        key = path.lstrip("/").upper()
        if key not in self._files:
            raise FileNotFoundError(f"File not found on PSX disc {self.path.name}: {path}")
        return self._files[key]

    def read_file(self, path: str) -> bytes:
        entry = self.get_entry(path)
        return self.read_sectors_user(entry.lba, entry.size)

    def iter_raw_sectors(self, path: str):
        """Yield (sector_index, raw_2352_bytes) for every sector occupied by a file."""
        entry = self.get_entry(path)
        n_sectors = (entry.size + USER_SECTOR_SIZE - 1) // USER_SECTOR_SIZE
        for i in range(n_sectors):
            yield i, self.read_sector_raw(entry.lba + i)
