"""Parser for GGSEA4 shared/codec.dat GCL string tables and subtitle extraction."""

from __future__ import annotations

import bisect
from dataclasses import dataclass
import re
import struct

from mgs_tts_dub.formats.tts_vox import TtsVoxArchive

# GGSEA4 GameCube 0x1F accent/punctuation escape table (shared across codec.dat & demo.dat)
_TTS_1F_MAP: dict[int, str] = {
    0x07: "à",
    0x08: "á",
    0x09: "â",
    0x0A: "ä",
    0x0D: "ç",
    0x0E: "è",
    0x0F: "é",
    0x10: "ê",
    0x11: "ë",
    0x12: "ì",
    0x13: "í",
    0x14: "î",
    0x15: "ï",
    0x17: "ñ",
    0x18: "ó",
    0x19: "ô",
    0x1A: "ö",
    0x1C: "ù",
    0x1D: "ú",
    0x1E: "ü",
    0x20: "ß",
    0x2B: "À",
    0x2C: "Á",
    0x2D: "Â",
    0x2E: "Ä",
    0x31: "Ç",
    0x32: "È",
    0x33: "É",
    0x34: "Ê",
    0x35: "Ë",
    0x36: "Ì",
    0x37: "Í",
    0x38: "Î",
    0x39: "Ï",
    0x3B: "Ñ",
    0x3C: "Ó",
    0x3D: "Ô",
    0x3E: "Ö",
    0x3F: "Ù",
    0x40: "Ú",
    0x41: "¿",
    0x42: "¡",
    0x43: "Ü",
}

# Language index inside GGSEA4 6-language codec.dat GCL scripts
LANG_INDEX: dict[str, int] = {
    "en": 0,
    "fr": 1,
    "de": 2,
    "it": 3,
    "es": 4,
    "jp": 5,
}


@dataclass(frozen=True)
class CodecStringRef:
    offset: int
    length: int
    text: str


@dataclass(frozen=True)
class CodecStringTable:
    table_start: int
    table_end: int
    base_offset: int
    ptrs: list[int]

    def get_ref(self, codec_dat: bytes, str_index: int) -> CodecStringRef | None:
        if str_index < 0 or str_index >= len(self.ptrs):
            return None
        off = self.base_offset + self.ptrs[str_index]
        end = codec_dat.find(b"\x00", off)
        if end < 0 or end <= off:
            return None
        return CodecStringRef(
            offset=off,
            length=end - off,
            text=decode_tts_text(codec_dat[off:end]),
        )


def decode_tts_text(raw: bytes) -> str:
    """Decode GGSEA4 ASCII + 0x1F escaped European text to clean UTF-8."""
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        b = raw[i]
        if b == 0:
            break
        if b == 0x1F and i + 1 < n:
            out.append(_TTS_1F_MAP.get(raw[i + 1], ""))
            i += 2
        elif b in (0x0A, 0x0D):
            out.append(" ")
            i += 1
        elif 0x20 <= b < 0x7F:
            out.append(chr(b))
            i += 1
        else:
            i += 1
    return " ".join("".join(out).split())


def read_codec_string(codec_dat: bytes, offset: int, length: int) -> str:
    """Deterministically read and decode a string slice from shared/codec.dat."""
    return decode_tts_text(codec_dat[offset : offset + length])


def normalize_for_tts(text: str, lang: str = "es") -> str:
    """Light phonetic normalization for TTS engines without altering dialogue meaning."""
    # Strip parenthetical stage directions like "(Emocionado)" or "(Susurrando)"
    s = re.sub(r"\([^)]{1,32}\)", "", text)
    # Strip control tokens or stray formatting markers
    s = s.replace("...", ", ")
    if lang == "es":
        # GameCube button & military acronyms pronounced cleanly in Castilian Spanish
        replacements = [
            (r"\bStick\s+C\b", "Stick Ce"),
            (r"\bC-Stick\b", "Stick Ce"),
            (r"\bBotón\s+Z\b", "Botón Zeta"),
            (r"\bBotón\s+X\b", "Botón Equis"),
            (r"\bBotón\s+Y\b", "Botón Y griega"),
            (r"\bBotón\s+L\b", "Botón Ele"),
            (r"\bBotón\s+R\b", "Botón Erre"),
            (r"\bO2\b", "O dos"),
            (r"\bC4\b", "C cuatro"),
            (r"\bC-4\b", "C cuatro"),
            (r"\bSOCOM\b", "Socom"),
            (r"\bDARPA\b", "Darpa"),
            (r"\bFOXDIE\b", "Foxdai"),
            (r"\bFOXHOUND\b", "Foxhound"),
            (r"\bVR\b", "realidad virtual"),
            (r"\bMGS\b", "Metal Gear Solid"),
        ]
        for pat, rep in replacements:
            s = re.sub(pat, rep, s, flags=re.IGNORECASE)
    return " ".join(s.split()).strip()


def parse_codec_tables(codec_dat: bytes) -> list[CodecStringTable]:
    """Locate all 0x80xxxxxx string pointer tables inside shared/codec.dat."""
    tables: list[CodecStringTable] = []
    n_bytes = len(codec_dat)
    pos = 0
    while True:
        p = codec_dat.find(b"\x00\x00\x00\x80", pos)
        if p < 0:
            break
        if p + 8 <= n_bytes:
            v1 = struct.unpack_from("<I", codec_dat, p + 4)[0]
            if (v1 & 0xFF000000) == 0x80000000 and 1 <= (v1 & 0xFFFFFF) <= 600:
                end_t = p + 4
                prev = 0
                while end_t + 4 <= n_bytes:
                    v = struct.unpack_from("<I", codec_dat, end_t)[0]
                    if (
                        (v & 0xFF000000) == 0x80000000
                        and (v & 0xFFFFFF) > prev
                        and (v & 0xFFFFFF) - prev < 1500
                    ):
                        prev = v & 0xFFFFFF
                        end_t += 4
                    else:
                        break
                count = (end_t - p) // 4
                if count >= 6:
                    ptrs = [
                        struct.unpack_from("<I", codec_dat, p + k * 4)[0] & 0xFFFFFF
                        for k in range(count)
                    ]
                    tables.append(CodecStringTable(p, end_t, end_t, ptrs))
                    pos = end_t
                    continue
        pos = p + 4
    return tables


def _parse_gcl_play_vox_strings(
    codec_dat: bytes,
    hit_pos: int,
    table: CodecStringTable,
    max_scan: int = 1024,
) -> list[CodecStringRef]:
    """Extract all `6d 0e <u16_le>` subtitle string refs inside a single `01 <varint_len> 0a <sec_le>` GCL block."""
    block_end = min(len(codec_dat), hit_pos + max_scan)
    if hit_pos >= 3 and codec_dat[hit_pos - 3] == 0x01 and codec_dat[hit_pos - 2] >= 0x80:
        blen = ((codec_dat[hit_pos - 2] & 0x7F) << 8) | codec_dat[hit_pos - 1]
        if 12 <= blen <= 8192:
            block_end = min(len(codec_dat), hit_pos + blen)
    elif hit_pos >= 2 and codec_dat[hit_pos - 2] == 0x01 and codec_dat[hit_pos - 1] < 0x80:
        blen = codec_dat[hit_pos - 1]
        if blen >= 12:
            block_end = min(len(codec_dat), hit_pos + blen)

    seg = codec_dat[hit_pos + 5 : block_end]
    refs: list[CodecStringRef] = []
    pos = 0
    while True:
        q = seg.find(b"\x6d\x0e", pos)
        if q < 0 or q + 4 > len(seg):
            break
        sidx = struct.unpack_from("<H", seg, q + 2)[0]
        ref = table.get_ref(codec_dat, sidx)
        if ref is not None and ref.text:
            refs.append(ref)
        pos = q + 4
    return refs


def extract_vox_script_refs(
    codec_dat: bytes,
    vox_sector: int,
    tables: list[CodecStringTable],
    table_starts: list[int],
    lang_index: int = 4,
) -> list[CodecStringRef]:
    """Return the exact subtitle string refs for a VOX block sector in the chosen language (4=ES)."""
    from collections import defaultdict

    pat = b"\x0a" + struct.pack("<I", vox_sector)
    by_table: dict[int, list[int]] = defaultdict(list)
    pos = 0
    while True:
        h = codec_dat.find(pat, pos)
        if h < 0:
            break
        ti = bisect.bisect_right(table_starts, h) - 1
        if ti >= 0:
            by_table[ti].append(h)
        pos = h + 5
    if not by_table:
        return []

    best: list[CodecStringRef] = []
    for ti, hits in by_table.items():
        # Every script table repeats its calls across 6 language branches (EN, FR, DE, IT, ES, JP).
        # If the same call appears K times per language inside one table, hits has 6*K entries;
        # each language branch has K hits, so language `lang_index` starts at `lang_index * (len // 6)`.
        if len(hits) >= 6 and len(hits) % 6 == 0:
            per_lang = len(hits) // 6
            hit = hits[lang_index * per_lang]
        elif len(hits) > lang_index:
            hit = hits[lang_index]
        else:
            continue
        refs = _parse_gcl_play_vox_strings(codec_dat, hit, tables[ti])
        if len(refs) > len(best):
            best = refs
    return best
