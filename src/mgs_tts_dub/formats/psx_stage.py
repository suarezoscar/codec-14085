"""Extractor for PlayStation 1 MGS/STAGE.DIR `sw` (WVX) SPU-ADPCM sound wave banks."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

import numpy as np

from mgs_tts_dub.formats.psx_adpcm import decode_spu_adpcm

SECTOR_ALIGN = 0x800


@dataclass(frozen=True)
class PsxStageSample:
    disc: int
    stage_name: str
    bank_id: str      # hex id e.g. "0xad5e"
    sample_index: int
    offset: int       # byte offset inside STAGE.DIR
    size: int         # ADPCM byte size
    sample_rate: int
    content_hash: str

    @property
    def duration_sec(self) -> float:
        return ((self.size // 16) * 28) / float(self.sample_rate)


class PsxStageArchive:
    """Indexes all unique SPU-ADPCM sound samples inside `sw` banks of PSX MGS/STAGE.DIR."""

    def __init__(self, data: bytes, disc_num: int = 1) -> None:
        self.data = data
        self.disc_num = disc_num
        self.samples: list[PsxStageSample] = []
        self._by_key: dict[tuple[str, int], PsxStageSample] = {}
        self._parse()

    def _parse(self) -> None:
        st = self.data
        tbl_sz = struct.unpack_from("<I", st, 0)[0]
        stages: list[tuple[str, int]] = []
        for off in range(4, tbl_sz, 12):
            name = st[off : off + 8].split(b"\x00", 1)[0].decode("ascii", errors="replace")
            sec = struct.unpack_from("<I", st, off + 8)[0]
            if name:
                stages.append((name, sec * SECTOR_ALIGN))

        seen_banks: set[str] = set()
        seen_hashes: set[str] = set()

        for i, (sname, soff) in enumerate(stages):
            send = stages[i + 1][1] if i + 1 < len(stages) else len(st)
            pos = soff + 4
            top_recs: list[tuple[str, int, int]] = []
            while pos + 8 <= send:
                hid, c1, c2, val = struct.unpack_from("<HBBI", st, pos)
                if hid == 0 and c1 == 0 and c2 == 0 and val == 0:
                    break
                tag = chr(c1) + chr(c2) if (32 <= c1 < 127 and 32 <= c2 < 127) else f"{c1:02x}{c2:02x}"
                if not tag.startswith("c"):
                    top_recs.append((tag, hid, val))
                pos += 8

            cur = soff + ((pos - soff + SECTOR_ALIGN - 1) // SECTOR_ALIGN) * SECTOR_ALIGN
            for tag, hid, sz in top_recs:
                if tag == "sw" and cur + sz <= send and sz > 0x100:
                    bank_id = f"0x{hid:04x}"
                    if bank_id not in seen_banks:
                        seen_banks.add(bank_id)
                        self._parse_sw_bank(sname, bank_id, cur, sz, seen_hashes)
                cur = ((cur + sz + SECTOR_ALIGN - 1) // SECTOR_ALIGN) * SECTOR_ALIGN

    def _parse_sw_bank(
        self,
        stage_name: str,
        bank_id: str,
        bank_off: int,
        bank_sz: int,
        seen_hashes: set[str],
    ) -> None:
        st = self.data
        data_rel = struct.unpack_from(">I", st, bank_off)[0]
        if data_rel < 0x20 or data_rel >= bank_sz:
            return

        # Default guard/stage WVX voice banks run at 11,025 Hz (pitch 0x0400) or 22,050 Hz;
        # we detect voice-length SPU-ADPCM runs terminated by flag 0x01/0x03/0x07.
        data_start = bank_off + data_rel
        bank_end = bank_off + bank_sz
        pos = data_start
        s_start = pos
        s_idx = 0

        while pos + 16 <= bank_end:
            flags = st[pos + 1]
            if flags in (0x01, 0x03, 0x07):
                s_end = pos + 16
                s_len = s_end - s_start
                if s_len >= 1200:  # >= ~0.18s @ 11025 Hz (skip tiny click/footstep SFX)
                    raw = st[s_start:s_end]
                    h = hashlib.sha256(raw).hexdigest()[:16]
                    if h not in seen_hashes:
                        seen_hashes.add(h)
                        # Guard bank 0xad5e and standard stage voice banks use 11025 Hz
                        sample = PsxStageSample(
                            disc=self.disc_num,
                            stage_name=stage_name,
                            bank_id=bank_id,
                            sample_index=s_idx,
                            offset=s_start,
                            size=s_len,
                            sample_rate=11025,
                            content_hash=h,
                        )
                        self.samples.append(sample)
                        self._by_key[(bank_id, s_idx)] = sample
                s_idx += 1
                s_start = s_end
            pos += 16

    def decode_pcm(self, sample: PsxStageSample) -> tuple[np.ndarray, int]:
        return decode_spu_adpcm(self.data[sample.offset : sample.offset + sample.size]), sample.sample_rate

    def get_sample(self, bank_id: str, sample_index: int) -> PsxStageSample:
        return self._by_key[(bank_id, sample_index)]
