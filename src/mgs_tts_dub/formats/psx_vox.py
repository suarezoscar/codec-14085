"""Parser for PlayStation 1 PS1 1998 MGS/VOX.DAT voice archives."""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from mgs_tts_dub.formats.psx_adpcm import decode_spu_adpcm

SECTOR_ALIGN = 0x800


@dataclass(frozen=True)
class PsxVoxBlock:
    index: int
    offset: int
    end_offset: int
    adpcm_size: int
    volume: int
    pitch: int
    channels: int
    adpcm_chunks: tuple[tuple[int, int], ...]  # (offset_in_file, length)

    @property
    def sample_rate(self) -> int:
        # PSX SPU pitch 0x1000 == 44100 Hz (0x0800 == 22050 Hz)
        return max(8000, int(round(44100.0 * self.pitch / 0x1000)))

    @property
    def duration_sec(self) -> float:
        total_samples = (self.adpcm_size // 16) * 28
        return total_samples / float(self.sample_rate * max(1, self.channels))


class PsxVoxArchive:
    """Indexed view of a PSX MGS/VOX.DAT container."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.blocks: list[PsxVoxBlock] = []
        self._parse()

    def _parse(self) -> None:
        data = self.data
        size = len(data)
        pos = 0
        idx = 0

        while pos + 4 <= size:
            b0 = data[pos]
            if b0 == 0x00:
                pos = ((pos // SECTOR_ALIGN) + 1) * SECTOR_ALIGN
                continue

            start = pos
            adpcm_size = 0
            volume = 0x3FFF
            pitch = 0x0800
            channels = 1
            chunks: list[tuple[int, int]] = []

            while pos + 4 <= size:
                t = data[pos]
                sz = data[pos + 1] | (data[pos + 2] << 8) | (data[pos + 3] << 16)
                if t == 0x10 and sz == 8:
                    pos += 8
                elif t == 0x02 and sz >= 16:
                    # Header payload: [4B adpcm_size BE][2B vol BE][2B pitch BE][1B ch][1B ...]
                    adpcm_size = struct.unpack_from(">I", data, pos + 4)[0]
                    volume, pitch = struct.unpack_from(">HH", data, pos + 8)
                    channels = data[pos + 12] or 1
                    pos += sz
                elif t == 0x01 and sz > 4:
                    chunks.append((pos + 4, sz - 4))
                    pos += sz
                elif t == 0xF0 and sz == 4:
                    pos += 4
                    break
                elif sz >= 4 and pos + sz <= size:
                    pos += sz
                else:
                    raise ValueError(
                        f"Unexpected PSX VOX packet at 0x{pos:08x}: type=0x{t:02x}, size=0x{sz:06x}"
                    )

            aligned_end = ((pos + SECTOR_ALIGN - 1) // SECTOR_ALIGN) * SECTOR_ALIGN
            actual_adpcm = sum(length for _, length in chunks)
            self.blocks.append(
                PsxVoxBlock(
                    index=idx,
                    offset=start,
                    end_offset=aligned_end,
                    adpcm_size=adpcm_size or actual_adpcm,
                    volume=volume,
                    pitch=pitch,
                    channels=channels,
                    adpcm_chunks=tuple(chunks),
                )
            )
            idx += 1
            pos = aligned_end

    def extract_adpcm(self, block_index: int) -> bytes:
        blk = self.blocks[block_index]
        buf = bytearray()
        for off, length in blk.adpcm_chunks:
            buf.extend(self.data[off : off + length])
        return bytes(buf)

    def decode_pcm(self, block_index: int, *, preserve_stereo: bool = False) -> tuple[np.ndarray, int]:
        blk = self.blocks[block_index]
        adpcm = self.extract_adpcm(block_index)
        if blk.channels == 2:
            # Stereo PSX VOX/DEMO streams use 0x1000-byte L/R interleave per 0x2000 chunk
            interleave = 0x1000
            left_b = bytearray()
            right_b = bytearray()
            for off in range(0, len(adpcm), interleave * 2):
                left_b.extend(adpcm[off : off + interleave])
                right_b.extend(adpcm[off + interleave : off + interleave * 2])
            left_pcm = decode_spu_adpcm(bytes(left_b))
            right_pcm = decode_spu_adpcm(bytes(right_b))
            n = min(len(left_pcm), len(right_pcm))
            if preserve_stereo:
                stereo = np.stack([left_pcm[:n], right_pcm[:n]], axis=1).astype(np.float32)
                return stereo, blk.sample_rate
            mono = ((left_pcm[:n] + right_pcm[:n]) * 0.5).astype(np.float32)
            return mono, blk.sample_rate
        return decode_spu_adpcm(adpcm), blk.sample_rate
