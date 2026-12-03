"""Parser and offset-preserving, tick-interleaved repacker for GGSEA4 demo.dat (cutscenes).

Each cutscene block in demo.dat (Disc 1 or Disc 2) is aligned to 0x800 bytes and contains:
- 0x00000010: substream declarations
- 0x00000001: single 44.1 kHz stereo Ogg Vorbis audio stream (0x2000 B chunks @ 300 ticks/sec)
- 0x00000002: animation/camera frames (every 5 ticks = 60 fps, preserved verbatim)
- 0x000*0004: subtitle cue tables with start/end ticks (0x00010004=EN, 0x00050004=ES, ...)
- 0x000000F0: block terminator
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from mgs_tts_dub.formats.tts_vox import (
    AUDIO_CHUNK_SIZE,
    SECTOR_ALIGN,
    TICK_RATE,
    VoxPacket,
    _align16,
    _schedule_chunk_ticks,
)


@dataclass(frozen=True)
class DemoSubtitleCue:
    start_sec: float
    end_sec: float
    text: str


@dataclass(frozen=True)
class TtsDemoBlock:
    block_index: int
    voiced_index: int | None
    offset: int
    data_end: int
    aligned_end: int
    packets: tuple[VoxPacket, ...]

    @property
    def is_voiced(self) -> bool:
        return self.voiced_index is not None

    @property
    def budget_bytes(self) -> int:
        return self.aligned_end - self.offset


class TtsDemoArchive:
    """Indexed reader and offset-preserving repacker for GGSEA4 demo.dat."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.blocks: list[TtsDemoBlock] = []
        self.voiced_blocks: list[TtsDemoBlock] = []
        self._parse()

    def _parse(self) -> None:
        data = self.data
        size = len(data)
        pos = 0
        block_idx = 0
        voiced_idx = 0

        while pos + 16 <= size:
            w0, w1, _, _ = struct.unpack_from(">IIII", data, pos)
            if w0 == 0 and w1 == 0:
                pos = ((pos // SECTOR_ALIGN) + 1) * SECTOR_ALIGN
                continue

            start = pos
            pkts: list[VoxPacket] = []
            has_audio = False
            while pos + 16 <= size:
                ptype, psz, w2, w3 = struct.unpack_from(">IIII", data, pos)
                if psz < 16 or pos + psz > size:
                    raise ValueError(
                        f"Invalid TTS demo packet at 0x{pos:08x}: type=0x{ptype:08x}, size=0x{psz:08x}"
                    )
                pkts.append(VoxPacket(offset=pos - start, ptype=ptype, size=psz, w2=w2, w3=w3))
                if ptype == 0x00000001:
                    has_audio = True
                pos += psz
                if ptype == 0x000000F0:
                    break

            data_end = pos
            aligned_end = ((data_end + SECTOR_ALIGN - 1) // SECTOR_ALIGN) * SECTOR_ALIGN
            v_idx = voiced_idx if has_audio else None
            blk = TtsDemoBlock(
                block_index=block_idx,
                voiced_index=v_idx,
                offset=start,
                data_end=data_end,
                aligned_end=aligned_end,
                packets=tuple(pkts),
            )
            self.blocks.append(blk)
            if has_audio:
                self.voiced_blocks.append(blk)
                voiced_idx += 1
            block_idx += 1
            pos = aligned_end

    def extract_ogg(self, block: TtsDemoBlock) -> bytes:
        if not block.is_voiced:
            raise ValueError(f"Demo block {block.block_index} has no audio stream")
        ogg = bytearray()
        audio_pkts = [p for p in block.packets if p.ptype == 0x00000001]
        for p in audio_pkts[1:]:
            if p.w3 > 0:
                abs_off = block.offset + p.offset + 16
                ogg.extend(self.data[abs_off : abs_off + p.w3])
        return bytes(ogg)

    def extract_subtitles(self, block: TtsDemoBlock, lang_ptype: int = 0x00010004) -> list[DemoSubtitleCue]:
        """Parse timestamped subtitle cues from 0x000*0004 packets (for Author Mode alignment)."""
        cues: list[DemoSubtitleCue] = []
        for p in block.packets:
            if p.ptype != lang_ptype:
                continue
            pl = self.data[block.offset + p.offset + 16 : block.offset + p.offset + p.size]
            if len(pl) < 20:
                continue
            total_len = struct.unpack_from("<I", pl, 0)[0]
            pos = 4
            limit = min(len(pl), 4 + total_len)
            while pos + 16 <= limit:
                start_t, end_t, _speaker, entry_sz = struct.unpack_from("<IIII", pl, pos)
                if entry_sz < 16 or pos + entry_sz > limit + 4:
                    break
                raw_txt = pl[pos + 16 : min(limit, pos + entry_sz)].split(b"\x00", 1)[0]
                txt = raw_txt.decode("latin-1", errors="replace").replace("\n", " ").strip()
                if txt:
                    cues.append(
                        DemoSubtitleCue(
                            start_sec=start_t / TICK_RATE,
                            end_sec=end_t / TICK_RATE,
                            text=txt,
                        )
                    )
                pos += entry_sz
        return cues

    def max_ogg_bytes_for_block(self, block: TtsDemoBlock) -> int:
        fixed_bytes = sum(p.size for p in block.packets if p.ptype != 0x00000001)
        avail = block.budget_bytes - fixed_bytes - 0x20 - 0x10
        if avail <= 0:
            return 0
        n_full = avail // (AUDIO_CHUNK_SIZE + 16)
        rem = avail % (AUDIO_CHUNK_SIZE + 16)
        extra = max(0, (rem - 16) & ~15) if rem >= 32 else 0
        return n_full * AUDIO_CHUNK_SIZE + extra

    def rebuild_block_with_ogg(self, block: TtsDemoBlock, new_ogg: bytes) -> bytes:
        """Rebuild a cutscene block replacing only Ogg Vorbis audio chunks while preserving
        exact tick interleaving with 60 fps animation packets (0x02) and exact 0x800 size."""
        if not block.is_voiced:
            raise ValueError(f"Demo block {block.block_index} has no audio stream")

        decl_pkts = [p for p in block.packets if p.ptype == 0x00000010]
        audio_pkts = [p for p in block.packets if p.ptype == 0x00000001]
        other_pkts = [p for p in block.packets if p.ptype not in (0x00000010, 0x00000001, 0x000000F0)]
        orig_f0 = block.packets[-1]

        chunks = [new_ogg[i : i + AUDIO_CHUNK_SIZE] for i in range(0, len(new_ogg), AUDIO_CHUNK_SIZE)]
        if not chunks:
            raise ValueError("Replacement Ogg Vorbis stream cannot be empty")
        ticks = _schedule_chunk_ticks(new_ogg)

        out = bytearray()

        # 1. Substream declarations verbatim
        for p in decl_pkts:
            abs_off = block.offset + p.offset
            out.extend(self.data[abs_off : abs_off + p.size])

        # 2. Tick-sorted interleaving of audio chunks and animation/subtitle packets
        events: list[tuple[int, int, int, bytes]] = []

        hdr_p = audio_pkts[0]
        hdr_bytes = self.data[block.offset + hdr_p.offset : block.offset + hdr_p.offset + hdr_p.size]
        events.append((0, 0, 0, hdr_bytes))

        for seq, (chunk_data, tick) in enumerate(zip(chunks, ticks), 1):
            padded_len = _align16(len(chunk_data))
            pkt = bytearray(struct.pack(">IIII", 0x00000001, 16 + padded_len, tick, len(chunk_data)))
            pkt.extend(chunk_data)
            if padded_len > len(chunk_data):
                pkt.extend(b"\x00" * (padded_len - len(chunk_data)))
            events.append((tick, 1 if seq == 1 else 2, seq, bytes(pkt)))

        eos_tick = ticks[-1] + 1
        events.append((eos_tick, 2, len(chunks) + 1, struct.pack(">IIII", 0x00000001, 0x10, eos_tick, 0)))

        for seq, p in enumerate(other_pkts):
            abs_off = block.offset + p.offset
            raw = self.data[abs_off : abs_off + p.size]
            prio = 2 if (p.ptype & 0xFFFF) == 0x0004 else 3
            events.append((p.w2, prio, seq, raw))

        events.sort(key=lambda e: (e[0], e[1], e[2]))
        for _, _, _, raw in events:
            out.extend(raw)

        # 3. Terminator 0xF0 preserving original duration tick
        f0_tick = max(orig_f0.w2, eos_tick + int(TICK_RATE))
        out.extend(struct.pack(">IIII", 0x000000F0, 0x10, f0_tick, 0))

        if len(out) > block.budget_bytes:
            raise ValueError(
                f"Rebuilt demo block {block.block_index} ({len(out):,} B) exceeds budget ({block.budget_bytes:,} B)"
            )

        out.extend(b"\x00" * (block.budget_bytes - len(out)))
        return bytes(out)

    def repack(self, replacements: dict[int, bytes]) -> bytes:
        """Return a complete demo.dat replacing voiced blocks by voiced_index -> ogg_bytes."""
        out = bytearray(self.data)
        for v_idx, new_ogg in replacements.items():
            blk = self.voiced_blocks[v_idx]
            rebuilt = self.rebuild_block_with_ogg(blk, new_ogg)
            out[blk.offset : blk.aligned_end] = rebuilt
        return bytes(out)
