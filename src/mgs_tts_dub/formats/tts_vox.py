"""Parser and offset-preserving repacker for GGSEA4 shared/vox.dat.

Each block in shared/vox.dat is aligned to 0x800 bytes and consists of big-endian
16-byte-header packets:
    struct PacketHeader { u32 type; u32 size; u32 w2; u32 w3; };
terminated by a packet of type 0x000000F0.

Voiced blocks contain:
- 0x00000010 substream declarations
- 0x00000001 audio stream header (codec 7 = Ogg Vorbis, chunk_size = 0x2000)
- 0x00000001 audio data packets (up to 0x2000 bytes each, scheduled at 300 ticks/sec)
- 0x00000001 EOS audio packet (w3 = 0)
- 0x00000007 face/lip animation data
- 0x000*0006 per-language cue timing tables (0x00010006=EN, 0x00050006=ES, ...)
- 0x000000F0 block terminator (w2 = last_audio_w2 + 300)
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

SECTOR_ALIGN = 0x800
AUDIO_CHUNK_SIZE = 0x2000
TICK_RATE = 300.0
PREBUFFER_CHUNKS = 7  # chunks 0..6 are pre-buffered at w2 = 0..6


@dataclass(frozen=True)
class VoxPacket:
    offset: int  # relative to block start
    ptype: int
    size: int
    w2: int
    w3: int


@dataclass(frozen=True)
class SubtitleCue:
    start_tick: int
    end_tick: int
    speaker_id: int


@dataclass(frozen=True)
class TtsVoxBlock:
    block_index: int
    voiced_index: int | None  # 0..1094 for voiced blocks, None for unvoiced text blocks
    offset: int               # byte offset in shared/vox.dat (0x800 aligned)
    data_end: int             # byte offset right after 0xF0 packet
    aligned_end: int          # 0x800-aligned end offset (next block start)
    packets: tuple[VoxPacket, ...]

    @property
    def is_voiced(self) -> bool:
        return self.voiced_index is not None

    @property
    def budget_bytes(self) -> int:
        return self.aligned_end - self.offset


def _align16(n: int) -> int:
    return (n + 15) & ~15


def _ogg_vorbis_sample_rate(ogg: bytes, default: int = 32000) -> int:
    """Read the sample rate from the Ogg Vorbis identification header."""
    idx = ogg.find(b"\x01vorbis")
    if idx != -1 and idx + 16 <= len(ogg):
        sr = struct.unpack_from("<I", ogg, idx + 12)[0]
        if 8000 <= sr <= 96000:
            return sr
    return default


def _ogg_page_times(ogg: bytes, sample_rate: int | None = None) -> list[tuple[int, float]]:
    """Walk real Ogg pages via segment tables and return (byte_offset, seconds)."""
    sr = sample_rate or _ogg_vorbis_sample_rate(ogg)
    pages: list[tuple[int, float]] = []
    pos = 0
    total = len(ogg)
    while pos + 27 <= total:
        if ogg[pos : pos + 4] != b"OggS":
            nxt = ogg.find(b"OggS", pos + 1)
            if nxt == -1:
                break
            pos = nxt
            continue
        granule = struct.unpack_from("<q", ogg, pos + 6)[0]
        n_segs = ogg[pos + 26]
        if pos + 27 + n_segs > total:
            break
        body_len = sum(ogg[pos + 27 : pos + 27 + n_segs])
        if granule >= 0:
            pages.append((pos, granule / float(sr)))
        pos += 27 + n_segs + body_len
    return pages


def _schedule_chunk_ticks(ogg: bytes, sample_rate: int | None = None) -> list[int]:
    """Compute GC engine 300 Hz delivery ticks (w2) for 0x2000-byte Ogg Vorbis chunks."""
    n_chunks = (len(ogg) + AUDIO_CHUNK_SIZE - 1) // AUDIO_CHUNK_SIZE
    if n_chunks == 0:
        return []
    pages = _ogg_page_times(ogg, sample_rate)
    ticks: list[int] = []
    for k in range(n_chunks):
        if k < PREBUFFER_CHUNKS:
            ticks.append(k)
        else:
            # Deliver chunk k when playback approaches byte offset (k - 6) * 0x2000
            ref_byte = (k - PREBUFFER_CHUNKS + 1) * AUDIO_CHUNK_SIZE
            sec = 0.0
            for p_off, p_sec in pages:
                if p_off <= ref_byte:
                    sec = p_sec
                else:
                    break
            t = max(ticks[-1] + 1, int(round(sec * TICK_RATE)))
            ticks.append(t)
    return ticks


class TtsVoxArchive:
    """Indexed reader and offset-preserving repacker for GGSEA4 shared/vox.dat."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.blocks: list[TtsVoxBlock] = []
        self.voiced_blocks: list[TtsVoxBlock] = []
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
                        f"Invalid TTS vox packet at 0x{pos:08x}: type=0x{ptype:08x}, size=0x{psz:08x}"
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
            blk = TtsVoxBlock(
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

    def extract_ogg(self, block: TtsVoxBlock) -> bytes:
        """Extract raw Ogg Vorbis stream from a voiced block."""
        if not block.is_voiced:
            raise ValueError(f"Block {block.block_index} is not a voiced block")
        ogg = bytearray()
        audio_pkts = [p for p in block.packets if p.ptype == 0x00000001]
        # Skip audio header packet (size == 0x20, w3 == 8) and EOS packet (w3 == 0)
        for p in audio_pkts[1:]:
            if p.w3 > 0:
                abs_off = block.offset + p.offset + 16
                ogg.extend(self.data[abs_off : abs_off + p.w3])
        return bytes(ogg)

    def max_ogg_bytes_for_block(self, block: TtsVoxBlock) -> int:
        """Compute maximum Ogg Vorbis payload size that fits inside block's exact 0x800 budget."""
        # Non-audio packets stay verbatim
        fixed_bytes = sum(p.size for p in block.packets if p.ptype != 0x00000001)
        # Overhead for audio header (0x20) + EOS packet (0x10)
        avail = block.budget_bytes - fixed_bytes - 0x20 - 0x10
        if avail <= 0:
            return 0
        # Each 0x2000-byte chunk takes 0x2010 bytes; reserve 16B header + up to 15B align per chunk
        n_full = avail // (AUDIO_CHUNK_SIZE + 16)
        rem = avail % (AUDIO_CHUNK_SIZE + 16)
        extra = max(0, (rem - 16) & ~15) if rem >= 32 else 0
        return n_full * AUDIO_CHUNK_SIZE + extra

    def extract_cues(self, block: TtsVoxBlock, lang_packet_type: int = 0x00050006) -> list[SubtitleCue]:
        """Parse 20-byte cue timing entries from a voiced block's language packet."""
        cues: list[SubtitleCue] = []
        for p in block.packets:
            if p.ptype == lang_packet_type:
                payload = self.data[block.offset + p.offset + 16 : block.offset + p.offset + p.size]
                if len(payload) < 4:
                    continue
                total_len = struct.unpack_from("<I", payload, 0)[0]
                pos = 4
                while pos + 20 <= min(len(payload), 4 + total_len):
                    start_t, end_t, speaker, entry_sz, _ = struct.unpack_from("<IIIII", payload, pos)
                    cues.append(SubtitleCue(start_tick=start_t, end_tick=end_t, speaker_id=speaker))
                    pos += max(20, entry_sz)
        return cues

    def rebuild_block_with_ogg(
        self,
        block: TtsVoxBlock,
        new_ogg: bytes,
        sample_rate: int | None = None,
    ) -> bytes:
        """Rebuild a single voiced block with a new Ogg Vorbis stream, preserving exact block size.

        Packet ordering mirrors the original game layout:
        1. All 0x10 substream declarations
        2. Audio header packet (type 1, size 0x20)
        3. First audio data chunk (chunk 0, w2=0)
        4. All metadata / subtitle cue packets (0x000*0006, 0x00000007)
        5. Remaining audio data chunks (chunks 1..N-1) interleaved cleanly
        6. EOS audio packet (type 1, size 0x10, w3=0)
        7. Terminator packet 0xF0 (w2 = eos_w2 + 300)
        8. Zero padding to block.budget_bytes
        """
        if not block.is_voiced:
            raise ValueError(f"Block {block.block_index} is not a voiced block")

        decl_pkts = [p for p in block.packets if p.ptype == 0x00000010]
        audio_pkts = [p for p in block.packets if p.ptype == 0x00000001]
        meta_pkts = [
            p for p in block.packets if p.ptype not in (0x00000010, 0x00000001, 0x000000F0)
        ]

        chunks = [
            new_ogg[i : i + AUDIO_CHUNK_SIZE] for i in range(0, len(new_ogg), AUDIO_CHUNK_SIZE)
        ]
        if not chunks:
            raise ValueError("Replacement Ogg Vorbis stream cannot be empty")
        ticks = _schedule_chunk_ticks(new_ogg, sample_rate)

        out = bytearray()

        # 1. Substream declarations (verbatim)
        for p in decl_pkts:
            abs_off = block.offset + p.offset
            out.extend(self.data[abs_off : abs_off + p.size])

        # 2. Audio header packet (verbatim from original)
        hdr_p = audio_pkts[0]
        out.extend(self.data[block.offset + hdr_p.offset : block.offset + hdr_p.offset + hdr_p.size])

        def emit_audio_chunk(chunk_data: bytes, tick: int) -> None:
            padded_len = _align16(len(chunk_data))
            pkt_size = 16 + padded_len
            out.extend(struct.pack(">IIII", 0x00000001, pkt_size, tick, len(chunk_data)))
            out.extend(chunk_data)
            if padded_len > len(chunk_data):
                out.extend(b"\x00" * (padded_len - len(chunk_data)))

        # 3. First audio chunk before metadata (matches original layout)
        emit_audio_chunk(chunks[0], ticks[0])

        # 4. Metadata & cue packets (verbatim)
        for p in meta_pkts:
            abs_off = block.offset + p.offset
            out.extend(self.data[abs_off : abs_off + p.size])

        # 5. Remaining audio chunks
        for chunk_data, tick in zip(chunks[1:], ticks[1:]):
            emit_audio_chunk(chunk_data, tick)

        # 6. EOS audio packet
        eos_tick = ticks[-1] + 1
        out.extend(struct.pack(">IIII", 0x00000001, 0x10, eos_tick, 0))

        # 7. Terminator 0xF0 packet
        f0_tick = eos_tick + int(TICK_RATE)
        out.extend(struct.pack(">IIII", 0x000000F0, 0x10, f0_tick, 0))

        if len(out) > block.budget_bytes:
            raise ValueError(
                f"Rebuilt block {block.block_index} ({len(out):,} B) exceeds fixed budget "
                f"({block.budget_bytes:,} B); lower Vorbis bitrate to fit."
            )

        # 8. Zero-pad to exact original aligned size
        out.extend(b"\x00" * (block.budget_bytes - len(out)))
        return bytes(out)

    def repack(self, replacements: dict[int, bytes]) -> bytes:
        """Return a complete shared/vox.dat replacing voiced blocks by voiced_index -> ogg_bytes."""
        out = bytearray(self.data)
        for v_idx, new_ogg in replacements.items():
            blk = self.voiced_blocks[v_idx]
            rebuilt = self.rebuild_block_with_ogg(blk, new_ogg)
            out[blk.offset : blk.aligned_end] = rebuilt
        return bytes(out)
