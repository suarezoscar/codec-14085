"""Parser and CD-XA 4-bit ADPCM decoder for PlayStation 1 MGS/ZMOVIE.STR."""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from mgs_tts_dub.discs.psx_bin import PsxDisc

# Standard CD-XA ADPCM filter coefficients (numerator / 64)
_XA_K0 = (0.0, 60.0 / 64.0, 115.0 / 64.0, 98.0 / 64.0)
_XA_K1 = (0.0, 0.0, -52.0 / 64.0, -55.0 / 64.0)


@dataclass(frozen=True)
class PsxMovieSegment:
    index: int
    start_sector: int
    end_sector: int
    audio_sectors: tuple[int, ...]  # relative sector indices inside ZMOVIE.STR
    sample_rate: int
    channels: int

    @property
    def duration_sec(self) -> float:
        # 18 sound groups * 224 samples = 4032 samples/sector (2016/ch stereo)
        return (len(self.audio_sectors) * 4032) / float(self.sample_rate * self.channels)


def decode_xa_adpcm_sectors(
    raw_sectors: list[bytes],
    *,
    channels: int = 2,
) -> np.ndarray:
    """Decode raw 2352-byte CD-XA Mode 2 Form 2 4-bit ADPCM sectors to float32 PCM.

    Returns shape (N, 2) for stereo or (N,) for mono.
    Each sector carries 18 sound groups of 128 bytes starting at byte offset 24:
      - bytes 0..15: sound parameters (headers for 8 sound units, duplicated)
      - bytes 16..127: 112 bytes = 28 words of 4 bytes (8 nibbles per 4-byte word,
        one nibble for each of the 8 sound units in the group).
    For stereo, even sound units (0,2,4,6) are Left and odd (1,3,5,7) are Right.
    """
    n_sec = len(raw_sectors)
    if n_sec == 0:
        return np.zeros((0, 2) if channels == 2 else (0,), dtype=np.float32)

    frames_per_sec = 2016 if channels == 2 else 4032
    out = np.empty((n_sec * frames_per_sec, 2) if channels == 2 else (n_sec * frames_per_sec,), dtype=np.float32)

    # Persistent decoder filter state per channel
    s1 = [0.0, 0.0]
    s2 = [0.0, 0.0]
    out_pos = 0

    for raw in raw_sectors:
        payload = raw[24 : 24 + 2304]
        for grp in range(18):
            g = payload[grp * 128 : (grp + 1) * 128]
            # Read 8 sound-unit headers from bytes 4..11 (redundant copy in 0..3 & 12..15)
            headers = g[4:12]
            if channels == 2:
                # 4 stereo pairs: (su=0,1), (2,3), (4,5), (6,7) -> 4 * 28 = 112 stereo frames/group
                for pair in range(4):
                    su_l = pair * 2
                    su_r = su_l + 1
                    hl, hr = headers[su_l], headers[su_r]
                    shift_l = hl & 0x0F
                    filt_l = (hl >> 4) & 0x03
                    if shift_l > 12:
                        shift_l = 9
                    shift_r = hr & 0x0F
                    filt_r = (hr >> 4) & 0x03
                    if shift_r > 12:
                        shift_r = 9
                    k0l, k1l = _XA_K0[filt_l], _XA_K1[filt_l]
                    k0r, k1r = _XA_K0[filt_r], _XA_K1[filt_r]
                    scale_l = 1.0 / float(1 << shift_l)
                    scale_r = 1.0 / float(1 << shift_r)
                    sl1, sl2 = s1[0], s2[0]
                    sr1, sr2 = s1[1], s2[1]

                    for samp in range(28):
                        byte = g[16 + samp * 4 + pair]
                        nl = byte & 0x0F
                        nr = byte >> 4
                        if nl >= 8:
                            nl -= 16
                        if nr >= 8:
                            nr -= 16

                        vl = (nl << 12) * scale_l + sl1 * k0l + sl2 * k1l
                        if vl > 32767.0:
                            vl = 32767.0
                        elif vl < -32768.0:
                            vl = -32768.0
                        sl2, sl1 = sl1, vl

                        vr = (nr << 12) * scale_r + sr1 * k0r + sr2 * k1r
                        if vr > 32767.0:
                            vr = 32767.0
                        elif vr < -32768.0:
                            vr = -32768.0
                        sr2, sr1 = sr1, vr

                        out[out_pos, 0] = vl / 32768.0
                        out[out_pos, 1] = vr / 32768.0
                        out_pos += 1

                    s1[0], s2[0] = sl1, sl2
                    s1[1], s2[1] = sr1, sr2
            else:
                for su in range(8):
                    h = headers[su]
                    shift = h & 0x0F
                    filt = (h >> 4) & 0x03
                    if shift > 12:
                        shift = 9
                    k0, k1 = _XA_K0[filt], _XA_K1[filt]
                    scale = 1.0 / float(1 << shift)
                    sv1, sv2 = s1[0], s2[0]
                    byte_col = su >> 1
                    hi_nib = bool(su & 1)
                    for samp in range(28):
                        byte = g[16 + samp * 4 + byte_col]
                        nib = (byte >> 4) if hi_nib else (byte & 0x0F)
                        if nib >= 8:
                            nib -= 16
                        v = (nib << 12) * scale + sv1 * k0 + sv2 * k1
                        if v > 32767.0:
                            v = 32767.0
                        elif v < -32768.0:
                            v = -32768.0
                        sv2, sv1 = sv1, v
                        out[out_pos] = v / 32768.0
                        out_pos += 1
                    s1[0], s2[0] = sv1, sv2

    return out[:out_pos]


class PsxMovieArchive:
    """Parser for PSX MGS/ZMOVIE.STR locating each embedded FMV and decoding its CD-XA audio."""

    def __init__(self, disc: PsxDisc, path: str = "MGS/ZMOVIE.STR") -> None:
        self.disc = disc
        self.entry = disc.get_entry(path)
        self.segments: list[PsxMovieSegment] = []
        self._scan()

    def _scan(self) -> None:
        n_sec = (self.entry.size + 2047) // 2048
        # Each movie in MGS1 ZMOVIE.STR begins with a non-audio header sector whose first u32 is 0x00010160
        movie_starts: list[int] = []
        for i in range(n_sec):
            raw = self.disc.read_sector_raw(self.entry.lba + i)
            sm = raw[18]
            if not (sm & 0x04):
                w0 = struct.unpack_from("<I", raw, 24)[0]
                if w0 == 0x00010160:
                    movie_starts.append(i)

        for idx, start_s in enumerate(movie_starts):
            end_s = movie_starts[idx + 1] if idx + 1 < len(movie_starts) else n_sec
            aud_secs: list[int] = []
            coding_info = 0x01
            for s in range(start_s, end_s):
                raw = self.disc.read_sector_raw(self.entry.lba + s)
                if raw[18] & 0x04:  # XA audio sector
                    aud_secs.append(s)
                    coding_info = raw[19]
            sr = 18900 if (coding_info & 0x04) else 37800
            ch = 2 if (coding_info & 0x01) else 1
            self.segments.append(
                PsxMovieSegment(
                    index=idx,
                    start_sector=start_s,
                    end_sector=end_s,
                    audio_sectors=tuple(aud_secs),
                    sample_rate=sr,
                    channels=ch,
                )
            )

    def decode_pcm(self, segment_index: int) -> tuple[np.ndarray, int]:
        seg = self.segments[segment_index]
        raws = [self.disc.read_sector_raw(self.entry.lba + s) for s in seg.audio_sectors]
        return decode_xa_adpcm_sectors(raws, channels=seg.channels), seg.sample_rate
