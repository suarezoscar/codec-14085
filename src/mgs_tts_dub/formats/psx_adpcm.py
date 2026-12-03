"""Sony PlayStation 1 SPU-ADPCM (VAG) decoder -> 16-bit signed PCM."""

from __future__ import annotations

import numpy as np

# Standard PSX SPU ADPCM filter coefficients (fixed-point, denominator = 64)
_F0 = (0.0, 60.0 / 64.0, 115.0 / 64.0, 98.0 / 64.0, 122.0 / 64.0)
_F1 = (0.0, 0.0, -52.0 / 64.0, -55.0 / 64.0, -60.0 / 64.0)


def decode_spu_adpcm(data: bytes) -> np.ndarray:
    """Decode raw PSX SPU-ADPCM (16-byte blocks -> 28 samples/block) to float32 [-1, 1]."""
    n_blocks = len(data) // 16
    if n_blocks == 0:
        return np.zeros(0, dtype=np.float32)

    out = np.empty(n_blocks * 28, dtype=np.float32)
    s1 = 0.0
    s2 = 0.0
    pos = 0
    out_idx = 0

    for _ in range(n_blocks):
        predict_nr = data[pos]
        flags = data[pos + 1]
        shift = predict_nr & 0x0F
        filt = (predict_nr >> 4) & 0x07
        if filt > 4:
            filt = 0
        if shift > 12:
            shift = 9  # PSX hardware clamp for shift > 12
        f0 = _F0[filt]
        f1 = _F1[filt]

        # Flags == 0x07 marks an end-of-stream silent block in VAG
        if flags == 0x07:
            out[out_idx : out_idx + 28] = 0.0
            out_idx += 28
            pos += 16
            continue

        scale = 1.0 / float(1 << shift)
        for j in range(2, 16):
            byte = data[pos + j]
            for nibble in (byte & 0x0F, byte >> 4):
                signed = (nibble - 16) if nibble >= 8 else nibble
                sample = (signed << 12) * scale + s1 * f0 + s2 * f1
                # Clamp to int16 range
                if sample > 32767.0:
                    sample = 32767.0
                elif sample < -32768.0:
                    sample = -32768.0
                s2 = s1
                s1 = sample
                out[out_idx] = sample / 32768.0
                out_idx += 1
        pos += 16

    return out[:out_idx]
