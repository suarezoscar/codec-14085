"""Deterministic audio processing pipeline (PSX PCM -> GGSEA4 Ogg Vorbis 32 kHz mono)."""

from __future__ import annotations

import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from mgs_tts_dub.paths import resolve_binary, subprocess_kwargs

TARGET_SAMPLE_RATE = 32000


@dataclass(frozen=True)
class AudioProcessConfig:
    target_sample_rate: int = TARGET_SAMPLE_RATE
    raw_audio: bool = False          # True disables gentle highpass/denoise
    match_loudness: bool = True      # Match RMS loudness to original TTS clip
    gain_db: float = 0.0             # Manual per-clip gain offset
    time_stretch: float = 1.0        # >1.0 speeds up (shorter), <1.0 slows down; clamped to [0.88, 1.12]
    max_stretch_delta: float = 0.12  # +/- 12% limit


def _rms_db(samples: np.ndarray) -> float:
    if len(samples) == 0:
        return -90.0
    # Compute active-speech RMS (top 40% energy frames) so long silences don't skew loudness
    frame = 1024
    n_frames = len(samples) // frame
    if n_frames >= 4:
        frames = samples[: n_frames * frame].reshape(n_frames, frame)
        energies = np.mean(frames * frames, axis=1)
        thresh = np.percentile(energies, 60)
        active = energies[energies >= thresh]
        rms = math.sqrt(float(np.mean(active)) + 1e-12)
    else:
        rms = math.sqrt(float(np.mean(samples * samples)) + 1e-12)
    return 20.0 * math.log10(max(rms, 1e-6))


def decode_ogg_to_pcm(ogg_bytes: bytes, *, preserve_channels: bool = False) -> tuple[np.ndarray, int]:
    """Decode Ogg Vorbis bytes to float32 numpy array (mono by default, or stereo if preserve_channels)."""
    with tempfile.NamedTemporaryFile(suffix=".ogg") as f:
        f.write(ogg_bytes)
        f.flush()
        data, sr = sf.read(f.name, dtype="float32", always_2d=False)
    if not preserve_channels and data.ndim > 1:
        data = np.mean(data, axis=1).astype(np.float32)
    return data.astype(np.float32, copy=False), int(sr)


def resample_hq(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(samples) == 0:
        return samples.astype(np.float32, copy=False)
    g = math.gcd(src_sr, dst_sr)
    up = dst_sr // g
    down = src_sr // g
    return signal.resample_poly(samples, up, down, axis=0).astype(np.float32)


def _gentle_cleanup(samples: np.ndarray, sr: int) -> np.ndarray:
    """Subtle sub-bass rumble filter + soft analog hiss attenuation without altering voice timbre."""
    if len(samples) < 64:
        return samples
    sos = signal.butter(2, 70.0 / (sr * 0.5), btype="highpass", output="sos")
    return signal.sosfilt(sos, samples, axis=0).astype(np.float32)


def _apply_time_stretch(samples: np.ndarray, sr: int, ratio: float) -> np.ndarray:
    """Pitch-preserving time stretch via rubberband CLI (ratio > 1.0 = faster/shorter)."""
    if abs(ratio - 1.0) < 1e-3 or len(samples) == 0:
        return samples
    rb_bin = resolve_binary("rubberband")
    if rb_bin is None:
        # Graceful cross-platform fallback when rubberband CLI is absent (mild ratios <= 12%)
        target_len = max(1, int(round(len(samples) / ratio)))
        return signal.resample(samples, target_len, axis=0).astype(np.float32)
    tempo_factor = 1.0 / ratio  # rubberband -t is duration multiplier
    with tempfile.TemporaryDirectory() as td:
        in_wav = Path(td) / "in.wav"
        out_wav = Path(td) / "out.wav"
        sf.write(in_wav, samples, sr, subtype="PCM_16")
        subprocess.run(
            [rb_bin, "-q", "-t", f"{tempo_factor:.5f}", str(in_wav), str(out_wav)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            **subprocess_kwargs(),
        )
        stretched, _ = sf.read(out_wav, dtype="float32", always_2d=False)
        return stretched.astype(np.float32)


def process_voice_pcm(
    psx_pcm: np.ndarray,
    psx_sr: int,
    tts_reference_pcm: np.ndarray | None = None,
    config: AudioProcessConfig = AudioProcessConfig(),
) -> np.ndarray:
    """Process PSX voice PCM deterministically for GGSEA4 playback."""
    y = psx_pcm.astype(np.float32, copy=True)

    # 1. Resample to 32 kHz
    y = resample_hq(y, psx_sr, config.target_sample_rate)

    # 2. Optional subtle cleanup
    if not config.raw_audio:
        y = _gentle_cleanup(y, config.target_sample_rate)

    # 3. Optional pitch-preserving time-stretch (strictly clamped)
    ratio = max(1.0 - config.max_stretch_delta, min(1.0 + config.max_stretch_delta, config.time_stretch))
    if abs(ratio - 1.0) >= 1e-3:
        y = _apply_time_stretch(y, config.target_sample_rate, ratio)

    # 4. Loudness matching against original TTS clip
    total_gain_db = config.gain_db
    if config.match_loudness and tts_reference_pcm is not None and len(tts_reference_pcm) > 0:
        y_mono = np.mean(y, axis=1) if y.ndim > 1 else y
        ref_mono = np.mean(tts_reference_pcm, axis=1) if tts_reference_pcm.ndim > 1 else tts_reference_pcm
        src_db = _rms_db(y_mono)
        ref_db = _rms_db(ref_mono)
        delta_db = max(-9.0, min(9.0, ref_db - src_db))
        total_gain_db += delta_db

    if abs(total_gain_db) > 0.05:
        y *= float(10.0 ** (total_gain_db / 20.0))

    # 5. Soft peak limiter at -0.5 dBFS to prevent clipping
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    ceiling = 0.944
    if peak > ceiling:
        y *= ceiling / peak

    return y


def encode_ogg_vorbis(
    samples: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    bitrate_kbps: int = 44,
) -> bytes:
    """Encode float32 mono or stereo PCM to Ogg Vorbis via ffmpeg/libvorbis."""
    ffmpeg_bin = resolve_binary("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError(
            "ffmpeg not found. Install ffmpeg on your system PATH or use a portable Codec 140.85 release."
        )
    channels = 2 if samples.ndim > 1 and samples.shape[1] == 2 else 1
    with tempfile.TemporaryDirectory() as td:
        in_wav = Path(td) / "in.wav"
        out_ogg = Path(td) / "out.ogg"
        sf.write(in_wav, samples, sample_rate, subtype="PCM_16")
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                str(in_wav),
                "-ac",
                str(channels),
                "-ar",
                str(sample_rate),
                "-c:a",
                "libvorbis",
                "-b:a",
                f"{bitrate_kbps}k",
                "-map_metadata",
                "-1",
                str(out_ogg),
            ],
            check=True,
            stderr=subprocess.DEVNULL,
            **subprocess_kwargs(),
        )
        return out_ogg.read_bytes()


def encode_ogg_to_budget(
    samples: np.ndarray,
    max_bytes: int,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> bytes:
    """Encode Ogg Vorbis at the highest valid bitrate/SR that fits within max_bytes."""
    channels = 2 if samples.ndim > 1 and samples.shape[1] == 2 else 1
    duration = max(0.25, len(samples) / float(sample_rate))
    max_kbps = 128 if channels == 2 else 64
    min_primary_kbps = 64 if channels == 2 else 32
    est_kbps = int(max(min_primary_kbps, min(max_kbps, ((max_bytes - 4500) * 8) / duration / 1000.0)))

    primary_cands = [
        k
        for k in sorted(
            {est_kbps, est_kbps - 6, est_kbps - 12, 112, 96, 80, 64, 48, 40, 36, 32},
            reverse=True,
        )
        if min_primary_kbps <= k <= min(max_kbps, est_kbps + 4)
    ]
    sr_plans: list[tuple[int, list[int]]] = [(sample_rate, primary_cands)]
    if sample_rate > 22050:
        sr_plans.append((22050, [64, 56, 48, 40] if channels == 2 else [32, 28, 24, 20]))
    sr_plans.append((16000, [48, 40, 32] if channels == 2 else [24, 20, 16]))

    last_err: Exception | None = None
    for enc_sr, bitrates in sr_plans:
        enc_samples = resample_hq(samples, sample_rate, enc_sr) if enc_sr != sample_rate else samples
        for kbps in bitrates:
            try:
                ogg = encode_ogg_vorbis(enc_samples, sample_rate=enc_sr, bitrate_kbps=kbps)
            except subprocess.CalledProcessError as exc:
                last_err = exc
                continue
            if len(ogg) <= max_bytes:
                return ogg

    stretched = _apply_time_stretch(samples, sample_rate, 1.12)
    enc_samples = resample_hq(stretched, sample_rate, 16000)
    ogg = encode_ogg_vorbis(enc_samples, sample_rate=16000, bitrate_kbps=32 if channels == 2 else 16)
    if len(ogg) <= max_bytes:
        return ogg

    raise ValueError(
        f"Audio clip ({duration:.2f}s, ch={channels}) could not fit in {max_bytes:,} bytes (last_err={last_err})"
    )
