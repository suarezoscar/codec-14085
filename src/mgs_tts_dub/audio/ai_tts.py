"""Optional local zero-shot voice synthesis (Qwen3-TTS Base) + PSX 1998 EQ matching.

Strictly opt-in (`--on-missing ai-tts`) for local private use on the user's own discs.
No audio, script text, or model weights are stored in the repository: speaker reference
audio is decoded on the fly from the user's PSX disc and target/reference strings are
read by numeric offset from the user's GGSEA4 `shared/codec.dat`.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

from mgs_tts_dub.audio.pipeline import _apply_time_stretch, _rms_db, resample_hq
from mgs_tts_dub.formats.psx_vox import PsxVoxArchive
from mgs_tts_dub.formats.tts_codec import normalize_for_tts, read_codec_string
from mgs_tts_dub.formats.tts_vox import TICK_RATE


def _match_rms(samples: np.ndarray, ref: np.ndarray, max_gain_db: float = 12.0) -> np.ndarray:
    s_db = _rms_db(samples)
    r_db = _rms_db(ref)
    if s_db < -60.0 or r_db < -60.0:
        return samples
    delta = max(-max_gain_db, min(max_gain_db, r_db - s_db))
    return (samples * (10.0 ** (delta / 20.0))).astype(np.float32)

MODEL_ALIASES: dict[str, str] = {
    "qwen3-1.7b": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "qwen3-0.6b": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
}


def match_psx_eq(
    synth: np.ndarray,
    synth_sr: int,
    ref: np.ndarray,
    ref_sr: int,
    *,
    mix: float = 0.72,
    target_sr: int = 22050,
) -> np.ndarray:
    """Apply smooth LTAS spectral envelope transfer so 24 kHz TTS matches 1998 PSX Codec timbre."""
    s = resample_hq(synth.astype(np.float32), synth_sr, target_sr) if synth_sr != target_sr else synth.astype(np.float32)
    r = resample_hq(ref.astype(np.float32), ref_sr, target_sr) if ref_sr != target_sr else ref.astype(np.float32)
    if len(s) == 0:
        return s

    n_fft = 2048
    hop = 512
    win = np.hanning(n_fft).astype(np.float32)

    def _avg_mag(x: np.ndarray) -> np.ndarray:
        if len(x) < n_fft:
            x = np.pad(x, (0, n_fft - len(x)))
        mags = []
        for start in range(0, len(x) - n_fft + 1, hop):
            seg = x[start : start + n_fft] * win
            if float(np.sqrt(np.mean(seg * seg))) < 0.008:
                continue
            mags.append(np.abs(np.fft.rfft(seg)))
        if not mags:
            return np.ones(n_fft // 2 + 1, dtype=np.float32)
        return np.mean(mags, axis=0).astype(np.float32) + 1e-6

    m_s = _avg_mag(s)
    m_r = _avg_mag(r)

    log_diff = np.log(m_r) - np.log(m_s)
    kernel = np.hanning(31).astype(np.float32)
    kernel /= kernel.sum()
    smooth_diff = np.convolve(np.pad(log_diff, 15, mode="edge"), kernel, mode="valid")
    max_log = float(np.log(10.0 ** (9.0 / 20.0)))
    smooth_diff = np.clip(smooth_diff, -max_log, max_log) * float(mix)
    eq_curve = np.exp(smooth_diff).astype(np.float32)

    n_orig = len(s)
    pad_len = n_fft
    sp = np.pad(s, (pad_len, pad_len))
    out = np.zeros_like(sp)
    wsum = np.zeros_like(sp)
    for start in range(0, len(sp) - n_fft + 1, hop):
        seg = sp[start : start + n_fft] * win
        spec = np.fft.rfft(seg) * eq_curve
        rec = np.fft.irfft(spec, n=n_fft).astype(np.float32) * win
        out[start : start + n_fft] += rec
        wsum[start : start + n_fft] += win * win
    out = out / np.maximum(wsum, 1e-6)
    out = out[pad_len : pad_len + n_orig]

    if len(out) > 64:
        sos_hp = butter(2, 90.0 / (target_sr / 2.0), btype="highpass", output="sos")
        out = sosfiltfilt(sos_hp, out).astype(np.float32)

    out = _match_rms(out, r)
    return np.clip(out, -0.98, 0.98).astype(np.float32)


def resolve_ai_model_id(ai_model: str, speakers_cfg: dict) -> tuple[str, str]:
    """Resolve CLI `--ai-model` choice to `(huggingface_model_id, device_str)`."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "El modo `--on-missing ai-tts` requiere instalar el extra opcional: `uv sync --extra ai-tts`"
        ) from exc

    has_cuda = torch.cuda.is_available()
    device = "cuda:0" if has_cuda else "cpu"

    if ai_model in MODEL_ALIASES:
        return MODEL_ALIASES[ai_model], device
    if ai_model != "auto":
        return ai_model, device

    default_big = speakers_cfg.get("default_model", MODEL_ALIASES["qwen3-1.7b"])
    low_vram = speakers_cfg.get("low_vram_model", MODEL_ALIASES["qwen3-0.6b"])
    if has_cuda:
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)
        return (default_big if total_gb >= 7.5 else low_vram), device
    return low_vram, device


class QwenVoiceSynthesizer:
    """Deterministic local voice synthesizer backed by Qwen3-TTS Base + PSX 1998 EQ matching."""

    def __init__(
        self,
        *,
        ai_speakers_path: Path,
        psx_archives: dict[int, PsxVoxArchive],
        codec_dat: bytes,
        ai_model: str = "auto",
        cache_dir: Path | None = None,
    ) -> None:
        self.speakers_cfg = json.loads(ai_speakers_path.read_text(encoding="utf-8"))
        self.language: str = self.speakers_cfg.get("language", "Spanish")
        self.lang_code: str = self.speakers_cfg.get("lang_code", "es")
        self.eq_mix: float = float(self.speakers_cfg.get("eq_mix", 0.72))
        self.known_speakers: set[str] = set(self.speakers_cfg.get("speakers", {}).keys())
        self.cache_dir = cache_dir
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._psx_archives = psx_archives
        self._codec_dat = codec_dat
        self.model_id, self.device = resolve_ai_model_id(ai_model, self.speakers_cfg)
        self._torch = None
        self.model = None
        self.prompts: dict[str, object] = {}
        self.ref_audio: dict[str, tuple[np.ndarray, int]] = {}

    def _ensure_loaded(self) -> None:
        """Lazy-load Qwen3-TTS weights and PSX speaker prompts only on the first cache miss."""
        if self.model is not None:
            return
        try:
            import torch
            from qwen_tts import Qwen3TTSModel
        except ImportError as exc:
            raise RuntimeError(
                "El modo `--on-missing ai-tts` requiere instalar el extra opcional: `uv sync --extra ai-tts`"
            ) from exc

        self._torch = torch
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.model = Qwen3TTSModel.from_pretrained(
            self.model_id,
            device_map=self.device,
            dtype=dtype,
        )

        with tempfile.TemporaryDirectory(prefix="mgs_ai_refs_") as td:
            td_path = Path(td)
            for sp_id, spec in self.speakers_cfg.get("speakers", {}).items():
                parts: list[np.ndarray] = []
                ref_sr = 22050
                for pr in spec["psx_refs"]:
                    pcm, sr = self._psx_archives[int(pr["psx_disc"])].decode_pcm(int(pr["psx_block"]))
                    ref_sr = sr
                    if parts:
                        parts.append(np.zeros(int(sr * 0.25), dtype=np.float32))
                    parts.append(pcm)
                ref_pcm = np.concatenate(parts)
                self.ref_audio[sp_id] = (ref_pcm, ref_sr)

                ref_texts = [
                    read_codec_string(self._codec_dat, int(cr["offset"]), int(cr["length"]))
                    for cr in spec["ref_text_codec_refs"]
                ]
                ref_text = normalize_for_tts(" ".join(t for t in ref_texts if t), self.lang_code)

                wav_path = td_path / f"{sp_id}.wav"
                sf.write(wav_path, ref_pcm, ref_sr)
                self.prompts[sp_id] = self.model.create_voice_clone_prompt(
                    ref_audio=str(wav_path),
                    ref_text=ref_text,
                    x_vector_only_mode=False,
                )

    def _cache_key(self, speaker_id: str, norm_text: str, seed: int) -> str:
        payload = f"{self.model_id}|{self.language}|{speaker_id}|{seed}|{self.eq_mix:.3f}|{norm_text}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def synthesize_turn_22k(self, speaker_id: str, text: str, seed: int = 42) -> np.ndarray:
        """Synthesize one turn at 22,050 Hz with PSX 1998 EQ matching (with optional disk cache)."""
        norm_text = normalize_for_tts(text, self.lang_code)
        if not norm_text or speaker_id not in self.known_speakers:
            return np.zeros(0, dtype=np.float32)

        cache_file: Path | None = None
        if self.cache_dir is not None:
            cache_file = self.cache_dir / f"{self._cache_key(speaker_id, norm_text, seed)}.wav"
            if cache_file.exists():
                cached, sr = sf.read(cache_file, dtype="float32")
                if sr == 22050 and len(cached) > 0:
                    return cached.astype(np.float32)

        self._ensure_loaded()
        self._torch.manual_seed(int(seed))
        if self.device.startswith("cuda"):
            self._torch.cuda.manual_seed_all(int(seed))

        wavs, sr = self.model.generate_voice_clone(
            text=norm_text,
            language=self.language,
            voice_clone_prompt=self.prompts[speaker_id],
        )
        pcm = np.asarray(wavs[0], dtype=np.float32)
        ref_pcm, ref_sr = self.ref_audio[speaker_id]
        eq_pcm = match_psx_eq(pcm, int(sr), ref_pcm, ref_sr, mix=self.eq_mix, target_sr=22050)

        if cache_file is not None:
            sf.write(cache_file, eq_pcm, 22050)
        return eq_pcm

    def synthesize_vox_block(
        self,
        entry: dict,
        codec_dat: bytes,
        ref_pcm: np.ndarray,
        target_sr: int,
    ) -> np.ndarray:
        """Assemble a complete Codec block placing each synthesized turn on its exact SubtitleCue window."""
        canvas = np.zeros(len(ref_pcm), dtype=np.float32)
        turns: list[dict] = entry.get("turns", [])

        for i, turn in enumerate(turns):
            start_s = int(turn["start_tick"]) / TICK_RATE
            end_s = int(turn["end_tick"]) / TICK_RATE
            start_idx = max(0, int(round(start_s * target_sr)))
            end_idx = min(len(canvas), int(round(end_s * target_sr)))

            action = turn.get("action", "synthesize")
            if action == "silence":
                continue

            if action == "keep_original":
                seg = ref_pcm[start_idx:end_idx].copy()
                fade = min(int(0.02 * target_sr), len(seg) // 4)
                if fade > 0:
                    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                    seg[:fade] *= ramp
                    seg[-fade:] *= ramp[::-1]
                canvas[start_idx : start_idx + len(seg)] = seg
                continue

            parts = [
                read_codec_string(codec_dat, int(cr["offset"]), int(cr["length"]))
                for cr in turn.get("codec_refs", [])
            ]
            raw_text = " ".join(p for p in parts if p).strip()
            if not raw_text:
                continue

            turn_22k = self.synthesize_turn_22k(
                speaker_id=turn["speaker_id"],
                text=raw_text,
                seed=int(turn.get("seed", 42)),
            )
            if len(turn_22k) == 0:
                continue

            turn_pcm = resample_hq(turn_22k, 22050, target_sr) if target_sr != 22050 else turn_22k

            # Trim leading/trailing near-silence so speech aligns sharply to cue start
            nz = np.where(np.abs(turn_pcm) > 0.012)[0]
            if len(nz) > 0:
                pad = int(0.03 * target_sr)
                t0 = max(0, int(nz[0]) - pad)
                t1 = min(len(turn_pcm), int(nz[-1]) + pad)
                turn_pcm = turn_pcm[t0:t1]

            # Compute available window up to next turn's start (leaving 80 ms breathing room)
            if i + 1 < len(turns):
                next_start = int(round((int(turns[i + 1]["start_tick"]) / TICK_RATE) * target_sr))
                max_len = max(int(0.25 * target_sr), next_start - start_idx - int(0.08 * target_sr))
            else:
                max_len = max(int(0.25 * target_sr), len(canvas) - start_idx)

            # Mild time-compression only if synthesized turn overflows its cue slot (ratio > 1.0 = shorter)
            if len(turn_pcm) > max_len:
                ratio = min(1.18, len(turn_pcm) / float(max_len))
                turn_pcm = _apply_time_stretch(turn_pcm, target_sr, ratio)
                if len(turn_pcm) > max_len:
                    turn_pcm = turn_pcm[:max_len]
                    fade = min(int(0.025 * target_sr), len(turn_pcm))
                    turn_pcm[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

            # Match turn loudness against corresponding original TTS window if voiced
            ref_win = ref_pcm[start_idx : min(len(ref_pcm), max(end_idx, start_idx + len(turn_pcm)))]
            if len(ref_win) > 256 and float(np.sqrt(np.mean(ref_win * ref_win))) > 0.01:
                turn_pcm = _match_rms(turn_pcm, ref_win)

            end_write = min(len(canvas), start_idx + len(turn_pcm))
            canvas[start_idx:end_write] = turn_pcm[: end_write - start_idx]

        return np.clip(canvas, -0.98, 0.98).astype(np.float32)
