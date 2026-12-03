"""Local Whisper transcription/translation cache for Author Mode (never committed to repo)."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from mgs_tts_dub.audio.pipeline import decode_ogg_to_pcm, resample_hq
from mgs_tts_dub.discs.gc_rvz import GcDisc
from mgs_tts_dub.discs.psx_bin import PsxDisc
from mgs_tts_dub.formats.psx_vox import PsxVoxArchive
from mgs_tts_dub.formats.tts_vox import TtsVoxArchive

console = Console()


def _preload_cuda12_libs() -> None:
    """Preload bundled nvidia-cublas-cu12 / nvidia-cudnn-cu12 wheels if installed in venv."""
    import ctypes
    import site

    lib_names = [
        ("nvidia/cublas/lib", "libcublasLt.so.12"),
        ("nvidia/cublas/lib", "libcublas.so.12"),
        ("nvidia/cudnn/lib", "libcudnn.so.9"),
        ("nvidia/cudnn/lib", "libcudnn_ops.so.9"),
        ("nvidia/cudnn/lib", "libcudnn_cnn.so.9"),
    ]
    roots = [Path(p) for p in site.getsitepackages()]
    for rel_dir, fname in lib_names:
        for root in roots:
            candidate = root / rel_dir / fname
            if candidate.exists():
                try:
                    ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
                break


def _load_whisper(model_size: str = "small"):
    _preload_cuda12_libs()
    from faster_whisper import WhisperModel
    import ctranslate2

    if ctranslate2.get_cuda_device_count() > 0:
        try:
            m = WhisperModel(model_size, device="cuda", compute_type="float16")
            # Quick smoke test to ensure cuBLAS/cuDNN shared libs are present
            list(m.transcribe(np.zeros(16000, dtype=np.float32), language="en")[0])
            console.print(f"[green]Whisper ({model_size}) running on CUDA float16[/green]")
            return m
        except Exception as exc:
            console.print(f"[yellow]CUDA init fallback to CPU int8 ({exc})[/yellow]")

    console.print(f"[cyan]Whisper ({model_size}) running on CPU int8[/cyan]")
    return WhisperModel(model_size, device="cpu", compute_type="int8", cpu_threads=8)


def _prepare_clip_16k(pcm: np.ndarray, sr: int, head_sec: float = 30.0, tail_sec: float = 20.0) -> np.ndarray:
    """For short clips (<= head+tail) use full audio; for long clips use head + 0.3s gap + tail."""
    dur = len(pcm) / float(sr)
    if dur <= head_sec + tail_sec + 2.0:
        snippet = pcm
    else:
        head_n = int(head_sec * sr)
        tail_n = int(tail_sec * sr)
        gap = np.zeros(int(0.3 * sr), dtype=np.float32)
        snippet = np.concatenate([pcm[:head_n], gap, pcm[-tail_n:]])
    return resample_hq(snippet, sr, 16000)


def _transcribe_one(model, audio16k: np.ndarray, *, language: str, task: str) -> str:
    if len(audio16k) < 1600 or float(np.max(np.abs(audio16k))) < 0.005:
        return ""
    segs, _ = model.transcribe(
        audio16k,
        language=language,
        task=task,
        beam_size=1,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    return " ".join(s.text.strip() for s in segs if s.text.strip())


def build_research_cache(
    psx_d1: Path,
    psx_d2: Path,
    tts_d1: Path,
    work_dir: Path,
    *,
    model_size: str = "small",
    source_language: str = "es",
) -> tuple[Path, Path]:
    """Transcribe all TTS voiced blocks (EN) and unique PSX VOX blocks (translated to EN).

    Results are cached incrementally in work_dir (outside the git repo) so reruns resume cleanly.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    tts_cache_path = work_dir / f"tts_vox_transcripts_{model_size}.json"
    psx_cache_path = work_dir / f"psx_vox_transcripts_{source_language}_{model_size}.json"

    tts_cache: dict[str, dict] = json.loads(tts_cache_path.read_text()) if tts_cache_path.exists() else {}
    psx_cache: dict[str, dict] = json.loads(psx_cache_path.read_text()) if psx_cache_path.exists() else {}

    model = None

    # 1. TTS voiced blocks (0..1094)
    with GcDisc(tts_d1) as gc:
        tvox = TtsVoxArchive(gc.read_file("shared/vox.dat"))

    missing_tts = [b for b in tvox.voiced_blocks if str(b.voiced_index) not in tts_cache]
    if missing_tts:
        if model is None:
            model = _load_whisper(model_size)
        t0 = time.time()
        with Progress(
            TextColumn("[bold cyan]TTS VOX"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as prog:
            task_id = prog.add_task("tts", total=len(missing_tts))
            for idx, blk in enumerate(missing_tts, 1):
                ogg = tvox.extract_ogg(blk)
                pcm, sr = decode_ogg_to_pcm(ogg)
                dur = len(pcm) / float(sr)
                a16 = _prepare_clip_16k(pcm, sr)
                text_en = _transcribe_one(model, a16, language="en", task="transcribe")
                tts_cache[str(blk.voiced_index)] = {
                    "voiced_index": blk.voiced_index,
                    "offset": f"0x{blk.offset:08x}",
                    "duration_sec": round(dur, 3),
                    "sample_rate": sr,
                    "budget_bytes": tvox.max_ogg_bytes_for_block(blk),
                    "cue_count": len(tvox.extract_cues(blk)),
                    "text_en": text_en,
                }
                if idx % 50 == 0:
                    tts_cache_path.write_text(json.dumps(tts_cache, ensure_ascii=False, indent=1))
                prog.advance(task_id)
        tts_cache_path.write_text(json.dumps(tts_cache, ensure_ascii=False, indent=1))
        console.print(f"[green]Cached {len(tts_cache)} TTS clips in {time.time()-t0:.1f}s[/green]")
    else:
        console.print(f"[dim]Reusing cached TTS transcripts ({len(tts_cache)} clips)[/dim]")

    # 2. PSX unique VOX blocks across Disc 1 & Disc 2 (SHA-256 deduplicated)
    unique_psx: dict[str, dict] = {}
    psx_archives: dict[int, PsxVoxArchive] = {}
    for dnum, dpath in [(1, psx_d1), (2, psx_d2)]:
        with PsxDisc(dpath) as psx:
            arch = PsxVoxArchive(psx.read_file("MGS/VOX.DAT"))
            psx_archives[dnum] = arch
            for blk in arch.blocks:
                adpcm = arch.extract_adpcm(blk.index)
                h = hashlib.sha256(adpcm).hexdigest()[:16]
                if h not in unique_psx:
                    unique_psx[h] = {
                        "hash": h,
                        "psx_disc": dnum,
                        "psx_block": blk.index,
                        "all_refs": [[dnum, blk.index]],
                        "duration_sec": round(blk.duration_sec, 3),
                        "sample_rate": blk.sample_rate,
                    }
                else:
                    unique_psx[h]["all_refs"].append([dnum, blk.index])

    missing_psx = [info for h, info in unique_psx.items() if h not in psx_cache]
    if missing_psx:
        if model is None:
            model = _load_whisper(model_size)
        t0 = time.time()
        with Progress(
            TextColumn("[bold magenta]PSX VOX"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as prog:
            task_id = prog.add_task("psx", total=len(missing_psx))
            for idx, info in enumerate(missing_psx, 1):
                pcm, sr = psx_archives[info["psx_disc"]].decode_pcm(info["psx_block"])
                a16 = _prepare_clip_16k(pcm, sr)
                text_en = _transcribe_one(model, a16, language=source_language, task="translate")
                entry = dict(info)
                entry["text_en"] = text_en
                psx_cache[info["hash"]] = entry
                if idx % 50 == 0:
                    psx_cache_path.write_text(json.dumps(psx_cache, ensure_ascii=False, indent=1))
                prog.advance(task_id)
        psx_cache_path.write_text(json.dumps(psx_cache, ensure_ascii=False, indent=1))
        console.print(f"[green]Cached {len(psx_cache)} unique PSX clips in {time.time()-t0:.1f}s[/green]")
    else:
        console.print(f"[dim]Reusing cached PSX transcripts ({len(psx_cache)} unique clips)[/dim]")

    return tts_cache_path, psx_cache_path
