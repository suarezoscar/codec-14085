"""Deterministic builder for GGSEA4 shared/vox.dat from a copyright-free JSON mapping."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from mgs_tts_dub.audio.codec_sync import align_codec_to_cues
from mgs_tts_dub.audio.pipeline import (
    AudioProcessConfig,
    decode_ogg_to_pcm,
    encode_ogg_to_budget,
    process_voice_pcm,
)
from mgs_tts_dub.discs.gc_rvz import GcDisc
from mgs_tts_dub.discs.psx_bin import PsxDisc
from mgs_tts_dub.formats.psx_vox import PsxVoxArchive
from mgs_tts_dub.formats.tts_vox import TtsVoxArchive

console = Console()


@dataclass(frozen=True)
class VoxBuildStats:
    total_voiced: int
    replaced: int
    kept_original: int
    muted: int
    ai_synthesized: int = 0


def _extract_segments_pcm(
    segments: list[dict],
    psx_archives: dict[int, PsxVoxArchive],
    target_sr: int,
) -> tuple[np.ndarray, int]:
    """Assemble one or more PSX VOX segments (with optional ms slicing) into a single PCM buffer."""
    parts: list[np.ndarray] = []
    out_sr = 22050
    for seg in segments:
        disc_num = int(seg["psx_disc"])
        blk_idx = int(seg["psx_block"])
        pcm, sr = psx_archives[disc_num].decode_pcm(blk_idx)
        out_sr = sr
        start_ms = seg.get("psx_start_ms")
        end_ms = seg.get("psx_end_ms")
        s_idx = int(round(start_ms * sr / 1000.0)) if start_ms is not None else 0
        e_idx = int(round(end_ms * sr / 1000.0)) if end_ms is not None else len(pcm)
        parts.append(pcm[max(0, s_idx) : min(len(pcm), e_idx)])
    if not parts:
        return np.zeros(0, dtype=np.float32), target_sr
    return np.concatenate(parts), out_sr


def build_vox_dat(
    psx_d1_path: Path,
    psx_d2_path: Path | None,
    tts_d1_path: Path,
    vox_map_path: Path,
    output_vox_path: Path,
    *,
    raw_audio: bool = False,
    on_missing: str = "keep",
    ai_speakers_path: Path | None = None,
    vox_ai_map_path: Path | None = None,
    ai_model: str = "auto",
    ai_cache_dir: Path | None = None,
    workers: int | None = None,
) -> VoxBuildStats:
    """Deterministically build a dubbed shared/vox.dat using a mapping JSON."""
    mapping = json.loads(vox_map_path.read_text(encoding="utf-8"))
    entries: list[dict] = mapping.get("entries", [])

    psx_archives: dict[int, PsxVoxArchive] = {}
    with PsxDisc(psx_d1_path) as d1:
        psx_archives[1] = PsxVoxArchive(d1.read_file("MGS/VOX.DAT"))
    if psx_d2_path is not None:
        with PsxDisc(psx_d2_path) as d2:
            psx_archives[2] = PsxVoxArchive(d2.read_file("MGS/VOX.DAT"))

    codec_dat: bytes | None = None
    with GcDisc(tts_d1_path) as gc:
        tvox = TtsVoxArchive(gc.read_file("shared/vox.dat"))
        if on_missing == "ai-tts":
            codec_dat = gc.read_file("shared/codec.dat")

    ai_entries_by_idx: dict[int, dict] = {}
    if on_missing == "ai-tts" and vox_ai_map_path is not None and vox_ai_map_path.exists():
        ai_doc = json.loads(vox_ai_map_path.read_text(encoding="utf-8"))
        for ae in ai_doc.get("entries", []):
            ai_entries_by_idx[int(ae["tts_voiced_index"])] = ae

    jobs: list[tuple[int, str, dict]] = []
    ai_jobs: list[tuple[int, dict]] = []
    for entry in entries:
        v_idx = int(entry["tts_voiced_index"])
        action = entry.get("action", "keep_original")
        if action == "replace" and entry.get("segments"):
            jobs.append((v_idx, "replace", entry))
        elif on_missing == "mute" and action == "keep_original":
            jobs.append((v_idx, "mute", entry))
        elif on_missing == "ai-tts" and action == "keep_original" and v_idx in ai_entries_by_idx:
            ai_jobs.append((v_idx, ai_entries_by_idx[v_idx]))

    def _run_job(job: tuple[int, str, dict]) -> tuple[int, str, bytes]:
        v_idx, mode, entry = job
        blk = tvox.voiced_blocks[v_idx]
        budget = tvox.max_ogg_bytes_for_block(blk)
        ref_pcm, ref_sr = decode_ogg_to_pcm(tvox.extract_ogg(blk))
        if mode == "replace":
            psx_pcm, psx_sr = _extract_segments_pcm(entry["segments"], psx_archives, ref_sr)
            cfg = AudioProcessConfig(
                target_sample_rate=ref_sr,
                raw_audio=raw_audio,
                match_loudness=True,
                gain_db=float(entry.get("gain_db", 0.0)),
                time_stretch=float(entry.get("stretch", 1.0)),
            )
            proc = process_voice_pcm(psx_pcm, psx_sr, ref_pcm, cfg)
            cues = tvox.extract_cues(blk, 0x00050006)
            if len(cues) > 1:
                proc = align_codec_to_cues(proc, ref_sr, cues, len(ref_pcm))
            return v_idx, "replace", encode_ogg_to_budget(proc, budget, sample_rate=ref_sr)
        silence = np.zeros_like(ref_pcm)
        return v_idx, "mute", encode_ogg_to_budget(silence, budget, sample_rate=ref_sr)

    replacements: dict[int, bytes] = {}
    replaced = 0
    muted = 0
    ai_synthesized = 0
    max_workers = workers or min(8, max(1, os.cpu_count() or 4))

    if jobs:
        with Progress(
            TextColumn("[bold green]Encoding VOX"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as prog:
            tid = prog.add_task("encode", total=len(jobs))
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_run_job, j) for j in jobs]
                for fut in as_completed(futs):
                    v_idx, mode, ogg = fut.result()
                    replacements[v_idx] = ogg
                    if mode == "replace":
                        replaced += 1
                    else:
                        muted += 1
                    prog.advance(tid)

    if ai_jobs and ai_speakers_path is not None and ai_speakers_path.exists() and codec_dat is not None:
        from mgs_tts_dub.audio.ai_tts import QwenVoiceSynthesizer

        synth = QwenVoiceSynthesizer(
            ai_speakers_path=ai_speakers_path,
            psx_archives=psx_archives,
            codec_dat=codec_dat,
            ai_model=ai_model,
            cache_dir=ai_cache_dir,
        )
        console.print(f"[cyan]AI-TTS engine loaded:[/cyan] {synth.model_id} on {synth.device}")
        with Progress(
            TextColumn("[bold magenta]Synthesizing missing VOX (AI-TTS)"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as prog:
            tid = prog.add_task("ai_vox", total=len(ai_jobs))
            for v_idx, ai_entry in ai_jobs:
                blk = tvox.voiced_blocks[v_idx]
                budget = tvox.max_ogg_bytes_for_block(blk)
                ref_pcm, ref_sr = decode_ogg_to_pcm(tvox.extract_ogg(blk))
                ai_pcm = synth.synthesize_vox_block(ai_entry, codec_dat, ref_pcm, ref_sr)
                replacements[v_idx] = encode_ogg_to_budget(ai_pcm, budget, sample_rate=ref_sr)
                ai_synthesized += 1
                prog.advance(tid)

    rebuilt = tvox.repack(replacements)
    output_vox_path.parent.mkdir(parents=True, exist_ok=True)
    output_vox_path.write_bytes(rebuilt)

    return VoxBuildStats(
        total_voiced=len(tvox.voiced_blocks),
        replaced=replaced,
        kept_original=len(tvox.voiced_blocks) - replaced - muted - ai_synthesized,
        muted=muted,
        ai_synthesized=ai_synthesized,
    )
