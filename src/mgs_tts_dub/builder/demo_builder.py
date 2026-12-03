"""Deterministic phrase-by-phrase cutscene dub builder for GGSEA4 demo.dat."""

from __future__ import annotations

import json
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from mgs_tts_dub.audio.pipeline import (
    AudioProcessConfig,
    decode_ogg_to_pcm,
    encode_ogg_to_budget,
    process_voice_pcm,
)
from mgs_tts_dub.discs.gc_rvz import GcDisc
from mgs_tts_dub.discs.psx_bin import PsxDisc
from mgs_tts_dub.formats.psx_vox import PsxVoxArchive
from mgs_tts_dub.formats.tts_demo import TtsDemoArchive

console = Console()


@dataclass(frozen=True)
class DemoBuildStats:
    total_voiced: int
    replaced: int
    kept_original: int


def _overlay_phrase_stereo(
    canvas: np.ndarray,
    psx_phrase: np.ndarray,
    sr: int,
    tts_start_ms: float,
    tts_end_ms: float,
    *,
    mid_duck_db: float = -22.0,
    side_duck_db: float = -6.0,
    fade_ms: float = 45.0,
) -> None:
    """Blend a Spanish PSX phrase into a stereo TTS cutscene audio canvas in-place.

    During the spoken window [tts_start_ms, tts_end_ms]:
    - Attenuates TTS Mid (center vocal channel) strongly (-22 dB) while gently ducking
      stereo Side ambience (-6 dB) with smooth raised-cosine crossfades so SFX/music
      breathe naturally between lines without abrupt dropouts.
    - Mixes the processed PSX phrase on top at matched speech loudness.
    """
    n_total = len(canvas)
    s0 = max(0, int(round(tts_start_ms * sr / 1000.0)))
    slot_end = min(n_total, int(round(tts_end_ms * sr / 1000.0)))
    phrase_len = len(psx_phrase)
    if phrase_len == 0 or s0 >= n_total:
        return

    # Duck across the union of the TTS English window and the placed Spanish phrase
    e0 = min(n_total, max(slot_end, s0 + phrase_len))
    win_len = e0 - s0
    if win_len <= 0:
        return

    fade_n = min(int(round(fade_ms * sr / 1000.0)), win_len // 3)
    env = np.ones(win_len, dtype=np.float32)
    if fade_n > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float32)))
        env[:fade_n] = ramp
        env[-fade_n:] = ramp[::-1]

    mid_gain_min = float(10.0 ** (mid_duck_db / 20.0))
    side_gain_min = float(10.0 ** (side_duck_db / 20.0))
    mid_gain = 1.0 - env * (1.0 - mid_gain_min)
    side_gain = 1.0 - env * (1.0 - side_gain_min)

    seg = canvas[s0:e0]
    mid = 0.5 * (seg[:, 0] + seg[:, 1])
    side = 0.5 * (seg[:, 0] - seg[:, 1])
    mid *= mid_gain
    side *= side_gain
    seg[:, 0] = mid + side
    seg[:, 1] = mid - side

    # Apply short edge fade on the PSX phrase itself to guarantee zero clicks
    p = psx_phrase.copy()
    if p.ndim == 1:
        p = np.stack([p, p], axis=1)
    p_len = min(len(p), n_total - s0)
    p = p[:p_len]
    pf = min(int(round(25.0 * sr / 1000.0)), p_len // 3)
    if pf > 1:
        pramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, pf, dtype=np.float32)))
        p[:pf] *= pramp[:, None]
        p[-pf:] *= pramp[::-1, None]

    canvas[s0 : s0 + p_len] += p


def build_demo_dat(
    psx_d1_path: Path,
    psx_d2_path: Path | None,
    tts_disc_path: Path,
    demo_map_path: Path,
    output_demo_path: Path,
    *,
    raw_audio: bool = False,
) -> DemoBuildStats:
    """Deterministically build a dubbed demo.dat (Disc 1 or Disc 2) from a copyright-free map."""
    mapping = json.loads(demo_map_path.read_text(encoding="utf-8"))
    entries: list[dict] = mapping.get("entries", [])

    psx_demo: dict[int, PsxVoxArchive] = {}
    psx_vox: dict[int, PsxVoxArchive] = {}
    with PsxDisc(psx_d1_path) as d1:
        psx_demo[1] = PsxVoxArchive(d1.read_file("MGS/DEMO.DAT"))
        psx_vox[1] = PsxVoxArchive(d1.read_file("MGS/VOX.DAT"))
    if psx_d2_path is not None:
        with PsxDisc(psx_d2_path) as d2:
            psx_demo[2] = PsxVoxArchive(d2.read_file("MGS/DEMO.DAT"))
            psx_vox[2] = PsxVoxArchive(d2.read_file("MGS/VOX.DAT"))

    with GcDisc(tts_disc_path) as gc:
        tdemo = TtsDemoArchive(gc.read_file("demo.dat"))

    # Pre-decode only the PSX source blocks actually referenced by this disc's demo map
    needed_keys: set[tuple[str, int, int]] = set()
    active_entries: list[dict] = []
    for entry in entries:
        if entry.get("action") == "replace" and entry.get("segments"):
            active_entries.append(entry)
            for seg in entry["segments"]:
                needed_keys.add((seg.get("psx_source", "demo"), int(seg["psx_disc"]), int(seg["psx_block"])))

    decoded_cache: dict[tuple[str, int, int], tuple[np.ndarray, int]] = {}
    for src_kind, disc_num, blk_idx in sorted(needed_keys):
        arch = psx_vox[disc_num] if src_kind == "vox" else psx_demo[disc_num]
        decoded_cache[(src_kind, disc_num, blk_idx)] = arch.decode_pcm(blk_idx, preserve_stereo=True)

    def _build_one(entry: dict) -> tuple[int, bytes]:
        v_idx = int(entry["tts_voiced_index"])
        blk = tdemo.voiced_blocks[v_idx]
        ref_pcm, ref_sr = decode_ogg_to_pcm(tdemo.extract_ogg(blk), preserve_channels=True)
        if ref_pcm.ndim == 1:
            ref_pcm = np.stack([ref_pcm, ref_pcm], axis=1)

        mode = entry.get("mix_mode", "overlay")
        canvas = ref_pcm.copy() if mode == "overlay" else np.zeros_like(ref_pcm)

        for seg in entry["segments"]:
            src_kind = seg.get("psx_source", "demo")
            disc_num = int(seg["psx_disc"])
            blk_idx = int(seg["psx_block"])
            psx_full, psx_sr = decoded_cache[(src_kind, disc_num, blk_idx)]

            ps = int(round(float(seg.get("psx_start_ms", 0.0)) * psx_sr / 1000.0))
            pe = (
                int(round(float(seg["psx_end_ms"]) * psx_sr / 1000.0))
                if seg.get("psx_end_ms") is not None
                else len(psx_full)
            )
            phrase = psx_full[max(0, ps) : min(len(psx_full), pe)]
            if len(phrase) == 0:
                continue

            tts_start_ms = float(seg.get("tts_start_ms", 0.0))
            tts_end_ms = float(seg.get("tts_end_ms", tts_start_ms + (len(phrase) * 1000.0 / psx_sr)))
            slot_dur = max(0.2, (tts_end_ms - tts_start_ms) / 1000.0)
            phrase_dur = len(phrase) / float(psx_sr)

            if "stretch" in seg:
                stretch = float(seg["stretch"])
            elif phrase_dur > slot_dur + 0.15:
                stretch = min(1.12, phrase_dur / slot_dur)
            else:
                stretch = 1.0

            ref_s0 = max(0, int(round(tts_start_ms * ref_sr / 1000.0)))
            ref_e0 = min(len(ref_pcm), int(round(tts_end_ms * ref_sr / 1000.0)))
            ref_win = ref_pcm[ref_s0:ref_e0]
            if len(ref_win) < 512:
                ref_win = ref_pcm

            cfg = AudioProcessConfig(
                target_sample_rate=ref_sr,
                raw_audio=raw_audio,
                match_loudness=True,
                gain_db=float(seg.get("gain_db", entry.get("gain_db", 0.0))),
                time_stretch=stretch,
            )
            proc = process_voice_pcm(phrase, psx_sr, ref_win, cfg)

            if mode == "overlay":
                _overlay_phrase_stereo(
                    canvas,
                    proc,
                    ref_sr,
                    tts_start_ms,
                    tts_end_ms,
                    mid_duck_db=float(seg.get("mid_duck_db", entry.get("mid_duck_db", -22.0))),
                    side_duck_db=float(seg.get("side_duck_db", entry.get("side_duck_db", -6.0))),
                    fade_ms=float(seg.get("fade_ms", 45.0)),
                )
            else:
                s0 = max(0, int(round(tts_start_ms * ref_sr / 1000.0)))
                if proc.ndim == 1:
                    proc = np.stack([proc, proc], axis=1)
                n_copy = min(len(proc), len(canvas) - s0)
                if n_copy > 0:
                    canvas[s0 : s0 + n_copy] = proc[:n_copy]

        peak = float(np.max(np.abs(canvas))) if len(canvas) else 0.0
        if peak > 0.96:
            canvas *= 0.96 / peak

        budget = tdemo.max_ogg_bytes_for_block(blk)
        return v_idx, encode_ogg_to_budget(canvas, budget, sample_rate=ref_sr)

    replacements: dict[int, bytes] = {}
    max_workers = min(8, max(1, os.cpu_count() or 4))
    if active_entries:
        with Progress(
            TextColumn("[bold green]Encoding DEMO"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as prog:
            tid = prog.add_task("demo", total=len(active_entries))
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_build_one, e) for e in active_entries]
                for fut in as_completed(futs):
                    v_idx, ogg = fut.result()
                    replacements[v_idx] = ogg
                    prog.advance(tid)
    replaced = len(replacements)

    rebuilt = tdemo.repack(replacements)
    output_demo_path.parent.mkdir(parents=True, exist_ok=True)
    output_demo_path.write_bytes(rebuilt)

    return DemoBuildStats(
        total_voiced=len(tdemo.voiced_blocks),
        replaced=replaced,
        kept_original=len(tdemo.voiced_blocks) - replaced,
    )
