"""Deterministic builder for GGSEA4 shared/movie.dat from a copyright-free JSON mapping."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mgs_tts_dub.audio.pipeline import (
    AudioProcessConfig,
    decode_ogg_to_pcm,
    encode_ogg_to_budget,
    process_voice_pcm,
)
from mgs_tts_dub.discs.gc_rvz import GcDisc
from mgs_tts_dub.discs.psx_bin import PsxDisc
from mgs_tts_dub.formats.psx_str import PsxMovieArchive
from mgs_tts_dub.formats.tts_movie import TtsMovieArchive


@dataclass(frozen=True)
class MovieBuildStats:
    total_voiced: int
    replaced: int
    kept_original: int


def _extract_movie_segment(
    seg_spec: dict,
    psx_movies: dict[int, PsxMovieArchive],
    target_channels: int,
) -> tuple[np.ndarray, int]:
    disc_num = int(seg_spec["psx_disc"])
    seg_idx = int(seg_spec["psx_segment"])
    pcm, sr = psx_movies[disc_num].decode_pcm(seg_idx)

    start_ms = seg_spec.get("psx_start_ms")
    end_ms = seg_spec.get("psx_end_ms")
    s_idx = int(round(start_ms * sr / 1000.0)) if start_ms is not None else 0
    e_idx = int(round(end_ms * sr / 1000.0)) if end_ms is not None else len(pcm)
    sliced = pcm[max(0, s_idx) : min(len(pcm), e_idx)]

    # Optional leading silence pad (ms) to match exact TTS video start cue
    lead_pad_ms = float(seg_spec.get("lead_pad_ms", 0.0))
    if lead_pad_ms > 0:
        pad_n = int(round(lead_pad_ms * sr / 1000.0))
        pad = np.zeros((pad_n, 2) if sliced.ndim > 1 else (pad_n,), dtype=np.float32)
        sliced = np.concatenate([pad, sliced], axis=0)

    # Match channel count of target TTS movie stream (usually stereo)
    if target_channels == 2 and sliced.ndim == 1:
        sliced = np.stack([sliced, sliced], axis=1)
    elif target_channels == 1 and sliced.ndim > 1:
        sliced = np.mean(sliced, axis=1).astype(np.float32)
    return sliced, sr


def build_movie_dat(
    psx_d1_path: Path,
    psx_d2_path: Path | None,
    tts_d1_path: Path,
    movie_map_path: Path,
    output_movie_path: Path,
    *,
    raw_audio: bool = False,
) -> MovieBuildStats:
    """Deterministically build a dubbed shared/movie.dat using movie_map.json."""
    mapping = json.loads(movie_map_path.read_text(encoding="utf-8"))
    entries: list[dict] = mapping.get("entries", [])

    psx_discs: list[PsxDisc] = []
    psx_movies: dict[int, PsxMovieArchive] = {}
    try:
        d1 = PsxDisc(psx_d1_path)
        psx_discs.append(d1)
        psx_movies[1] = PsxMovieArchive(d1)
        if psx_d2_path is not None:
            d2 = PsxDisc(psx_d2_path)
            psx_discs.append(d2)
            psx_movies[2] = PsxMovieArchive(d2)

        with GcDisc(tts_d1_path) as gc:
            tmov = TtsMovieArchive(gc.read_file("shared/movie.dat"))

        replacements: dict[int, bytes] = {}
        replaced = 0
        for entry in entries:
            v_idx = int(entry["tts_voiced_index"])
            if entry.get("action") != "replace" or not entry.get("segments"):
                continue
            blk = tmov.voiced_blocks[v_idx]
            ref_pcm, ref_sr = decode_ogg_to_pcm(tmov.extract_ogg(blk), preserve_channels=True)
            ref_ch = 2 if (ref_pcm.ndim > 1 and ref_pcm.shape[1] == 2) else 1

            parts = []
            src_sr = 37800
            for seg in entry["segments"]:
                part, src_sr = _extract_movie_segment(seg, psx_movies, ref_ch)
                parts.append(part)
            psx_pcm = np.concatenate(parts, axis=0)

            cfg = AudioProcessConfig(
                target_sample_rate=ref_sr,
                raw_audio=raw_audio,
                match_loudness=True,
                gain_db=float(entry.get("gain_db", 0.0)),
                time_stretch=float(entry.get("stretch", 1.0)),
            )
            proc = process_voice_pcm(psx_pcm, src_sr, ref_pcm, cfg)

            # Optional prefix preserved from original TTS track (e.g. an intro sentence not in ZMOVIE.STR)
            keep_prefix_ms = float(entry.get("keep_tts_prefix_ms", 0.0))
            if keep_prefix_ms > 0:
                pref_n = min(len(ref_pcm), int(round(keep_prefix_ms * ref_sr / 1000.0)))
                proc = np.concatenate([ref_pcm[:pref_n], proc], axis=0)

            # Keep duration == original TTS video duration (pad trailing silence or trim cleanly)
            target_len = len(ref_pcm)
            if len(proc) < target_len:
                pad_shape = (target_len - len(proc), ref_ch) if ref_ch == 2 else (target_len - len(proc),)
                proc = np.concatenate([proc, np.zeros(pad_shape, dtype=np.float32)], axis=0)
            elif len(proc) > target_len:
                proc = proc[:target_len]

            budget = tmov.max_ogg_bytes_for_block(blk)
            replacements[v_idx] = encode_ogg_to_budget(proc, budget, sample_rate=ref_sr)
            replaced += 1

        rebuilt = tmov.repack(replacements)
        output_movie_path.parent.mkdir(parents=True, exist_ok=True)
        output_movie_path.write_bytes(rebuilt)
        return MovieBuildStats(
            total_voiced=len(tmov.voiced_blocks),
            replaced=replaced,
            kept_original=len(tmov.voiced_blocks) - replaced,
        )
    finally:
        for d in psx_discs:
            d.close()
