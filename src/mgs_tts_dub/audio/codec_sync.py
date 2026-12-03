"""Deterministic Silence-Valley DP turn aligner for GGSEA4 multi-cue Codec calls.

Aligns natural pauses in a PSX Spanish Codec recording to the exact subtitle/speaker
cue timestamps (`0x00050006`) embedded in GGSEA4 `shared/vox.dat`, keeping both
subtitles and portrait lip-sync animations (`0x00000007`) tightly synchronized without
needing any AI models at build time.
"""

from __future__ import annotations

import math

import numpy as np

from mgs_tts_dub.audio.pipeline import _apply_time_stretch
from mgs_tts_dub.formats.tts_vox import SubtitleCue, TICK_RATE


def _find_silence_valleys(
    pcm: np.ndarray,
    sr: int,
    p_start_s: float,
    p_end_s: float,
    *,
    min_quiet_ms: int = 120,
    thresh_db: float = -28.0,
) -> list[tuple[float, int]]:
    """Return list of (center_time_sec, duration_ms) for quiet pauses inside [p_start_s, p_end_s]."""
    hop = max(1, int(round(0.02 * sr)))  # 20 ms frames
    n_f = len(pcm) // hop
    if n_f < 4:
        return []
    env = np.sqrt(np.mean(pcm[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12)
    peak = float(np.max(env)) + 1e-12
    env_db = 20.0 * np.log10(env / peak)
    quiet = env_db < thresh_db

    valleys: list[tuple[float, int]] = []
    i = 0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            dur_ms = (j - i) * 20
            if dur_ms >= min_quiet_ms:
                center_t = ((i + j) * 0.5) * 0.02
                if p_start_s + 0.35 < center_t < p_end_s - 0.35:
                    valleys.append((center_t, dur_ms))
            i = j
        else:
            i += 1
    return valleys


def align_codec_to_cues(
    pcm: np.ndarray,
    sr: int,
    cues: list[SubtitleCue],
    target_total_len: int,
    *,
    max_stretch_delta: float = 0.12,
) -> np.ndarray:
    """Align a mono PSX Codec PCM clip onto GGSEA4's per-turn subtitle/portrait cues.

    - Single-cue clips (len(cues) <= 1) are returned cleanly trimmed/padded to start at cue 0.
    - Multi-cue clips split PSX at its deepest natural silence valleys matching the relative
      structure of the TTS cues, then place each Spanish turn at the exact TTS cue start
      so subtitles and speaker portraits switch right on cue.
    """
    if len(pcm) == 0 or not cues:
        return pcm

    # Active speech envelope to trim leading/trailing dead air
    hop = max(1, int(round(0.02 * sr)))
    n_f = len(pcm) // hop
    if n_f < 6:
        return pcm
    env = np.sqrt(np.mean(pcm[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12)
    env_db = 20.0 * np.log10(env / (float(np.max(env)) + 1e-12))
    active = np.where(env_db > -34.0)[0]
    if len(active) < 2:
        return pcm

    p_start_s = max(0.0, (int(active[0]) - 2) * 0.02)
    p_end_s = min(len(pcm) / float(sr), (int(active[-1]) + 4) * 0.02)
    p_dur = p_end_s - p_start_s
    t_dur = cues[-1].end_tick / TICK_RATE

    # Single-cue or tiny clips: keep completely natural
    if len(cues) <= 1 or p_dur < 1.5 or t_dur < 1.5:
        return pcm

    # If total duration is already within 0.6s and only 2 cues, keep natural unless noticeable drift
    K = len(cues)
    if abs(p_dur - t_dur) < 0.5 and K <= 2:
        return pcm

    # Prefer deep, clear inter-sentence pauses (>=260 ms) first to avoid splitting mid-sentence,
    # gradually relaxing to >=140 ms and >=80 ms only when a block has very brisk pacing.
    valleys = _find_silence_valleys(pcm, sr, p_start_s, p_end_s, min_quiet_ms=260, thresh_db=-28.0)
    if len(valleys) < K - 1:
        valleys = _find_silence_valleys(pcm, sr, p_start_s, p_end_s, min_quiet_ms=140, thresh_db=-28.0)
    if len(valleys) < K - 1:
        valleys = _find_silence_valleys(pcm, sr, p_start_s, p_end_s, min_quiet_ms=80, thresh_db=-26.0)
    if len(valleys) < K - 1:
        # Not enough clear pauses -> fall back gracefully to original natural PSX flow
        return pcm

    V = len(valleys)
    scale = p_dur / t_dur
    targets = [
        ((cues[k].end_tick + cues[k + 1].start_tick) * 0.5 / TICK_RATE) * scale + p_start_s
        for k in range(K - 1)
    ]

    # Dynamic programming: choose K-1 strictly increasing silence valleys minimizing timing error
    INF = 1e9
    dp = np.full((K - 1, V), INF, dtype=np.float64)
    bt = np.full((K - 1, V), -1, dtype=np.int32)

    for v in range(V):
        vt, vd = valleys[v]
        # Reward deeper/longer natural pauses strongly so real sentence boundaries beat micro-pauses
        pause_bonus = min(1.4, vd / 420.0)
        dp[0, v] = abs(vt - targets[0]) - pause_bonus

    for b in range(1, K - 1):
        tts_seg = max(0.2, (cues[b].end_tick - cues[b].start_tick) / TICK_RATE)
        expected_psx_seg = tts_seg * scale
        for v in range(b, V):
            vt, vd = valleys[v]
            pause_bonus = min(1.4, vd / 420.0)
            best_c = INF
            best_pv = -1
            for pv in range(b - 1, v):
                psx_seg = vt - valleys[pv][0]
                if psx_seg < 0.25:
                    continue
                seg_pen = abs(psx_seg - expected_psx_seg) * 0.9
                c = dp[b - 1, pv] + abs(vt - targets[b]) + seg_pen - pause_bonus
                if c < best_c:
                    best_c = c
                    best_pv = pv
            dp[b, v] = best_c
            bt[b, v] = best_pv

    best_v = int(np.argmin(dp[K - 2]))
    if not math.isfinite(dp[K - 2, best_v]) or dp[K - 2, best_v] >= INF * 0.5:
        return pcm

    cuts = [0.0] * (K - 1)
    cur = best_v
    for b in range(K - 2, -1, -1):
        cuts[b] = valleys[cur][0]
        cur = int(bt[b, cur])

    bounds = [p_start_s] + cuts + [p_end_s]

    # Assemble aligned output buffer on the exact TTS cue timeline
    last_end_samp = max(target_total_len, int(round((cues[-1].end_tick / TICK_RATE + 0.25) * sr)))
    out = np.zeros(last_end_samp, dtype=np.float32)

    fade_n = int(round(0.015 * sr))  # 15 ms anti-click edge fade
    for k in range(K):
        ps_idx = max(0, int(round(bounds[k] * sr)))
        pe_idx = min(len(pcm), int(round(bounds[k + 1] * sr)))
        seg = pcm[ps_idx:pe_idx].copy()
        if len(seg) < 64:
            continue

        # Trim excess dead air from the ends of this individual turn
        seg_n_f = len(seg) // hop
        if seg_n_f >= 3:
            s_env = np.sqrt(np.mean(seg[: seg_n_f * hop].reshape(seg_n_f, hop) ** 2, axis=1) + 1e-12)
            s_db = 20.0 * np.log10(s_env / (float(np.max(s_env)) + 1e-12))
            s_act = np.where(s_db > -34.0)[0]
            if len(s_act) >= 1:
                a0 = max(0, (int(s_act[0]) - 1) * hop)
                a1 = min(len(seg), (int(s_act[-1]) + 2) * hop)
                seg = seg[a0:a1]

        tts_s_sec = cues[k].start_tick / TICK_RATE
        next_s_sec = (cues[k + 1].start_tick / TICK_RATE) if (k + 1 < K) else (last_end_samp / float(sr))
        avail_sec = max(0.35, next_s_sec - tts_s_sec - 0.04)
        seg_sec = len(seg) / float(sr)

        # Only time-stretch if this individual Spanish turn exceeds the gap before the next speaker
        if seg_sec > avail_sec + 0.05:
            ratio = min(1.0 + max_stretch_delta, seg_sec / avail_sec)
            if ratio > 1.015:
                seg = _apply_time_stretch(seg, sr, ratio)

        # Clamp strictly to not overwrite the next turn's start
        max_n = max(1, int(round(avail_sec * sr)))
        if len(seg) > max_n:
            seg = seg[:max_n]

        fn = min(fade_n, len(seg) // 4)
        if fn > 1:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fn, dtype=np.float32)))
            seg[:fn] *= ramp
            seg[-fn:] *= ramp[::-1]

        dst0 = max(0, int(round(tts_s_sec * sr)))
        dst1 = min(len(out), dst0 + len(seg))
        if dst1 > dst0:
            out[dst0:dst1] += seg[: dst1 - dst0]

    # Trim trailing unused padding beyond original TTS length (keep at least last spoken sample)
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0.944:
        out *= 0.944 / peak
    return out[:target_total_len] if len(out) > target_total_len else out
