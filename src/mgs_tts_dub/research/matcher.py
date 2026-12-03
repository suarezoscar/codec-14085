"""3-stage Anchor + Monotonic Needleman-Wunsch VOX matcher (TTS English <-> PSX translated)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from rapidfuzz import fuzz

# Keywords strongly indicative of GameCube/GGSEA4-exclusive lines
_TTS_EXCLUSIVE_PATTERNS = re.compile(
    r"\b("
    r"gamecube|nintendo|c[- ]?stick|y button|z button|x button|b button|a button|"
    r"first[- ]person|locker|lockers|hanging|hang from|ledge|grip gauge|"
    r"m9|tranquilizer|sunshine|luigi|eternal darkness|wind waker|super mario|"
    r"pikmin|smash bros|metroid|silicon knights|dragging"
    r")\b",
    re.IGNORECASE,
)

# Common MGS proper-noun Whisper normalizations
_NORM_SUBS = [
    (re.compile(r"\b(es\s*nike|s\s*nike|sneak|snakes|nick)\b", re.I), "snake"),
    (re.compile(r"\b(otakon|ottacon|autocom|otacom|otacon)\b", re.I), "otacon"),
    (re.compile(r"\b(emerick|emeric|emery|emarica|america|emed[iy]|emmerich)\b", re.I), "emmerich"),
    (re.compile(r"\b(merrill|meryl|meril|meryll)\b", re.I), "meryl"),
    (re.compile(r"\b(fox\s*hound|foxhound)\b", re.I), "foxhound"),
    (re.compile(r"\b(shadow\s*moses)\b", re.I), "shadow moses"),
    (re.compile(r"\b(metal\s*gear|mental\s*gear)\b", re.I), "metal gear"),
    (re.compile(r"\b(psycho\s*mantis|cycle\s*mantis)\b", re.I), "psycho mantis"),
    (re.compile(r"\b(vulcan\s*raven)\b", re.I), "vulcan raven"),
    (re.compile(r"\b(sniper\s*wolf)\b", re.I), "sniper wolf"),
    (re.compile(r"\b(revolver\s*ocelot|ocelot)\b", re.I), "ocelot"),
    (re.compile(r"\b(darpa|d'arpa)\b", re.I), "darpa"),
    (re.compile(r"\b(codec|kodak|codek)\b", re.I), "codec"),
    (re.compile(r"\b(colonel|kernel)\b", re.I), "colonel"),
    (re.compile(r"\b(hind\s*d|hind)\b", re.I), "hind"),
    (re.compile(r"\b(pal\s*key|pal\s*card)\b", re.I), "pal"),
    (re.compile(r"\b(nanomachines?|nano\s*machines?)\b", re.I), "nanomachines"),
    (re.compile(r"\b(chaff|shaft)\b", re.I), "chaff"),
    (re.compile(r"\b(stinger)\b", re.I), "stinger"),
    (re.compile(r"\b(nikita)\b", re.I), "nikita"),
    (re.compile(r"\b(famas|fa-mas)\b", re.I), "famas"),
    (re.compile(r"\b(socom)\b", re.I), "socom"),
    (re.compile(r"\b(c4|c-4)\b", re.I), "c4"),
    (re.compile(r"\b(claymore)\b", re.I), "claymore"),
]


def normalize_text(text: str) -> str:
    s = text.lower().strip()
    for pat, repl in _NORM_SUBS:
        s = pat.sub(repl, s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _duration_factor(dur_tts: float, dur_psx: float) -> float:
    if dur_tts <= 0.1 or dur_psx <= 0.1:
        return 0.5
    ratio = dur_psx / dur_tts
    if 0.65 <= ratio <= 1.35:
        return 1.0
    dist = abs(math.log(ratio)) - math.log(1.35)
    return max(0.15, math.exp(-2.2 * max(0.0, dist)))


def score_pair(tts_norm: str, psx_norm: str, dur_tts: float, dur_psx: float) -> tuple[float, float, float]:
    if not tts_norm or not psx_norm:
        return 0.0, 0.0, _duration_factor(dur_tts, dur_psx)

    r_base = fuzz.ratio(tts_norm, psx_norm) / 100.0
    r_tok_set = fuzz.token_set_ratio(tts_norm, psx_norm) / 100.0
    r_tok_sort = fuzz.token_sort_ratio(tts_norm, psx_norm) / 100.0

    if len(tts_norm) > 120:
        text_score = 0.50 * r_base + 0.30 * r_tok_sort + 0.20 * r_tok_set
    else:
        text_score = 0.40 * r_base + 0.30 * r_tok_sort + 0.30 * r_tok_set

    w_tts = len(tts_norm.split())
    w_psx = len(psx_norm.split())
    w_ratio = min(w_tts, w_psx) / max(1, max(w_tts, w_psx))
    if w_ratio < 0.5:
        text_score *= (0.55 + 0.9 * w_ratio)

    dur_f = _duration_factor(dur_tts, dur_psx)
    return text_score * (0.75 + 0.25 * dur_f), text_score, dur_f


def _align_window_nw(
    t_list: list[dict],
    p_list: list[dict],
    gap_penalty: float = 0.38,
) -> list[tuple[int, int, float, float, float]]:
    """Needleman-Wunsch monotonic alignment inside a small anchor-bounded window.

    Returns list of (local_t_idx, local_p_idx, combined_score, text_score, dur_factor).
    """
    n = len(t_list)
    m = len(p_list)
    if n == 0 or m == 0:
        return []

    scores: list[list[tuple[float, float, float]]] = []
    for t in t_list:
        row = []
        for p in p_list:
            comb, txt_s, dur_f = score_pair(t["_norm"], p["_norm"], float(t["duration_sec"]), float(p["duration_sec"]))
            # Penalize matching a GC-exclusive line inside a window unless text is genuinely strong
            if t["_gc_only_hint"] and comb < 0.68:
                comb *= 0.5
            row.append((comb, txt_s, dur_f))
        scores.append(row)

    # DP table: maximize sum of (score - gap_penalty) for matched pairs
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]  # 1=diag, 2=up (skip t), 3=left (skip p)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            comb = scores[i - 1][j - 1][0]
            best = dp[i - 1][j]
            move = 2
            if dp[i][j - 1] > best:
                best = dp[i][j - 1]
                move = 3
            diag = dp[i - 1][j - 1] + (comb - gap_penalty)
            if diag > best:
                best = diag
                move = 1
            dp[i][j] = best
            bt[i][j] = move

    matches: list[tuple[int, int, float, float, float]] = []
    i, j = n, m
    while i > 0 and j > 0:
        mv = bt[i][j]
        if mv == 1:
            comb, txt_s, dur_f = scores[i - 1][j - 1]
            matches.append((i - 1, j - 1, comb, txt_s, dur_f))
            i -= 1
            j -= 1
        elif mv == 2:
            i -= 1
        else:
            j -= 1
    matches.reverse()
    return matches


def _filter_monotonic_anchors(anchors: list[tuple[int, int, int, float]]) -> list[tuple[int, int, int, float]]:
    """Remove isolated outlier anchors that contradict both neighbors on the same disc."""
    if len(anchors) < 3:
        return anchors
    clean: list[tuple[int, int, int, float]] = []
    for i, a in enumerate(anchors):
        t, d, p, sc = a
        prev_same = [x for x in anchors[max(0, i - 3) : i] if x[1] == d]
        next_same = [x for x in anchors[i + 1 : min(len(anchors), i + 4)] if x[1] == d]
        if prev_same and next_same:
            # Check if both prev and next are monotonic with each other, while current jumps wildly outside
            p_prev = prev_same[-1][2]
            p_next = next_same[0][2]
            if p_prev < p_next and not (p_prev < p < p_next) and sc < 0.88:
                continue
        clean.append(a)
    return clean


def match_all_vox(
    tts_cache_path: Path,
    psx_cache_path: Path,
    work_dir: Path,
    profile_vox_map_path: Path,
    *,
    profile_id: str = "psx-es-pal",
    accept_threshold: float = 0.62,
    review_threshold: float = 0.45,
) -> dict:
    """Match all 1,095 TTS voiced blocks against PSX Disc 1 & 2 VOX blocks."""
    tts_raw: dict[str, dict] = json.loads(tts_cache_path.read_text())
    psx_raw: dict[str, dict] = json.loads(psx_cache_path.read_text())

    tts_items = sorted(tts_raw.values(), key=lambda x: int(x["voiced_index"]))
    tts_by_idx = {int(t["voiced_index"]): t for t in tts_items}
    psx_items = list(psx_raw.values())

    for item in tts_items:
        item["_norm"] = normalize_text(item.get("text_en", ""))
        item["_gc_only_hint"] = bool(_TTS_EXCLUSIVE_PATTERNS.search(item.get("text_en", "")))
    for item in psx_items:
        item["_norm"] = normalize_text(item.get("text_en", ""))

    # Map every (disc, block_index) -> psx unique record (so monotonic windows see shared D1/D2 blocks on BOTH discs!)
    psx_by_ref: dict[tuple[int, int], dict] = {}
    for p in psx_items:
        for d, b in p["all_refs"]:
            psx_by_ref[(int(d), int(b))] = p

    # --- STAGE 1: Global candidate scoring & strong monotonic anchors ---
    global_cands: dict[int, list[tuple[float, float, float, dict]]] = {}
    for t in tts_items:
        v_idx = int(t["voiced_index"])
        t_norm = t["_norm"]
        t_dur = float(t["duration_sec"])
        cands: list[tuple[float, float, float, dict]] = []
        if t_norm:
            for p in psx_items:
                p_norm = p["_norm"]
                if not p_norm:
                    continue
                p_dur = float(p["duration_sec"])
                if t_dur > 4.0 and (p_dur < t_dur * 0.35 or p_dur > t_dur * 2.6):
                    continue
                comb, txt_s, dur_f = score_pair(t_norm, p_norm, t_dur, p_dur)
                if comb >= 0.35:
                    cands.append((comb, txt_s, dur_f, p))
        cands.sort(key=lambda x: x[0], reverse=True)
        global_cands[v_idx] = cands[:5]

    # Pick trusted anchors (>= 0.68 and not gc_hint) with 1-to-1 preference
    used_hashes: set[str] = set()
    assigned: dict[int, dict] = {}  # v_idx -> {psx_disc, psx_block, hash, score, text_score, dur_factor, method}

    order = sorted(
        tts_items,
        key=lambda t: global_cands[int(t["voiced_index"])][0][0]
        if global_cands[int(t["voiced_index"])]
        else 0.0,
        reverse=True,
    )
    raw_anchors: list[tuple[int, int, int, float]] = []
    for t in order:
        v_idx = int(t["voiced_index"])
        if t["_gc_only_hint"]:
            continue
        cands = global_cands[v_idx]
        if not cands:
            continue
        chosen = None
        for comb, txt_s, dur_f, p in cands:
            if comb < 0.68:
                break
            if p["hash"] not in used_hashes or comb >= 0.85:
                chosen = (comb, txt_s, dur_f, p)
                break
        if chosen is not None:
            comb, txt_s, dur_f, p = chosen
            used_hashes.add(p["hash"])
            assigned[v_idx] = {
                "psx_disc": int(p["psx_disc"]),
                "psx_block": int(p["psx_block"]),
                "hash": p["hash"],
                "score": comb,
                "text_score": txt_s,
                "dur_factor": dur_f,
                "method": "anchor",
            }
            raw_anchors.append((v_idx, int(p["psx_disc"]), int(p["psx_block"]), comb))

    raw_anchors.sort(key=lambda x: x[0])
    # Refine disc choice on shared D1/D2 anchors so neighboring anchors stay on the same disc!
    refined_anchors: list[tuple[int, int, int, float]] = []
    for idx_a, (v_idx, d, b, sc) in enumerate(raw_anchors):
        p = psx_by_ref[(d, b)]
        if len(p["all_refs"]) > 1:
            # Prefer ref whose disc matches neighbors and preserves monotonicity
            prev_a = refined_anchors[-1] if refined_anchors else None
            best_ref = (d, b)
            for rd, rb in p["all_refs"]:
                if prev_a and rd == prev_a[1] and 0 < rb - prev_a[2] <= 30:
                    best_ref = (int(rd), int(rb))
                    break
            d, b = best_ref
            assigned[v_idx]["psx_disc"] = d
            assigned[v_idx]["psx_block"] = b
        refined_anchors.append((v_idx, d, b, sc))

    anchors = _filter_monotonic_anchors(refined_anchors)
    kept_anchor_ids = {a[0] for a in anchors}
    for v_idx in list(assigned.keys()):
        if v_idx not in kept_anchor_ids:
            used_hashes.discard(assigned[v_idx]["hash"])
            del assigned[v_idx]

    # --- STAGE 2: Monotonic Window Alignment between consecutive same-disc anchors ---
    for (t1, d1, p1, _), (t2, d2, p2, _) in zip(anchors, anchors[1:]):
        if d1 != d2:
            continue
        dt = t2 - t1 - 1
        dp = p2 - p1 - 1
        if dt <= 0 or dp <= 0 or dt > 40 or dp > 60:
            continue

        t_win = [tts_by_idx[k] for k in range(t1 + 1, t2) if k in tts_by_idx and k not in assigned]
        p_win = [psx_by_ref[(d1, b)] for b in range(p1 + 1, p2) if (d1, b) in psx_by_ref]
        p_win_blocks = [b for b in range(p1 + 1, p2) if (d1, b) in psx_by_ref]

        # Case A: Exact 1:1 diagonal lock (dt == dp and all unassigned)
        if dt == dp and len(t_win) == dt and len(p_win) == dp:
            for t, p, b_idx in zip(t_win, p_win, p_win_blocks):
                v_idx = int(t["voiced_index"])
                t_dur = float(t["duration_sec"])
                p_dur = float(p["duration_sec"])
                comb, txt_s, dur_f = score_pair(t["_norm"], p["_norm"], t_dur, p_dur)
                dur_ratio = p_dur / max(0.1, t_dur)
                # Diagonal lock: require non-empty text and reasonable similarity (guards against swapped/empty slots)
                if (
                    t["_norm"]
                    and p["_norm"]
                    and 0.45 <= dur_ratio <= 2.25
                    and (
                        (not t["_gc_only_hint"] and (comb >= 0.44 or (t_dur <= 2.2 and comb >= 0.32 and dur_f >= 0.70)))
                        or (t["_gc_only_hint"] and comb >= 0.68)
                    )
                ):
                    assigned[v_idx] = {
                        "psx_disc": d1,
                        "psx_block": b_idx,
                        "hash": p["hash"],
                        "score": max(comb, min(0.82, comb + 0.22)),
                        "text_score": txt_s,
                        "dur_factor": dur_f,
                        "method": "diagonal_lock",
                    }
                    used_hashes.add(p["hash"])
            continue

        # Case B: Needleman-Wunsch alignment inside window
        nw_matches = _align_window_nw(t_win, p_win, gap_penalty=0.38)
        for ti, pi, comb, txt_s, dur_f in nw_matches:
            t = t_win[ti]
            p = p_win[pi]
            b_idx = p_win_blocks[pi]
            v_idx = int(t["voiced_index"])
            min_sc = 0.68 if t["_gc_only_hint"] else 0.44
            if comb >= min_sc and dur_f >= 0.40:
                assigned[v_idx] = {
                    "psx_disc": d1,
                    "psx_block": b_idx,
                    "hash": p["hash"],
                    "score": min(0.95, comb + 0.14),
                    "text_score": txt_s,
                    "dur_factor": dur_f,
                    "method": "window_nw",
                }
                used_hashes.add(p["hash"])

    # --- STAGE 3: Strict global fallback for unanchored remaining TTS clips ---
    for t in tts_items:
        v_idx = int(t["voiced_index"])
        if v_idx in assigned:
            continue
        cands = global_cands[v_idx]
        if not cands:
            continue
        min_sc = 0.76 if t["_gc_only_hint"] else accept_threshold
        for comb, txt_s, dur_f, p in cands:
            if comb < min_sc:
                break
            if p["hash"] not in used_hashes or comb >= 0.80:
                assigned[v_idx] = {
                    "psx_disc": int(p["psx_disc"]),
                    "psx_block": int(p["psx_block"]),
                    "hash": p["hash"],
                    "score": comb,
                    "text_score": txt_s,
                    "dur_factor": dur_f,
                    "method": "global_fallback",
                }
                used_hashes.add(p["hash"])
                break

    # --- Build QA report (local work_dir only) & copyright-free vox_map.json (repo) ---
    qa_entries = []
    map_entries = []
    counts = {
        "replace": 0,
        "by_method": {"anchor": 0, "diagonal_lock": 0, "window_nw": 0, "global_fallback": 0},
        "review": 0,
        "keep_original": 0,
    }

    for t in tts_items:
        v_idx = int(t["voiced_index"])
        m = assigned.get(v_idx)
        gc_hint = t["_gc_only_hint"]

        if m is not None:
            counts["replace"] += 1
            counts["by_method"][m["method"]] += 1
            p = psx_by_ref[(m["psx_disc"], m["psx_block"])]
            map_entries.append(
                {
                    "tts_voiced_index": v_idx,
                    "tts_offset": t["offset"],
                    "action": "replace",
                    "segments": [{"psx_disc": m["psx_disc"], "psx_block": m["psx_block"]}],
                    "confidence": round(m["score"], 4),
                    "method": m["method"],
                }
            )
            qa_entries.append(
                {
                    "tts_voiced_index": v_idx,
                    "tts_offset": t["offset"],
                    "tts_dur": t["duration_sec"],
                    "tts_text_en": t.get("text_en", ""),
                    "gc_hint": gc_hint,
                    "status": "replace",
                    "method": m["method"],
                    "score": round(m["score"], 4),
                    "text_score": round(m["text_score"], 4),
                    "dur_factor": round(m["dur_factor"], 4),
                    "psx_disc": m["psx_disc"],
                    "psx_block": m["psx_block"],
                    "psx_dur": p["duration_sec"],
                    "psx_text_en": p.get("text_en", ""),
                }
            )
        else:
            best = global_cands[v_idx][0] if global_cands[v_idx] else None
            best_sc = best[0] if best else 0.0
            status = "review" if (best and best_sc >= review_threshold and not gc_hint) else "keep_original"
            counts[status] += 1
            map_entries.append(
                {
                    "tts_voiced_index": v_idx,
                    "tts_offset": t["offset"],
                    "action": "keep_original",
                    "confidence": round(best_sc, 4),
                }
            )
            qa_entries.append(
                {
                    "tts_voiced_index": v_idx,
                    "tts_offset": t["offset"],
                    "tts_dur": t["duration_sec"],
                    "tts_text_en": t.get("text_en", ""),
                    "gc_hint": gc_hint,
                    "status": status,
                    "method": None,
                    "score": round(best_sc, 4),
                    "text_score": round(best[1], 4) if best else 0.0,
                    "dur_factor": round(best[2], 4) if best else 0.0,
                    "psx_disc": best[3]["psx_disc"] if best else None,
                    "psx_block": best[3]["psx_block"] if best else None,
                    "psx_dur": best[3]["duration_sec"] if best else None,
                    "psx_text_en": best[3].get("text_en", "") if best else "",
                }
            )

    qa_report = {"summary": counts, "total_tts": len(tts_items), "entries": qa_entries}
    qa_path = work_dir / "vox_qa_report.json"
    qa_path.write_text(json.dumps(qa_report, ensure_ascii=False, indent=1))

    clean_map = {
        "schema_version": 1,
        "profile": profile_id,
        "container": "shared/vox.dat",
        "stage": "phase2-full-codec",
        "stats": {
            "total_voiced": len(tts_items),
            "replaced": counts["replace"],
            "kept_original": counts["review"] + counts["keep_original"],
        },
        "entries": map_entries,
    }
    profile_vox_map_path.write_text(json.dumps(clean_map, indent=2) + "\n", encoding="utf-8")

    return {"summary": counts, "qa_path": str(qa_path), "map_path": str(profile_vox_map_path)}
