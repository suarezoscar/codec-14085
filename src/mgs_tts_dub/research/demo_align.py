"""Spanish-to-Spanish cutscene transcriber & phrase-by-phrase timeline aligner (Author Mode).

Matches every voiced cutscene block in GGSEA4 `demo.dat` (Disc 1 & Disc 2) against
PSX `MGS/DEMO.DAT` (Disc 1 & Disc 2) and PSX `MGS/VOX.DAT` (#1..#19 briefing tapes):
  1. Extracts exact Spanish subtitle cues (0x00050004) directly from TTS `demo.dat` (zero AI).
  2. Transcribes PSX `DEMO.DAT` (119 blocks) + Briefing `VOX.DAT` (19 blocks) in native Spanish
     with word-level timestamps using local Whisper on GPU (cached outside the git repo).
  3. Matches each TTS cutscene to its 1..3 PSX source blocks, then aligns every Spanish
     sentence phrase-by-phrase onto the exact TTS subtitle window, emitting copyright-free
     `demo_d1_map.json` and `demo_d2_map.json` (numeric IDs and milliseconds only).
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from pathlib import Path

from rapidfuzz import fuzz
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from mgs_tts_dub.audio.pipeline import decode_ogg_to_pcm, resample_hq
from mgs_tts_dub.discs.gc_rvz import GcDisc
from mgs_tts_dub.discs.psx_bin import PsxDisc
from mgs_tts_dub.formats.psx_vox import PsxVoxArchive
from mgs_tts_dub.formats.tts_demo import DemoSubtitleCue, TtsDemoArchive
from mgs_tts_dub.research.transcribe import _load_whisper

console = Console()

# Fix Latin-1/game-font corrupted Spanish glyphs in TTS 0x00050004 subtitles & normalize accents
_ES_SUBS = [
    (re.compile(r"\b(es\s*nike|s\s*nike|sneak|snakes|nick)\b", re.I), "snake"),
    (re.compile(r"\b(otakon|ottacon|autocom|otacon)\b", re.I), "otacon"),
    (re.compile(r"\b(merrill|meryl|meril|meryll)\b", re.I), "meryl"),
    (re.compile(r"\b(fox\s*hound|foxhound|foxhawn|foxhaw)\b", re.I), "foxhound"),
    (re.compile(r"\b(shadow\s*moses|shado\s*mos\w*)\b", re.I), "shadow moses"),
    (re.compile(r"\b(metal\s*gear|mental\s*gear)\b", re.I), "metal gear"),
    (re.compile(r"\b(siko\s*mantis|psycho\s*mantis|psico\s*mantis)\b", re.I), "psycho mantis"),
    (re.compile(r"\b(codek|codec|kodak)\b", re.I), "codec"),
    (re.compile(r"\b(darba|darpa)\b", re.I), "darpa"),
    (re.compile(r"\b(armstek|armstech|thernstek)\b", re.I), "armstech"),
    (re.compile(r"\b(voa|boa|voo)\b", re.I), "voa"),
    (re.compile(r"\b(ois|ozy|ozi)\b", re.I), "ois"),
    (re.compile(r"\b(liquid|licuit|lícuitas)\b", re.I), "liquid"),
    (re.compile(r"\b(vulcan\s*raven|vulcan)\b", re.I), "vulcan raven"),
    (re.compile(r"\b(sniper\s*wolf)\b", re.I), "sniper wolf"),
    (re.compile(r"\b(decoy\s*octopus|de\s*koy\s*octopus)\b", re.I), "decoy octopus"),
    (re.compile(r"\b(revolver\s*ocelot|ocelot)\b", re.I), "ocelot"),
]


_TTS_1F_MAP = {
    0x08: "a",  # á
    0x0F: "e",  # é
    0x13: "i",  # í
    0x17: "n",  # ñ
    0x18: "o",  # ó
    0x1D: "u",  # ú
    0x41: " ",  # ¿
    0x42: " ",  # ¡
    0x68: "a",  # Á
    0x6F: "o",  # Ó
    0x79: "o",  # º
}


def _decode_tts_spanish(raw_text: str) -> str:
    """Decode GGSEA4 GameCube 0x1F Spanish font escape bytes and normalize."""
    out = []
    i = 0
    n = len(raw_text)
    while i < n:
        ch = raw_text[i]
        if ch == "\x1f" and i + 1 < n:
            code = ord(raw_text[i + 1])
            out.append(_TTS_1F_MAP.get(code, ""))
            i += 2
            continue
        out.append(ch)
        i += 1
    s = "".join(out)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    # Strip standalone leading 'A'/'B' when TTS encoded ¿/¡ without 0x1F prefix at cue start
    s = re.sub(r"(?:^|\s)[AB](?=[A-ZÁÉÍÓÚa-z])", " ", s)
    s = s.lower()
    for pat, repl in _ES_SUBS:
        s = pat.sub(repl, s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_es(text: str) -> str:
    s = unicodedata.normalize("NFKD", text)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    for pat, repl in _ES_SUBS:
        s = pat.sub(repl, s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _group_subtitle_sentences(cues: list[DemoSubtitleCue]) -> list[dict]:
    """Merge consecutive short subtitle lines belonging to the same spoken sentence."""
    if not cues:
        return []
    groups: list[dict] = []
    cur_s = cues[0].start_sec
    cur_e = cues[0].end_sec
    cur_txts = [cues[0].text]

    for c in cues[1:]:
        gap = c.start_sec - cur_e
        prev_txt = cur_txts[-1].rstrip()
        ends_sentence = prev_txt.endswith((".", "?", "!", '"')) and not prev_txt.endswith("...")
        combined_dur = c.end_sec - cur_s
        # Merge if tight gap (< 0.45s), sentence didn't end cleanly, and total chunk stays <= 11s
        if gap < 0.45 and not ends_sentence and combined_dur <= 11.0:
            cur_e = c.end_sec
            cur_txts.append(c.text)
        else:
            joined = " ".join(cur_txts)
            groups.append(
                {
                    "start_sec": round(cur_s, 3),
                    "end_sec": round(cur_e, 3),
                    "text": joined,
                    "norm": _decode_tts_spanish(joined),
                }
            )
            cur_s, cur_e, cur_txts = c.start_sec, c.end_sec, [c.text]

    joined = " ".join(cur_txts)
    groups.append(
        {
            "start_sec": round(cur_s, 3),
            "end_sec": round(cur_e, 3),
            "text": joined,
            "norm": _decode_tts_spanish(joined),
        }
    )
    return groups


def build_psx_demo_cache(
    psx_d1: Path,
    psx_d2: Path,
    work_dir: Path,
    *,
    model_size: str = "small",
    source_language: str = "es",
) -> Path:
    """Transcribe all PSX DEMO.DAT blocks (D1 & D2) + Briefing VOX blocks (#1..#19) with word timestamps."""
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_path = work_dir / f"psx_demo_words_{source_language}_{model_size}.json"
    cache: dict[str, dict] = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    jobs: list[tuple[str, str, int, int]] = []  # (key, src_kind, disc, block)
    archives: dict[tuple[str, int], PsxVoxArchive] = {}

    for dnum, dpath in [(1, psx_d1), (2, psx_d2)]:
        with PsxDisc(dpath) as psx:
            arch_demo = PsxVoxArchive(psx.read_file("MGS/DEMO.DAT"))
            archives[("demo", dnum)] = arch_demo
            for blk in arch_demo.blocks:
                key = f"demo:d{dnum}:{blk.index}"
                if key not in cache:
                    jobs.append((key, "demo", dnum, blk.index))
            if dnum == 1:
                arch_vox = PsxVoxArchive(psx.read_file("MGS/VOX.DAT"))
                archives[("vox", 1)] = arch_vox
                # Blocks 1..19 of PSX D1 VOX.DAT are the 19 Briefing tapes (which live in TTS demo.dat #0..#18!)
                for b_idx in range(1, min(20, len(arch_vox.blocks))):
                    key = f"vox:d1:{b_idx}"
                    if key not in cache:
                        jobs.append((key, "vox", 1, b_idx))

    if jobs:
        model = _load_whisper(model_size)
        t0 = time.time()
        with Progress(
            TextColumn("[bold magenta]PSX DEMO"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as prog:
            tid = prog.add_task("psx_demo", total=len(jobs))
            for i, (key, src_kind, dnum, b_idx) in enumerate(jobs, 1):
                pcm, sr = archives[(src_kind, dnum)].decode_pcm(b_idx)
                dur = len(pcm) / float(sr)
                a16 = resample_hq(pcm, sr, 16000)
                segs, _ = model.transcribe(
                    a16,
                    language=source_language,
                    task="transcribe",
                    beam_size=1,
                    vad_filter=False,
                    word_timestamps=True,
                    condition_on_previous_text=False,
                )
                words = []
                texts = []
                for s in segs:
                    txt = s.text.strip()
                    if not txt:
                        continue
                    # Filter Whisper silence hallucinations on music-only scenes
                    if txt.lower().strip("¡!¿?., ") in {"suscribete", "subtitulos por la comunidad de amara org", "gracias por ver el video", "musica"}:
                        continue
                    texts.append(txt)
                    for w in s.words or []:
                        nw = normalize_es(w.word)
                        if nw:
                            words.append(
                                {
                                    "s": round(float(w.start), 3),
                                    "e": round(float(w.end), 3),
                                    "w": nw,
                                }
                            )
                cache[key] = {
                    "key": key,
                    "psx_source": src_kind,
                    "psx_disc": dnum,
                    "psx_block": b_idx,
                    "duration_sec": round(dur, 3),
                    "text_es": " ".join(texts),
                    "words": words,
                }
                if i % 10 == 0:
                    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1))
                prog.advance(tid)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1))
        console.print(f"[green]Cached {len(cache)} PSX DEMO/Briefing blocks in {time.time()-t0:.1f}s[/green]")
    else:
        console.print(f"[dim]Reusing cached PSX DEMO word timestamps ({len(cache)} blocks)[/dim]")

    return cache_path


def _find_best_word_span(
    target_norm: str,
    target_dur: float,
    word_stream: list[dict],
    min_word_idx: int,
) -> tuple[float, int, int]:
    """Find the best matching contiguous span [w_start, w_end] in word_stream starting >= min_word_idx.

    Returns (score, w_start, w_end_inclusive).
    """
    t_words = target_norm.split()
    nw = len(t_words)
    n_stream = len(word_stream)
    if nw == 0 or n_stream == 0 or min_word_idx >= n_stream:
        return 0.0, -1, -1

    # Search forward from min_word_idx (allowing small rewind of 3 words for boundary overlap)
    search_start = max(0, min_word_idx - 3)
    lo_len = max(1, int(nw * 0.5))
    hi_len = max(lo_len + 2, int(nw * 1.75) + 3)

    best_sc = 0.0
    best_i = -1
    best_j = -1

    # Precompute individual normalized words for fast slicing
    w_strs = [w["w"] for w in word_stream]
    w_blocks = [w["block_key"] for w in word_stream]

    # Quick token-overlap prefilter: only evaluate starts that share at least 1 word (or short phrase)
    t_set = set(t_words)
    for i in range(search_start, n_stream):
        # Quick lookahead check within window
        if nw >= 3:
            win_set = set(w_strs[i : min(n_stream, i + hi_len)])
            if not (t_set & win_set):
                continue
        blk_i = w_blocks[i]
        for length in range(lo_len, hi_len + 1):
            j = i + length - 1
            if j >= n_stream or w_blocks[j] != blk_i:
                break
            span_dur = word_stream[j]["e"] - word_stream[i]["s"]
            # Reject wildly impossible durations
            if span_dur > max(target_dur * 2.4, target_dur + 4.5) or span_dur < 0.12:
                continue
            cand = " ".join(w_strs[i : j + 1])
            sc = (0.65 * fuzz.ratio(target_norm, cand) + 0.35 * fuzz.token_sort_ratio(target_norm, cand)) / 100.0
            # Mild locality bonus preferring forward progression near min_word_idx
            dist_words = max(0, i - min_word_idx)
            loc_bonus = 0.04 * max(0.0, 1.0 - dist_words / 80.0)
            total = sc + loc_bonus
            if total > best_sc:
                best_sc = total
                best_i = i
                best_j = j

    return min(1.0, best_sc), best_i, best_j


def align_demo_disc(
    tts_disc_path: Path,
    tts_disc_num: int,
    psx_cache_path: Path,
    work_dir: Path,
    output_map_path: Path,
    *,
    profile_id: str = "psx-es-pal",
    preserve_manual_indices: dict[int, dict] | None = None,
) -> dict:
    """Align all voiced cutscenes in TTS `demo.dat` (Disc 1 or Disc 2) to PSX Spanish blocks."""
    psx_raw: dict[str, dict] = json.loads(psx_cache_path.read_text())
    psx_list = list(psx_raw.values())
    for p in psx_list:
        p["_norm"] = normalize_es(p.get("text_es", ""))

    with GcDisc(tts_disc_path) as gc:
        tdemo = TtsDemoArchive(gc.read_file("demo.dat"))

    map_entries = []
    qa_entries = []
    stats = {"total_voiced": len(tdemo.voiced_blocks), "replaced": 0, "kept_original": 0, "total_phrases": 0}

    for blk in tdemo.voiced_blocks:
        v_idx = int(blk.voiced_index)

        # Preserve any hand-verified entries (e.g. demo01a #20 and Liquid elevator #21)
        if preserve_manual_indices and v_idx in preserve_manual_indices:
            manual = dict(preserve_manual_indices[v_idx])
            map_entries.append(manual)
            stats["replaced"] += 1
            stats["total_phrases"] += len(manual.get("segments", []))
            qa_entries.append(
                {
                    "tts_voiced_index": v_idx,
                    "tts_block_index": blk.block_index,
                    "status": "replace_manual",
                    "phrases": len(manual.get("segments", [])),
                }
            )
            continue

        cues = tdemo.extract_subtitles(blk, 0x00050004)
        sentences = _group_subtitle_sentences(cues)
        if not sentences:
            # Music / SFX-only cutscene with zero spoken dialogue -> keep original TTS cleanly!
            map_entries.append(
                {
                    "tts_voiced_index": v_idx,
                    "tts_block_index": blk.block_index,
                    "tts_offset": f"0x{blk.offset:08x}",
                    "action": "keep_original",
                    "reason": "no_subtitles",
                }
            )
            stats["kept_original"] += 1
            continue

        # Special clean 1:1 case: Briefing tapes (voiced #0..#18 on BOTH Disc 1 & Disc 2) -> PSX D1 VOX #1..#19!
        if 0 <= v_idx <= 18:
            psx_key = f"vox:d1:{v_idx + 1}"
            p_blk = psx_raw.get(psx_key)
            if p_blk and p_blk.get("words"):
                word_stream = [
                    {**w, "block_key": psx_key, "psx_source": "vox", "psx_disc": 1, "psx_block": v_idx + 1}
                    for w in p_blk["words"]
                ]
                segs_out = []
                cur_w = 0
                for sent in sentences:
                    sc, wi, wj = _find_best_word_span(sent["norm"], sent["end_sec"] - sent["start_sec"], word_stream, cur_w)
                    if sc >= 0.56 and wi != -1:
                        segs_out.append(
                            {
                                "psx_source": "vox",
                                "psx_disc": 1,
                                "psx_block": v_idx + 1,
                                "psx_start_ms": max(0, int(round((word_stream[wi]["s"] - 0.08) * 1000))),
                                "psx_end_ms": int(round((word_stream[wj]["e"] + 0.12) * 1000)),
                                "tts_start_ms": max(0, int(round((sent["start_sec"] - 0.04) * 1000))),
                                "tts_end_ms": int(round((sent["end_sec"] + 0.08) * 1000)),
                                "score": round(sc, 3),
                            }
                        )
                        cur_w = wj + 1
                if segs_out:
                    map_entries.append(
                        {
                            "tts_voiced_index": v_idx,
                            "tts_block_index": blk.block_index,
                            "tts_offset": f"0x{blk.offset:08x}",
                            "action": "replace",
                            "mix_mode": "overlay",
                            "mid_duck_db": -26.0,
                            "side_duck_db": -10.0,
                            "confidence": round(sum(s["score"] for s in segs_out) / len(segs_out), 4),
                            "segments": [{k: v for k, v in s.items() if k != "score"} for s in segs_out],
                        }
                    )
                    stats["replaced"] += 1
                    stats["total_phrases"] += len(segs_out)
                    qa_entries.append(
                        {
                            "tts_voiced_index": v_idx,
                            "tts_block_index": blk.block_index,
                            "status": "replace_briefing",
                            "matched_phrases": f"{len(segs_out)}/{len(sentences)}",
                            "psx_sources": [psx_key],
                            "avg_score": round(sum(s["score"] for s in segs_out) / len(segs_out), 3),
                        }
                    )
                    continue

        # General cutscene matching: find top candidate PSX DEMO blocks matching this TTS cutscene's Spanish subtitles
        full_tts_norm = " ".join(s["norm"] for s in sentences)
        cand_scores = []
        for p in psx_list:
            if p["psx_source"] != "demo" or not p["_norm"]:
                continue
            # Score using sentence-level coverage + partial/token_set overlap
            tsr = fuzz.token_set_ratio(full_tts_norm, p["_norm"]) / 100.0
            # Also count how many TTS sentences hit strongly inside this PSX block
            sent_hits = sum(
                1 for s in sentences if len(s["norm"]) >= 8 and fuzz.partial_ratio(s["norm"], p["_norm"]) >= 72
            )
            hit_frac = sent_hits / max(1, len(sentences))
            # Mild preference for matching disc number
            disc_bonus = 0.06 if p["psx_disc"] == tts_disc_num else 0.0
            sc = 0.45 * tsr + 0.55 * hit_frac + disc_bonus
            if sc >= 0.35 or sent_hits >= 1:
                cand_scores.append((sc, sent_hits, p))

        cand_scores.sort(key=lambda x: (x[0], x[1]), reverse=True)
        # Keep top 4 candidate blocks ordered chronologically by (disc, block) so multi-part PSX scenes flow in order!
        top_psx = [p for _, _, p in cand_scores[:4]]
        top_psx.sort(key=lambda p: (p["psx_disc"], p["psx_block"]))

        word_stream = []
        for p in top_psx:
            for w in p.get("words", []):
                word_stream.append(
                    {
                        **w,
                        "block_key": p["key"],
                        "psx_source": p["psx_source"],
                        "psx_disc": p["psx_disc"],
                        "psx_block": p["psx_block"],
                    }
                )

        segs_out = []
        qa_phrases = []
        cur_w = 0
        for sent in sentences:
            dur = max(0.3, sent["end_sec"] - sent["start_sec"])
            sc, wi, wj = _find_best_word_span(sent["norm"], dur, word_stream, cur_w)
            # If forward search missed (e.g., scene order shifted across PSX blocks), try full candidate stream once
            if sc < 0.54 and cur_w > 0:
                sc2, wi2, wj2 = _find_best_word_span(sent["norm"], dur, word_stream, 0)
                if sc2 > sc + 0.08:
                    sc, wi, wj = sc2, wi2, wj2

            min_accept = 0.64 if len(sent["norm"].split()) >= 4 else 0.72
            if sc >= min_accept and wi != -1:
                w0 = word_stream[wi]
                w1 = word_stream[wj]
                segs_out.append(
                    {
                        "psx_source": w0["psx_source"],
                        "psx_disc": int(w0["psx_disc"]),
                        "psx_block": int(w0["psx_block"]),
                        "psx_start_ms": max(0, int(round((w0["s"] - 0.08) * 1000))),
                        "psx_end_ms": int(round((w1["e"] + 0.12) * 1000)),
                        "tts_start_ms": max(0, int(round((sent["start_sec"] - 0.04) * 1000))),
                        "tts_end_ms": int(round((sent["end_sec"] + 0.08) * 1000)),
                        "score": round(sc, 3),
                    }
                )
                qa_phrases.append(
                    {
                        "sc": round(sc, 3),
                        "tts": sent["text"][:80],
                        "psx": " ".join(x["w"] for x in word_stream[wi : wj + 1])[:80],
                        "src": w0["block_key"],
                    }
                )
                cur_w = wj + 1
            else:
                qa_phrases.append({"sc": round(sc, 3), "tts": sent["text"][:80], "psx": "(KEPT ORIGINAL)"})

        # Strict scene-level quality gate to prevent false positives on short/unmatched scenes
        avg_sc = (sum(s["score"] for s in segs_out) / len(segs_out)) if segs_out else 0.0
        matched_frac = len(segs_out) / max(1, len(sentences))
        min_scene_avg = 0.74 if len(sentences) <= 4 else 0.68
        if segs_out and avg_sc >= min_scene_avg and matched_frac >= 0.35:
            map_entries.append(
                {
                    "tts_voiced_index": v_idx,
                    "tts_block_index": blk.block_index,
                    "tts_offset": f"0x{blk.offset:08x}",
                    "action": "replace",
                    "mix_mode": "overlay",
                    "mid_duck_db": -22.0,
                    "side_duck_db": -6.0,
                    "confidence": round(avg_sc, 4),
                    "segments": [{k: v for k, v in s.items() if k != "score"} for s in segs_out],
                }
            )
            stats["replaced"] += 1
            stats["total_phrases"] += len(segs_out)
            qa_entries.append(
                {
                    "tts_voiced_index": v_idx,
                    "tts_block_index": blk.block_index,
                    "status": "replace",
                    "matched_phrases": f"{len(segs_out)}/{len(sentences)}",
                    "psx_sources": sorted({f"{s['psx_source']}:d{s['psx_disc']}:{s['psx_block']}" for s in segs_out}),
                    "avg_score": round(avg_sc, 3),
                    "sample_phrases": qa_phrases[:5],
                }
            )
        else:
            map_entries.append(
                {
                    "tts_voiced_index": v_idx,
                    "tts_block_index": blk.block_index,
                    "tts_offset": f"0x{blk.offset:08x}",
                    "action": "keep_original",
                    "confidence": 0.0,
                }
            )
            stats["kept_original"] += 1
            qa_entries.append(
                {
                    "tts_voiced_index": v_idx,
                    "tts_block_index": blk.block_index,
                    "status": "keep_original",
                    "matched_phrases": f"0/{len(sentences)}",
                    "sample_phrases": qa_phrases[:3],
                }
            )

    qa_path = work_dir / f"demo_d{tts_disc_num}_qa_report.json"
    qa_path.write_text(json.dumps({"stats": stats, "entries": qa_entries}, ensure_ascii=False, indent=1))

    clean_map = {
        "schema_version": 1,
        "profile": profile_id,
        "container": "demo.dat",
        "disc": tts_disc_num,
        "stage": "phase4-full-cutscenes",
        "stats": stats,
        "entries": map_entries,
    }
    output_map_path.write_text(json.dumps(clean_map, indent=2) + "\n", encoding="utf-8")
    return {"stats": stats, "qa_path": str(qa_path), "map_path": str(output_map_path)}
