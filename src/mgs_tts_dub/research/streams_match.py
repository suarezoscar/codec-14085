"""GPU transcriber and matcher for GGSEA4 in-game voices (`shared/audio/stream/*`).

Matches the 1,147 standalone mono GameCube `.dsp` streams (guards, bosses, combat callouts)
against:
  1. PSX `MGS/STAGE.DIR` `sw` sound wave banks (iconic guard barks like footprints, box, alert).
  2. PSX `MGS/VOX.DAT` short clips (<= 15 s) already cached during Phase 2 (bosses, Meryl, Johnny).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from rapidfuzz import fuzz
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from mgs_tts_dub.audio.pipeline import resample_hq
from mgs_tts_dub.discs.gc_rvz import GcDisc
from mgs_tts_dub.discs.psx_bin import PsxDisc
from mgs_tts_dub.formats.gc_dsp import decode_gc_dsp
from mgs_tts_dub.formats.psx_stage import PsxStageArchive
from mgs_tts_dub.research.matcher import normalize_text, score_pair
from mgs_tts_dub.research.transcribe import _load_whisper

console = Console()

_HALLUCINATIONS = {
    "subscribe",
    "thanks for watching",
    "thank you for watching",
    "music",
    "suscribete",
    "musica",
    "you",
    "bye",
    "bye bye",
}


def _clean_whisper(text: str) -> str:
    s = text.strip()
    if s.lower().strip("¡!¿?., ") in _HALLUCINATIONS:
        return ""
    return s


def build_streams_cache(
    psx_d1: Path,
    tts_d1: Path,
    work_dir: Path,
    *,
    model_size: str = "small",
    source_language: str = "es",
) -> tuple[Path, Path]:
    """Transcribe all mono `.dsp` files in TTS `shared/audio/stream/` and PSX `STAGE.DIR` `sw` banks."""
    work_dir.mkdir(parents=True, exist_ok=True)
    tts_cache_p = work_dir / f"tts_streams_{model_size}.json"
    psx_cache_p = work_dir / f"psx_stage_sw_{source_language}_{model_size}.json"

    tts_cache: dict[str, dict] = json.loads(tts_cache_p.read_text()) if tts_cache_p.exists() else {}
    psx_cache: dict[str, dict] = json.loads(psx_cache_p.read_text()) if psx_cache_p.exists() else {}
    model = None

    # 1. TTS shared/audio/stream/* mono DSP files
    with GcDisc(tts_d1) as gc:
        mono_entries = [
            e for e in gc.list_files() if e.path.startswith("shared/audio/stream/") and e.path[-1].isdigit()
        ]
        missing_tts = [e for e in mono_entries if e.path not in tts_cache]
        if missing_tts:
            model = _load_whisper(model_size)
            t0 = time.time()
            with Progress(
                TextColumn("[bold cyan]TTS Streams"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                console=console,
            ) as prog:
                tid = prog.add_task("tts_s", total=len(missing_tts))
                for idx, e in enumerate(missing_tts, 1):
                    raw = gc.read(e.offset, e.size)
                    pcm, sr = decode_gc_dsp(raw)
                    dur = len(pcm) / float(sr)
                    txt = ""
                    if dur >= 0.35 and float(abs(pcm).max()) >= 0.01:
                        segs, _ = model.transcribe(
                            resample_hq(pcm, sr, 16000),
                            language="en",
                            task="transcribe",
                            beam_size=1,
                            vad_filter=False,
                            condition_on_previous_text=False,
                        )
                        txt = _clean_whisper(" ".join(s.text.strip() for s in segs))
                    tts_cache[e.path] = {
                        "path": e.path,
                        "size": e.size,
                        "sample_rate": sr,
                        "duration_sec": round(dur, 3),
                        "text_en": txt,
                    }
                    if idx % 100 == 0:
                        tts_cache_p.write_text(json.dumps(tts_cache, ensure_ascii=False, indent=1))
                    prog.advance(tid)
            tts_cache_p.write_text(json.dumps(tts_cache, ensure_ascii=False, indent=1))
            console.print(f"[green]Cached {len(tts_cache)} TTS stream DSPs in {time.time()-t0:.1f}s[/green]")
        else:
            console.print(f"[dim]Reusing cached TTS stream transcripts ({len(tts_cache)})[/dim]")

    # 2. PSX STAGE.DIR unique `sw` bank samples (transcribe ES + translate EN)
    with PsxDisc(psx_d1) as psx:
        st_arch = PsxStageArchive(psx.read_file("MGS/STAGE.DIR"), disc_num=1)
        missing_psx = [s for s in st_arch.samples if s.content_hash not in psx_cache]
        if missing_psx:
            if model is None:
                model = _load_whisper(model_size)
            t0 = time.time()
            with Progress(
                TextColumn("[bold magenta]PSX STAGE sw"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                console=console,
            ) as prog:
                tid = prog.add_task("psx_s", total=len(missing_psx))
                for idx, samp in enumerate(missing_psx, 1):
                    pcm, sr = st_arch.decode_pcm(samp)
                    dur = len(pcm) / float(sr)
                    a16 = resample_hq(pcm, sr, 16000)
                    segs_es, _ = model.transcribe(
                        a16, language=source_language, task="transcribe", beam_size=1, vad_filter=False, condition_on_previous_text=False
                    )
                    txt_es = _clean_whisper(" ".join(s.text.strip() for s in segs_es))
                    txt_en = ""
                    if txt_es:
                        segs_en, _ = model.transcribe(
                            a16, language=source_language, task="translate", beam_size=1, vad_filter=False, condition_on_previous_text=False
                        )
                        txt_en = _clean_whisper(" ".join(s.text.strip() for s in segs_en))
                    psx_cache[samp.content_hash] = {
                        "hash": samp.content_hash,
                        "psx_source": "stage",
                        "psx_disc": 1,
                        "stage_name": samp.stage_name,
                        "bank_id": samp.bank_id,
                        "sample_index": samp.sample_index,
                        "sample_rate": sr,
                        "duration_sec": round(dur, 3),
                        "text_es": txt_es,
                        "text_en": txt_en,
                    }
                    if idx % 50 == 0:
                        psx_cache_p.write_text(json.dumps(psx_cache, ensure_ascii=False, indent=1))
                    prog.advance(tid)
            psx_cache_p.write_text(json.dumps(psx_cache, ensure_ascii=False, indent=1))
            console.print(f"[green]Cached {len(psx_cache)} PSX STAGE sw samples in {time.time()-t0:.1f}s[/green]")
        else:
            console.print(f"[dim]Reusing cached PSX STAGE sw transcripts ({len(psx_cache)})[/dim]")

    return tts_cache_p, psx_cache_p


# Direct iconic PSX Spain guard bank (0xad5e) phrase rules where Whisper EN translation diverges
_GUARD_BARK_RULES: list[tuple[tuple[str, ...], str, int]] = [
    (("footprint", "footprints"), "0xad5e", 19),                                   # ¿De quién son estas huellas?
    (("just a box", "that box", "cardboard box", "a box"), "0xad5e", 21),         # ¡Es sólo una caja!
    (("return to your post", "back to your post", "return to post", "resume patrol"), "0xad5e", 10),  # ¡Vuelvan a sus puestos!
    (("there he is", "found him", "spotted him"), "0xad5e", 4),                   # ¡Ahí está!
    (("whose footprints",), "0xad5e", 19),
    (("what was that", "what s that noise", "what was that sound"), "0xad5e", 14),  # ¿Qué ha sido eso?
]


def match_all_streams(
    tts_cache_p: Path,
    psx_stage_cache_p: Path,
    psx_vox_cache_p: Path | None,
    work_dir: Path,
    output_map_path: Path,
    *,
    profile_id: str = "psx-es-pal",
    min_score: float = 0.75,
) -> dict:
    """Match spoken TTS `shared/audio/stream/*` files against PSX STAGE `sw` + short PSX VOX clips."""
    tts_items = sorted(json.loads(tts_cache_p.read_text()).values(), key=lambda x: x["path"])
    psx_pool: list[dict] = []

    for s in json.loads(psx_stage_cache_p.read_text()).values():
        norm = normalize_text(s.get("text_en", ""))
        if len(norm.split()) >= 2:
            psx_pool.append({**s, "_norm": norm})

    if psx_vox_cache_p is not None and psx_vox_cache_p.exists():
        for v in json.loads(psx_vox_cache_p.read_text()).values():
            if float(v.get("duration_sec", 99.0)) <= 16.0:
                norm = normalize_text(v.get("text_en", ""))
                if len(norm.split()) >= 2:
                    psx_pool.append(
                        {
                            "psx_source": "vox",
                            "psx_disc": int(v["psx_disc"]),
                            "psx_block": int(v["psx_block"]),
                            "duration_sec": float(v["duration_sec"]),
                            "text_en": v.get("text_en", ""),
                            "_norm": norm,
                        }
                    )

    entries = []
    qa_entries = []
    counts = {"total": len(tts_items), "replaced": 0, "by_source": {"stage": 0, "vox": 0}, "kept_original": 0}

    for t in tts_items:
        t_norm = normalize_text(t.get("text_en", ""))
        t_dur = float(t["duration_sec"])
        # Require at least 2 real words to avoid replacing grunts/screams/SFX with random words
        if len(t_norm.split()) < 2:
            counts["kept_original"] += 1
            continue

        # Check iconic guard-bark rules for guard bucket (3xxx)
        is_guard = t["path"].startswith("shared/audio/stream/3")
        if is_guard and t_dur <= 3.0:
            rule_hit = None
            for kws, b_id, s_idx in _GUARD_BARK_RULES:
                if any(kw in t_norm for kw in kws):
                    rule_hit = (b_id, s_idx)
                    break
            if rule_hit is not None:
                b_id, s_idx = rule_hit
                counts["replaced"] += 1
                counts["by_source"]["stage"] += 1
                seg = {"psx_source": "stage", "psx_disc": 1, "bank_id": b_id, "sample_index": s_idx}
                entries.append({"tts_path": t["path"], "action": "replace", "source": seg, "confidence": 0.98})
                qa_entries.append(
                    {
                        "tts_path": t["path"],
                        "tts_dur": t_dur,
                        "tts_text_en": t["text_en"],
                        "score": 0.98,
                        "source": seg,
                        "psx_text_es": f"[guard_rule {b_id}#{s_idx}]",
                    }
                )
                continue

        best = None
        best_sc = 0.0
        for p in psx_pool:
            p_dur = float(p["duration_sec"])
            if p_dur > max(t_dur * 2.2, t_dur + 3.0) or p_dur < t_dur * 0.35:
                continue
            comb, txt_s, dur_f = score_pair(t_norm, p["_norm"], t_dur, p_dur)
            # Also check strict token_sort_ratio so short partial overlaps don't falsely trigger
            tsr = fuzz.token_sort_ratio(t_norm, p["_norm"]) / 100.0
            final_sc = 0.7 * comb + 0.3 * tsr
            if final_sc > best_sc:
                best_sc = final_sc
                best = (final_sc, txt_s, dur_f, p)

        # Slightly stricter threshold on very short 2-word phrases
        thresh = max(min_score, 0.78) if len(t_norm.split()) <= 2 else min_score
        if best is not None and best_sc >= thresh:
            _, txt_s, dur_f, p = best
            src = p["psx_source"]
            counts["replaced"] += 1
            counts["by_source"][src] += 1
            seg = (
                {
                    "psx_source": "stage",
                    "psx_disc": int(p["psx_disc"]),
                    "bank_id": p["bank_id"],
                    "sample_index": int(p["sample_index"]),
                }
                if src == "stage"
                else {
                    "psx_source": "vox",
                    "psx_disc": int(p["psx_disc"]),
                    "psx_block": int(p["psx_block"]),
                }
            )
            entries.append(
                {
                    "tts_path": t["path"],
                    "action": "replace",
                    "source": seg,
                    "confidence": round(best_sc, 4),
                }
            )
            qa_entries.append(
                {
                    "tts_path": t["path"],
                    "tts_dur": t_dur,
                    "tts_text_en": t["text_en"],
                    "score": round(best_sc, 4),
                    "source": seg,
                    "psx_dur": p["duration_sec"],
                    "psx_text_en": p.get("text_en", ""),
                    "psx_text_es": p.get("text_es", ""),
                }
            )
        else:
            counts["kept_original"] += 1

    qa_path = work_dir / "streams_qa_report.json"
    qa_path.write_text(json.dumps({"counts": counts, "entries": qa_entries}, ensure_ascii=False, indent=1))

    clean_map = {
        "schema_version": 1,
        "profile": profile_id,
        "container": "shared/audio/stream/*",
        "stage": "phase5-ingame-voices",
        "stats": counts,
        "entries": entries,
    }
    output_map_path.write_text(json.dumps(clean_map, indent=2) + "\n", encoding="utf-8")
    return {"counts": counts, "qa_path": str(qa_path), "map_path": str(output_map_path)}
