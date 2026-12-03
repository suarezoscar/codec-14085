"""Generate copyright-free profiles/<lang>/vox_ai_map.json from shared/codec.dat GCL scripts."""

from __future__ import annotations

import json
from pathlib import Path

from mgs_tts_dub.discs.gc_rvz import GcDisc
from mgs_tts_dub.formats.tts_codec import (
    LANG_INDEX,
    CodecStringRef,
    decode_tts_text,
    extract_vox_script_refs,
    parse_codec_tables,
)
from mgs_tts_dub.formats.tts_vox import TtsVoxArchive


def _read_contiguous_strings(codec_dat: bytes, start_off: int, count: int) -> list[CodecStringRef]:
    refs: list[CodecStringRef] = []
    pos = start_off
    while len(refs) < count and pos < len(codec_dat):
        end = codec_dat.find(b"\x00", pos)
        if end < 0:
            break
        txt = decode_tts_text(codec_dat[pos:end])
        if txt:
            refs.append(CodecStringRef(offset=pos, length=end - pos, text=txt))
        pos = end + 1
    return refs


def _has_spoken_words(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


def generate_vox_ai_map(
    tts_d1_path: Path,
    vox_map_path: Path,
    ai_speakers_path: Path,
    output_map_path: Path,
    qa_report_path: Path | None = None,
    *,
    profile_id: str = "psx-es-pal",
    lang_code: str = "es",
    default_seed: int = 42,
) -> dict:
    """Build numeric-only vox_ai_map.json linking every missing VOX block turn to shared/codec.dat."""
    vox_map = json.loads(vox_map_path.read_text(encoding="utf-8"))
    speakers_cfg = json.loads(ai_speakers_path.read_text(encoding="utf-8"))
    known_speakers = set(speakers_cfg.get("speakers", {}).keys())
    lang_idx = LANG_INDEX[lang_code]

    missing_entries = [e for e in vox_map.get("entries", []) if e.get("action") != "replace"]

    with GcDisc(tts_d1_path) as gc:
        cdat = gc.read_file("shared/codec.dat")
        vox = TtsVoxArchive(gc.read_file("shared/vox.dat"))

    tables = parse_codec_tables(cdat)
    tstarts = [t.table_start for t in tables]

    # Manual numeric codec.dat ranges for the Disc-2 ending calls (#100..#106) and #170 cue 1
    # whose GCL opcodes sit outside the standard 0a <sec_le> table in Spanish (lang_code == 'es').
    es_ending_strings: dict[int, list[CodecStringRef]] = {}
    if lang_code == "es":
        seq = _read_contiguous_strings(cdat, 0xBBE5A3, 64)
        es_ending_strings[100] = seq[0:2]      # 2 cues
        es_ending_strings[102] = seq[2:14]     # 12 cues
        es_ending_strings[103] = seq[14:16]    # 2 cues
        # VOX #104 has 12 cues: "Coronel." + "No soy coronel." + seq[16:26]
        es_ending_strings[104] = [seq[62], seq[4]] + seq[16:26]
        es_ending_strings[105] = seq[26:27]    # 1 cue
        es_ending_strings[106] = seq[27:54]    # 27 cues
        es_ending_strings[101] = seq[54:64]    # 10 cues

    entries: list[dict] = []
    qa_entries: list[dict] = []
    total_turns = 0
    skipped_unmapped: list[int] = []

    for e in missing_entries:
        v_idx = int(e["tts_voiced_index"])
        blk = vox.voiced_blocks[v_idx]
        cues = vox.extract_cues(blk, 0x00050006)
        if not cues or all(c.speaker_id == 0 for c in cues):
            continue

        if v_idx in es_ending_strings:
            refs = es_ending_strings[v_idx]
        else:
            refs = extract_vox_script_refs(cdat, blk.offset // 0x800, tables, tstarts, lang_index=lang_idx)

        # Special case in GGSEA4 Spanish: VOX #170 (Dock Stick-C) omitted cue 1 in that table;
        # reuse the identical official retail Spanish elevator-alert line from VOX #142 (@0x0F2F2D).
        if lang_code == "es" and v_idx == 170 and len(refs) == 1 and len(cues) == 2:
            # Slice after "¿Le están persiguiendo, Snake? " -> "Cuando esté en Modo Evasión o Alerta, los ascensores no funcionarán."
            base_off = 0x0F2F2D + 32
            end_off = cdat.find(b"\x00", base_off)
            refs = refs + [CodecStringRef(base_off, end_off - base_off, decode_tts_text(cdat[base_off:end_off]))]

        if not refs:
            skipped_unmapped.append(v_idx)
            continue

        turns: list[dict] = []
        qa_turns: list[dict] = []
        n_pair = min(len(cues), len(refs))
        for ci in range(n_pair):
            cue = cues[ci]
            ref = refs[ci]
            sp_hex = f"0x{cue.speaker_id:06x}"
            if sp_hex not in known_speakers:
                continue
            if not _has_spoken_words(ref.text):
                # Pure ellipsis / pause cue (e.g. ".........." or "???") -> silence, do not synthesize
                turns.append(
                    {
                        "cue_index": ci,
                        "speaker_id": sp_hex,
                        "start_tick": int(cue.start_tick),
                        "end_tick": int(cue.end_tick),
                        "action": "silence",
                    }
                )
                continue
            # Guard against GC engine' 2004 Spanish localization placeholder typo on 5 tutorial cues
            if lang_code == "es" and ref.text.strip().lower() == "voy a salir vivo de aquí.":
                turns.append(
                    {
                        "cue_index": ci,
                        "speaker_id": sp_hex,
                        "start_tick": int(cue.start_tick),
                        "end_tick": int(cue.end_tick),
                        "action": "keep_original",
                    }
                )
                continue
            turns.append(
                {
                    "cue_index": ci,
                    "speaker_id": sp_hex,
                    "start_tick": int(cue.start_tick),
                    "end_tick": int(cue.end_tick),
                    "action": "synthesize",
                    "codec_refs": [{"offset": int(ref.offset), "length": int(ref.length)}],
                    "seed": int(default_seed),
                }
            )
            qa_turns.append(
                {
                    "cue_index": ci,
                    "speaker_id": sp_hex,
                    "dur_sec": round((cue.end_tick - cue.start_tick) / 300.0, 2),
                    "offset": hex(ref.offset),
                    "text": ref.text,
                }
            )
            total_turns += 1

        if any(t["action"] == "synthesize" for t in turns):
            entries.append(
                {
                    "tts_voiced_index": v_idx,
                    "tts_offset": f"0x{blk.offset:08x}",
                    "turns": turns,
                }
            )
            qa_entries.append({"tts_voiced_index": v_idx, "n_cues": len(cues), "turns": qa_turns})

    out_doc = {
        "schema_version": 1,
        "profile_id": profile_id,
        "language": speakers_cfg.get("language", "Spanish"),
        "lang_code": lang_code,
        "default_model": speakers_cfg.get("default_model", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"),
        "low_vram_model": speakers_cfg.get("low_vram_model", "Qwen/Qwen3-TTS-12Hz-0.6B-Base"),
        "entries": entries,
    }
    output_map_path.parent.mkdir(parents=True, exist_ok=True)
    output_map_path.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")

    if qa_report_path is not None:
        qa_report_path.parent.mkdir(parents=True, exist_ok=True)
        qa_report_path.write_text(
            json.dumps(
                {
                    "mapped_blocks": len(entries),
                    "synthesized_turns": total_turns,
                    "skipped_unmapped": skipped_unmapped,
                    "entries": qa_entries,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    return {
        "mapped_blocks": len(entries),
        "synthesized_turns": total_turns,
        "skipped_unmapped": skipped_unmapped,
    }
