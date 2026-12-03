"""Deterministic builder for GGSEA4 in-game voices (`shared/audio/stream/*` .dsp files)."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from mgs_tts_dub.audio.pipeline import AudioProcessConfig, process_voice_pcm
from mgs_tts_dub.discs.gc_rvz import GcDisc
from mgs_tts_dub.discs.psx_bin import PsxDisc
from mgs_tts_dub.formats.gc_dsp import decode_gc_dsp, encode_gc_dsp_to_budget
from mgs_tts_dub.formats.psx_stage import PsxStageArchive
from mgs_tts_dub.formats.psx_vox import PsxVoxArchive

console = Console()


@dataclass(frozen=True)
class StreamsBuildStats:
    replaced: int
    total_mapped: int


def build_streams(
    psx_d1_path: Path,
    psx_d2_path: Path | None,
    tts_d1_path: Path,
    streams_map_path: Path,
    output_root: Path,
    *,
    raw_audio: bool = False,
) -> tuple[StreamsBuildStats, dict[str, Path]]:
    """Build replacement `.dsp` files under `output_root/shared/audio/stream/...`.

    Returns `(stats, {disc_fst_path: local_file_path})` ready for `disc_packager` or `user/mods/`.
    """
    mapping = json.loads(streams_map_path.read_text(encoding="utf-8"))
    entries = [e for e in mapping.get("entries", []) if e.get("action") == "replace" and e.get("source")]
    if not entries:
        return StreamsBuildStats(replaced=0, total_mapped=0), {}

    psx_vox: dict[int, PsxVoxArchive] = {}
    psx_stage: dict[int, PsxStageArchive] = {}
    with PsxDisc(psx_d1_path) as d1:
        psx_vox[1] = PsxVoxArchive(d1.read_file("MGS/VOX.DAT"))
        psx_stage[1] = PsxStageArchive(d1.read_file("MGS/STAGE.DIR"), disc_num=1)
    if psx_d2_path is not None:
        with PsxDisc(psx_d2_path) as d2:
            psx_vox[2] = PsxVoxArchive(d2.read_file("MGS/VOX.DAT"))
            psx_stage[2] = PsxStageArchive(d2.read_file("MGS/STAGE.DIR"), disc_num=2)

    # Read original TTS DSP files once to measure target loudness, sample rate, and exact FST size
    tts_orig: dict[str, bytes] = {}
    with GcDisc(tts_d1_path) as gc:
        for e in entries:
            p = e["tts_path"]
            tts_orig[p] = gc.read_file(p)

    def _build_one(entry: dict) -> tuple[str, Path]:
        tts_path = entry["tts_path"]
        orig_raw = tts_orig[tts_path]
        ref_pcm, ref_sr = decode_gc_dsp(orig_raw)
        src = entry["source"]
        if src["psx_source"] == "stage":
            arch = psx_stage[int(src["psx_disc"])]
            samp = arch.get_sample(src["bank_id"], int(src["sample_index"]))
            psx_pcm, psx_sr = arch.decode_pcm(samp)
        else:
            arch_v = psx_vox[int(src["psx_disc"])]
            psx_pcm, psx_sr = arch_v.decode_pcm(int(src["psx_block"]))

        cfg = AudioProcessConfig(
            target_sample_rate=ref_sr,
            raw_audio=raw_audio,
            match_loudness=True,
            gain_db=float(entry.get("gain_db", 0.0)),
            time_stretch=float(entry.get("stretch", 1.0)),
        )
        proc = process_voice_pcm(psx_pcm, psx_sr, ref_pcm, cfg)
        dsp_bytes = encode_gc_dsp_to_budget(proc, ref_sr, len(orig_raw), preferred_sr=ref_sr)

        out_path = output_root / tts_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(dsp_bytes)
        return tts_path, out_path

    built_files: dict[str, Path] = {}
    max_workers = min(8, max(1, os.cpu_count() or 4))
    with Progress(
        TextColumn("[bold green]Encoding DSP"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as prog:
        tid = prog.add_task("dsp", total=len(entries))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_build_one, e) for e in entries]
            for fut in as_completed(futs):
                tts_path, out_path = fut.result()
                built_files[tts_path] = out_path
                prog.advance(tid)

    return StreamsBuildStats(replaced=len(built_files), total_mapped=len(entries)), built_files
