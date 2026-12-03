"""CLI entrypoint for Codec 140.85 (`codec-14085`)."""

from __future__ import annotations

from pathlib import Path
import click
from rich.console import Console
from rich.table import Table

from mgs_tts_dub.builder.demo_builder import build_demo_dat
from mgs_tts_dub.builder.disc_packager import package_patched_iso
from mgs_tts_dub.builder.gecko_codes import ensure_spanish_codes_ini
from mgs_tts_dub.builder.movie_builder import build_movie_dat
from mgs_tts_dub.builder.streams_builder import build_streams
from mgs_tts_dub.builder.vox_builder import build_vox_dat
from mgs_tts_dub.discs.gc_rvz import GcDisc
from mgs_tts_dub.discs.psx_bin import PsxDisc
from mgs_tts_dub.paths import get_profiles_root

console = Console()


@click.group()
def main() -> None:
    """Codec 140.85 — Copyright-free classic PS1 -> GGSEA4 voice dub porter."""


@main.command()
def gui() -> None:
    """Launch the Codec 140.85 desktop graphical builder."""
    from mgs_tts_dub.gui import launch_gui

    launch_gui()


@main.command()
@click.option("--psx-d1", required=True, type=click.Path(exists=True, path_type=Path), help="PSX Disc 1 (.bin/.iso)")
@click.option("--psx-d2", type=click.Path(exists=True, path_type=Path), help="PSX Disc 2 (.bin/.iso)")
@click.option("--tts-d1", required=True, type=click.Path(exists=True, path_type=Path), help="GGSEA4 Disc 1 (.rvz/.iso)")
@click.option("--tts-d2", type=click.Path(exists=True, path_type=Path), help="GGSEA4 Disc 2 (.rvz/.iso)")
@click.option("--profile", default="psx-es-pal", show_default=True, help="Language profile under profiles/")
@click.option(
    "--output-mode",
    type=click.Choice(["mod", "disc"]),
    default="mod",
    show_default=True,
    help="mod -> GC PC recomp user/mods/ folder; disc -> patched Disc 1 & Disc 2 ISO images",
)
@click.option("--output-dir", required=True, type=click.Path(path_type=Path), help="Destination mod or patched discs dir")
@click.option("--work-dir", type=click.Path(path_type=Path), help="Scratch dir for intermediate containers in disc mode")
@click.option("--user-dir", type=click.Path(path_type=Path), help="GC PC recomp user/ dir to configure codes.ini")
@click.option(
    "--layers",
    default="vox,movie,demo,streams",
    show_default=True,
    help="Comma-separated layers to build (vox, movie, demo, streams)",
)
@click.option("--raw-audio", is_flag=True, help="Disable subtle PSX cleanup filter")
@click.option(
    "--on-missing",
    type=click.Choice(["keep", "mute", "ai-tts"]),
    default="keep",
    show_default=True,
    help="Fallback policy for TTS-exclusive lines without PSX equivalent (ai-tts requires `uv sync --extra ai-tts`)",
)
@click.option(
    "--ai-model",
    type=click.Choice(["auto", "qwen3-1.7b", "qwen3-0.6b"]),
    default="auto",
    show_default=True,
    help="Local Qwen3-TTS model size when `--on-missing ai-tts` is active",
)
@click.option(
    "--ai-cache-dir",
    type=click.Path(path_type=Path),
    help="Optional local cache dir for synthesized AI turns (avoids regenerating on rebuilds)",
)
def build(
    psx_d1: Path,
    psx_d2: Path | None,
    tts_d1: Path,
    tts_d2: Path | None,
    profile: str,
    output_mode: str,
    output_dir: Path,
    work_dir: Path | None,
    user_dir: Path | None,
    layers: str,
    raw_audio: bool,
    on_missing: str,
    ai_model: str,
    ai_cache_dir: Path | None,
) -> None:
    """Deterministically build dubbed assets from a copyright-free profile."""
    profile_dir = get_profiles_root() / profile
    selected = {x.strip().lower() for x in layers.split(",") if x.strip()}

    stage_dir = (work_dir or (output_dir / "_staging")) if output_mode == "disc" else output_dir
    stage_dir.mkdir(parents=True, exist_ok=True)

    if on_missing == "ai-tts":
        console.print(
            "[yellow]Aviso (--on-missing ai-tts):[/yellow] Modo experimental opcional de síntesis local "
            "para uso estrictamente privado sobre tus propios discos. No redistribuyas los archivos generados."
        )

    shared_replacements: dict[str, Path] = {}

    if "vox" in selected:
        vox_map = profile_dir / "vox_map.json"
        if not vox_map.exists():
            raise click.ClickException(f"Profile mapping not found: {vox_map}")
        out_vox = stage_dir / "shared" / "vox.dat"
        console.print(f"[bold]Building shared/vox.dat[/bold] using profile [cyan]{profile}[/cyan]...")
        stats = build_vox_dat(
            psx_d1_path=psx_d1,
            psx_d2_path=psx_d2,
            tts_d1_path=tts_d1,
            vox_map_path=vox_map,
            output_vox_path=out_vox,
            raw_audio=raw_audio,
            on_missing=on_missing,
            ai_speakers_path=profile_dir / "ai_speakers.json",
            vox_ai_map_path=profile_dir / "vox_ai_map.json",
            ai_model=ai_model,
            ai_cache_dir=ai_cache_dir or (stage_dir / "_ai_cache" if on_missing == "ai-tts" else None),
        )
        shared_replacements["shared/vox.dat"] = out_vox
        console.print(
            f"[green]OK[/green] {out_vox} ({out_vox.stat().st_size:,} B) — "
            f"replaced={stats.replaced}, ai_synthesized={stats.ai_synthesized}, "
            f"kept_original={stats.kept_original}, muted={stats.muted} / {stats.total_voiced}"
        )

    if "movie" in selected:
        movie_map = profile_dir / "movie_map.json"
        if movie_map.exists():
            out_movie = stage_dir / "shared" / "movie.dat"
            console.print(f"[bold]Building shared/movie.dat[/bold] using profile [cyan]{profile}[/cyan]...")
            mstats = build_movie_dat(
                psx_d1_path=psx_d1,
                psx_d2_path=psx_d2,
                tts_d1_path=tts_d1,
                movie_map_path=movie_map,
                output_movie_path=out_movie,
                raw_audio=raw_audio,
            )
            shared_replacements["shared/movie.dat"] = out_movie
            console.print(
                f"[green]OK[/green] {out_movie} ({out_movie.stat().st_size:,} B) — "
                f"replaced={mstats.replaced}, kept_original={mstats.kept_original} / {mstats.total_voiced}"
            )

    if "streams" in selected:
        streams_map = profile_dir / "streams_map.json"
        if streams_map.exists():
            console.print(f"[bold]Building shared/audio/stream/* (.dsp)[/bold] using profile [cyan]{profile}[/cyan]...")
            sstats, stream_files = build_streams(
                psx_d1_path=psx_d1,
                psx_d2_path=psx_d2,
                tts_d1_path=tts_d1,
                streams_map_path=streams_map,
                output_root=stage_dir,
                raw_audio=raw_audio,
            )
            shared_replacements.update(stream_files)
            console.print(f"[green]OK[/green] built {sstats.replaced} in-game .dsp voice files")

    d1_demo_path: Path | None = None
    d2_demo_path: Path | None = None
    if "demo" in selected:
        d1_map = profile_dir / "demo_d1_map.json"
        if d1_map.exists():
            d1_demo_path = stage_dir / ("demo_d1.dat" if output_mode == "disc" else "demo.dat")
            console.print(f"[bold]Building demo.dat (Disc 1)[/bold] using profile [cyan]{profile}[/cyan]...")
            dstats = build_demo_dat(
                psx_d1_path=psx_d1,
                psx_d2_path=psx_d2,
                tts_disc_path=tts_d1,
                demo_map_path=d1_map,
                output_demo_path=d1_demo_path,
                raw_audio=raw_audio,
            )
            console.print(
                f"[green]OK[/green] {d1_demo_path} ({d1_demo_path.stat().st_size:,} B) — "
                f"replaced={dstats.replaced}, kept_original={dstats.kept_original} / {dstats.total_voiced}"
            )

        d2_map = profile_dir / "demo_d2_map.json"
        if output_mode == "disc" and tts_d2 is not None and d2_map.exists():
            d2_demo_path = stage_dir / "demo_d2.dat"
            console.print(f"[bold]Building demo.dat (Disc 2)[/bold] using profile [cyan]{profile}[/cyan]...")
            d2stats = build_demo_dat(
                psx_d1_path=psx_d1,
                psx_d2_path=psx_d2,
                tts_disc_path=tts_d2,
                demo_map_path=d2_map,
                output_demo_path=d2_demo_path,
                raw_audio=raw_audio,
            )
            console.print(
                f"[green]OK[/green] {d2_demo_path} ({d2_demo_path.stat().st_size:,} B) — "
                f"replaced={d2stats.replaced}, kept_original={d2stats.kept_original} / {d2stats.total_voiced}"
            )

    if output_mode == "disc":
        output_dir.mkdir(parents=True, exist_ok=True)
        d1_repl = dict(shared_replacements)
        if d1_demo_path is not None:
            d1_repl["demo.dat"] = d1_demo_path
        iso_d1 = output_dir / f"GGSEA4 ({profile}) (Disc 1).iso"
        package_patched_iso(tts_d1, iso_d1, d1_repl)
        console.print(f"[bold green]OK Patched Disc 1 ISO:[/bold green] {iso_d1} ({iso_d1.stat().st_size:,} B)")

        if tts_d2 is not None:
            d2_repl = dict(shared_replacements)
            if d2_demo_path is not None:
                d2_repl["demo.dat"] = d2_demo_path
            iso_d2 = output_dir / f"GGSEA4 ({profile}) (Disc 2).iso"
            package_patched_iso(tts_d2, iso_d2, d2_repl)
            console.print(f"[bold green]OK Patched Disc 2 ISO:[/bold green] {iso_d2} ({iso_d2.stat().st_size:,} B)")

    if user_dir is not None:
        changed = ensure_spanish_codes_ini(user_dir / "codes.ini")
        status = "updated" if changed else "already enabled"
        console.print(f"[green]OK[/green] Spanish Gecko code in {user_dir / 'codes.ini'} ({status})")


@main.command()
@click.option("--psx-d1", type=click.Path(exists=True, path_type=Path), help="PSX Disc 1 (.bin/.iso)")
@click.option("--psx-d2", type=click.Path(exists=True, path_type=Path), help="PSX Disc 2 (.bin/.iso)")
@click.option("--tts-d1", type=click.Path(exists=True, path_type=Path), help="GGSEA4 Disc 1 (.rvz/.iso)")
@click.option("--tts-d2", type=click.Path(exists=True, path_type=Path), help="GGSEA4 Disc 2 (.rvz/.iso)")
def inspect(
    psx_d1: Path | None,
    psx_d2: Path | None,
    tts_d1: Path | None,
    tts_d2: Path | None,
) -> None:
    """Inspect and verify PSX and GGSEA4 disc images."""
    for label, path in [("PSX Disc 1", psx_d1), ("PSX Disc 2", psx_d2)]:
        if path is None:
            continue
        with PsxDisc(path) as disc:
            table = Table(title=f"{label}: {disc.product_id or '?'} ({disc.volume_id}) — {path.name}")
            table.add_column("Path")
            table.add_column("LBA", justify="right")
            table.add_column("Size", justify="right")
            for entry in disc.list_files():
                table.add_row(entry.path, str(entry.lba), f"{entry.size:,}")
            console.print(table)

    key_names = {"shared/vox.dat", "shared/movie.dat", "shared/codec.dat", "demo.dat", "stage.dat", "shared/mgso.rel"}
    for label, path in [("TTS Disc 1", tts_d1), ("TTS Disc 2", tts_d2)]:
        if path is None:
            continue
        with GcDisc(path) as disc:
            table = Table(
                title=f"{label}: {disc.game_id} rev {disc.revision} (Disc {disc.disc_number}) — {disc.title}"
            )
            table.add_column("Path")
            table.add_column("Offset", justify="right")
            table.add_column("Size", justify="right")
            files = disc.list_files()
            for entry in files:
                if entry.path.lower() in key_names:
                    table.add_row(entry.path, f"0x{entry.offset:08X}", f"{entry.size:,}")
            table.add_row(f"[dim](total files: {len(files)})[/dim]", "", "")
            console.print(table)


@main.command("research-vox")
@click.option("--psx-d1", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--psx-d2", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--tts-d1", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--work-dir", required=True, type=click.Path(path_type=Path), help="External scratch dir outside git repo")
@click.option("--profile", default="psx-es-pal", show_default=True)
@click.option("--model", "model_size", default="small", show_default=True, help="Whisper model size")
@click.option("--source-lang", default="es", show_default=True)
@click.option("--threshold", default=0.62, show_default=True, type=float)
def research_vox(
    psx_d1: Path,
    psx_d2: Path,
    tts_d1: Path,
    work_dir: Path,
    profile: str,
    model_size: str,
    source_lang: str,
    threshold: float,
) -> None:
    """[Author Mode] Transcribe & auto-match all shared/vox.dat blocks against PSX Disc 1 & 2."""
    from mgs_tts_dub.research.matcher import match_all_vox
    from mgs_tts_dub.research.transcribe import build_research_cache

    repo_root = Path(__file__).resolve().parents[2]
    map_path = repo_root / "profiles" / profile / "vox_map.json"
    tts_cache, psx_cache = build_research_cache(
        psx_d1=psx_d1,
        psx_d2=psx_d2,
        tts_d1=tts_d1,
        work_dir=work_dir,
        model_size=model_size,
        source_language=source_lang,
    )
    res = match_all_vox(
        tts_cache_path=tts_cache,
        psx_cache_path=psx_cache,
        work_dir=work_dir,
        profile_vox_map_path=map_path,
        profile_id=profile,
        accept_threshold=threshold,
    )
    console.print(f"[bold green]Matching complete:[/bold green] {res['summary']}")
    console.print(f"  QA report (local only): {res['qa_path']}")
    console.print(f"  Copyright-free profile: {res['map_path']}")


@main.command("research-demo")
@click.option("--psx-d1", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--psx-d2", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--tts-d1", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--tts-d2", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--work-dir", required=True, type=click.Path(path_type=Path))
@click.option("--profile", default="psx-es-pal", show_default=True)
@click.option("--model", "model_size", default="small", show_default=True)
@click.option("--source-lang", default="es", show_default=True)
def research_demo(
    psx_d1: Path,
    psx_d2: Path,
    tts_d1: Path,
    tts_d2: Path,
    work_dir: Path,
    profile: str,
    model_size: str,
    source_lang: str,
) -> None:
    """[Author Mode] Transcribe PSX DEMO.DAT (D1+D2) and align all 179 TTS cutscenes phrase-by-phrase."""
    import json
    from mgs_tts_dub.research.demo_align import align_demo_disc, build_psx_demo_cache

    repo_root = Path(__file__).resolve().parents[2]
    profile_dir = repo_root / "profiles" / profile
    psx_cache = build_psx_demo_cache(
        psx_d1=psx_d1,
        psx_d2=psx_d2,
        work_dir=work_dir,
        model_size=model_size,
        source_language=source_lang,
    )

    # Preserve hand-verified PoC entries (#20 intro & #21 Liquid elevator) on Disc 1
    manual_d1: dict[int, dict] = {}
    d1_map = profile_dir / "demo_d1_map.json"
    if d1_map.exists():
        existing = json.loads(d1_map.read_text(encoding="utf-8"))
        for e in existing.get("entries", []):
            if e.get("tts_voiced_index") in (20, 21) and e.get("action") == "replace":
                manual_d1[int(e["tts_voiced_index"])] = e

    for dnum, tts_path, manual in [(1, tts_d1, manual_d1), (2, tts_d2, None)]:
        out_map = profile_dir / f"demo_d{dnum}_map.json"
        res = align_demo_disc(
            tts_disc_path=tts_path,
            tts_disc_num=dnum,
            psx_cache_path=psx_cache,
            work_dir=work_dir,
            output_map_path=out_map,
            profile_id=profile,
            preserve_manual_indices=manual,
        )
        console.print(f"[bold green]Disc {dnum} demo alignment complete:[/bold green] {res['stats']}")
        console.print(f"  QA report: {res['qa_path']}")
        console.print(f"  Profile map: {res['map_path']}")


@main.command("research-streams")
@click.option("--psx-d1", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--tts-d1", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--work-dir", required=True, type=click.Path(path_type=Path))
@click.option("--vox-cache", type=click.Path(exists=True, path_type=Path), help="Existing PSX VOX transcript cache")
@click.option("--profile", default="psx-es-pal", show_default=True)
@click.option("--model", "model_size", default="small", show_default=True)
@click.option("--source-lang", default="es", show_default=True)
def research_streams(
    psx_d1: Path,
    tts_d1: Path,
    work_dir: Path,
    vox_cache: Path | None,
    profile: str,
    model_size: str,
    source_lang: str,
) -> None:
    """[Author Mode] Transcribe & match GGSEA4 in-game DSP voices against PSX STAGE.DIR & VOX.DAT."""
    from mgs_tts_dub.research.streams_match import build_streams_cache, match_all_streams

    repo_root = Path(__file__).resolve().parents[2]
    out_map = repo_root / "profiles" / profile / "streams_map.json"
    tts_c, psx_c = build_streams_cache(
        psx_d1=psx_d1,
        tts_d1=tts_d1,
        work_dir=work_dir,
        model_size=model_size,
        source_language=source_lang,
    )
    res = match_all_streams(
        tts_cache_p=tts_c,
        psx_stage_cache_p=psx_c,
        psx_vox_cache_p=vox_cache,
        work_dir=work_dir,
        output_map_path=out_map,
        profile_id=profile,
    )
    console.print(f"[bold green]In-game streams matching complete:[/bold green] {res['counts']}")
    console.print(f"  QA report: {res['qa_path']}")
    console.print(f"  Profile map: {res['map_path']}")


@main.command("audit-repo")
def audit_repo() -> None:
    """Verify the repository contains zero copyrighted media, disc images, or script dumps."""
    repo_root = Path(__file__).resolve().parents[2]
    forbidden_exts = {
        ".bin", ".cue", ".iso", ".gcm", ".gcz", ".rvz", ".wia",
        ".dat", ".dir", ".str", ".rel", ".dol",
        ".wav", ".flac", ".ogg", ".mp3", ".dsp", ".vag", ".xa", ".xdelta",
    }
    violations: list[Path] = []
    for p in repo_root.rglob("*"):
        if ".git" in p.parts or ".venv" in p.parts or "work" in p.parts:
            continue
        if p.is_file() and p.suffix.lower() in forbidden_exts:
            violations.append(p)
    if violations:
        for v in violations:
            console.print(f"[red]FORBIDDEN FILE:[/red] {v}")
        raise click.ClickException(f"Found {len(violations)} forbidden files in repository!")
    console.print("[green]PASS[/green] Repository audit clean: 0 copyrighted binary/media files detected.")


if __name__ == "__main__":
    main()
