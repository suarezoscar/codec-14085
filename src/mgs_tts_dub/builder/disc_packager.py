"""In-place GameCube ISO disc packager (--output-mode disc) for GC PC recomp & Dolphin.

Because `tts_vox.py`, `tts_movie.py`, and `tts_demo.py` preserve the exact byte length
of every container (`shared/vox.dat`, `shared/movie.dat`, `demo.dat`), this packager
converts a user's RVZ/ISO disc image 1:1 into a patched `.iso` and overwrites only the
replaced file ranges at their original FST offsets—leaving `main.dol`, `shared/mgso.rel`,
and the entire FST 100% intact.
"""

from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from mgs_tts_dub.discs.gc_rvz import GcDisc

console = Console()
COPY_CHUNK = 4 * 1024 * 1024  # 4 MiB streaming chunks


def package_patched_iso(
    src_disc_path: Path,
    output_iso_path: Path,
    file_replacements: dict[str, Path],
) -> None:
    """Create a patched 1:1 GameCube ISO from src_disc_path (.rvz/.iso) with in-place file overrides.

    `file_replacements` maps disc FST path (e.g. `"demo.dat"`, `"shared/vox.dat"`) to a
    local replacement file of the exact same byte size.
    """
    output_iso_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_iso = output_iso_path.with_suffix(output_iso_path.suffix + ".tmp")

    with GcDisc(src_disc_path) as disc:
        # Validate every replacement exists and matches exact FST file size before writing 1.36 GiB
        patch_ranges: list[tuple[int, int, str, Path]] = []
        for fpath, local_path in file_replacements.items():
            entry = disc.get_entry(fpath)
            actual_sz = local_path.stat().st_size
            if actual_sz != entry.size:
                raise ValueError(
                    f"Size mismatch for {fpath}: expected {entry.size:,} B on disc, got {actual_sz:,} B ({local_path})"
                )
            patch_ranges.append((entry.offset, entry.size, entry.path, local_path))

        total_size = disc.disc_size
        with Progress(
            TextColumn(f"[bold cyan]ISO Disc {disc.disc_number}"),
            BarColumn(),
            DownloadColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as prog:
            tid = prog.add_task("iso", total=total_size)
            with tmp_iso.open("wb") as out:
                off = 0
                while off < total_size:
                    take = min(COPY_CHUNK, total_size - off)
                    out.write(disc.read(off, take))
                    off += take
                    prog.advance(tid, take)

                # Patch each replacement file in-place at its exact FST offset
                for f_off, f_sz, disc_path, local_path in patch_ranges:
                    out.seek(f_off)
                    written = 0
                    with local_path.open("rb") as src_f:
                        while written < f_sz:
                            buf = src_f.read(COPY_CHUNK)
                            if not buf:
                                break
                            out.write(buf)
                            written += len(buf)
                    if written != f_sz:
                        raise IOError(f"Short write patching {disc_path}: {written} != {f_sz}")

    tmp_iso.replace(output_iso_path)
