"""Cross-platform resource and bundled-tool path helpers (source tree & PyInstaller builds)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def get_profiles_root() -> Path:
    """Locate the `profiles/` directory in both editable installs and frozen PyInstaller bundles."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cand = Path(meipass) / "profiles"
        if cand.is_dir():
            return cand
    exe_cand = Path(sys.executable).resolve().parent / "profiles"
    if exe_cand.is_dir():
        return exe_cand
    return Path(__file__).resolve().parents[2] / "profiles"


def list_available_profiles() -> list[str]:
    """Return sorted profile IDs found under `profiles/` containing `profile.json`."""
    root = get_profiles_root()
    if not root.is_dir():
        return []
    return sorted(
        p.name for p in root.iterdir() if p.is_dir() and (p / "profile.json").is_file()
    )


def resolve_binary(name: str) -> str | None:
    """Resolve an external binary (`ffmpeg`, `rubberband`), preferring bundled copies next to the executable."""
    suffix = ".exe" if os.name == "nt" else ""
    candidates: list[Path] = []

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "bin" / f"{name}{suffix}")
        candidates.append(Path(meipass) / f"{name}{suffix}")

    exe_dir = Path(sys.executable).resolve().parent
    candidates.append(exe_dir / "bin" / f"{name}{suffix}")
    candidates.append(exe_dir / f"{name}{suffix}")

    for cand in candidates:
        if cand.is_file():
            return str(cand)

    return shutil.which(name)


def subprocess_kwargs() -> dict:
    """Return platform-safe subprocess kwargs (prevents flashing CMD consoles on Windows)."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}
