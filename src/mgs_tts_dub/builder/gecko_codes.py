"""Gecko code helper for enabling built-in Spanish text on GGSEA4 USA (GGSEA4)."""

from __future__ import annotations

from pathlib import Path

SPANISH_CODE_DEF = "$Language Modifier - Spanish [Ralf]"
SPANISH_CODE_ENABLED = "$Language Modifier - Spanish"
SPANISH_CODE_BODY = "04006500 38000005"


def ensure_spanish_codes_ini(codes_ini_path: Path) -> bool:
    """Ensure codes.ini defines and enables the GGSEA4 Spanish language modifier.

    Note: GC PC recomp strips `[creator]` when parsing `[Gecko]` definitions,
    so `[Gecko_Enabled]` must reference `$Language Modifier - Spanish` without `[Ralf]`.
    Returns True if the file was created or modified.
    """
    codes_ini_path.parent.mkdir(parents=True, exist_ok=True)
    if not codes_ini_path.exists():
        content = (
            "# GC PC recomp cheat codes (Dolphin GameSettings format)\n"
            "[Gecko]\n"
            f"{SPANISH_CODE_DEF}\n"
            f"{SPANISH_CODE_BODY}\n\n"
            "[Gecko_Enabled]\n"
            f"{SPANISH_CODE_ENABLED}\n"
        )
        codes_ini_path.write_text(content, encoding="utf-8")
        return True

    text = codes_ini_path.read_text(encoding="utf-8")
    original = text

    if SPANISH_CODE_BODY not in text:
        if "[Gecko]" not in text:
            text += f"\n[Gecko]\n{SPANISH_CODE_DEF}\n{SPANISH_CODE_BODY}\n"
        else:
            text = text.replace("[Gecko]", f"[Gecko]\n{SPANISH_CODE_DEF}\n{SPANISH_CODE_BODY}", 1)

    if "[Gecko_Enabled]" not in text:
        text += f"\n[Gecko_Enabled]\n{SPANISH_CODE_ENABLED}\n"
    else:
        head, tail = text.split("[Gecko_Enabled]", 1)
        lines = [ln.strip() for ln in tail.splitlines()]
        if SPANISH_CODE_ENABLED not in lines:
            text = head + "[Gecko_Enabled]\n" + SPANISH_CODE_ENABLED + tail

    if text != original:
        codes_ini_path.write_text(text, encoding="utf-8")
        return True
    return False
