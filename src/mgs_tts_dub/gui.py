"""Codec 140.85 — Desktop GUI builder (CustomTkinter, Codec phosphor-green dark theme)."""

from __future__ import annotations

import importlib.util
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import traceback
from pathlib import Path
from tkinter import filedialog

from mgs_tts_dub.builder.demo_builder import build_demo_dat
from mgs_tts_dub.builder.disc_packager import package_patched_iso
from mgs_tts_dub.builder.gecko_codes import ensure_spanish_codes_ini
from mgs_tts_dub.builder.movie_builder import build_movie_dat
from mgs_tts_dub.builder.streams_builder import build_streams
from mgs_tts_dub.builder.vox_builder import build_vox_dat
from mgs_tts_dub.discs.gc_rvz import GcDisc
from mgs_tts_dub.discs.psx_bin import PsxDisc
from mgs_tts_dub.paths import get_profiles_root, list_available_profiles, resolve_binary

# Codec 140.85 tactical CRT palette
BG_DARK = "#07110d"
CARD_BG = "#0d1c16"
CARD_BORDER = "#1c4734"
ACCENT = "#2fd880"
ACCENT_HOVER = "#23b368"
TEXT_MAIN = "#e3f7ec"
TEXT_MUTED = "#7fa994"
WARN_AMBER = "#e6b34a"
ERR_RED = "#ef5b5b"


def _open_folder(path: Path) -> None:
    if sys.platform.startswith("win"):
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def _probe_disc(kind: str, path: Path) -> tuple[bool, str]:
    """Quickly validate a selected PS1 or GameCube disc image."""
    try:
        if kind == "psx":
            with PsxDisc(path) as d:
                pid = d.product_id or d.volume_id or "PS1"
                return True, f"✓ {pid}"
        with GcDisc(path) as gc:
            return True, f"✓ {gc.game_id} rev{gc.revision} D{gc.disc_number}"
    except Exception as exc:
        return False, f"✗ {str(exc)[:40]}"


def launch_gui() -> None:
    """Launch the Codec 140.85 graphical builder."""
    try:
        import customtkinter as ctk
    except ImportError as exc:
        raise RuntimeError(
            "La interfaz gráfica requiere el extra opcional `gui`: ejecuta `uv sync --extra gui`."
        ) from exc

    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("green")

    app = ctk.CTk()
    app.title("Codec 140.85 — Voice Dubbing Builder")
    app.geometry("920x790")
    app.minsize(780, 660)
    app.configure(fg_color=BG_DARK)

    log_q: queue.Queue[tuple[str, object]] = queue.Queue()
    is_building = False

    # --- Header ---
    header = ctk.CTkFrame(app, fg_color=CARD_BG, border_width=1, border_color=CARD_BORDER, corner_radius=12)
    header.pack(fill="x", padx=16, pady=(14, 8))

    h_left = ctk.CTkFrame(header, fg_color="transparent")
    h_left.pack(side="left", padx=16, pady=10)
    ctk.CTkLabel(
        h_left,
        text="CODEC  140.85",
        font=ctk.CTkFont(family="monospace", size=24, weight="bold"),
        text_color=ACCENT,
    ).pack(anchor="w")
    ctk.CTkLabel(
        h_left,
        text="Portador determinista de doblaje clásico (PS1 → GC GGSEA4) • Bring Your Own Discs",
        font=ctk.CTkFont(size=12),
        text_color=TEXT_MUTED,
    ).pack(anchor="w")

    h_right = ctk.CTkFrame(header, fg_color="transparent")
    h_right.pack(side="right", padx=16, pady=10)
    has_ff = resolve_binary("ffmpeg") is not None
    has_rb = resolve_binary("rubberband") is not None
    has_ai = importlib.util.find_spec("qwen_tts") is not None
    ctk.CTkLabel(
        h_right,
        text=f"ffmpeg: {'✓' if has_ff else '✗'}   •   rubberband: {'✓' if has_rb else 'fallback'}   •   ai-tts: {'✓' if has_ai else 'opcional'}",
        font=ctk.CTkFont(family="monospace", size=11),
        text_color=ACCENT if has_ff else ERR_RED,
    ).pack(anchor="e")

    # --- Scrollable Body ---
    body = ctk.CTkScrollableFrame(app, fg_color="transparent")
    body.pack(fill="both", expand=True, padx=12, pady=4)

    # === CARD 1: Source Discs ===
    c_discs = ctk.CTkFrame(body, fg_color=CARD_BG, border_width=1, border_color=CARD_BORDER, corner_radius=12)
    c_discs.pack(fill="x", padx=4, pady=(0, 10))
    ctk.CTkLabel(
        c_discs,
        text="1. DISCOS ORIGINALES (TUS PROPIAS COPIAS)",
        font=ctk.CTkFont(family="monospace", size=13, weight="bold"),
        text_color=ACCENT,
    ).pack(anchor="w", padx=14, pady=(10, 6))

    disc_vars: dict[str, ctk.StringVar] = {}
    disc_badges: dict[str, ctk.CTkLabel] = {}

    def _add_file_row(parent, key: str, label: str, kind: str, filetypes: list[tuple[str, str]]):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=3)
        ctk.CTkLabel(row, text=label, width=155, anchor="w", text_color=TEXT_MAIN).pack(side="left")
        var = ctk.StringVar()
        disc_vars[key] = var
        entry = ctk.CTkEntry(row, textvariable=var, fg_color="#091510", border_color=CARD_BORDER, text_color=TEXT_MAIN)
        entry.pack(side="left", fill="x", expand=True, padx=(4, 6))
        badge = ctk.CTkLabel(row, text="", width=135, anchor="w", font=ctk.CTkFont(family="monospace", size=11), text_color=TEXT_MUTED)
        disc_badges[key] = badge

        def _browse():
            p = filedialog.askopenfilename(title=f"Seleccionar {label}", filetypes=filetypes)
            if p:
                var.set(p)
                badge.configure(text="verificando...", text_color=TEXT_MUTED)

                def _check():
                    ok, msg = _probe_disc(kind, Path(p))
                    log_q.put(("badge", (key, ok, msg)))

                threading.Thread(target=_check, daemon=True).start()

        ctk.CTkButton(
            row,
            text="Examinar",
            width=86,
            fg_color="#143326",
            hover_color="#1d4a37",
            text_color=TEXT_MAIN,
            command=_browse,
        ).pack(side="left", padx=(0, 6))
        badge.pack(side="left")

    psx_ft = [("Imágenes PS1 (.bin, .iso)", "*.bin *.iso *.BIN *.ISO"), ("Todos", "*.*")]
    gc_ft = [("Imágenes GameCube (.rvz, .iso, .gcm)", "*.rvz *.iso *.gcm *.RVZ *.ISO *.GCM"), ("Todos", "*.*")]
    _add_file_row(c_discs, "psx_d1", "PS1 Disco 1 (.bin/.iso):", "psx", psx_ft)
    _add_file_row(c_discs, "psx_d2", "PS1 Disco 2 (.bin/.iso):", "psx", psx_ft)
    _add_file_row(c_discs, "tts_d1", "GC Disco 1 (.rvz/.iso):", "gc", gc_ft)
    _add_file_row(c_discs, "tts_d2", "GC Disco 2 (opcional):", "gc", gc_ft)
    ctk.CTkFrame(c_discs, height=6, fg_color="transparent").pack()

    # === CARD 2: Options & Output ===
    c_opts = ctk.CTkFrame(body, fg_color=CARD_BG, border_width=1, border_color=CARD_BORDER, corner_radius=12)
    c_opts.pack(fill="x", padx=4, pady=(0, 10))
    ctk.CTkLabel(
        c_opts,
        text="2. PERFIL, CAPAS Y SALIDA",
        font=ctk.CTkFont(family="monospace", size=13, weight="bold"),
        text_color=ACCENT,
    ).pack(anchor="w", padx=14, pady=(10, 6))

    profiles = list_available_profiles() or ["psx-es-pal"]
    prof_row = ctk.CTkFrame(c_opts, fg_color="transparent")
    prof_row.pack(fill="x", padx=14, pady=3)
    ctk.CTkLabel(prof_row, text="Perfil de idioma:", width=155, anchor="w", text_color=TEXT_MAIN).pack(side="left")
    profile_var = ctk.StringVar(value=profiles[0])
    ctk.CTkOptionMenu(
        prof_row,
        values=profiles,
        variable=profile_var,
        fg_color="#143326",
        button_color="#1d4a37",
        button_hover_color=ACCENT_HOVER,
    ).pack(side="left", padx=(4, 16))

    ctk.CTkLabel(prof_row, text="Modo de salida:", text_color=TEXT_MAIN).pack(side="left", padx=(0, 8))
    mode_var = ctk.StringVar(value="ISO parcheadas (Disc 1 y 2)")
    ctk.CTkSegmentedButton(
        prof_row,
        values=["ISO parcheadas (Disc 1 y 2)", "Carpeta mod (user/mods/)"],
        variable=mode_var,
        selected_color=ACCENT,
        selected_hover_color=ACCENT_HOVER,
        fg_color="#091510",
    ).pack(side="left")

    # Output directory + optional user/ directory
    def _add_dir_row(parent, label: str, default: str = "") -> ctk.StringVar:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=3)
        ctk.CTkLabel(row, text=label, width=155, anchor="w", text_color=TEXT_MAIN).pack(side="left")
        var = ctk.StringVar(value=default)
        ctk.CTkEntry(row, textvariable=var, fg_color="#091510", border_color=CARD_BORDER, text_color=TEXT_MAIN).pack(
            side="left", fill="x", expand=True, padx=(4, 6)
        )
        ctk.CTkButton(
            row,
            text="Carpeta",
            width=86,
            fg_color="#143326",
            hover_color="#1d4a37",
            text_color=TEXT_MAIN,
            command=lambda: var.set(filedialog.askdirectory(title=label) or var.get()),
        ).pack(side="left")
        return var

    out_dir_var = _add_dir_row(c_opts, "Carpeta de salida:", str(Path.home() / "Codec14085_Output"))
    user_dir_var = _add_dir_row(c_opts, "Carpeta user/ (Gecko ES):")

    # Layers checkboxes
    layers_row = ctk.CTkFrame(c_opts, fg_color="transparent")
    layers_row.pack(fill="x", padx=14, pady=(6, 4))
    ctk.CTkLabel(layers_row, text="Capas de voz:", width=155, anchor="w", text_color=TEXT_MAIN).pack(side="left")
    layer_vars = {
        "vox": ctk.BooleanVar(value=True),
        "movie": ctk.BooleanVar(value=True),
        "demo": ctk.BooleanVar(value=True),
        "streams": ctk.BooleanVar(value=True),
    }
    for key, lbl in [
        ("vox", "Códec"),
        ("movie", "Vídeos FMV"),
        ("demo", "Cinemáticas y Briefing"),
        ("streams", "Voces in-game"),
    ]:
        ctk.CTkCheckBox(
            layers_row,
            text=lbl,
            variable=layer_vars[key],
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
            border_color=CARD_BORDER,
            text_color=TEXT_MAIN,
        ).pack(side="left", padx=(4, 14))

    # On-missing policy
    miss_row = ctk.CTkFrame(c_opts, fg_color="transparent")
    miss_row.pack(fill="x", padx=14, pady=(4, 6))
    ctk.CTkLabel(miss_row, text="Líneas sin equivalente:", width=155, anchor="w", text_color=TEXT_MAIN).pack(side="left")
    miss_choices = [
        "keep — Mantener audio original (recomendado)",
        "mute — Silenciar huecos",
        "ai-tts — Síntesis local Qwen3-TTS (experimental, uso privado)",
    ]
    miss_var = ctk.StringVar(value=miss_choices[0])
    ai_notice = ctk.CTkLabel(
        c_opts,
        text="",
        font=ctk.CTkFont(size=11),
        text_color=WARN_AMBER,
        wraplength=820,
        justify="left",
    )

    def _on_miss_change(choice: str):
        if choice.startswith("ai-tts"):
            if has_ai:
                ai_notice.configure(
                    text="Aviso: Modo experimental de síntesis local (Qwen3-TTS) solo para uso estrictamente privado en tu PC. No redistribuyas los archivos generados."
                )
            else:
                ai_notice.configure(
                    text="Extra `ai-tts` no instalado en este entorno. Para usarlo, instala desde código fuente con `uv sync --extra gui --extra ai-tts`."
                )
        else:
            ai_notice.configure(text="")

    ctk.CTkOptionMenu(
        miss_row,
        values=miss_choices,
        variable=miss_var,
        command=_on_miss_change,
        width=450,
        fg_color="#143326",
        button_color="#1d4a37",
        button_hover_color=ACCENT_HOVER,
    ).pack(side="left", padx=4)
    ai_notice.pack(anchor="w", padx=14, pady=(0, 8))

    # === CARD 3: Progress & Log ===
    c_run = ctk.CTkFrame(body, fg_color=CARD_BG, border_width=1, border_color=CARD_BORDER, corner_radius=12)
    c_run.pack(fill="both", expand=True, padx=4, pady=(0, 8))

    ctrl_row = ctk.CTkFrame(c_run, fg_color="transparent")
    ctrl_row.pack(fill="x", padx=14, pady=(12, 6))

    status_lbl = ctk.CTkLabel(
        ctrl_row,
        text="Listo. Selecciona tus discos y pulsa Construir.",
        font=ctk.CTkFont(family="monospace", size=12),
        text_color=TEXT_MUTED,
    )
    status_lbl.pack(side="left", fill="x", expand=True)

    open_btn = ctk.CTkButton(
        ctrl_row,
        text="Abrir carpeta",
        width=120,
        state="disabled",
        fg_color="#143326",
        hover_color="#1d4a37",
        command=lambda: _open_folder(Path(out_dir_var.get())),
    )
    open_btn.pack(side="right", padx=(8, 0))

    build_btn = ctk.CTkButton(
        ctrl_row,
        text="▶  CONSTRUIR DOBLAJE",
        width=200,
        height=38,
        font=ctk.CTkFont(family="monospace", size=13, weight="bold"),
        fg_color=ACCENT,
        hover_color=ACCENT_HOVER,
        text_color="#05130c",
    )
    build_btn.pack(side="right")

    pbar = ctk.CTkProgressBar(c_run, progress_color=ACCENT, fg_color="#091510", height=12)
    pbar.pack(fill="x", padx=14, pady=(4, 8))
    pbar.set(0.0)

    log_box = ctk.CTkTextbox(
        c_run,
        height=175,
        fg_color="#050c09",
        border_width=1,
        border_color=CARD_BORDER,
        text_color="#a7e8c4",
        font=ctk.CTkFont(family="monospace", size=11),
    )
    log_box.pack(fill="both", expand=True, padx=14, pady=(0, 12))
    log_box.configure(state="disabled")

    def _append_log(line: str) -> None:
        log_box.configure(state="normal")
        log_box.insert("end", line + "\n")
        log_box.see("end")
        log_box.configure(state="disabled")

    def _run_build_worker() -> None:
        nonlocal is_building
        try:
            psx_d1 = Path(disc_vars["psx_d1"].get().strip())
            psx_d2_raw = disc_vars["psx_d2"].get().strip()
            psx_d2 = Path(psx_d2_raw) if psx_d2_raw else None
            tts_d1 = Path(disc_vars["tts_d1"].get().strip())
            tts_d2_raw = disc_vars["tts_d2"].get().strip()
            tts_d2 = Path(tts_d2_raw) if tts_d2_raw else None
            out_dir = Path(out_dir_var.get().strip())
            user_dir_raw = user_dir_var.get().strip()
            user_dir = Path(user_dir_raw) if user_dir_raw else None

            if not psx_d1.is_file() or not tts_d1.is_file():
                raise ValueError("Debes seleccionar al menos PS1 Disco 1 y GC Disco 1.")

            profile = profile_var.get()
            profile_dir = get_profiles_root() / profile
            output_mode = "disc" if mode_var.get().startswith("ISO") else "mod"
            on_missing = miss_var.get().split("—", 1)[0].strip()
            selected = [k for k, v in layer_vars.items() if v.get()]
            if not selected:
                raise ValueError("Selecciona al menos una capa de voz.")

            stage_dir = (out_dir / "_staging") if output_mode == "disc" else out_dir
            stage_dir.mkdir(parents=True, exist_ok=True)

            total_steps = len(selected) + (1 if output_mode == "disc" else 0) + (1 if user_dir else 0)
            done = 0

            def _step(msg: str) -> None:
                log_q.put(("status", msg))
                log_q.put(("log", f"[Codec 140.85] {msg}"))

            shared_repl: dict[str, Path] = {}

            if "vox" in selected:
                _step("Construyendo Códec (shared/vox.dat)...")
                out_vox = stage_dir / "shared" / "vox.dat"
                st = build_vox_dat(
                    psx_d1_path=psx_d1,
                    psx_d2_path=psx_d2,
                    tts_d1_path=tts_d1,
                    vox_map_path=profile_dir / "vox_map.json",
                    output_vox_path=out_vox,
                    on_missing=on_missing,
                    ai_speakers_path=profile_dir / "ai_speakers.json",
                    vox_ai_map_path=profile_dir / "vox_ai_map.json",
                    ai_cache_dir=(out_dir / "_ai_cache") if on_missing == "ai-tts" else None,
                )
                shared_repl["shared/vox.dat"] = out_vox
                log_q.put(
                    (
                        "log",
                        f"  OK shared/vox.dat — reemplazados={st.replaced}, ai={st.ai_synthesized}, originales={st.kept_original}",
                    )
                )
                done += 1
                log_q.put(("progress", done / total_steps))

            if "movie" in selected and (profile_dir / "movie_map.json").exists():
                _step("Construyendo vídeos FMV (shared/movie.dat)...")
                out_mov = stage_dir / "shared" / "movie.dat"
                mst = build_movie_dat(
                    psx_d1_path=psx_d1,
                    psx_d2_path=psx_d2,
                    tts_d1_path=tts_d1,
                    movie_map_path=profile_dir / "movie_map.json",
                    output_movie_path=out_mov,
                )
                shared_repl["shared/movie.dat"] = out_mov
                log_q.put(("log", f"  OK shared/movie.dat — reemplazados={mst.replaced}/{mst.total_voiced}"))
                done += 1
                log_q.put(("progress", done / total_steps))

            if "streams" in selected and (profile_dir / "streams_map.json").exists():
                _step("Construyendo voces in-game (shared/audio/stream/*)...")
                sst, sfiles = build_streams(
                    psx_d1_path=psx_d1,
                    psx_d2_path=psx_d2,
                    tts_d1_path=tts_d1,
                    streams_map_path=profile_dir / "streams_map.json",
                    output_root=stage_dir,
                )
                shared_repl.update(sfiles)
                log_q.put(("log", f"  OK voces in-game — {sst.replaced} clips .dsp compilados"))
                done += 1
                log_q.put(("progress", done / total_steps))

            d1_demo: Path | None = None
            d2_demo: Path | None = None
            if "demo" in selected and (profile_dir / "demo_d1_map.json").exists():
                _step("Construyendo cinemáticas y Briefing (demo.dat Disc 1)...")
                d1_demo = stage_dir / ("demo_d1.dat" if output_mode == "disc" else "demo.dat")
                dst1 = build_demo_dat(
                    psx_d1_path=psx_d1,
                    psx_d2_path=psx_d2,
                    tts_disc_path=tts_d1,
                    demo_map_path=profile_dir / "demo_d1_map.json",
                    output_demo_path=d1_demo,
                )
                log_q.put(("log", f"  OK demo.dat D1 — {dst1.replaced}/{dst1.total_voiced} escenas"))
                if output_mode == "disc" and tts_d2 is not None and (profile_dir / "demo_d2_map.json").exists():
                    _step("Construyendo cinemáticas (demo.dat Disc 2)...")
                    d2_demo = stage_dir / "demo_d2.dat"
                    dst2 = build_demo_dat(
                        psx_d1_path=psx_d1,
                        psx_d2_path=psx_d2,
                        tts_disc_path=tts_d2,
                        demo_map_path=profile_dir / "demo_d2_map.json",
                        output_demo_path=d2_demo,
                    )
                    log_q.put(("log", f"  OK demo.dat D2 — {dst2.replaced}/{dst2.total_voiced} escenas"))
                done += 1
                log_q.put(("progress", done / total_steps))

            if output_mode == "disc":
                out_dir.mkdir(parents=True, exist_ok=True)
                _step("Empaquetando ISO parcheada (Disc 1)...")
                d1_repl = dict(shared_repl)
                if d1_demo is not None:
                    d1_repl["demo.dat"] = d1_demo
                iso1 = out_dir / f"GGSEA4 ({profile}) (Disc 1).iso"
                package_patched_iso(tts_d1, iso1, d1_repl)
                log_q.put(("log", f"  OK ISO Disc 1: {iso1}"))

                if tts_d2 is not None:
                    _step("Empaquetando ISO parcheada (Disc 2)...")
                    d2_repl = dict(shared_repl)
                    if d2_demo is not None:
                        d2_repl["demo.dat"] = d2_demo
                    iso2 = out_dir / f"GGSEA4 ({profile}) (Disc 2).iso"
                    package_patched_iso(tts_d2, iso2, d2_repl)
                    log_q.put(("log", f"  OK ISO Disc 2: {iso2}"))

                shutil.rmtree(stage_dir, ignore_errors=True)
                done += 1
                log_q.put(("progress", done / total_steps))

            if user_dir is not None:
                _step("Configurando código Gecko de textos en español (codes.ini)...")
                ensure_spanish_codes_ini(user_dir / "codes.ini")
                log_q.put(("log", f"  OK {user_dir / 'codes.ini'}"))
                done += 1
                log_q.put(("progress", done / total_steps))

            log_q.put(("done", f"¡Completado! Archivos listos en: {out_dir}"))
        except Exception as exc:
            log_q.put(("log", traceback.format_exc()))
            log_q.put(("error", f"Error: {exc}"))
        finally:
            is_building = False

    def _on_build_click() -> None:
        nonlocal is_building
        if is_building:
            return
        is_building = True
        build_btn.configure(state="disabled", text="CONSTRUYENDO...")
        open_btn.configure(state="disabled")
        pbar.set(0.02)
        _append_log("─" * 64)
        threading.Thread(target=_run_build_worker, daemon=True).start()

    build_btn.configure(command=_on_build_click)

    # Footer legal note
    ctk.CTkLabel(
        app,
        text="Codec 140.85 (MIT) • 100 % libre de copyright (Bring Your Own Discs) • Proyecto independiente sin afiliación comercial",
        font=ctk.CTkFont(size=10),
        text_color=TEXT_MUTED,
    ).pack(pady=(0, 8))

    def _poll_queue() -> None:
        try:
            while True:
                kind, payload = log_q.get_nowait()
                if kind == "log":
                    _append_log(str(payload))
                elif kind == "status":
                    status_lbl.configure(text=str(payload), text_color=ACCENT)
                elif kind == "progress":
                    pbar.set(float(payload))
                elif kind == "badge":
                    key, ok, msg = payload  # type: ignore[misc]
                    disc_badges[key].configure(text=msg, text_color=ACCENT if ok else ERR_RED)
                elif kind == "done":
                    pbar.set(1.0)
                    status_lbl.configure(text=str(payload), text_color=ACCENT)
                    _append_log(f"✓ {payload}")
                    build_btn.configure(state="normal", text="▶  CONSTRUIR DOBLAJE")
                    open_btn.configure(state="normal")
                elif kind == "error":
                    status_lbl.configure(text=str(payload), text_color=ERR_RED)
                    build_btn.configure(state="normal", text="▶  CONSTRUIR DOBLAJE")
        except queue.Empty:
            pass
        app.after(120, _poll_queue)

    app.after(120, _poll_queue)
    app.mainloop()


if __name__ == "__main__":
    launch_gui()
