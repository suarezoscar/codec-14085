# Codec 140.85

**Codec 140.85** (`codec-14085`) es una herramienta open-source (licencia MIT) y **100 % libre de copyright** (*Bring Your Own Discs*) que porta de forma determinista el doblaje de voz de la edición clásica de 1998 de PS1 (`SLES-01734` / `SLES-11734` u otras ediciones regionales) al remake de 2004 de GameCube (`GGSEA4`, rev 0), compatible con los recompiladores nativos de PC y con Dolphin.

> **Aviso legal y de marcas:** Este proyecto es una herramienta técnica independiente de la comunidad y **no está afiliado, avalado ni patrocinado por ningún titular de derechos de autor o marca registrada**. El repositorio **no contiene ni distribuye** archivos de audio, imágenes de disco, textos del guion, binarios de juego ni pesos de modelos de IA. Únicamente incluye código fuente y recetas declarativas numéricas (IDs de bloque, timestamps en milisegundos, parámetros de mezcla y punteros de offset) que el usuario aplica localmente sobre sus propias copias legales de los discos.

---

## Características

* **4 capas de audio completas** (manteniendo intacta la banda sonora original y los efectos de sonido del remake):
  1. **Códec (`shared/vox.dat`):** 964 / 1.095 bloques portados con alineación automática a pausas para conservar la sincronía de subtítulos y animación facial.
  2. **Vídeos FMV (`shared/movie.dat`):** 6 / 7 vídeos doblados al milisegundo conservando el flujo de vídeo intacto.
  3. **Cinemáticas en tiempo real y cintas de Briefing (`demo.dat` Disc 1 y Disc 2):** 136 / 179 escenas (2.542 frases) mezcladas con atenuación selectiva Mid/Side para preservar la música y SFX del remake.
  4. **Voces in-game (`shared/audio/stream/*`):** 218 clips de guardias (`STAGE.DIR`) y jefes en combate recodificados en formato nativo GameCube DSP ADPCM.
* **Textos y menús en español:** configuración automática del código Gecko de idioma en `codes.ini` para `GGSEA4`.
* **Dos modos de salida:**
  * `--output-mode disc` *(recomendado)*: genera imágenes `.iso` parcheadas 1:1 (Disc 1 y Disc 2) conservando el ejecutable y módulos binarios originales bit a bit.
  * `--output-mode mod`: genera una carpeta de reemplazo de archivos (`user/mods/`).
* **Interfaz gráfica de escritorio (`Codec 140.85`)** y **CLI** para Windows, Linux y macOS.
* **Opción experimental desactivada por defecto (`--on-missing ai-tts`):** permite rellenar localmente los bloques exclusivos del remake (tutoriales de botones de GameCube, etc.) mediante **Qwen3-TTS Base** (Apache 2.0) + coincidencia espectral 1998, leyendo referencias y subtítulos exclusivamente de los discos propios del usuario (para uso estrictamente privado; no redistribuir).

---

## Perfiles incluidos

| Perfil | Discos origen (PS1) | Disco destino (GC) | Cobertura |
| :--- | :--- | :--- | :--- |
| `psx-es-pal` | `SLES-01734` / `SLES-11734` (Español España) | `GGSEA4` rev 0 (Disc 1 y 2) | Códec (964 + 116 opc. IA), FMV (6/7), Cinemáticas (136/179 + 19 Briefing), In-game (218) |

La arquitectura está preparada para perfiles adicionales de la comunidad (`psx-en-us`, `psx-fr-pal`, `psx-de-pal`, `psx-it-pal`, `psx-jp-ntsc`). Consulta [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Uso rápido

### Opción A — Ejecutable portátil (Windows y Linux, sin instalar Python)

1. Descarga la última versión desde [GitHub Releases](https://github.com/suarezoscar/codec-14085/releases):
   * Windows: `Codec-140.85-windows-x64.zip`
   * Linux: `Codec-140.85-linux-x64.tar.gz`
2. Descomprime y ejecuta **`Codec-140.85`** (`ffmpeg` ya viene incluido dentro del paquete).
3. Selecciona tus 4 imágenes de disco originales (`.bin`/`.iso` de PS1 y `.rvz`/`.iso` de GameCube), elige carpeta de salida y pulsa **Construir doblaje**.

### Opción B — Desde código fuente con `uv` (Linux / Windows / macOS)

Requisitos del sistema: Python 3.11+, [`uv`](https://docs.astral.sh/uv/), `ffmpeg` y (opcionalmente) `rubberband`.

```bash
git clone https://github.com/suarezoscar/codec-14085.git
cd codec-14085

# Instalación estándar + interfaz gráfica
uv sync --extra gui

# Lanzar la interfaz gráfica
uv run codec-14085 gui
```

### Uso por línea de comandos (CLI)

1. **Verificar tus discos originales:**
   ```bash
   uv run codec-14085 inspect \
     --psx-d1 "/ruta/PS1_Disc1.bin" \
     --psx-d2 "/ruta/PS1_Disc2.bin" \
     --tts-d1 "/ruta/GC_GGSEA4_Disc1.rvz" \
     --tts-d2 "/ruta/GC_GGSEA4_Disc2.rvz"
   ```

2. **Construir Disc 1 y Disc 2 parcheados (100 % voces originales de PS1):**
   ```bash
   uv run codec-14085 build \
     --psx-d1 "/ruta/PS1_Disc1.bin" \
     --psx-d2 "/ruta/PS1_Disc2.bin" \
     --tts-d1 "/ruta/GC_GGSEA4_Disc1.rvz" \
     --tts-d2 "/ruta/GC_GGSEA4_Disc2.rvz" \
     --profile psx-es-pal \
     --output-mode disc \
     --output-dir "./salida_iso" \
     --user-dir "/ruta/al/recomp/user"
   ```

3. **Opción experimental: rellenar bloques exclusivos del remake con IA local (`--on-missing ai-tts`):**

   > Esta opción es **totalmente opcional y está desactivada por defecto**. En el modo normal (y en los ejecutables portátiles de GitHub Releases) **no se descarga ningún modelo de IA ni se necesita GPU**.

   ```bash
   uv sync --extra gui --extra ai-tts

   uv run codec-14085 build \
     --psx-d1 "/ruta/PS1_Disc1.bin" \
     --psx-d2 "/ruta/PS1_Disc2.bin" \
     --tts-d1 "/ruta/GC_GGSEA4_Disc1.rvz" \
     --tts-d2 "/ruta/GC_GGSEA4_Disc2.rvz" \
     --output-mode disc \
     --output-dir "./salida_iso" \
     --on-missing ai-tts \
     --ai-model auto
   ```

   * **Descarga automática del modelo:** el repositorio **no aloja pesos de IA**. La primera vez que ejecutes `--on-missing ai-tts`, `qwen-tts` descargará automáticamente desde Hugging Face el modelo open-source **Qwen3-TTS Base** (licencia Apache 2.0):
     * `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (~4,5 GB en disco, ~4,2 GB VRAM — seleccionado automáticamente con `--ai-model auto` en GPUs de ≥ 8 GB).
     * `Qwen/Qwen3-TTS-12Hz-0.6B-Base` (~2,5 GB en disco, ~2,2 GB VRAM — seleccionado automáticamente en GPUs de 4–6 GB o CPU).
   * **Dónde se guarda el modelo:** en la caché estándar de Hugging Face (`~/.cache/huggingface`). Si quieres guardarlo en otro disco, define la variable de entorno `HF_HOME=/ruta/a/tu/disco` antes de lanzar el comando.
   * **Tiempo estimado:** la primera síntesis completa de los 116 bloques del Códec (277 turnos) tarda ~20–25 min en una GPU tipo RTX 3070; los turnos se cachean en disco (`--ai-cache-dir`), por lo que las recompilaciones posteriores tardan menos de 30 segundos.
   * **Por qué no va dentro del `.zip` portátil:** PyTorch + CUDA añadiría ~2,5 GB al ejecutable; por eso las Releases portátiles se mantienen ligeras (~80 MB) para el doblaje 100 % original de PS1, y quienes deseen el modo `ai-tts` lo activan desde código fuente con `uv sync --extra gui --extra ai-tts`.
   * **Uso estrictamente privado:** los resultados sintetizados localmente a partir de tus discos no deben redistribuirse.

---

## Verificación de tests y auditoría de copyright

```bash
uv sync --extra dev --extra gui
uv run pytest -v
uv run codec-14085 audit-repo
```

## Licencia

MIT — ver [LICENSE](LICENSE).
