# Contribuir a Codec 140.85

¡Las contribuciones de código, correcciones de formato y nuevos **perfiles de idioma** (`psx-en-us`, `psx-fr-pal`, `psx-de-pal`, `psx-it-pal`, `psx-jp-ntsc`) son bienvenidas!

---

## Regla de oro (cero copyright en el repositorio)

Antes de abrir un Pull Request, asegúrate de que **NO** incluyes ninguno de estos elementos:
* Archivos de audio (`.wav`, `.ogg`, `.mp3`, `.dsp`, `.vag`, `.xa`).
* Imágenes de disco o contenedores de juego (`.bin`, `.iso`, `.rvz`, `.dat`, `.dir`, `.str`, `.dol`, `.rel`).
* Transcripciones literales, subtítulos extraídos ni informes de QA (`*transcript*`, `vox_qa_report.json`, etc.).
* Pesos o modelos de IA entrenados.

Todos los archivos de trabajo e informes de QA deben generarse **fuera del repositorio** mediante `--work-dir /ruta/externa`. Ejecuta siempre:

```bash
uv run pytest -v
uv run codec-14085 audit-repo
```

El pipeline de CI bloquea automáticamente cualquier PR que falle las pruebas o la auditoría de copyright.

---

## Cómo crear un nuevo perfil de idioma (Modo Autor)

Instala las herramientas de investigación (GPU recomendada con CUDA):

```bash
uv sync --extra dev --extra research
```

### 1. Crear la carpeta del perfil
Crea `profiles/<id-perfil>/profile.json` tomando como plantilla `profiles/psx-es-pal/profile.json` (indicando el `product_id` de tus discos PS1 y el código de idioma).

### 2. Generar las recetas declarativas con tus discos locales

* **Códec (`vox_map.json`):**
  ```bash
  uv run codec-14085 research-vox \
    --psx-d1 "/ruta/PS1_D1.bin" --psx-d2 "/ruta/PS1_D2.bin" \
    --tts-d1 "/ruta/GGSEA4_D1.rvz" \
    --work-dir "/tmp/codec_work/vox" \
    --profile psx-fr-pal --source-lang fr
  ```

* **Cinemáticas y Briefing (`demo_d1_map.json` y `demo_d2_map.json`):**
  ```bash
  uv run codec-14085 research-demo \
    --psx-d1 "/ruta/PS1_D1.bin" --psx-d2 "/ruta/PS1_D2.bin" \
    --tts-d1 "/ruta/GGSEA4_D1.rvz" --tts-d2 "/ruta/GGSEA4_D2.rvz" \
    --work-dir "/tmp/codec_work/demo" \
    --profile psx-fr-pal --source-lang fr
  ```

* **Voces in-game (`streams_map.json`):**
  ```bash
  uv run codec-14085 research-streams \
    --psx-d1 "/ruta/PS1_D1.bin" --tts-d1 "/ruta/GGSEA4_D1.rvz" \
    --vox-cache "/tmp/codec_work/vox/psx_vox_transcripts_fr_small.json" \
    --work-dir "/tmp/codec_work/streams" \
    --profile psx-fr-pal --source-lang fr
  ```

* **Vídeos FMV (`movie_map.json`):** al ser solo 6 pistas, se definen sus offsets en milisegundos tomando como ejemplo `profiles/psx-es-pal/movie_map.json`.

### 3. Revisar QA local y verificar limpieza
Revisa los archivos `*_qa_report.json` generados dentro de `--work-dir` (nunca los copies al repo), ajusta los umbrales si hace falta, valida el resultado en juego y ejecuta `uv run codec-14085 audit-repo` antes de hacer commit.
