---
title: "OCR and troubleshooting"
type: "documentation"
content_type: "Runbook"
schema: "chai.metadata/v2"
id: "01M8A8KCH8M69K2NE0T5R7MFDH"
tags: ["ocr", "troubleshooting", "parse", "screenshot", "pdf", "thumbnails", "iwork", "wasm", "deprecated-flags", "recovery"]
container_id: "01M8A8KCH8CGBADTAZR9N6G7K9"
---

# OCR and troubleshooting

Pure-Rust `glassbox inspect`, `glassbox extract`, and browser `glassbox-wasm` never run OCR or render PDF pages.
Native `glassbox parse` runs built-in Tesseract OCR (and optional upstream HTTP OCR servers when explicitly configured), and native `glassbox screenshot` renders PDF pages with PDFium.

## Choose the right command or API

| Need | Route | Behavior |
| --- | --- | --- |
| Triage identity, structure, and encryption without prose | `glassbox inspect` or `glassbox-wasm` `inspect` | Pure Rust; zero prose extraction, zero OCR, zero PDFium. Leaves unsubstantiated PDF `text_layer`/`ocr` as `unknown`. |
| Extract digital PDFs, Office, ODF, RTF, EPUB, CSV/JSON, and identify scanned PDF pages | `glassbox extract` or `glassbox-wasm` `extract` | Pure Rust; extracts digital and verified `blank` PDF pages, flags selected scanned pages as `status: "ocr_needed"` in `pages_needing_ocr` and column-zero `bodymatter:v1` markers (native CLI exits `2`; browser `glassbox-wasm` returns `{ ok: true, value }` with `value.report.status === "partial"`). |
| Run OCR on scanned PDF pages, raster images, or image-only iWork previews | `glassbox parse FILE [--target-pages ...]` | Native LiteParse pipeline with built-in Tesseract OCR reading language models from disk. |
| Render PDF page images or thumbnails | `glassbox screenshot FILE [--target-pages ...]` | Native PDFium page rendering. |

## Why OCR or rendering recovery is required

- **Scanned or undecodable PDF pages in `extract`**: Pure-Rust `pdf-inspector` extracts embedded digital text and `lopdf` verifies truly blank pages (`status: "blank"`, `text: ""`, exit 0). Pages with image-only scans, suspect annotated blanks, or undecodable glyphs cannot be trusted as blank; Glassbox retains their physical ordinal as `status: "ocr_needed"`, `text: null`, `completeness: "partial"`, diagnostic `needs_ocr`, and exit 2.
  - On `--format text` and `--format markdown` (including `--no-markers`, saved single output, and batch `--output-dir` in output order), Glassbox prints to stderr:
    `OCR needed on PDF pages <ordinals> of <total>. Use glassbox parse or external OCR.`
  - Recover only those pages natively with `glassbox parse FILE --target-pages <ordinals>`, or send them to an external OCR service.
- **Standalone raster images and image-only Apple iWork packages**: `glassbox extract` returns `status: "unsupported"`, `completeness: "unavailable"`, diagnostic `needs_ocr`, and exit 2. Run `glassbox parse FILE` for raster images, or OCR the embedded preview for image-only iWork files.
- **PDF and PDF-only iWork thumbnails**: `inspect --thumbnail` and `extract --thumbnail` on valid PDFs return `pdf_thumbnail_unsupported` (`status: "partial"`, exit 2) and never open or modify the destination file. For Apple iWork, Glassbox prefers eligible embedded raster thumbnails (`QuickLook/Thumbnail.jpg`, `preview.jpg`, etc.); when `QuickLook/Preview.pdf` is the sole thumbnail source, it returns `pdf_thumbnail_unsupported` (`partial`, exit 2) with destination untouched. Use `glassbox screenshot` for PDF rendering.
- **Deprecated `extract` OCR flags**: `--no-ocr`, `--probe-ocr`, `--identify`, and `--ocr-language` stay accepted on `extract` for one migration period and never run OCR. Defaults and `--no-ocr` stay quiet; explicit `--probe-ocr`, `--identify`, or command-line `--ocr-language` prints one deprecation warning per invocation pointing to `glassbox parse`.
- **Native CLI exit `2` versus browser `glassbox-wasm` result envelope**:
  - **Native CLI (`glassbox inspect` / `glassbox extract`)**: returns process exit code `2` whenever the report finishes with `status: "partial"` or `status: "unsupported"` (including selected OCR-needed PDF slots, valid PDF or PDF-only iWork `--thumbnail`, and standalone raster or image-only iWork extraction).
  - **Browser `glassbox-wasm` (`inspect()` / `extract()`)**: has no process exit code. It returns a successful `{ ok: true, value }` envelope carrying the canonical schema v3 report — including `status: "partial"` (OCR-needed PDF slots, safety-limit truncation) and `status: "unsupported"` (standalone raster, image-only iWork) — so callers branch on `value.status` (`inspect`) or `value.report.status` (`extract`). `{ ok: false, error }` (`invalid_input`, `invalid_options`, `input_too_large`, `internal_error`) is reserved strictly for boundary and pre-copy admission failures where no trustworthy report can be produced.

## Native OCR models and languages (`glassbox parse`)

`glassbox parse` defaults to English (`eng`) and reads Tesseract `.traineddata` files locally from disk.

Model lookup order:

1. `TESSDATA_PREFIX`, when set.
2. `~/.tesseract-rs/tessdata` or the platform equivalent.
3. System directories such as `/usr/share/tesseract-ocr/5/tessdata` or `/usr/share/tessdata`.

An explicit `TESSDATA_PREFIX` overrides automatic search; a bad directory does not fall back to system models.
A missing language pack stops native `parse` OCR with an error. Fix it by installing language data and pointing `TESSDATA_PREFIX` at it.
You can install pinned `tessdata_fast` packs with `extensionalities/scripts/install-helpers.py --tess-lang` and run commands with `--run`. See [Optional dependencies](../DEPENDENCIES.md).

## Resource limits

Pure-Rust `inspect` and `extract` bound PDF input at `256 MiB` aggregate native bytes (`64 MiB` browser default, up to `256 MiB` override), `4,096` pages, `/Pages` depth `64`, `100,000` xref objects, `16 MiB` single / `64 MiB` total `/ObjStm` expansion, and `64 MiB` decoded Markdown text.
`--jobs N` bounds concurrent file leases across batch and directory runs without running OCR inside `extract`.

## Troubleshooting

| Symptom | Cause and action |
| --- | --- |
| Exit 64 on `inspect --max-pages ...` | Content flags belong to `extract`. Rerun as `glassbox extract FILE --pages ...`. |
| Exit 64 on `--pages 0`, `--pages 4-2`, or text like `not-a-range` | Selector is invalid. Use one-based positive ascending values. |
| Exit 64 when `--pages` and `--max-pages` are both set | The flags conflict. Keep one. |
| Exit 1 with `selection` diagnostic and no units | Every requested range index is past the total. Request an existing index. |
| Exit 1 with `unsupported_binary_deck_selection` | Explicit `--pages` range reached past unit 1 on a binary `.ppt`, `.pps`, or `.pot` deck. Omit `--pages` or request unit 1. |
| Exit 2 with `unsupported` on an identified file | The format has no content reader. See [formats and limits](formats.md). |
| Exit 2 on DjVu or Parquet extraction | These formats are identification-only. Inspection completes; extraction does not. |
| Exit 1 on `extract` of a directory | Extraction reads single files. Inventory directories with `inspect DIR`. |
| Inventory reports the operation as unavailable | Linux (`/proc/self/mountinfo`) and macOS (local `fstatfs` and `st_dev` checks) support directory inventory. Run it on Linux or macOS. |
| Inventory exits 2 with `symlink_skipped` or `cross_mount_skipped` | Safety rules skipped those entries. Do not expect their reports. |
| Inventory rejects the root as non-local | Network mounts such as NFS or CIFS are rejected by design. Copy files to a local filesystem. |
| macOS inventory rejects `/tmp` or `/var` as a symbolic link | `/tmp` and `/var` are macOS symbolic links to `/private/tmp` and `/private/var`. Pass the real path under `/private/tmp` or `/private/var`. |
| macOS inventory emits `cloud_placeholder_skipped` (`Partial`) | Glassbox skips iCloud or FileProvider dataless placeholders (`SF_DATALESS`) without triggering a network download. |
| Exit 2 (CLI) or `{ ok: true, value }` with `status: "partial"` / `"unsupported"` (`glassbox-wasm`) and `needs_ocr` | Selected PDF pages require OCR (native CLI also writes `OCR needed on PDF pages ...` to stderr on text/Markdown), or input is a standalone raster / image-only iWork file. Run `glassbox parse FILE --target-pages <ordinals>` for native OCR, or route those pages to external OCR. |
| Exit 2 with `pdf_thumbnail_unsupported` on `--thumbnail` | Pure-Rust `inspect`/`extract` does not render PDF pages (or PDF-only iWork `QuickLook/Preview.pdf` thumbnails). Destination was left untouched; run `glassbox screenshot FILE` to render PDF pages. |
| Stderr warning about deprecated `--probe-ocr`, `--identify`, or `--ocr-language` on `extract` | Local OCR flags on `extract` are deprecated and no longer run OCR. Drop them for pure-Rust extraction, or switch to `glassbox parse` for native OCR. |
| Browser `glassbox-wasm` returns `{ ok: false, error: { code: "input_too_large" } }` | Pre-copy boundary rejection (no report produced; 0 bytes copied) because input exceeded the `64 MiB` default. Pass `maxInputBytes` up to `256 MiB` if worker memory permits, or process on native CLI. |
| Native `glassbox parse` reports missing `eng.traineddata` or another `.traineddata` pack | Install Tesseract language data and set `TESSDATA_PREFIX`, or use `install-helpers.py --tess-lang` with `--run`. See [Optional dependencies](../DEPENDENCIES.md). |
| `metadata_cap_exceeded` or `content_limit` diagnostics | A fixed cap applied. Output is partial and disclosed. Caps are not configurable. |
| Report says `text_layer: unknown` on PDF `inspect` | Pure-Rust PDF inspection never reads page prose and leaves unsubstantiated `text_layer`/`ocr` as `unknown`. Run `glassbox extract` to identify `pages_needing_ocr`. |
| Process exits 1 when stdout closes early | This is expected behavior, not a crash. Keep the pipe open or read the output. |
| Encrypted file yields no content | Passwords and DRM are not bypassed. Use the password-removed original. |
| `--format` rejected in batch mode | Batch output is JSONL. Drop `--format`, `--pretty`, and `--thumbnail`. |
| Exit 1 with an input-stage diagnostic | The file could not be opened or read, for example by permissions. Fix read access, then retry. |
| `media_helper_missing` diagnostic for `ffmpeg` or `ffprobe` | Install FFmpeg or point `GLASSBOX_FFMPEG` and `GLASSBOX_FFPROBE` at executable paths. See [Optional dependencies](../DEPENDENCIES.md). |
| `asr_asset_missing` for Whisper ONNX model files | Put `encoder_model[_int8].onnx`, `decoder_model_merged[_int8].onnx`, `generation_config.json`, and `vocab.json` in `model_dir` (or `model_dir/onnx/`). |
| `asr_asset_missing` for ONNX Runtime (`libonnxruntime`) | Set `ORT_DYLIB_PATH` to `libonnxruntime.so` or `libonnxruntime.dylib`, or install the cached runtime via `glassbox parse models pull ocria-nano`. |
| `asr_config_failed` on `--asr-device cuda` | CUDA refuses silent CPU fallback. Rebuild `glassbox-cli` with `--features whisper-onnx-cuda`, or pass `--asr-device cpu`. |
| Exit 64 on ambiguous ASR environment variables | Both `GLASSBOX_ASR_URL` and `GLASSBOX_ASR_MODEL_DIR` are set without a backend selector. Set `--asr-backend` or `GLASSBOX_ASR_BACKEND` (`openai` or `whisper-onnx`). |
| Compile error enabling `--features magika` with default features | Default `whisper-onnx` and optional `magika` pin incompatible `ort` versions. Build with `--no-default-features --features magika` for the CLI without LiteParse. Use `--no-default-features --features native-parse,magika` to include native parsing and rendering. |

## Diagnostics first

Every failure lands in `metadata.diagnostics` with a stage and a code. Read them before the content. When you report a problem, include the command, the exit code, and the diagnostics. Never upload private documents or raw reports.

## Where to go next

- [CLI reference and parsing](cli.md): the full `parse` surface and every flag.
- [Metadata inspection](inspect.md) for OCR advice without OCR.
- [Content extraction](extract.md) for selection and coverage.
- [Automation and directory inventories](automation.md) for batch failures.
