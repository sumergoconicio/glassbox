---
schema: "chai.metadata/v2"
id: "01M8A8KCH8J8GPJAW1JN0BTZ9S"
type: "documentation"
title: "CLI reference and parsing"
tags: ["cli", "reference", "parsing", "inspect", "extract", "screenshot", "ocr", "thumbnails", "migrations", "modelfit"]
---
# CLI reference and parsing

`glassbox` is one executable with seven top-level commands.
The runtime `--help` output of your build is the authoritative reference.

## Command surface

| Command | Purpose |
| --- | --- |
| `glassbox parse FILE [ARGS]` | Upstream LiteParse parsing and native built-in Tesseract OCR. Includes `glassbox screenshot` for PDFium page rendering. |
| `glassbox inspect PATH` | Pure-Rust schema v3 metadata-only inspection (file or directory; zero PDFium or OCR). |
| `glassbox extract PATH` | Pure-Rust offline schema v3 content extraction (zero PDFium, Tesseract, or LibreOffice) with rich GFM `bodymatter:v1` Markdown and explicit PDF OCR-needed slots, plus opt-in FFmpeg media extraction. |
| `glassbox models SUBCOMMAND` | Manage persistent model endpoints and capability bindings (`models.json`). |
| `glassbox calc SUBCOMMAND` | Estimate local LLM memory fit, context capacity, and inference speed (`modelfit`). |
| `glassbox sysinfo [OPTIONS] [SUBCOMMAND]` | Passive offline hardware telemetry, bounded watch/history/alerts, zero-install SSH/HTTP fleet polling, profile export, fleet LLM placement, and lazy read-only serving. |
| `glassbox defaults` | Print the upstream library default configuration as JSON. |

The default build includes the full command set.
The [build without LiteParse](installation.md#build-the-cli-without-liteparse) exposes `inspect`, `extract`, `models`, `calc`, and `sysinfo`.

## Upstream parsing and rendering: `parse` and `screenshot`

`glassbox parse` and `glassbox screenshot` route directly to the upstream CLI without changes.
Use `glassbox parse` for native built-in Tesseract OCR on scanned PDFs or raster images.
Use `glassbox screenshot` for PDFium page rendering.
They preserve every upstream command, option, default, exit status, and output file.
Hidden and future upstream commands work through automatic discovery.

```sh
"$GLASSBOX" parse /path/to/scanned.pdf --target-pages 4
"$GLASSBOX" screenshot /path/to/document.pdf --target-pages 1
"$GLASSBOX" parse --help
```

Nested commands keep their upstream names, such as `glassbox parse is-complex /path/to/document.pdf`.
Help and error labels show Glassbox branding while output and attribution remain upstream.
Downstream flags do not apply to `parse` or `screenshot`.

## Inspection: `inspect`

| Flag | Meaning |
| --- | --- |
| `PATH` | File or directory to inspect. Required without `--batch`. |
| `--batch` | Read one `{"id":...,"path":"..."}` JSON request per stdin line. Conflicts with `--pretty`, `--format`, and `--thumbnail`. |
| `--output-dir DIR` | Save a content-free Markdown summary and a v3 JSON report per file atomically (`0600`) into a `0700` directory without overwriting. Rejects symbolic-link components; on macOS, depth-0 root-owned OS aliases (`/var -> private/var` and `/tmp -> private/tmp`) step atomically through `/private/<name>` with `O_NOFOLLOW`, while all deeper or non-OS symlinks remain rejected. |
| `--recursive` | With a directory, recurse into same-mount real subdirectories. Links and other mounts are skipped. |
| `--jobs N` | Concurrent worker limit from 1 to 32. Default 1. Shared file budget. |
| `--thumbnail PATH` | Write one bounded thumbnail for eligible raster or embedded previews (no OCR; off by default). Valid PDFs and PDF-only iWork packages return `pdf_thumbnail_unsupported` (`partial`, exit 2) with destination untouched; use `glassbox screenshot`. |
| `--thumbnail-max-edge N` | Thumbnail edge cap in pixels. Default 320. Range 1–4096. |
| `--format` | `json` (default), `text`, or `markdown`. Text and Markdown print content-free v3 summaries. |
| `--pretty` | Indent JSON output. Single-file JSON only. |
| `--full-hash` | Stream full SHA-256 even for files larger than 128 MiB. Works in single-file, directory, and batch modes. |
| `--verbose` | Include reader `provenance` and tracked `structure.model.sources` in v3 JSON and summary outputs. Works in single-file, directory, and batch modes. |
| `--no-companions` | Disable local sibling companion reads (`config.json`, `README.md`, index manifests), shard stats, and ONNX `external_data` stat checks. Works in single-file, directory, and batch modes. |

File inspection never returns body text, row values, tensor weights, or OCR output.
Files up to 128 MiB receive `file.sha256`.
Larger files receive a `glassbox-sampled-sha256/v1` `file.fingerprint` unless `--full-hash` is set.
Every admitted file uses one pinned read-only descriptor across hashing, detection, and structural parsing.
Unless `--no-companions` is set, single-file, directory, and batch inspection share one bounded `DirCompanionCache` (up to 64 directories) per command.

Explicit file paths reject disallowed symlinks with `input_symlink_rejected`.
One narrow exception admits a repo-local Hugging Face snapshot model leaf (`models--<org>--<repo>/snapshots/<rev>/<model>` for `.safetensors`, `.gguf`, or `.onnx`).
The one-hop link must target a same-device (`st_dev`) regular file at verbatim `../../blobs/<blob>`.
Glassbox preserves the logical snapshot path and rechecks the link binding after reading.
Single regular-file inspection also works on SSHFS mounts; directory inventory requires an approved local filesystem root.
On macOS, Glassbox holds `NoMaterializeGuard` (`IOPOL_MATERIALIZE_DATALESS_FILES_OFF`) across single-file, `--batch`, direct library, and directory inspection.
Pre-open `SF_DATALESS` checks use `fstatat(..., AT_SYMLINK_NOFOLLOW)` without opening leaves.
Post-open checks read `st_flags` from the opened descriptor (`is_dataless_descriptor`), preventing cloud hydration of models and companions.

Directory inspection emits ordered JSONL carrying schema v3 inspect reports.
By default it scans immediate regular files only; add `--recursive` for same-mount subdirectories.
Directory inventory applies the same repo-local Hugging Face leaf exception and adds Linux descriptor `mnt_id` checks.
It rejects remote or FUSE roots with `non_local_root_rejected`.
Inventory classifies rejected Hugging Face leaves distinctly as `cloud_placeholder_skipped`, `cross_mount_skipped`, or `symlink_skipped`.
Directory inspection rejects `--pretty`, `--thumbnail`, and non-JSON `--format` with exit 64.
Saved `--output-dir` artifacts must sit outside the scanned directory.

## Extraction: `extract`

| Flag | Meaning |
| --- | --- |
| `PATH` | File to extract. Required without `--batch`. |
| `--pages [SELECTION]` | Select native units. Bare flag: first five. Integer: first N. Ranges: `3-7,10`. |
| `--max-pages N` | Deprecated alias for `--pages N`. Conflicts with `--pages`. |
| `--no-ocr` | Deprecated compatibility flag (stays quiet; `extract` never runs OCR). Conflicts with `--probe-ocr` and `--identify`. |
| `--ocr-language LANG` | Deprecated compatibility flag (retained for one migration period; no longer runs OCR). Explicit command-line use emits one deprecation warning per invocation pointing to `glassbox parse`. |
| `--identify` | Deprecated compatibility flag (retained for one migration period; no longer runs OCR). Emits one deprecation warning per invocation pointing to `glassbox parse`. |
| `--probe-ocr` | Deprecated compatibility flag (retained for one migration period; no longer runs OCR). Emits one deprecation warning per invocation pointing to `glassbox parse`. |
| `--max-tokens N` | Bound whitespace-delimited word tokens. Not model subword tokens. |
| `--max-chars N` | Bound output characters. Default 67,108,864. Fixed reader caps still apply. |
| `--max-units N` | Bound processed preview or probe units. Default 5. |
| `--thumbnail PATH` | Save a bounded thumbnail for eligible raster or embedded previews alongside extraction. Valid PDFs and PDF-only iWork packages return `pdf_thumbnail_unsupported` (`partial`, exit 2) with destination untouched; use `glassbox screenshot`. |
| `--thumbnail-max-edge N` | Thumbnail edge cap in pixels. Default 320. Range 1–4096. |
| `--packet` | Deprecated. Schema v3 `content.units` carries the extracted payload. |
| `--output-dir DIR` | Save Markdown content (byte-for-byte identical to stdout `--format markdown`) and a v3 JSON report atomically (`0600`) without overwriting. Existing directories must have mode `0700` or stricter; missing directories are created with mode `0700`. Rejects symbolic-link components; on macOS, depth-0 root-owned OS aliases (`/var -> private/var` and `/tmp -> private/tmp`) step atomically through `/private/<name>` with `O_NOFOLLOW`, while all deeper or non-OS symlinks remain rejected. |
| `--full-hash` | Stream full SHA-256 for embedded metadata even above 128 MiB. |
| `--verbose` | Include reader and extraction `provenance` in v3 JSON reports. |
| `--no-markers` | Suppress only generated `bodymatter:v1` comment lines from stdout Markdown and saved `.md` artifacts. Keeps anti-forgery escaping and rich Markdown formatting. |
| `--no-frontmatter` | Omit `schema: "glassbox:v1"` YAML frontmatter from `--asr` Markdown stdout and saved `.md` files. |
| `--imagegrid [MODE]` | Generate a video contact sheet: `default` (5x5), `adaptive` (1–10 rows), or `custom`. |
| `--every-seconds N` | Fixed interval in seconds for `--imagegrid custom` (or bare `--imagegrid`). Capped at 250 tiles. |
| `--quality` | Use 360x202 contact-sheet cells (1,920 px wide). Default with `--imagegrid`. Conflicts with `--performance`. |
| `--performance` | Use 240x134 contact-sheet cells (1,280 px wide). Conflicts with `--quality`. |
| `--imagegrid-format FMT` | Contact-sheet encoding: `jpg` (default under `--output-dir`) or `png`. |
| `-o`, `--output PATH` | Explicit `.jpg`, `.jpeg`, or `.png` file path for single-file `--imagegrid`. Rejected with `--batch`. |
| `--asr [MODE]` | Transcribe audio: `short` (default, VAD up to 60 s), `adaptive` (30 s every 15 min), or `full`. |
| `--extract-audio [FMT]` | Save full audio to `<stem>-extract.<ext>` in `--output-dir`: `wav` (default), `flac`, `m4a`, or `opus`. |
| `--asr-backend KIND` | Explicit ASR backend override: `openai` or `whisper-onnx`. |
| `--asr-url URL` | OpenAI-compatible ASR API base URL override. |
| `--asr-model ID` | OpenAI-compatible ASR model identifier override. |
| `--asr-api-key-env VAR` | Environment variable name holding the Bearer API key. Rejects raw secrets with exit 64. |
| `--asr-protocol PROTO` | OpenAI-compatible wire protocol: `transcriptions` (default) or `chat`. |
| `--asr-model-dir PATH` | Local Whisper ONNX model directory override. |
| `--asr-device DEV` | Local Whisper ONNX device override: `cpu` (default) or `cuda`. |
| `--asr-language LANG` | Optional BCP-47 or ISO language hint sent to the ASR backend. |
| `--format FORMAT` | `json` (default, schema v3 extract report with PDF-only `page_count` and `pages_needing_ocr`), `text` (coverage line plus plain `[unit N ...]` blocks, including empty headers for OCR-needed PDF pages), `markdown` (offline rich GFM Markdown with `bodymatter:v1` markers unless `--no-markers` is set), or `csv` (full RFC 4180 spreadsheet export for `.numbers`, `.xlsx`, `.xlsm`, `.xlsb`, `.xls`, `.ods`, `.csv`, and `.tsv`; prints pure CSV on stdout for single-sheet workbooks, `# Sheet N: <name>` sections for multi-sheet stdout, or one create-new `.csv` file per sheet under `--output-dir`). |
| `--batch`, `--jobs N`, `--pretty` | Same flags as `inspect`. `--batch` preserves pinned admission, rich Markdown rendering, `--output-dir` parity, and severity-ordered exit codes. |

Selection, format, and limit rules:

- Selection indices are one-based, inclusive, deduplicated, and returned in source order (preserving ordinal holes when earlier source parts are omitted).
- Place `PATH` before bare `--pages`, `--imagegrid`, `--asr`, or `--extract-audio` (or use `--flag=value`). Otherwise Glassbox parses `PATH` as a flag value.
- A bare count above the document total completes with all available units and exits 0. An explicit range wholly past the document total fails with exit 1.
- **Pure-Rust PDF extraction and OCR slots**: `glassbox extract` uses pure Rust (`lopdf` and `pdf-inspector`) with zero PDFium or Tesseract OCR. A clean selected PDF slice (even when scanned pages exist outside the slice) returns `status: "complete"`, `pages_needing_ocr: []`, and exit 0. Any selected scanned or undecodable PDF page (including all-scanned PDFs) returns `status: "partial"`, exit 2, unit `status: "ocr_needed"`, `text: null`, diagnostic `needs_ocr`, and column-zero marker `<!-- bodymatter:v1 <page number="N" ... origin="native" completeness="partial" status="ocr_needed" placeholder="OCR needed."/> -->`. On text and Markdown output (including `--no-markers`, saved single output, and batch `--output-dir` in output order), Glassbox prints `OCR needed on PDF pages <ordinals> of <total>. Use glassbox parse or external OCR.` to stderr. Pure JSON stdout and non-saved batch JSONL keep stderr clean.
- **Standalone raster and image-only iWork extraction**: Returns `status: "unsupported"`, `completeness: "unavailable"`, diagnostic `needs_ocr`, and exit 2. Route raster files to `glassbox parse` and image-only iWork previews to OCR.
- **PDF and iWork thumbnails**: Valid PDF `--thumbnail` returns `pdf_thumbnail_unsupported` (`status: "partial"`, exit 2) without opening or modifying the target path, directing callers to `glassbox screenshot`. For Apple iWork packages, Glassbox prefers eligible embedded raster thumbnails (`QuickLook/Thumbnail.jpg`, `preview.jpg`, etc.); when `QuickLook/Preview.pdf` is the sole thumbnail source, it returns `pdf_thumbnail_unsupported` (`partial`, exit 2) with destination untouched while still extracting usable pure-Rust PDF preview text within preview bounds.
- **Deprecated `extract` OCR flags**: Default `extract` and explicit `--no-ocr` stay quiet. Explicit `--probe-ocr`, `--identify`, or command-line `--ocr-language` emits one deprecation warning per invocation directing callers to `glassbox parse`.
- **Binary presentation decks (`.ppt`, `.pps`, `.pot`)**: extract as one `document` unit without `<slide>` markers. A bare first-N count (`--pages 3`) saturates at 1 and exits 0; an explicit range reaching beyond unit 1 (`--pages 2-3`) fails with exit 1 (`unsupported_binary_deck_selection`).
- **Workbook previews vs full CSV export (`.xlsx`, `.xlsm`, `.ods`, `.xls`, `.xlsb`, `.numbers`)**: Markdown, text, and JSON outputs cap each worksheet preview at 6 non-empty rows (1 header plus up to 5 data rows) and 256 columns with `derived_preview` provenance (returning `status: "partial"` and exit 2 when truncated). Pass `--format csv` to export full RFC 4180 CSV tables across all rows (honoring `--pages` sheet selection, failing closed on confirmed encryption, and writing per-sheet `.csv` files under `--output-dir`).
- **Unsupported templates and inspect-only formats**: Out-of-scope spreadsheet templates (`.xltx`, `.xltm`, `.ots`), AI models, and Arrow/Feather files return `status: "unsupported"` (exit 2) with empty content units.
- **Terminal locks and caps**: Confirmed encryption (`readiness.encrypted: "locked"`), duplicate ZIP entries, and admission rejections fail immediately with `status: "failed"` (exit 1). Safety-limit truncation (including unified PDF GFM retention bounds of depth `32`, `100,000` events, and `64 MiB` bytes) and unit or resource caps return `status: "partial"` (exit 2) with verified units and no looser retry.
- `--extract-audio` requires `--output-dir`. It runs standalone or with `--asr full` only, and exits 64 with `--asr short` or `--asr adaptive`.
- `glassbox inspect` rejects all media flags with exit 64.
- See [Formats and limits](formats.md) for native units per format and [Content extraction](extract.md) for rich Markdown, budgeting, recovery, and media workflows.

### Common extraction examples

```sh
# Offline rich GFM Markdown from Word/ODF/RTF (zero LibreOffice) and save to a 0700 directory
mkdir -m 0700 -p ./out
"$GLASSBOX" extract /path/to/report.docx --format markdown --output-dir ./out
"$GLASSBOX" extract /path/to/memo.rtf --format markdown --no-markers

# Select specific slides from modern presentations; binary decks saturate bare first-N at 1
"$GLASSBOX" extract /path/to/deck.pptx --pages 2-3 --format markdown
"$GLASSBOX" extract /path/to/legacy.ppt --pages 3 --format markdown

# Bounded 6x256 workbook preview vs full RFC 4180 CSV export
"$GLASSBOX" extract /path/to/budget.xlsb --format markdown
"$GLASSBOX" extract /path/to/budget.numbers --format csv --output-dir ./out
"$GLASSBOX" extract /path/to/budget.xlsx --pages 1 --format csv

# Pure-Rust PDF extraction (digital Markdown/text, OCR-needed slots) vs native OCR and rendering
"$GLASSBOX" extract /path/to/paper.pdf --format markdown
"$GLASSBOX" extract /path/to/paper.pdf --pages 1-3 --format text
"$GLASSBOX" parse /path/to/scanned.pdf --target-pages 4
"$GLASSBOX" screenshot /path/to/paper.pdf --target-pages 1
```

## Model configuration: `models`

`glassbox models` manages named OpenAI-compatible endpoints and capability bindings without storing raw API keys.

| Command | Purpose |
| --- | --- |
| `glassbox models endpoint add NAME --base-url URL [--api-key-env VAR]` | Add or replace a named OpenAI-compatible HTTP endpoint. |
| `glassbox models endpoint list [--format text\|json]` | List saved endpoints without reading secret values. |
| `glassbox models endpoint remove NAME [--force]` | Remove an endpoint. Fails with exit 64 if bound unless `--force` is set. |
| `glassbox models bind CAPABILITY --endpoint NAME --model ID [--protocol transcriptions\|chat]` | Bind a capability (such as `asr`) to a saved HTTP endpoint. |
| `glassbox models bind CAPABILITY --local-onnx --model-dir PATH [--device cpu\|cuda]` | Bind a capability to a local offline ONNX model directory. |
| `glassbox models unbind CAPABILITY` | Remove a capability binding. |
| `glassbox models show [CAPABILITY] [--format text\|json]` | Show endpoints and bindings without printing secret values. |

Configuration storage and security rules:

- Config path order: `$GLASSBOX_CONFIG_DIR/models.json`, then `$XDG_CONFIG_HOME/glassbox/models.json`, then `~/.config/glassbox/models.json`.
- Glassbox creates missing config directories with mode `0700` and writes `models.json` atomically with mode `0600`.
- `--api-key-env` accepts only an environment variable identifier matching `^[A-Za-z_][A-Za-z0-9_]*$` and rejects raw keys with exit 64.

### Media and ASR environment variables

ASR resolution follows strict `CLI > env > models.json` precedence.
Setting both `GLASSBOX_ASR_URL` and `GLASSBOX_ASR_MODEL_DIR` without `--asr-backend` or `GLASSBOX_ASR_BACKEND` fails closed with exit 64.

| Variable | Purpose |
| --- | --- |
| `GLASSBOX_CONFIG_DIR` | Override the directory that stores `models.json`. |
| `GLASSBOX_ASR_BACKEND` | Select ASR backend (`openai` or `whisper-onnx`). |
| `GLASSBOX_ASR_URL` | OpenAI-compatible ASR API base URL. |
| `GLASSBOX_ASR_MODEL` | OpenAI-compatible ASR model identifier. |
| `GLASSBOX_ASR_API_KEY_ENV` | Environment variable name holding the Bearer API key. |
| `GLASSBOX_ASR_PROTOCOL` | OpenAI-compatible wire protocol (`transcriptions` or `chat`). |
| `GLASSBOX_ASR_TIMEOUT_SECS` | Per-window HTTP read timeout in seconds. Default `120`. |
| `GLASSBOX_ASR_MODEL_DIR` | Local Whisper ONNX model directory path. |
| `GLASSBOX_ASR_DEVICE` | Local Whisper ONNX execution device (`cpu` or `cuda`). |
| `GLASSBOX_FFMPEG`, `GLASSBOX_FFPROBE` | Override `ffmpeg` and `ffprobe` executable paths. |
| `GLASSBOX_FFMPEG_IO_TIMEOUT_SECS` | Idle-read timeout in seconds for piped FFmpeg audio streams. Default `30`, clamped to `1..=600`. |
| `ORT_DYLIB_PATH` | Override the ONNX Runtime shared library path (`libonnxruntime.so` or `libonnxruntime.dylib`). |

## Inference calculator: `calc modelfit`

Run `glassbox calc modelfit <TARGET> [FLAGS]` to size local LLM memory fit, chat length, and speed before downloading weights.
Glassbox needs no local inference runtime to run this check.

```sh
"$GLASSBOX" calc modelfit https://huggingface.co/Qwen/Qwen2.5-32B-Instruct
"$GLASSBOX" calc modelfit /path/to/model --offline --host psychedervish --format json
```

| Argument or flag | Meaning |
| --- | --- |
| `<TARGET>` | Hugging Face URL (`https://huggingface.co/org/repo`), repo ID (`org/repo`), or local model file or directory. |
| `--ctx <CTX>` | Target per-request context length. Accepts integers or binary suffixes (`8k`, `32k`, `128k`, `1m`). Default `32768`. |
| `--chats <CHATS>` | Target simultaneous chats or concurrent sequences (`>= 1`). Alias: `--concurrency`. Default `1`. |
| `--engine <ENGINE>` | Static allocator model: `llamacpp` (default, unified KV cache), `llamacpp-partitioned`, `vllm`, or `mlx`. |
| `--compare-engines` | Append companion engine comparison rows (for example, `vllm` alongside `llamacpp`). |
| `--kv-quant <KV_QUANT>` | Optional KV cache override: `f16`, `fp8`, `q8_0`, `q4_0`, or `mlx-4bit`. Defaults follow `--engine` and host support. |
| `--host <HOST>` | Named host profile from the embedded or `--profile-file` registry (11 built-in profiles, such as `psychedervish` or `rtx-4090-24g`). |
| `--vram <VRAM>` | Manual discrete GPU VRAM override (for example, `12G` or `24GiB`). |
| `--ram <RAM>` | Manual host system RAM override (for example, `32G` or `64GiB`). |
| `--unified <UNIFIED>` | Manual unified memory pool override (for example, `48G` or `128GiB`). |
| `--task <TASK>` | Reference task profile: `chat` (8K in + 4K out, overrides reasoning auto-detection) or `reasoning` (20K in + 25K thinking and visible out). Auto-detects reasoning when omitted. |
| `--no-mmap` | Model startup memory duplication when memory mapping is disabled. |
| `--format <FORMAT>` | Output format: `text` (default, 99-column jargon-free table) or `json` (`ProjectionReport` schema v1 JSON). |
| `--verbose` | Append engineering pool math, bottleneck regimes, and latency breakdowns in text output. JSON output stays unchanged. |
| `--offline` | Forbid all network access. Rejects remote Hugging Face targets with exit 1. |
| `--profile-file <PATH>` | Optional custom `hardware_profiles.json` registry override (UTF-8 JSON, max 4 MiB). |

Default `--kv-quant` selection follows `--engine`:
- `llamacpp` and `llamacpp-partitioned` default to `q8_0`.
- `vllm` defaults to `fp8` on FP8-capable hosts, otherwise `f16`.
- `mlx` defaults to `mlx-4bit`.

Flag conflicts and validation rules:

- `--host` conflicts with `--vram`, `--ram`, and `--unified`. Choose either `--host` or manual capacity flags.
- `--unified` conflicts with `--vram` and `--ram`. Use `--unified` for shared memory, or `--vram` and `--ram` for discrete GPUs.
- On a probed unified host, pass both `--vram` and `--ram` to model a discrete GPU, or pass `--unified`.
- `--kv-quant` must match `--engine`. `llamacpp` and `llamacpp-partitioned` allow `f16`, `q8_0`, and `q4_0`. `vllm` allows `f16` and `fp8`; `mlx` allows `f16` and `mlx-4bit`.
- `--ctx` and `--chats` require positive values (`>= 1`).
- `--offline` rejects remote Hugging Face URLs and repo IDs before starting the network client. Pass a local path instead.
- Remote fetches allow only HTTPS port 443 to public IP addresses on `huggingface.co`, `*.huggingface.co`, and `*.hf.co`. Each command shares a 4 MiB, 12-request, and 20-second aggregate metadata budget. Within that budget, Glassbox resolves root and nested `*.safetensors.index.json` files (up to 4 indexes). Glassbox withholds remote weight files that omit size metadata and blocks directories whose Safetensors index is incomplete, unsized, or unresolved.
- Set `HF_TOKEN` (fallback `HUGGING_FACE_HUB_TOKEN`) to read gated repositories. Glassbox sends this token only to `huggingface.co` and strips it on CDN redirects.
- Local paths reject symlinked directory components and disallowed symlinks, using the same Hugging Face snapshot leaf exception as `inspect`.
- Targeting an explicit local GGUF file reads geometry from that GGUF header before any sibling `config.json`. For local split GGUF checkpoints, Glassbox reads bounded headers across all shards without reading weight payloads.

### `calc modelfit` exit codes and recovery

| Outcome | Exit code | Recovery action |
| --- | ---: | --- |
| Valid calculation (including `Does not fit` rows) | 0 | Read stdout table or JSON report; no retry needed. |
| Invalid arguments, flag conflict, `--offline` remote target, or invalid registry file | 1 | Read stderr, remove conflicting flags or fix registry JSON, and re-run. |
| Missing, symlink-rejected, corrupt, gated, or unreachable target, or insufficient geometry | 2 | Check local path or repo ID, set `HF_TOKEN` for gated repos, or point to `config.json` or a GGUF file. |

See [Reports](reports.md#inference-calculator-reports-calc-modelfit) for text columns and schema v1 JSON fields.
See [Automation](automation.md#offline-and-ci-model-fit-checks-calc-modelfit) for offline CI workflows and custom registries.

## System telemetry and fleet inspection: `sysinfo`

Run `glassbox sysinfo` to inspect local hardware identity, capacity pools, sensors, power, and network posture offline.
A plain invocation reads no configuration files (`sysinfo.json`, `fleet.json`, `models.json`), writes no files, opens no network sockets, wakes no suspended GPUs, and spawns no child processes.
Every side effect (sampling sleep, posture walks, external IP lookup, history recording, rules, alert sinks, fleet polling, and HTTP serving) requires an explicit flag.

```sh
# Passive offline local snapshot (text or glassbox.sysinfo/v1 JSON)
"$GLASSBOX" sysinfo
"$GLASSBOX" sysinfo --format json --select 'hw:local:L2:power:*'

# Local paired delta rates and bounded JSONL watch
"$GLASSBOX" sysinfo --sample 200ms --format json
"$GLASSBOX" sysinfo --watch --format jsonl --interval 5s --window 5m --max-ring-mb 32

# Export a bare HardwareProfileRegistry v1 file for `calc modelfit`
mkdir -m 0700 -p ./out
"$GLASSBOX" sysinfo --export-profile --output-dir ./out
"$GLASSBOX" calc modelfit /path/to/model --offline --profile-file ./out/hardware_profiles.json --host local
```

### `sysinfo` subcommands and flags

| Subcommand or flag | Meaning |
| --- | --- |
| *(no flags)* | Passive local instant snapshot to stdout as plain text (40 ms soft collection budget). |
| `--format text\|json\|jsonl`, `--json`, `--pretty` | Output format. `--json` aliases `--format json`. `--pretty` applies to single JSON documents only. `--format jsonl` emits one compact `glassbox.sysinfo/v1` line per round. |
| `--output-dir <DIR>` | Publish one-shot snapshot JSON (`sysinfo.json`), profile registry (`hardware_profiles.json`), or report (`report.{txt,json,jsonl}`) under an anchored `0700` directory with exclusive `0600` no-overwrite files. Text reports print the saved path; machine modes retain the payload on stdout. Returns `Unsupported` on Windows. |
| `--select <GLOBS>` | Up to 32 comma-separated HwRAM globs (`hw:<fleet>:<layer>:<noun>:<host>[:<entity>[:<sub_plane>]]`, max 4096 bytes). Closes hardware dependencies once, hides dependency-only inputs, and rejects `L3` or unknown literals with exit 64. |
| `--sample <DUR>` | Local paired delta sample over `100ms..=60s` for CPU utilization, disk/network byte rates, and watts. Conflicts with `--watch` and fleet flags. |
| `--top <N>`, `--ports`, `--firewall`, `--external-ip` | Opt-in local snapshot/watch posture flags. `--top` accepts `1..=100` (short process names only; no arguments or environment). Process and socket walks cap at 4096 entries each. `--firewall` stays read-only with no `sudo`. `--external-ip` queries only `https://api.ipify.org` (2 s, 128 B max, public IP pinned). |
| `--watch`, `--interval <DUR>`, `--window <DUR>`, `--max-ring-mb <N>` | Bounded periodic streaming (`text` or `jsonl`; rejects `--format json` and `--output-dir`). Defaults: `5s` local / `10s` fleet interval (warns below `1s`), `5m` window (`>= interval`), `32` MiB arena (`1..=1024`). Computes L4 `oom_slope` (GiB/min) over at least three contiguous same-boot points. Exits cleanly on `q`, `SIGINT`, or `SIGTERM`. |
| `--record <PATH>`, `--max-file-mb <N>` | Append-only self-contained UTC JSONL history (snapshot/watch/fleet/fit). Requires local anchored storage and owner-only single-link `0600` files under a nonblocking exclusive sibling lock. Rotates exclusively before exceeding `--max-file-mb` MiB or after a torn tail; never truncates or deletes segments. |
| `report --from <PATH> --since <DUR>` | Offline bounded-memory rollup over one recorded history file up to its opening length. Summarizes up to 4096 series (count, min, mean, max, approximate log-bin p95 bounds), timeline gaps/reboots, and trapezoidal watt-hour energy (`kWh`) over covered spans. Accepts only format and `--output-dir` flags. |
| `--rules[=<PATH>]` | Load declarative rules from `sysinfo.json` (precedence: `$GLASSBOX_CONFIG_DIR`, `$XDG_CONFIG_HOME/glassbox`, `~/.config/glassbox`) or `<PATH>` (max 256 KiB, `schema_version: 1`, unique keys, max 128 rules, no interpolation or literal credentials). Evaluates built-in presets alongside explicit rules. |
| `--state-file <PATH>` | Opt-in locked atomic checkpoint file for scheduled one-shot rule continuity (snapshot/sample/fleet; conflicts with `--watch`). Persists pending delivery IDs before sink delivery and acknowledges success afterwards. |
| `--alert-dir <DIR>`, `--on-alert <CMD>`, `--webhook-url <URL>` | Opt-in independent alert transition sinks (snapshot/watch/fleet). `--alert-dir` publishes immutable `0600` JSON per event ID via private no-overwrite rules. `--on-alert` runs an absolute executable directly with JSON stdin (no shell, clean env, 2 s timeout). `--webhook-url` posts JSON to a local, private HTTPS, or verified encrypted tailnet origin (no redirects/proxies, 2 s timeout, 8 KiB reply cap; optional `webhook_token_env` from active `sysinfo.json`). |
| `fleet init [--dry-run] [--force]` | Read up to 256 KiB of `~/.ssh/config`, import literal `Host` aliases only (skipping wildcards, `!`, `Match`, and `Include`, never reading keys), preview without a TTY, and save selected aliases privately to `fleet.json`. |
| `--hosts <CSV>`, `--fleet`, `--timeout <DUR>` | Mutually exclusive fleet targets (up to 64 ordered hosts, 8 concurrent transfers). `--hosts` takes comma-separated literal SSH aliases. `--fleet` loads `fleet.json` (mixing `ssh` and `http` hosts). `--timeout` sets the hard per-host deadline (`250ms..=60s`, default `4s`). Stock `ssh` prefers installed `glassbox` and falls back to read-only POSIX collection only when `glassbox` is absent. Unix `--watch` owns foreground `ssh -MN` masters in a `0700` directory and cleans owned sockets on exit. |
| `--export-profile` | Emit bare `HardwareProfileRegistry` v1 JSON (local or configured fleet/hosts), round-tripped through schema v1 validation before publication. Rejects `--select`, `--fit`, `--record`, and `--watch`. |
| `--fleet --fit <TARGET>` | Resolve `<TARGET>` once on the controller (never sent remotely) and run paired static capacity and live headroom `calc modelfit` evaluations per host. Supports `--ctx` (default `32768`), `--chats` (default `1`), `--engine` (`llamacpp`, `llamacpp-partitioned`, `vllm`, `mlx`), and `--kv-quant` (`f16`, `fp8`, `q8_0`, `q4_0`, `mlx-4bit`). Rejects `--watch`, `--hosts`, `--select`, `--output-dir`, and `--export-profile`. |
| `--serve`, `--bind <ADDR>`, `--token-env <VAR>` | Exclusive lazy read-only HTTP/1 server exposing `GET /v1/sysinfo` only (max 16 connections, 8 KiB headers, 2 s read timeout, 1 MiB response cap, `Connection: close`, no upgrades/pipelining). Default bind `127.0.0.1:7420`, or `unix:<abs-path>` under a verified `0700` parent with a `0600` socket (refuses existing paths and unlinks only the owned inode). Rejects wildcards (`0.0.0.0`, `::`), public IPs, and direct LAN binds with exit 64. Non-loopback tailnet binds require `--token-env`, `serve.transport="tailnet"` + `serve.interface` in `sysinfo.json`, verified local tunnel interface, and interface-restricted ingress. Constant-time Bearer auth runs before cache, ring, or hardware reads. Coalesces concurrent reads with a 1 s monotonic cache and zero idle polling. |
| `--ring <DUR>`, `--idle-sleep <DUR>` | Optional lazy idle-sleeping ring sampler for `--serve` (accepts `--interval` and `--max-ring-mb`, `--ring >= --interval`). Starts only on the first authorized request, stops polling and clears baselines and rule continuity after `--idle-sleep` (default `15m`), and resumes fresh on the next authorized read. |

Durations use positive checked integers with unit `ms`, `s`, `m`, `h`, or `d` through `365d`.
For ordinary LAN access to `--serve`, terminate HTTPS at an operator-managed reverse proxy forwarding to authenticated loopback (`127.0.0.1:7420`) or `unix:<abs-path>`; Glassbox ignores `X-Forwarded-*` trust headers.

### Common `sysinfo` workflows

```sh
# Record periodic history and summarize power/memory offline
"$GLASSBOX" sysinfo --watch --interval 5s --record ./history.jsonl --max-file-mb 16 --format jsonl
"$GLASSBOX" sysinfo report --from ./history.jsonl --since 1h --format text

# Scheduled alerting with checkpointed rule continuity and private alert directory
"$GLASSBOX" sysinfo --rules --state-file ./sysinfo.state.json --alert-dir ./alerts --format json

# Zero-install SSH/HTTP fleet inspection and live model placement
"$GLASSBOX" sysinfo fleet init --dry-run
"$GLASSBOX" sysinfo --hosts node1,node2 --timeout 4s --format json
"$GLASSBOX" sysinfo --fleet --fit /path/to/model --ctx 32k --engine llamacpp

# Lazy authenticated loopback or Unix socket server with idle-sleeping ring
export GLASSBOX_SYSINFO_TOKEN="replace-with-strong-random-token"
"$GLASSBOX" sysinfo --serve --bind 127.0.0.1:7420 --token-env GLASSBOX_SYSINFO_TOKEN --ring 10m --idle-sleep 15m
"$GLASSBOX" sysinfo --serve --bind unix:/run/user/1000/glassbox-private/sysinfo.sock
```

### `sysinfo` exit codes and recovery

| Outcome | Exit code | Recovery action |
| --- | ---: | --- |
| Healthy snapshot, report, init, or valid calculation (including ordinary optional hardware absence or negative fit verdicts) | 0 | Consume stdout or saved artifact; no action required. |
| Degraded health, active alerts, or usable partial fleet/profile export (`ok: true`) | 2 | Inspect `health`, `alerts[]`, `warnings[]`, or per-host `status` fields; retry unreachable hosts if needed. |
| Operational, configuration, missing credential (`missing_credential`), policy, publication, history, state conflict, delivery, or total collection failure (`ok: false`) | 1 | Read `error.code` and `error.message`; verify config permissions (`0600`), set the named token env var, or fix destination path and re-run. |
| Invalid flags/mode conflict (`invalid_usage`), bad selector (`invalid_selector`), invalid env var name (`invalid_token_name`), or unsafe bind (`unsafe_bind`) | 64 | Run `glassbox sysinfo --help`, fix selector syntax or variable name, or switch `--bind` to loopback / `unix:` / verified tailnet. |

### `sysinfo` platform support tiers

| Platform | Native telemetry & build status | Known limits |
| --- | --- | --- |
| Linux x86-64 and ARM64 | Verified in default and `--no-default-features` builds (including live GB10 ARM64 UMA/NVML validation). | Full native procfs/sysfs, D3cold-gated hwmon/NVML, cgroup v2, RDMA, ControlMaster watch, and `0700`/`0600` private publication. |
| macOS (Apple Silicon) | Native Mach, `sysctl`, IOKit, Metal recommended working set, IOReport deltas, and bounded SMC paths implemented. | Hardware verification requires manual Apple Silicon runs; private SMC/IOReport channels degrade per field when restricted. |
| Windows | Compiles locally in both default and lean builds with Win32, DXGI, WDDM, and native network category probes. | Private `0700`/`0600` publication (`--output-dir`, `--alert-dir`, `--record`, `--state-file`) returns `Unsupported`, and Unix socket/ControlMaster reuse are unavailable. Full Windows CI remains tracked under `IDEA-016`. |

## Exit statuses

| Outcome | Downstream exit |
| --- | ---: |
| Complete requested operation | 0 |
| Partial result or unsupported operation | 2 |
| Operational failure | 1 |
| Invalid invocation | 64 |

Both native `glassbox inspect` and `glassbox extract` map final document status directly to process exit codes: `complete` exits 0, `partial` or `unsupported` exits 2, `failed` exits 1, and CLI usage or flag conflicts exit 64.
For native `extract`, exit 2 covers selected OCR-needed PDF pages (including all-scanned PDFs), standalone raster or image-only iWork `needs_ocr`, valid PDF or PDF-only iWork `--thumbnail` (`pdf_thumbnail_unsupported`), safety-limit truncation (including unified PDF GFM retention bounds), truncated 6x256 workbook previews, omitted parts, resource or unit caps, and unsupported formats or templates (`.xltx`, `.xltm`, `.ots`).
A clean PDF `--pages` subset exits 0 (`status: "complete"`, `pages_needing_ocr: []`) even when scanned pages exist outside the selected slice.
Exit 1 covers admission rejections, duplicate ZIP entries, confirmed encryption locks, invalid out-of-range or binary-deck selections (`unsupported_binary_deck_selection`), and fatal reader or cap errors (such as `metadata_cap_exceeded`).
Browser `glassbox-wasm` has no process exit code and uses a separate `Result<T>` envelope: every trustworthy document outcome — including `complete`, `partial` (selected OCR-needed PDF pages, safety-limit truncation), `unsupported` (standalone raster, image-only iWork), and document-level `failed` reports — returns `{ ok: true, value }` containing the canonical v3 report (`value.status` or `value.report.status`).
Only boundary or pre-copy admission failures where a trustworthy report cannot be produced (pre-init calls, non-`Uint8Array` input, invalid logical filename, invalid options or page grammar, `maxInputBytes` oversize rejection, or internal error) return `{ ok: false, error: { code, message, field? } }`, and `init()` failures reject its promise.
See [Reports](reports.md#downstream-exit-codes-inspect-and-extract) and [`glassbox-wasm`](../crates/litx-wasm/README.md#return-types-and-error-boundary).
`glassbox calc modelfit` uses exit codes `0` (valid), `1` (invalid flags or registries), and `2` (target or geometry error).
See [`calc modelfit` exit codes](#calc-modelfit-exit-codes-and-recovery).
`glassbox sysinfo` uses exit codes `0` (healthy), `2` (degraded, active alerts, or partial fleet/export), `1` (operational, config, credential, policy, history, state, publication, or delivery error), and `64` (invalid usage, selector, token variable name, or unsafe bind).
See [`sysinfo` exit codes](#sysinfo-exit-codes-and-recovery).
`glassbox parse` keeps upstream exit codes.
Batch runs aggregate by severity: invalid requests (64) beat failures (1), which beat partial results (2), which beat complete (0).
Reports print to stdout; diagnostics print to stderr or inside report JSON.
Intentional `--pages`, `--asr short`, and `--asr adaptive` subsets leave source coverage `partial` while the requested operation exits 0.

## Command and file collisions

Nested `parse` subcommands reserve their bare token.
Pass `./screenshot`, an absolute path, or `glassbox parse FILE` when a filename matches a subcommand.

## Migrations

| Old usage | Current behavior |
| --- | --- |
| `inspect --identify`, `--max-pages`, `--max-tokens`, `--max-chars`, `--probe-ocr`, `--no-ocr`, `--ocr-language`, `--packet`, `--no-markers`, and all media flags (`--imagegrid`, `--every-seconds`, `--quality`, `--performance`, `--imagegrid-format`, `--asr`, `--asr-*`, `--extract-audio`, `--no-frontmatter`) | Rejected with exit 64 and migration advice. Use `glassbox extract`. |
| `inspect` body previews | Removed. Inspection is metadata-only. Use `glassbox extract`. |
| `extract --probe-ocr`, `--identify`, `--ocr-language` | Deprecated for one migration period; no longer runs OCR. Explicit invocation emits one warning pointing to `glassbox parse`. Defaults and `--no-ocr` stay quiet. |
| `inspect --thumbnail` or `extract --thumbnail` on PDFs (or PDF-only iWork) | Returns `pdf_thumbnail_unsupported` (`status: "partial"`, exit 2) with destination untouched. Use `glassbox screenshot` to render PDF pages. |
| `extract --max-pages N` | Deprecated; maps to `--pages N` with a warning. |
| `extract --packet` | Deprecated; read v3 `content.units`. |
| Schema v1 or v2 `inspect` and `extract` reports | Schema v3 replaces v1 and v2 for `inspect` and `extract`. No `--schema 2` flag exists. `calc modelfit` emits `ProjectionReport` (schema v1). See [Reports](reports.md). |
| `litx` executable name | Retained as a compatibility alias binary for `glassbox`. Prefer `glassbox` in new commands and scripts. |

See [Automation](automation.md) for batch and directory rules.
See [Reports](reports.md) for JSON contracts: schema v3 for `inspect` and `extract`, and schema v1 for `calc modelfit`.
See [OCR and troubleshooting](ocr-and-troubleshooting.md) for OCR models, media helpers, and common errors.
