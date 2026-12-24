# Glassbox

> What's in the box?!

Glassbox parses, inspects, and extracts documents locally.
It also estimates local LLM memory fit, inspects host and fleet hardware telemetry offline, and compares live placement headroom before you download weights.
It reports file identity, structure, and system posture without cloud services.
It builds on [LiteParse](https://github.com/run-llama/liteparse) and adds a local triage layer.

This directory holds the isolated downstream workspace inside the Glassbox fork.

Build the native CLI from source or use the Web Worker package from a successful Glassbox CI run.
Downstream reports use schema version 3, sampled fingerprints above 128 MiB, and `bodymatter:v1` Markdown markers.
Read the [user guides](docs/README.md) for installation, commands, formats, and troubleshooting.

## Quickstart

Run these commands from the repository root, the parent of this directory.
Capture your real tool caches first, then build with an isolated, architecture-specific `HOME`.
This prevents stale foreign-architecture Tesseract archives and preserves existing caches.
See [Installation](docs/installation.md) for full build details.

```sh
CARGO_HOME="${CARGO_HOME:-$HOME/.cargo}"
RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.rustup}"
XDG_CACHE_HOME="${XDG_CACHE_HOME:-$HOME/.cache}"
BUILD_HOME="$PWD/extensionalities/target/build-home-$(uname -m)"
mkdir -p "$BUILD_HOME"
env HOME="$BUILD_HOME" CARGO_HOME="$CARGO_HOME" RUSTUP_HOME="$RUSTUP_HOME" \
  XDG_CACHE_HOME="$XDG_CACHE_HOME" CARGO_TARGET_DIR="$PWD/extensionalities/target" \
  cargo build --locked --release --manifest-path extensionalities/Cargo.toml --bin glassbox
GLASSBOX="$PWD/extensionalities/target/release/glassbox"
"$GLASSBOX" inspect extensionalities/fixtures/hello.txt --format text
```

The command exits 0.
The text summary starts with `Schema: 3`, then prints status, source, format, size, SHA-256, readiness, and counts.
It contains no body text.

### Prerequisites

Read [Installation](docs/installation.md) for toolchain, OCR data, platform coverage, and verification steps.
Choose the [build without LiteParse](docs/installation.md#build-the-cli-without-liteparse) for inspection, extraction, model configuration, memory estimates, and hardware/fleet telemetry (`sysinfo`) without native OCR or PDF rendering.
Use [the optional-dependencies guide](DEPENDENCIES.md) to preview and install 14 opt-in helpers, OCR language packs, and saved `--run` environments.
Read [Local build cleanup](docs/automation.md#local-build-cleanup) for disposable test and build trees.

## Usage

Glassbox handles five tasks:

| Task | Command | Output |
| --- | --- | --- |
| Parse and OCR like upstream LiteParse | `glassbox parse FILE [ARGS]` | Full upstream behavior, built-in Tesseract OCR, and `glassbox screenshot` for PDFium page rendering. |
| Triage a file without reading content | `glassbox inspect PATH` | Pure-Rust schema v3 identity, SHA-256 or sampled fingerprint, 25 format types, metadata, structure blocks (`pdf`, `office`, `geospatial`, `audio`, `archive`, `exif`, `shape`, `model`), and readiness (zero PDFium, FFmpeg, or OCR). |
| Extract document content | `glassbox extract PATH [--pages ...]` | Pure-Rust offline extraction (zero PDFium, Tesseract, or LibreOffice) as rich GFM `bodymatter:v1` Markdown, plain text, v3 JSON, or full RFC 4180 CSV (`--format csv`). Reports exact PDF `pages_needing_ocr` slots and routes OCR recovery to `glassbox parse` or external OCR. |
| Estimate local LLM fit | `glassbox calc modelfit TARGET` | 6-column memory fit, chat length, and speed table (or schema v1 JSON) for Hugging Face or local models. Requires no local inference runtime. |
| Inspect hardware, fleets, and live LLM fit | `glassbox sysinfo [OPTIONS]` | Offline passive hardware telemetry (`glassbox.sysinfo/v1`), bounded watch/history/alerts, zero-install SSH/HTTP fleet polling, `HardwareProfileRegistry` v1 export, paired static/live `--fleet --fit`, and lazy read-only `--serve`. |

Pass a directory to `glassbox inspect` for an ordered JSONL inventory.
Pass `--batch` to `inspect` or `extract` to read JSONL requests from stdin.
Pass `--no-companions` to `glassbox inspect` to disable sibling companion reads for AI models.
See the [CLI reference](docs/cli.md) for every flag and migration note.

### Read files in a browser

Download the `glassbox-wasm-package` artifact from a successful Glassbox CI run.
Load its ES module in a Web Worker and call `inspect` or `extract` with the file bytes and a logical filename.
Read the report status to distinguish complete output from an OCR-needed or otherwise partial result.
See the [browser package guide](crates/litx-wasm/README.md) for initialization and examples.

### Check local LLM fit before downloading

Run `glassbox calc modelfit` on a Hugging Face URL, repo ID, or local model path.
Glassbox reads only bounded metadata and needs no installed inference runtime.

```sh
"$GLASSBOX" calc modelfit https://huggingface.co/Qwen/Qwen2.5-32B-Instruct
"$GLASSBOX" calc modelfit /path/to/local-model-dir --offline --host psychedervish
```

The command exits 0 for every valid calculation, including when no version fits.
It prints a 3-field header and a 6-column table ready to paste into an AI agent.
Columns cover `Version`, `Download`, `Fit`, `Chat Length`, `Estimated`, and `Theoretical`.
Pass `--format json` for a schema v1 JSON report, or `--verbose` for per-pool memory details.
If a gated repository fails with exit 2, set `HF_TOKEN` or pass a local path with `--offline`.
If a command exits 1, fix the conflicting flag or invalid host profile reported on stderr.
Read the [CLI reference](docs/cli.md#inference-calculator-calc-modelfit) and [Reports](docs/reports.md#inference-calculator-reports-calc-modelfit) for flags and schemas.

### Inspect local hardware and fleets

Run `glassbox sysinfo` for an offline passive snapshot with zero config reads, zero disk writes, zero network egress, and zero GPU wakeups.
Add opt-in flags for paired rate sampling, bounded watch streams, append-only history rollups, declarative alerts, zero-install SSH/HTTP fleet checks, live placement fit, or lazy read-only serving.

```sh
"$GLASSBOX" sysinfo
"$GLASSBOX" sysinfo --sample 200ms --format json
"$GLASSBOX" sysinfo --export-profile --output-dir ./out
"$GLASSBOX" sysinfo --fleet --fit /path/to/local-model-dir
"$GLASSBOX" sysinfo --serve --bind 127.0.0.1:7420 --token-env GLASSBOX_SYSINFO_TOKEN
```

Exit `0` means healthy (including ordinary absent optional hardware), `2` means degraded health, active alerts, or usable partial fleet/export results, `1` means an operational/config/credential/publication error, and `64` means invalid flags, selector syntax, token variable name, or unsafe bind address.
Read the [CLI reference](docs/cli.md#system-telemetry-and-fleet-inspection-sysinfo) for every flag, selector, security boundary, and recovery action.

These older README sections live in the user guides:

- [<a id="inspect-before-extracting"></a>Inspect before extracting](docs/inspect.md)
- [<a id="extract-document-content"></a>Extract document content](docs/extract.md)
- [<a id="preview-data"></a>Preview data](docs/formats.md)
- [<a id="save-markdown-and-json"></a>Save Markdown and JSON](docs/extract.md)
- [<a id="process-json-lines"></a>Process JSON Lines](docs/reports.md)
- [<a id="read-completeness-and-provenance"></a>Read completeness and provenance](docs/reports.md)

## Format support and limits

Read [Formats and limits](docs/formats.md) for the 25 canonical format types (including `geospatial`), support matrix, and fixed caps.
Format identification never implies extraction support.

- **Pure-Rust document, iWork, email, web, markup, and subtitle extraction**: `glassbox inspect` and `glassbox extract` run in pure Rust (`lopdf 0.42.0`, `pdf-inspector 1.14.2`, pinned MIT `anydoc 0.2.5`, and pure-Rust parsers) with zero PDFium, Tesseract, FFmpeg, or LibreOffice dependency. They cover PDF, Office/ODF/RTF (`.docx`, `.docm`, `.dotx`, `.dotm`, `.odt`, `.ott`, `.doc`, `.dot`, `.rtf`, `.pptx`, `.pptm`, `.ppsx`, `.ppsm`, `.potx`, `.potm`, `.odp`, `.otp`, `.ppt`, `.pps`, `.pot`), Apple iWork (`.pages`, `.numbers`, `.key`), `.epub`, email (`.eml`, `.msg`), web and markup (`.html`, `.htm`, `.xhtml`, `.mhtml`, `.org`, `.adoc`, `.djot`, `.rst`, `.opml`), and subtitles (`.vtt`, `.srt`).
- **Explicit OCR and PDF rendering recovery**: Scanned PDF pages remain indexed in `content.units` as `status: "ocr_needed"`, listed in `pages_needing_ocr`, and marked with column-zero `bodymatter:v1` slots so callers route OCR to native `glassbox parse` or an external OCR service. PDF page rendering uses native `glassbox screenshot`.
- **Portable Rust byte API and browser WebAssembly**: `glassbox-inspect` exposes `inspect_bytes` and `extract_bytes`, and [`glassbox-wasm`](crates/litx-wasm/README.md) packages the same pure-Rust readers (including `format: "csv"`) as a bundler-free ESM + TypeScript Web Worker artifact (`glassbox-wasm-package` in CI).
- **Rich Markdown, plain text, and full CSV export**: `--format markdown` emits rich GFM Markdown with `bodymatter:v1` source markers. `--format text` emits coverage headers and plain-text units. `--format csv` (and WASM `format: "csv"`) exports complete RFC 4180 CSV tables for `.numbers`, `.xlsx`, `.xlsm`, `.xlsb`, `.xls`, `.ods`, `.csv`, and `.tsv` without the 6-row preview ceiling.
- **Bounded workbook previews**: Under Markdown, text, and JSON output, all six workbook formats (`.xlsx`, `.xlsm`, `.ods`, `.xls`, `.xlsb`, `.numbers`) cap previews at 6 non-empty rows (1 header plus up to 5 data rows) and 256 columns per sheet. Spreadsheet templates and add-ins (`.xltx`, `.xltm`, `.xlam`, `.ots`) remain unsupported for extraction.
- **Metadata-only formats**: Geospatial files (`geospatial`), CAD files, WordPerfect (`.wpd`/`.wp*`), AI models (`ai_models`), and Apache Arrow or Feather files (`tabular_data`) remain metadata-only (`identification_only`).
- **Safety boundary**: Glassbox is not a malware scanner or a security sandbox.

### Pinned upstream custody and platform coverage

- **Offline `anydoc` custody**: Glassbox vendors a byte-identical pinned MIT core of [`anydoc`](../firecrawl/anydoc/LICENSE) under `firecrawl/anydoc/` with its receipt in [`UPSTREAM.json`](UPSTREAM.json). Verify all tracked paths and SHA-256 digests offline with `python3 -B extensionalities/scripts/sync_anydoc.py --check`.
- **Platform coverage**:
  - **Linux ARM64**: verified locally on `glytchbot-1` across the default and lean release verification, `sysinfo` hardware/fleet/serve suites, and dogfood checks.
  - **Linux x86-64**: covered by the blocking GitHub Actions CI matrix (`.github/workflows/glassbox-ci.yml`, verified when CI runs on the branch).
  - **macOS (Apple Silicon)**: native `sysinfo` providers (Mach, `sysctl`, IOKit, Metal working set, IOReport) implemented; requires manual hardware verification and remains non-blocking for offline Office extraction gates.
  - **Windows**: `sysinfo` compiles locally in default and lean modes with per-field degradation and `Unsupported` private publication (`--output-dir`, `--record`, `--state-file`, `--alert-dir`); full Windows CI remains tracked under `IDEA-016`.

### Development checks

Run downstream checks from the repository root:

```sh
python3 -B extensionalities/scripts/sync_anydoc.py --check
cargo fmt --manifest-path extensionalities/Cargo.toml -p glassbox-cli -p glassbox-inspect -p glassbox-calc -p glassbox-wasm --check
cargo test --locked --manifest-path extensionalities/Cargo.toml --workspace
python3 -B extensionalities/scripts/ci.py check
```

Keep all downstream implementation inside `extensionalities/`.

### Downstream continuous integration

Moved to [Automation](docs/automation.md#continuous-integration).

### Branch and merge policy

Moved to [Automation](docs/automation.md#branch-and-merge-policy).

### Weekly upstream synchronization

Moved to [Automation](docs/automation.md#weekly-upstream-synchronization).

### Activation checklist

Moved to [Automation](docs/automation.md#one-time-activation-checklist).

## Docs and support

- [User guides](docs/README.md): installation, CLI, inspection, extraction, formats, automation, reports, and troubleshooting.
- [Offline documentation portal](docs/portal/index.html): browse and search the user guides from a local checkout.
- [Browser WebAssembly package (`glassbox-wasm`)](crates/litx-wasm/README.md): bundler-free ESM, TypeScript declarations, `init`/`inspect`/`extract` API, pre-copy limits, and browser boundary.
- [Optional dependencies](DEPENDENCIES.md): cross-platform helper installer (`scripts/install-helpers.py`), 14 opt-in tools, `tessdata_fast` packs, `--update`, `--prune`, `alpacacpp`, `--run`, and pure-Rust crate boundaries.
- [CLI implementation](crates/litx/src/main.rs) and [CLI tests](crates/litx/tests/inspect_cli.rs).
- [Inspection library](crates/litx-inspect/src/lib.rs).
- [Issue tracker](https://github.com/sumergoconicio/glassbox/issues).
- [Upstream LiteParse documentation](https://developers.llamaindex.ai/liteparse/) for the inherited parsing library.

Report the command, diagnostics, and a small non-sensitive reproducer.
Never upload private documents, credentials, or raw extraction reports.

## License and attribution

Glassbox uses the [Apache License 2.0](../LICENSE).
It retains LiteParse's upstream code, license, and attribution.
It uses pure-Rust `lopdf 0.42.0`, `pdf-inspector 1.14.2`, and a pinned MIT core of `anydoc` ([license](../firecrawl/anydoc/LICENSE), receipt in [`UPSTREAM.json`](UPSTREAM.json), commit `6feb6c2aedd69b97fa8af112ffeb187dcf79986e`) for offline PDF, Office, and EPUB inspection and extraction.
PDFium and Tesseract remain linked in `glassbox-cli` for native `glassbox parse` OCR and `glassbox screenshot` PDF rendering.
The [original LiteParse documentation](../README.md) remains unchanged in the repository root.
