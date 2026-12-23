# `glassbox-wasm`

`glassbox-wasm` runs pure-Rust Glassbox document inspection and content extraction inside a local browser Web Worker.
It inspects metadata without exposing page prose, extracts selected digital units, and reports exact PDF physical pages that need OCR.
It ships as a bundler-free ES module (`index.mjs`), TypeScript declarations (`index.d.ts`), and WebAssembly binary (`glassbox_wasm_bg.wasm`) with zero native PDFium, Tesseract, or LibreOffice dependencies.

**Delivery status:** CI artifact only (`glassbox-wasm-package` uploaded by `.github/workflows/glassbox-ci.yml`).
Package registry publication, browser UI, WASI targets, and browser-side OCR remain outside scope.

## Supported inputs

`glassbox-wasm` uses the same portable pure-Rust readers (`lopdf 0.42.0`, `pdf-inspector 1.14.2`, pinned MIT `anydoc 0.2.5`, and bounded native readers) as native `glassbox inspect` and `glassbox extract`:

- **PDF**: metadata-only inspection (verified effective PDF version in `structure.pdf.version` when established, physical page count, geometry, `/UserUnit`, allowlisted `/Info`, encryption state without prose leaks, catalog/active-content triage signals `tagged`, `has_forms`, `has_xfa`, `has_signatures`, `has_javascript`, `has_open_action`, `outlines`, `form_fields`, `annotations`, and bounded `/PageLabels` validation that emits warning `pdf_page_labels_malformed` on malformed, cyclic, oversized `> 64`-char, or ambiguous trees without returning per-page label strings) and selected-page extraction with verified per-page labels (`content.units[i].label` and `<page label="..."/>`, omitting clipped, oversized `> 64`-char, control-bearing, invalid, or ambiguous labels while preserving exact physical ordinals), verified `blank` and `ocr_needed` slots, `page_count`, `pages_needing_ocr`, and `bodymatter:v1` Markdown markers.
- **Word and text documents**: `.docx`, `.docm`, `.dotx`, `.dotm`, `.doc`, `.dot`, `.odt`, `.ott`, `.rtf`, `.epub`, plain UTF-8 text, OPML (`.opml`), and markup dialects (`.org`, `.adoc`, `.asciidoc`, `.dj`, `.djot`, `.rst`, `.mdx`, `.qmd`, `.rmd`, `.commonmark`, `.markdown`, `.doctags`), plus content-free OOXML/ODF `structure.office` triage signals.
- **Web, email, and subtitles**: `.html`, `.htm`, `.xhtml`, `.xht`, `.mhtml` (`html-to-markdown-rs` / `html5ever`), `.eml` (`mail-parser`), Outlook `.msg` (pure-Rust OLE2 MAPI with FAT-sector padding, MS-OXRTFCP LZFu RTF decompression, Windows codepages, FILETIME dates, and nested `.msg` extraction), and timed subtitles `.vtt` / `.srt` (emitting `bodymatter:v1` `<time>` markers without YAML frontmatter).
- **Presentations**: `.pptx`, `.pptm`, `.ppsx`, `.ppsm`, `.potx`, `.potm`, `.odp`, `.otp`, and binary `.ppt`, `.pps`, `.pot`.
- **Spreadsheets (bounded 6x256 Markdown previews or full RFC 4180 CSV via `format: "csv"`)**: `.xlsx`, `.xlsm`, `.ods`, `.xls`, `.xlsb`, `.numbers`, `.csv`, and `.tsv`.
- **Apple iWork**: native pure-Rust `.iwa` extraction for `.pages`, `.key` (`<slide>` markers), and `.numbers` (`<sheet>` markers, full `TST.Tile` v1–v5 structured cells, and `format: "csv"` export, with QuickLook fallback for preview-only packages).
- **Inspect-only identification and pure-Rust structural headers (zero content extraction)**: WordPerfect (`.wpd`, `.wp`, `.wp5`, `.wp6`), geospatial (`.shp`, `.shz`, `.geojson`, `.kml`, `.kmz`, `.gpx`, `.gml`, `.gpkg`, `.gpkx`, GeoTIFF/CRS `structure.geospatial` with `readiness.ocr: "not_needed"`), CAD (`.ifc`, `.step`, `.stp`, `.igs`, `.iges`, `.dxf`), pure-Rust audio headers (`structure.audio`), bounded archive directories (`.tar`, `.tar.gz`, `.gz`, `.7z`, `.zip` -> `structure.archive` with unsafe-path detection), and legacy spreadsheet variants (`.dbf`, `.xlt`, `.xla`, `.xlam`).
- **Structured and tabular data**: CSV, TSV, and JSON previews and inspection shapes.
- **Raster images**: header-first pixel dimensions (`structure.image`), allowlisted EXIF/XMP tags (`structure.exif`), and GeoTIFF georeferencing (`structure.geospatial`) via pure-Rust codecs; extraction returns `status: "unsupported"` with diagnostic `needs_ocr`.

## Browser versus native boundary

`glassbox-wasm` operates strictly on in-memory `Uint8Array` buffers and a logical basename:

- **No local filesystem access**: omits OS-only identity fields (`file.file_id`), sibling AI-model companion discovery, directory inventory, and `--output-dir` artifact writes.
- **No thumbnail writes**: thumbnail rendering is unavailable in the browser; use native `glassbox screenshot` for PDF page rendering or native `glassbox inspect --thumbnail` for eligible raster/embedded previews.
- **No browser OCR**: scanned PDF pages and raster images never run OCR in the browser. Selected scanned PDF pages return `status: "ocr_needed"`, `text: null`, `pages_needing_ocr`, and column-zero `bodymatter:v1` markers so callers can route only those pages to native `glassbox parse` or an external OCR service.
- **No FFmpeg media extraction**: video contact sheets (`--imagegrid`) and ASR (`--asr`) stay native-only.

## Quick start (Web Worker)

Run `glassbox-wasm` inside a dedicated Web Worker so synchronous parsing never blocks the main thread:

```js
import { init, inspect, extract } from "./index.mjs";

// 1. Initialize once (omitted argument loads sibling ./glassbox_wasm_bg.wasm)
await init();

// 2. Metadata-only inspection (zero body prose)
const meta = inspect(pdfBytes, "quarterly.pdf", { verbose: false });
if (!meta.ok) {
  throw new Error(`${meta.error.code}: ${meta.error.message}`);
}
console.log(meta.value.format.type, meta.value.structure.pdf?.version, meta.value.structure.counts.pages);

// 3. Extract selected pages as rich GFM Markdown with bodymatter:v1 markers
const extracted = extract(pdfBytes, "quarterly.pdf", {
  pages: "1-5",
  format: "markdown",
  includeMarkers: true,
});
if (extracted.ok && extracted.value.format === "markdown") {
  console.log(extracted.value.output);
  console.log("OCR needed on pages:", extracted.value.report.pages_needing_ocr);
}
```

## API reference

### Initialization

`init(source?)` (alias `initGlassbox(source?)`, also default export) returns `Promise<GlassboxWasm>`.

Accepted `source` values:

- Omitted (`undefined`): resolves sibling `glassbox_wasm_bg.wasm` relative to `index.mjs`.
- `string` or `URL`: fetches and instantiates the `.wasm` asset at that URL.
- `Uint8Array` / `ArrayBuffer` (`BufferSource`): instantiates raw WebAssembly bytes directly.
- `Response`: streams or instantiates from a Fetch `Response`.
- `WebAssembly.Module`: instantiates a pre-compiled module (useful for worker pools).

Initialization failures (missing asset, invalid module, or bad input) reject the returned promise.

### `inspect(bytes, filename, options?)`

Performs synchronous metadata-only inspection and returns `Result<InspectReportV3>`.

- `bytes`: genuine `Uint8Array` (rejects `ArrayBuffer`, other typed arrays, and plain arrays before copying).
- `filename`: host-independent logical UTF-8 basename (`<= 1,024` bytes; rejects empty strings, `.`, `..`, `/`, `\`, `:` drive/stream separators, control characters, and Unicode line/paragraph separators `U+2028` / `U+2029`). Used for `file.path` and `file.name`.
- `options` (`InspectOptions`, optional):
  - `verbose?: boolean` — include reader provenance blocks.
  - `fullHash?: boolean` — compute full SHA-256 even above the 128 MiB sampled-fingerprint threshold.
  - `maxInputBytes?: number` — override the default `64 MiB` (`67,108,864` B) pre-copy byte ceiling up to `256 MiB` (`268,435,456` B).

PDF inspection emits `structure.pdf.version` (`string`, verified effective `major.minor` computed numerically from `%PDF-M.N` header and catalog `/Version` override without downgrading) on ordinary unlocked PDFs and empty-password `accessible` encrypted PDFs, and omits it when unestablished (such as password-protected `locked` PDFs where the catalog cannot be read, malformed or truncated PDFs, and all non-PDFs).
`inspect` validates the PDF `/PageLabels` number tree and emits a `stage: "metadata"` warning (`code: "pdf_page_labels_malformed"`) when invalid, cyclic, oversized (`> 64` chars), or ambiguous, but never returns per-page label strings; verified per-page labels appear in `extract` (`content.units[i].label` and `<page label="..."/>`).

### `extract(bytes, filename, options?)`

Performs synchronous native-unit extraction and returns `Result<ExtractValue>`.

- `bytes`, `filename`: same strict validation as `inspect`.
- `options` (`ExtractOptions`, extends `InspectOptions`, optional):
  - `pages?: string` — shared one-based selection grammar (for example `"5"`, `"1-3"`, `"1-2,5"`). Page ordinals and counts must be exact JavaScript safe integers (`<= Number.MAX_SAFE_INTEGER`, `9,007,199,254,740,991` / `2^53 - 1`); larger values are rejected with `invalid_options` so `JSON.parse` never silently rounds requested ordinals.
  - `format?: "markdown" | "text" | "json" | "csv"` — output mode (default `"markdown"`). Pass `"csv"` for full RFC 4180 spreadsheet export (`.numbers`, `.xlsx`, `.xlsm`, `.xlsb`, `.xls`, `.ods`, `.csv`, `.tsv`).
  - `includeMarkers?: boolean` — emit `bodymatter:v1` markers in Markdown output (default `true`).
  - `maxChars?: number` — positive integer character cap on retained extracted content, up to the `wasm32` `usize::MAX` ceiling `4,294,967,295` (`2^32 - 1`; larger values fail with `invalid_options`).
  - `maxTokens?: number` — positive integer whitespace-word token cap on retained extracted content, up to the `wasm32` `usize::MAX` ceiling `4,294,967,295` (`2^32 - 1`; larger values fail with `invalid_options`).

### Return types and error boundary

Unlike the native `glassbox` CLI — which maps document status to process exit codes (`complete` -> exit `0`, `partial` / `unsupported` -> exit `2`, `failed` -> exit `1`, usage/flag conflicts -> exit `64`) — browser `glassbox-wasm` has no process exit code:

- **`Result<T>`**:
  - `{ ok: true, value: T }`: returned for **every** trustworthy document outcome, including `complete`, `partial` (selected OCR-needed PDF pages, safety-limit truncation), `unsupported` (standalone raster, image-only iWork), and document-level `failed` reports. Branch on `value.status` (from `inspect`) or `value.report.status` (from `extract`).
  - `{ ok: false, error: { code, message, field? } }`: returned only for boundary or pre-copy admission failures where a trustworthy report cannot be produced — pre-init calls, non-`Uint8Array` input, invalid logical filename (including `:`), invalid options or page grammar (including `pages` ordinals/counts above `Number.MAX_SAFE_INTEGER`, or `maxChars`/`maxTokens` above `4,294,967,295`), `maxInputBytes` oversize pre-copy rejection, or internal error (`invalid_input`, `invalid_options`, `input_too_large`, `internal_error`).
  - Initializer failures reject the `init()` promise.
- **`ExtractValue`**:
  - `{ format: "markdown", output: string, report: ExtractReportV3 }`
  - `{ format: "text", output: string, report: ExtractReportV3 }`
  - `{ format: "json", report: ExtractReportV3 }` — report-only JSON with no duplicated `output` string.
  - `{ format: "csv", output: string, sheets: CsvSheetV3[], total_sheets: number, truncated: boolean, warnings: string[] }` — full RFC 4180 spreadsheet CSV export carrying content-free operational warnings (`warnings`). CSV export failures map cleanly into the canonical `GlassboxErrorCode` union (`invalid_input`, `invalid_options`, `input_too_large`, `internal_error`) inside `{ ok: false, error }`.
- **Pre-copy admission**: initialization state, argument types, host-independent logical filename rules (including `:` rejection), option bounds (`pages <= Number.MAX_SAFE_INTEGER`; `maxChars` and `maxTokens <= 4,294,967,295`), and `bytes.byteLength <= maxInputBytes` (`64 MiB` default, `256 MiB` hard max) run in JavaScript before any bytes copy into WebAssembly linear memory. Rejected calls copy `0` bytes.
- **Telemetry helpers**: `isInitialized()`, `getWasmMemoryBytes()`, `getLastCopiedBytes()`, `getTotalCopiedBytes()`, `getWasmReceivedBytes()`.

## Measured footprint and resource bounds

- **Package binary size**: The `wasm-release` build (`build-r1`) with `wasm-bindgen 0.2.130` measures `13,010,787` bytes (`12.408 MiB`) raw and `4,908,185` bytes (`4.681 MiB`) gzip-9 (reflecting the added pure-Rust markup, email, iWork, geospatial, audio, and archive decoders). Both exceed the original advisory targets of `6 MiB` raw and `2.5 MiB` gzip and are explicitly accepted for the pure-Rust format expansion.
- **Runtime memory**: The 108-case headless Chromium acceptance replay reached `115 MiB` of WebAssembly linear memory. The 24-case core replay reached `20 MiB`. Both stayed below the `256 MiB` verification ceiling.
- **Shared caps and transport parity**: enforces the same PDF structural limits (`4,096` pages, depth `64`, `100,000` xref objects, `16 MiB` single / `64 MiB` total `/ObjStm` expansion, `128 MiB` decoded stream preflight on `wasm32`), unified PDF GFM retention bounds (depth `32`, `100,000` events, `64 MiB` decoded Markdown bytes — closing open markup cleanly and reporting `selection.omitted: "safety_limit"`, `status: "partial"`, `completeness: "partial"`, and deterministic warning diagnostics `pdf_gfm_retention_limit` or `pdf_text_byte_cap`), shared transport caps (`16 MiB` single-range cap for raster, JSON extract, and plain-text metadata; `16,384 px` raster dimension cap; `256 MiB` physical cap with `64 MiB` default / `256 MiB` max override pre-copy cap), archive limits (`4,096` entries, `256 MiB` expansion), workbook `6x256` preview bounds, and safe PDF link allowlist (`http://`, `https://`, `mailto:`, `#fragment`).

## Local build and verification

Run from the repository root (requires `rustup target add wasm32-unknown-unknown`, `wasm-bindgen-cli 0.2.130`, Node.js with `extensionalities/scripts/wasm` dependencies, and Playwright Chromium):

```sh
python3 -B extensionalities/scripts/wasm/build.py package --run-id local-check
npx --prefix extensionalities/scripts/wasm tsc --project extensionalities/scripts/wasm/tsconfig.json --noEmit
python3 -B extensionalities/scripts/wasm/worker_smoke.py --mode package --run-id local-check --suite smoke
```

See [Reports and programmatic use](../../docs/reports.md) for the schema v3 JSON contract and [Automation](../../docs/automation.md#continuous-integration) for the CI `wasm` job and `glassbox-wasm-package` artifact details.
