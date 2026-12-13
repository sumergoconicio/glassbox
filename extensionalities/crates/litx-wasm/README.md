# `glassbox-wasm`

`glassbox-wasm` runs pure-Rust Glassbox document inspection and content extraction inside a local browser Web Worker.
It inspects metadata without exposing page prose, extracts selected digital units, and reports exact PDF physical pages that need OCR.
It ships as a bundler-free ES module (`index.mjs`), TypeScript declarations (`index.d.ts`), and WebAssembly binary (`glassbox_wasm_bg.wasm`) with zero native PDFium, Tesseract, or LibreOffice dependencies.

**Delivery status:** CI artifact only (`glassbox-wasm-package` uploaded by `.github/workflows/glassbox-ci.yml`).
Package registry publication, browser UI, WASI targets, and browser-side OCR remain outside scope.

## Supported inputs

`glassbox-wasm` uses the same portable pure-Rust readers (`lopdf 0.42.0`, `pdf-inspector 1.14.2`, pinned MIT `anydoc 0.2.5`, and bounded native readers) as native `glassbox inspect` and `glassbox extract`:

- **PDF**: metadata-only inspection (verified effective PDF version in `structure.pdf.version` when established, physical page count, geometry, `/UserUnit`, allowlisted `/Info`, encryption state without prose leaks, and bounded `/PageLabels` validation that emits warning `pdf_page_labels_malformed` on malformed, cyclic, oversized `> 64`-char, or ambiguous trees without returning per-page label strings) and selected-page extraction with verified per-page labels (`content.units[i].label` and `<page label="..."/>`, omitting clipped, oversized `> 64`-char, control-bearing, invalid, or ambiguous labels while preserving exact physical ordinals), verified `blank` and `ocr_needed` slots, `page_count`, `pages_needing_ocr`, and `bodymatter:v1` Markdown markers.
- **Word and text documents**: `.docx`, `.docm`, `.dotx`, `.dotm`, `.doc`, `.odt`, `.ott`, `.rtf`, `.epub`, and plain UTF-8 text.
- **Presentations**: `.pptx`, `.pptm`, `.ppsx`, `.ppsm`, `.potx`, `.potm`, `.odp`, `.otp`, and binary `.ppt`, `.pps`, `.pot`.
- **Spreadsheets (bounded 6x256 previews)**: `.xlsx`, `.xlsm`, `.ods`, `.xls`, and `.xlsb` (capped at 6 non-empty rows including header and 256 columns per sheet).
- **Apple iWork**: `.pages`, `.key`, and `.numbers` derived previews (pure-Rust preview text when present; image-only packages return `unsupported` with `needs_ocr`).
- **Structured and tabular data**: CSV, TSV, and JSON previews and inspection shapes.
- **Raster images**: header-first pixel dimensions and format metadata via pure-Rust codecs; extraction returns `status: "unsupported"` with diagnostic `needs_ocr`.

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
  - `format?: "markdown" | "text" | "json"` — output mode (default `"markdown"`).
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
- **Pre-copy admission**: initialization state, argument types, host-independent logical filename rules (including `:` rejection), option bounds (`pages <= Number.MAX_SAFE_INTEGER`; `maxChars` and `maxTokens <= 4,294,967,295`), and `bytes.byteLength <= maxInputBytes` (`64 MiB` default, `256 MiB` hard max) run in JavaScript before any bytes copy into WebAssembly linear memory. Rejected calls copy `0` bytes.
- **Telemetry helpers**: `isInitialized()`, `getWasmMemoryBytes()`, `getLastCopiedBytes()`, `getTotalCopiedBytes()`, `getWasmReceivedBytes()`.

## Measured footprint and resource bounds

- **Package binary size** (`wasm-release` profile, `wasm-bindgen 0.2.130`, without `wasm-opt`): `9.07 MiB` raw (`9,514,982` B) / `3.54 MiB` gzip (`3,713,296` B). The `data` section includes `1.11 MiB` of embedded CJK `bcmaps` in `pdf-inspector 1.14.2`, and the `code` section (`6.52 MiB`) covers all pure-Rust multi-format readers.
- **Runtime memory**: verified at `6.56 MiB` peak WebAssembly linear memory across the 83-case headless Chromium acceptance suite (under the binding `256 MiB` ceiling), with `46.4 ms` cold initialization.
- **Shared caps and transport parity**: enforces the same PDF structural limits (`4,096` pages, depth `64`, `100,000` xref objects, `16 MiB` single / `64 MiB` total `/ObjStm` expansion, `128 MiB` decoded stream preflight on `wasm32`), unified PDF GFM retention bounds (depth `32`, `100,000` events, `64 MiB` decoded Markdown bytes — closing open markup cleanly and reporting `selection.omitted: "safety_limit"`, `status: "partial"`, `completeness: "partial"`, and deterministic warning diagnostics `pdf_gfm_retention_limit` or `pdf_text_byte_cap`), shared transport caps (`16 MiB` single-range cap for raster, JSON extract, and plain-text metadata; `16,384 px` raster dimension cap; `256 MiB` physical cap with `64 MiB` default / `256 MiB` max override pre-copy cap), archive limits (`4,096` entries, `256 MiB` expansion), workbook `6x256` preview bounds, and safe PDF link allowlist (`http://`, `https://`, `mailto:`, `#fragment`).

## Local build and verification

Run from the repository root (requires `rustup target add wasm32-unknown-unknown`, `wasm-bindgen-cli 0.2.130`, Node.js with `extensionalities/scripts/wasm` dependencies, and Playwright Chromium):

```sh
python3 -B extensionalities/scripts/wasm/build.py package --run-id local-check
npx --prefix extensionalities/scripts/wasm tsc --project extensionalities/scripts/wasm/tsconfig.json --noEmit
python3 -B extensionalities/scripts/wasm/worker_smoke.py --mode package --run-id local-check --suite smoke
```

See [Reports and programmatic use](../../docs/reports.md) for the schema v3 JSON contract and [Automation](../../docs/automation.md#continuous-integration) for the CI `wasm` job and `glassbox-wasm-package` artifact details.
