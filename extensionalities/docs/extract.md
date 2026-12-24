---
title: "Content extraction"
type: "documentation"
content_type: "Runbook"
schema: "chai.metadata/v2"
id: "01M8A8KCH86QGN3TZXSRA2YETW"
tags: ["content", "extraction", "pure-rust", "pdf", "ocr", "bodymatter", "markdown", "anydoc", "thumbnails", "limits"]
container_id: "01M8A8KCH8CGBADTAZR9N6G7K9"
---

# Content extraction

`glassbox extract` returns document content offline in pure Rust (`lopdf 0.42.0`, `pdf-inspector 1.14.2`, and pinned MIT `anydoc 0.2.5`) with zero PDFium, Tesseract, or LibreOffice dependency.
A native unit is a page, slide, sheet, table, chapter, document, block, line, record, or row defined by the format.
Each unit carries its source index and provenance.
The report discloses what was returned, what was omitted, and which PDF pages require OCR.

## Choose an output view

`glassbox extract` supports four output views from the same admitted source and budget:

- **Rich Markdown (`--format markdown`)**: emits offline GitHub Flavored Markdown (GFM) with trusted `bodymatter:v1` source markers for Office, OpenDocument, RTF, EPUB, and PDF. Preserves headings, emphasis, allowlisted links, lists, checkboxes, quotes, code fences, math, footnotes, endnotes, and GFM tables (emitting each merged origin cell once and leaving covered slots empty). Selected scanned PDF pages emit a column-zero `ocr_needed` marker with an empty body.
- **Plain text (`--format text`)**: emits one coverage line followed by `[unit N ...]` blocks, preserving empty unit headers for selected `ocr_needed` PDF pages.
- **Schema v3 JSON (`--format json`, default)**: emits `ExtractReportV3` (`schema_version: 3`, `kind: "extract"`) with top-level PDF-only `page_count` and `pages_needing_ocr`, per-unit `status` (`"blank"` or `"ocr_needed"` on PDF pages), plain `text` (`null` on `ocr_needed`), tabular `rows`, labels, provenance, and completeness. Rich Markdown fragments stay private and are never serialized into v3 JSON.
- **Full spreadsheet CSV (`--format csv`)**: exports complete RFC 4180 CSV tables from `.numbers`, `.xlsx`, `.xlsm`, `.xlsb`, `.xls`, `.ods`, `.csv`, and `.tsv` without the 6-row preview ceiling (while still enforcing reader safety caps and fail-closed encryption checks). Honors `--pages` for sheet selection. Prints pure CSV on stdout for single-sheet workbooks, separates multi-sheet stdout with `# Sheet N: <name>` headers, and writes one create-new `.csv` file per sheet with mode `0600` under `--output-dir`. Incompatible with `glassbox inspect` and media extraction flags (`--imagegrid`, `--asr`, `--extract-audio`); conflicting invocations exit `64` before opening any input.

## Select units with `--pages`

By default, `extract` requests every native unit within fixed reader caps.
Pass `--pages` to select a subset.

| Command | Selection |
| --- | --- |
| `glassbox extract FILE` | All units |
| `glassbox extract FILE --pages` | First five units |
| `glassbox extract FILE --pages 12` | First twelve units |
| `glassbox extract FILE --pages 3-7,10` | Units 3 to 7 and unit 10 |

Selector rules:

- Indices are one-based and must ascend within each range.
- Repeated and overlapping ranges merge into sorted, disjoint order.
- A bare count past the document total returns all available units, completes, and exits 0.
- An explicit range wholly past the document total fails and exits 1.
- Malformed, zero, descending, or overflowing values exit 64 before opening any file. In browser `glassbox-wasm`, `pages` selectors and `maxChars`/`maxTokens` caps enforce exact JavaScript safe integers (`<= Number.MAX_SAFE_INTEGER`, `9,007,199,254,740,991` / `2^53 - 1`), rejecting larger values with `invalid_options` so `JSON.parse` never silently rounds requested ordinals.
- **Binary presentation decks (`.ppt`, `.pps`, `.pot`)**: extract as one `document` unit without `<slide>` markers. A bare first-N count (`--pages 3`) saturates at 1 and exits 0; an explicit range reaching beyond unit 1 (`--pages 2-3`) fails with exit 1 (`unsupported_binary_deck_selection`).
- **Modern Word, presentations, and EPUB**: keep original one-based source ordinals under partial `--pages` selections. Skipped or unreadable source parts leave explicit ordinal holes in output numbering. Modern presentations keep speaker notes attached to their owning slide.
- **PDF subsets**: preserve physical page identity and verified `/PageLabels`. Verified per-page labels appear on selected units at `content.units[i].label` and in `bodymatter:v1` `<page number="N" label="..." .../>` markers (for both digital/blank and `ocr_needed` slots), whereas `glassbox inspect` validates `/PageLabels` without emitting per-page label strings. Glassbox never emits a clipped or ambiguous page label as verified: oversized (`> 64` chars), control-bearing, invalid, or ambiguous labels are omitted (`label` absent), exact one-based physical ordinals stay intact, and a `stage: "metadata"` warning (`pdf_page_labels_malformed`) is emitted. A clean selected subset returns `status: "complete"`, `pages_needing_ocr: []`, and exit 0 even when scanned pages exist outside the requested slice. Any selected OCR-needed page retains its physical ordinal in `selection.returned_indices` and `pages_needing_ocr`, returning `status: "partial"` and exit 2.

`--max-pages N` is deprecated.
It maps to `--pages N` and prints a warning.
Combining `--pages` and `--max-pages` exits 64.

## Coverage is disclosed, never guessed

Selection coverage and operation status stay separate:

- A fully emitted subset completes and exits 0.
- Unrequested units stay disclosed through `selection.omitted: "selection"`.
- Content lost to caps, parser errors, or OCR failures marks the report `partial` and exits 2.
- `selection.returned_indices` lists returned units in source order.
- `selection.available` states the available total and its completeness.
- Withheld units set `selection.omitted` to `safety_limit` or `partial_failure` and mark the report `partial`.

## `bodymatter:v1` Markdown structure markers

`glassbox extract --format markdown` emits clean Markdown with `bodymatter:v1` HTML comment markers by default.
Saved `.md` files under `--output-dir` use the exact same renderer.

### Marker syntax

Each marker occupies one line and sits between blank lines:

```text
<!-- bodymatter:v1 <ELEMENT ATTR="VALUE" .../> -->
```

### Elements

| Element | Source formats | Attributes | Notes |
| --- | --- | --- | --- |
| `page` | PDF | `number` (required), `label` (optional), `origin="native"` (required), `completeness="partial"` (optional), and for OCR-needed slots `status="ocr_needed" placeholder="OCR needed."` | `label` comes from verified PDF `/PageLabels` (emitted on both digital/blank and `ocr_needed` slots when verified; omitted when absent, oversized `> 64` chars, control-bearing, invalid, or ambiguous—never clipped). The `status` and `placeholder` pair appears only on native partial OCR-needed slots with an empty body. |
| `sheet` | XLSX, XLSM, ODS, XLS, XLSB, Numbers (`.numbers`), CSV, TSV | `number` (required), `name` (optional) | `name` carries the original worksheet name and is omitted for unnamed CSV or TSV tables. Followed by a bounded GFM pipe table (`\| --- \|`). |
| `slide` | PPTX, PPTM, PPSX, PPSM, POTX, POTM, ODP, OTP, Keynote (`.key`) | `number` (required) | Physical slide index in source order; speaker notes stay inside the owning slide. Binary `.ppt`, `.pps`, and `.pot` emit no `<slide>` marker. |
| `table` | DOCX, DOCM, DOTX, DOTM, ODT, OTT, DOC, RTF | `number` (required) | Independent one-based data table index in source order. |
| `chapter` | EPUB | `number` (required), `href` (optional) | `href` carries the container-relative spine path through selection, omissions, and recovery. |
| `page-break` | DOCX, DOCM, DOTX, DOTM | `number` (required) | Independent one-based ordinal for explicit `<w:br w:type="page"/>` breaks (including mid-paragraph splits); soft `<w:lastRenderedPageBreak/>` breaks are ignored. |
| `time` | WebVTT (`.vtt`), SubRip (`.srt`), `--asr` audio/video transcripts | `start` (required, `HH:MM:SS.mmm`), `end` (required, `HH:MM:SS.mmm`) | Inclusive start and exclusive end interval. Subtitle files (`.vtt`/`.srt`) emit `<time>` markers without YAML frontmatter; `--asr` transcripts also emit `schema: "glassbox:v1"` frontmatter unless `--no-frontmatter` is set. |

Other units (paragraphs, binary deck `document` units, lines, JSON scalars, XML elements, archive entries, and images) emit no marker.

### Placement, escaping, and anti-forgery rules

1. **Forward scope**: each marker starts a region. The region runs until the next same-element marker or end of output.
2. **Source numbering**: Every `number` attribute keeps its original one-based source ordinal under partial `--pages` selections and after earlier omissions, matching full extraction. Independent table and explicit page-break counters read `marker_index`. Glassbox never invents page numbers for reflowable formats.
3. **Indentation inside lists**: Top-level markers start at column 0. Explicit `<page-break/>` markers inside a list item indent with ASCII spaces to the open list item's content column so CommonMark preserves list hierarchy.
4. **Strict XML 1.0 markers**: Glassbox inserts trusted `bodymatter:v1` comments last via `bodymatter::format_marker`. Attribute values XML-escape `&`, `<`, `>`, `"`, `\r`, `\n`, `\t`, and Unicode line terminators (`U+0085`, `U+2028`, `U+2029`), replace illegal XML 1.0 controls and noncharacters with `U+FFFD`, and rewrite `--` as `&#45;&#45;`.
5. **Anti-forgery and control neutralization**: Glassbox escapes every literal source `<` as `&lt;` in body text and table cells, neutralizing forged `<!-- bodymatter:v1 ... -->` comments and raw HTML such as `<script>`. Source line separators normalize cleanly and forbidden C0 controls (including `0x1B`) become `U+FFFD`.
6. **Context-aware Markdown escaping and PDF link allowlist**: Glassbox escapes line-leading block triggers (such as `#`, `>`, `-`, `+`, `*`, ordered lists, thematic breaks, Setext underlines, and code fences), escapes link destinations by context, and sizes generated code fences beyond any retained source fence. For PDF GFM output, Glassbox admits only `http://`, `https://`, `mailto:`, and safe document-internal `#fragment` links; unsafe or unrecognized schemes (`javascript:`, `data:`, `vbscript:`, `file:`, or destinations containing raw or percent-encoded controls) become escaped plain text with the href removed. Open inline, list, and table constructs close cleanly before a unit ends.
7. **GFM tables**: Row-bearing and structured tables render as GFM pipe tables with a `| --- |` separator row. Merged origin cells emit once and leave covered slots empty. Cells escape `<` as `&lt;` and `|` as `\|`, replace forbidden controls with `U+FFFD`, and convert line breaks and tabs to `<br>`.
8. **No synthetic headings or anchors**: Markdown output omits synthetic wrappers (`# Glassbox extraction`, coverage headers, `## Unit N`, and synthetic anchor links). Coverage stays in v3 JSON and plain-text output.

### Example Markdown output

```markdown
<!-- bodymatter:v1 <page number="1" label="i" origin="native"/> -->

Quarterly results improved across all regions.

<!-- bodymatter:v1 <page number="4" label="iv" origin="native" completeness="partial" status="ocr_needed" placeholder="OCR needed."/> -->
```

An OCR-needed PDF page emits one column-zero marker (including `label` only when verified), followed by an empty body separated by a blank line.
Under `--no-markers`, Glassbox strips generated `bodymatter:v1` markers (including OCR-slot markers) and emits only extracted content, while still printing the stderr OCR summary on text and Markdown runs.

### Consumer recipe

Process extracted Markdown in three steps:

1. Match lines against `^ *<!-- bodymatter:v1 (<.*/>) -->$`. Leading ASCII spaces occur only on explicit `<page-break/>` markers inside list items; anti-forgery `&lt;` escaping guarantees no literal source text can match.
2. Parse capture group 1 with any standard XML parser.
3. Remove the marker line before text chunking.

### Suppressing markers with `--no-markers`

Pass `--no-markers` to omit only generated `bodymatter:v1` comment lines from stdout Markdown and saved `--output-dir` `.md` files.
Anti-forgery escaping (such as `&lt;` for literal source comments), context-aware Markdown escaping, rich formatting, and clean GFM tables remain active.

## Shared metadata consumers

ChAI's Python metadata tools consume the six Glassbox structure elements defined above.
Their shared reference lives at `~/chai/skills/meta/atlas-indexer/references/document-metadata.md`.
The versioned field registry lives beside that reference in `metadata-fields.json`.

Python-managed notes, PRDs, projects, documentation, transcripts, and extracts use flat `chai.metadata/v2` frontmatter.
Shared fields use snake_case: `schema`, `id`, `type`, `content_type`, `status`, `container_id`, and `source_url` where applicable.
Each workflow retains its existing content-type values and routing rules.
`source_url` accepts an original URL, filename, or path. The source header omits source_format.
New document IDs are uppercase ULIDs. Existing document IDs remain stable through migration.
Existing curated document and section tags retain their navigation roles. Atlas stores generated document keywords.
No per-section keyword markers are generated.
The full-file SHA-256 lives outside the source document, in Atlas or a migration manifest.
Glassbox's existing extraction Markdown remains valid marker-bearing input without a frontmatter header.

### Registered ChAI bodymatter extensions

These consumer extensions share the `bodymatter:v1` comment envelope:

| Element | Attributes | Scope |
| --- | --- | --- |
| `time` | Required `start` and `end`, formatted `HH:MM:SS.mmm` | Following transcript text until the next `time` marker or output end. |
| `segment` | Required positive `number` only | Following legacy text segment until the next `segment` marker or output end. |

Temporal starts are inclusive; ends are exclusive. Hours may exceed two digits.
Explicit intervals preserve silent gaps. They do not expand to the next marker's start time.
Historical `<page no="X">...</page>` wrappers become untimed segments unless timing is verified.
Their numbers never establish elapsed minutes or physical PDF pages by themselves.

Glassbox emits the document structure elements above and emits `<time start="HH:MM:SS.mmm" end="HH:MM:SS.mmm"/>` markers for `.vtt`/`.srt` subtitles and `--asr` transcripts.
`--asr` Markdown also emits flat `schema: "glassbox:v1"` YAML frontmatter by default (`--no-frontmatter` omits it).
Document extraction Markdown stays frontmatter-free.
The reviewed historical import adapter emits `segment`; Glassbox does not emit `segment`.

## Shared budgeting, safety caps, and recovery

Extraction applies shared source budgets and fixed safety caps to every request:

- **Shared source budgeting**: Glassbox applies `--max-chars` (default 67,108,864), `--max-tokens` (whitespace-delimited words, unlimited by default), and the 65,536-character per-unit ceiling to source content before rendering plain text or rich Markdown. Both views retain identical source content at truncation boundaries.
- **Single-charge footnotes and endnotes**: Referenced footnotes and endnotes are charged once against the shared budget. Only retained definitions are emitted, and open constructs finish cleanly before unit close. Footnotes referenced inside DOCX list items flush at column 0 after the list closes so list nesting stays intact.
- **Workbook 6x256 previews vs `--format csv`**: Under Markdown, text, and JSON output, all six workbook formats (`.xlsx`, `.xlsm`, `.ods`, `.xls`, `.xlsb`, `.numbers`) cap each worksheet preview at 6 non-empty rows (1 header plus up to 5 data rows) and 256 columns, with `origin: "derived_preview"`. Native `.xlsx`/`.xlsm`/`.ods` readers also enforce 200,000-node and 262,144-cell work limits. Truncated rows, truncated columns, or omitted worksheets return `status: "partial"` and exit 2. Pass `--format csv` for full RFC 4180 CSV export across all rows (still bounded by reader memory and cell limits).
- **Tabular headers and dataset previews**: CSV and TSV headers obey `--max-chars` and `--max-tokens` budgets alongside data rows. Dataset previews default to five units (`--max-units` sets this limit).
- **PDF**: `256 MiB` native physical ceiling (`64 MiB` browser default, up to `256 MiB` override), `4,096` physical pages, `/Pages` tree depth `64`, `100,000` xref indirect objects, `16 MiB` single / `64 MiB` total `/ObjStm` expansion, `256 MiB` native / `128 MiB` `wasm32` decoded-stream preflight for structural and text-bearing streams (verified raster-only `/Subtype /Image` XObjects and attached `/SMask`, `/Mask`, `/Alternates`, and `/Thumb` images not referenced in non-image roles are exempt), and unified PDF GFM retention bounds (depth `32`, `100,000` GFM events, and `64 MiB` decoded Markdown bytes). Hitting any retention bound closes open markup cleanly and reports `selection.omitted: "safety_limit"`, `status: "partial"`, `completeness: "partial"`, and a deterministic warning diagnostic (`pdf_gfm_retention_limit` or `pdf_text_byte_cap`).
- **Container admission and transport parity**: One pinned regular-file descriptor flows from admission through conversion and recovery, preserving no-follow symlink checks and post-read identity checks. ZIP packages enforce duplicate-name rejection, a 4,096-entry cap, and separate 256 MiB physical and 256 MiB declared-expansion caps. Both native file and portable byte/browser paths enforce the same `16 MiB` single-range cap for raster, JSON extract, and plain-text metadata, the `16,384 px` raster dimension cap, and the `256 MiB` physical cap (`64 MiB` default / `256 MiB` max override pre-copy cap in `glassbox-wasm`). Host-independent logical filenames on byte/browser paths reject empty strings, `> 1,024` UTF-8 bytes, `.`, `..`, `/`, `\`, `:` (drive/stream separator), control characters, and Unicode line/paragraph separators (`U+2028`, `U+2029`).
- **Plain text**: 16 MiB read window and 65,536 emitted selected lines.
- **Office, ODF, and RTF**: 4,096-unit cap for DOCX and ODT; 65,536 characters per unit. Clipped units keep retained text, append `[unit text truncated]`, and turn `partial`.

### Terminal locks, caps, and bounded recovery

- **Admission rejection and confirmed encryption**: Duplicate ZIP entries, invalid containers, symlink rejections, and confirmed encrypted files (`readiness.encrypted: "locked"`) stop immediately with `status: "failed"` and exit 1 without invoking conversion or leaking prose.
- **Terminal resource caps**: Hitting a unit, node, cell, or memory cap stops with `status: "partial"` and exit 2, returning verified units without retrying under looser limits.
- **Bounded single native recovery (`native_fallback`)**: For an admitted modern package (`.docx`, `.odt`, `.pptx`, `.odp`, `.epub`, and supported variants), a conversion or correspondence failure permits at most one bounded native recovery attempt using the remaining character and token budgets. Recovery commits each source identity at most once and records the initial failure reason, `native_fallback` engine, recovered units, and omissions in report diagnostics.

See [Formats and limits](formats.md) for full per-format caps.
Glassbox discloses every cap hit through partial status, diagnostics, or truncation markers.

## PDF extraction, blank pages, and OCR recovery

`glassbox extract` reads PDFs in pure Rust (`lopdf 0.42.0` + `pdf-inspector 1.14.2`) without PDFium or local Tesseract OCR.
Every selected physical page resolves to one of three states:

- **Digital page**: extracts text and rich GFM Markdown with `origin: "native"` and `completeness: "exact"`.
- **Verified blank page**: a bounded structural check confirms no `/Contents` stream (or whitespace-only stream) and no annotation appearance. Emits `status: "blank"`, `text: ""`, `completeness: "exact"`, and an ordinary native page marker. Clean blank pages complete with exit 0.
- **OCR-needed page**: a selected scanned, image-only, undecodable, or suspect annotated blank page retains its physical ordinal in `selection.returned_indices` and top-level `pages_needing_ocr`, sets `status: "ocr_needed"`, `text: null`, `rows: []`, `provenance: []`, and `completeness: "partial"`, emits a `stage: "ocr"` warning (`code: "needs_ocr"`), and sets overall status to `partial` (exit 2).

### Stderr summary and exit codes

- **Clean slice**: selecting only digital or verified blank pages returns `status: "complete"`, `pages_needing_ocr: []`, and exit 0, even if scanned pages exist outside the requested slice.
- **OCR-needed slice or all-scanned PDF**: returns `status: "partial"` and exit 2. On `--format text` and `--format markdown` (including `--no-markers`, saved single `--output-dir`, and batch `--output-dir` in output order), Glassbox prints one exact summary line to stderr per affected PDF:

```text
OCR needed on PDF pages 4 of 5. Use glassbox parse or external OCR.
```

- Pure `--format json` stdout and non-saved `--batch` JSONL keep stderr clean; machine consumers read top-level `page_count` and `pages_needing_ocr` directly from the JSON report.
- **Standalone raster images and image-only iWork packages**: return `status: "unsupported"`, `completeness: "unavailable"`, diagnostic `needs_ocr`, and exit 2. Route raster files to native `glassbox parse` and image-only iWork previews to OCR.

### Deprecated OCR flags and thumbnail boundary

- **Deprecated OCR flags**: `--no-ocr`, `--probe-ocr`, `--identify`, and `--ocr-language` stay accepted for one migration period and never run OCR during `extract`. Default use and `--no-ocr` stay quiet. Explicit `--probe-ocr`, `--identify`, or command-line `--ocr-language` emits one deprecation warning per invocation directing callers to `glassbox parse`.
- **PDF and iWork thumbnails**: valid PDF `--thumbnail` returns `pdf_thumbnail_unsupported` (`status: "partial"`, exit 2) without opening or modifying the target path, directing callers to `glassbox screenshot`. For Apple iWork packages, Glassbox prefers eligible embedded raster thumbnails (`QuickLook/Thumbnail.jpg`, `preview.jpg`, etc.); when `QuickLook/Preview.pdf` is the sole thumbnail source, it returns `pdf_thumbnail_unsupported` (`partial`, exit 2) with destination untouched while still extracting usable pure-Rust PDF preview text within preview bounds.

See [OCR and troubleshooting](ocr-and-troubleshooting.md) for native `glassbox parse` OCR recovery and `glassbox screenshot` rendering commands.

## Media extraction

`glassbox extract` supports opt-in FFmpeg workflows for audio and video files.
`glassbox inspect` remains metadata-only and rejects all media flags with exit 64.

### Video contact sheets (`--imagegrid`)

`glassbox extract VIDEO --imagegrid [default|adaptive|custom]` builds a JPEG or PNG contact sheet from motion video.

- Glassbox composites frames in memory and creates zero temporary frame directories on disk.
- Supply an explicit `-o PATH` (single-file only) or `--output-dir DIR` (`<stem>-contact-sheet.<ext>`). Existing files are never overwritten.
- `default` builds a 5x5 grid. `adaptive` scales from 1 to 10 rows by duration. `custom` uses `--every-seconds` up to a 250-tile cap (higher counts exit 64).
- `--quality` (default, 360x202 cells, 1,920 px wide) and `--performance` (240x134 cells, 1,280 px wide) choose sheet geometry. `--imagegrid-format` selects `jpg` or `png`.

### Piped ASR (`--asr`) and audio export (`--extract-audio`)

`glassbox extract FILE --asr [short|adaptive|full]` streams 16 kHz mono PCM from FFmpeg over a pipe with zero temporary audio files.

- `short` (default) detects speech onset with local VAD and captures up to 60 seconds.
- `adaptive` samples 30-second windows every 15 minutes starting at `0:00`.
- `full` transcribes the entire track in 30-second windows with 4-second overlap stitching.
- Healthy `short` and `adaptive` runs exit 0 with `completeness: "partial"` and `selection.omitted: "selection"`.
- ASR supports OpenAI-compatible HTTP endpoints (`transcriptions` multipart WAV or `chat` base64 `input_audio`) and local offline Whisper ONNX models. Configure backends with CLI flags, `GLASSBOX_ASR_*` variables, or `glassbox models`. See [CLI reference and parsing](cli.md#model-configuration-models).
- `--asr` Markdown emits flat `schema: "glassbox:v1"` YAML frontmatter (`--no-frontmatter` omits it) and `bodymatter:v1` `<time>` markers (`--no-markers` omits them). Document extraction Markdown remains frontmatter-free.
- Optional `--extract-audio [wav|flac|m4a|opus]` streams the full audio track to `<stem>-extract.<ext>` inside `--output-dir` without overwriting. It runs standalone or with `--asr full` (sharing one decode pass for `wav`). Combining `--extract-audio` with `--asr short` or `--asr adaptive` exits 64.

### Combined triage

Combine `--imagegrid` and `--asr` (and `--extract-audio` with `--asr full`) in one command to produce a contact sheet, transcript Markdown, and one v3 JSON report.
If one stage fails while another succeeds, Glassbox preserves the completed artifact, records a `media` diagnostic, and exits 2 (`status: "partial"`).

## Output forms and hashing

- **JSON (default)**: schema v3 extract report (`schema_version: 3`, `kind: "extract"`) with embedded v3 `metadata`, `selection`, and `content.units`. Add `--pretty` for indented output and `--verbose` for reader and extraction provenance.
- **Text (`--format text`)**: prints one coverage line followed by `[unit N ...]` sections.
- **Markdown (`--format markdown`)**: prints clean `bodymatter:v1` Markdown (or marker-free Markdown with `--no-markers`).
- **Saved artifacts (`--output-dir DIR`)**: writes `.md` and v3 `.json` files atomically with mode `0600` without overwriting. Saved `.md` bytes match stdout `--format markdown` byte-for-byte within the same invocation (including `--no-markers` and `--batch`). Missing directories are created with mode `0700`; existing target directories must already have mode `0700` or stricter. Output directories reject symbolic-link components; on macOS, depth-0 root-owned OS aliases (`/var -> private/var` and `/tmp -> private/tmp`) step atomically through `/private/<name>` with `O_NOFOLLOW`, while all deeper or non-OS symlinks remain rejected. See [Automation](automation.md#save-artifacts).

File hashing follows the same 128 MiB threshold as `inspect`.
Pass `--full-hash` to stream full SHA-256 above 128 MiB.

## Provenance per unit

Each entry in `content.units` records:

- `unit_index`: one-based source position.
- `unit`: native unit kind (for example `physical_page`, `worksheet`, `slide`, `table`, `spine_item`, `page_break`, `logical_line`, or `time_interval`).
- `source_part`: internal part or page identifier, when present.
- `label`: verified printed PDF page label from `/PageLabels` (omitted when absent or unverified—never clipped or ambiguous) or verified worksheet name, when present.
- `marker_index`: optional one-based source ordinal for DOCX, DOCM, DOTX, and DOTM `page-break` markers and Word, ODT, or RTF `table` markers, omitted when absent.
- `start_ms`, `end_ms`: optional inclusive start and exclusive end milliseconds for `time_interval` subtitle (`.vtt`/`.srt`) and `--asr` units, omitted for non-timed units.
- `status`: optional per-unit PDF extraction state (`"blank"` or `"ocr_needed"`), omitted for normal digital or non-PDF units.
- `text` or `rows`: extracted payload (`text` is `null` and `rows` is `[]` on `ocr_needed` PDF units; `text` is `""` on verified `blank` PDF units).
- `provenance`: reader, stage, fact source, and `origin` (`native`, `ocr`, `mixed`, or `derived_preview`; empty `[]` on `ocr_needed` PDF units).
- `completeness`: `exact` or `partial`.

Dataset previews keep `derived_preview` origin and `partial` completeness.
They provide bounded evidence, never full exports.

## Example

```sh
glassbox extract /path/to/document.pdf --pages 2-4 --format text
```

For a twelve-page PDF, the first line reports coverage:

```text
Selection: unit=PhysicalPage; available=12 (exact); returned=[2,3,4]; omitted=Selection; completeness=Partial
```

Selected unit text follows below the coverage line.

## Where to go next

- [CLI reference and parsing](cli.md): complete flag tables and migrations.
- [Metadata inspection](inspect.md): schema v3 inspection without content.
- [Formats and limits](formats.md): native units and caps per format.
- [Reports](reports.md): full v3 extraction JSON schema and Rust API.
