---
title: "Formats and limits"
type: "documentation"
content_type: "Guide"
schema: "chai.metadata/v2"
id: "01M8A8KCH859QZ4H83EXA9HRA7"
tags: ["formats", "limits", "pdf", "pure-rust", "anydoc", "iwork", "wasm", "glassbox-wasm", "encryption", "caps"]
container_id: "01M8A8KCH8CGBADTAZR9N6G7K9"
---

# Formats and limits

Glassbox identifies files from bounded header probes and their filename suffix.
Format identification never implies extraction support.
This page lists the 25 canonical format types, per-format behavior, and fixed safety caps.

## Canonical `format.type` families

Schema v3 classifies every file into one of 25 lowercase `format.type` identifiers.
Conclusive byte detection overrides the filename suffix.
Tier A magic probes match these signatures without reading weight or batch payloads:

- `GGUF` with little-endian v2 or v3, or big-endian v3 (including extensionless Ollama `sha256-*` blobs).
- Exact 8-byte `ARROW1\0\0` (Arrow IPC File) and 4-byte `FEA1` (Feather v1).
- `0xFFFFFFFF` Arrow IPC Stream continuation runs byte-first regardless of suffix, including `.onnx`. It requires a `16 B..=4 MiB` in-file length and a valid 4-byte FlatBuffers root offset at bytes `8..12`. The message bytes must validate as a zero-body `Schema`. Failed `0xFFFFFFFF` candidates never fall through to a generic 64 KiB payload read.
- Legacy length-prefixed Arrow IPC streams only for `.arrows` and `.ipc` suffixes. The 4-byte length must be `16 B..=4 MiB`, divisible by 4, and fit inside the file. The bytes must validate as a zero-body `Schema` message.

Zero-payload guarantees apply to detection and structural parsing.
Hashing follows [Digest and sampled fingerprint](inspect.md#digest-and-sampled-fingerprint).
Glassbox hashes full SHA-256 up to 128 MiB (or with `--full-hash`), otherwise three 1 MiB windows.
When byte detection is inconclusive, the longest known suffix decides (`tar.gz`, `tar.bz2`, `tar.xz`, and `tar.zst` match before single suffixes).
Unknown or missing suffixes map to `other`.

- `pdf` (`pdf`)
- `office_docs` (`doc`, `dot`, `docx`, `docm`, `dotx`, `dotm`, `odt`, `ott`, `rtf`, `pages`, `wpd`, `wp`, `wp5`, `wp6`)
- `presentations` (`ppt`, `pptx`, `pptm`, `ppsx`, `ppsm`, `pps`, `pot`, `potx`, `potm`, `odp`, `otp`, `key`)
- `spreadsheets` (`xls`, `xlt`, `xla`, `xlsx`, `xlsm`, `xlsb`, `xltx`, `xltm`, `xlam`, `ods`, `ots`, `numbers`, `dbf`)
- `text` (`txt`, `md`, `markdown`, `commonmark`, `rst`, `tex`, `org`, `adoc`, `asciidoc`, `dj`, `djot`, `mdx`, `qmd`, `rmd`, `doctags`)
- `tabular_data` (`csv`, `tsv`, `parquet`, `arrow`, `feather`, `arrows`, `ipc`)
- `structured_data` (`json`, `jsonl`, `ndjson`, `xml`, `opml`, `yaml`, `yml`, `toml`)
- `images` (`jpg`, `jpeg`, `png`, `gif`, `webp`, `heic`, `avif`, `tif`, `tiff`, `bmp`)
- `vector_graphics` (`svg`, `eps`)
- `ebooks` (`epub`, `mobi`, `azw`, `azw3`, `prc`, `djvu`, `djv`)
- `comics` (`cbz`, `cbr`)
- `audio` (`mp3`, `m4a`, `aac`, `flac`, `wav`, `ogg`, `opus`, `aiff`)
- `video` (`mp4`, `mkv`, `mov`, `avi`, `webm`, `m4v`, `mpeg`)
- `archives` (`tar.gz`, `tar.bz2`, `tar.xz`, `tar.zst`, `zip`, `rar`, `7z`, `tar`, `gz`, `bz2`, `xz`, `zst`)
- `source_code` (`py`, `go`, `js`, `ts`, `jsx`, `tsx`, `java`, `c`, `cpp`, `rs`, `sh`, `sql`)
- `web` (`html`, `htm`, `xhtml`, `xht`, `css`, `mhtml`)
- `databases` (`sqlite`, `sqlite3`, `db`, `mdb`, `accdb`)
- `personal_info` (`eml`, `msg`, `mbox`, `ics`, `vcf`)
- `subtitles` (`srt`, `vtt`, `ass`)
- `fonts` (`ttf`, `otf`, `woff`, `woff2`)
- `3d_cad` (`stl`, `obj`, `gltf`, `glb`, `step`, `stp`, `dwg`, `dxf`, `ifc`, `igs`, `iges`)
- `applications` (`exe`, `msi`, `apk`, `deb`, `rpm`, `appimage`)
- `ai_models` (`safetensors`, `gguf`, `onnx`)
- `geospatial` (`shp`, `shz`, `geojson`, `kml`, `kmz`, `gpx`, `gml`, `gpkg`, `gpkx`)
- `other` (unmapped or missing suffix)

`format.extension` keeps the literal normalized lowercase suffix without a leading dot, and is omitted when absent.
`format.extension_mismatch: true` appears only when conclusive byte detection disagrees with a known suffix family.
Valid aliases within the same family (such as `.jpg`/`.jpeg` or `.azw3`/MOBI) do not trigger a mismatch.

## Support matrix

| Input | Inspection | Extraction | Native unit | Boundaries |
| --- | --- | --- | --- | --- |
| PDF | Pure-Rust structural inspection (`lopdf 0.42.0`, zero PDFium): verified effective version (`structure.pdf.version` when established), pages, geometry, `/UserUnit`, allowlisted `/Info` + XMP `/Metadata` fallback, security (`encryption`, `/JavaScript`, `/OpenAction`), `/AcroForm`/`/XFA`/signature/outline/annotation-subtype counts, tagged-PDF detection, `/EmbeddedFiles` attachment names; validates `/PageLabels` (`pdf_page_labels_malformed` warning on malformed, cyclic, oversized `> 64`-char, or ambiguous trees, without emitting per-page label strings); leaves unsubstantiated `text_layer`/`ocr` as `unknown` | Yes (pure-Rust `pdf-inspector 1.14.2`, zero PDFium or OCR; detects unmapped/broken-`/ToUnicode` glyph corruption via `pdf_unmapped_glyphs` warning or `ocr_needed`) | Physical page (`<page>` with verified `/PageLabels` on `extract` units/markers, `origin="native"`, verified `blank` or `ocr_needed` slots) | 256 MiB native (`64 MiB` browser default / `256 MiB` override); `4,096` pages; depth `64`; `100,000` xref objects; `16 MiB` single / `64 MiB` total `/ObjStm`; `256 MiB` native / `128 MiB` `wasm32` structural and text-bearing decoded-stream preflight (verified raster-only `/Subtype /Image` XObjects exempt); unified GFM retention bounds (depth `32`, `100,000` events, `64 MiB` bytes -> closed markup, `omitted: "safety_limit"`, `partial`); safe link allowlist (`http://`, `https://`, `mailto:`, `#fragment`). Use `glassbox parse` for OCR and `glassbox screenshot` for rendering |
| Raster images | Image count, header-first pixel dimensions via 14 pure-Rust `image` codecs, allowlisted EXIF/XMP tags (`nom-exif`), and OGC GeoTIFF 1.1 IFD georeferencing (`structure.geospatial` EPSG, CRS, pixel scale, bounds on `.tif`/`.tiff`) | Not supported in `extract` (`status: "unsupported"`, `needs_ocr`, exit 2) | One image unit | `16 MiB` single-range cap across native and byte/browser transports; `16,384 x 16,384` px dimension cap; 128 MiB decode allocation. Use native `glassbox parse` for OCR |
| Plain text, Markdown, source code | Exact line count (within 16 MiB window) | Yes | Logical line | UTF-8 only; `16 MiB` single-range read window across native and byte/browser paths; 65,536 emitted units |
| DOCX, DOCM, DOTX, DOTM | `[Content_Types].xml` check, properties, counts | Yes (offline, zero LibreOffice) | Top-level paragraph, table (`<table>`), or explicit `<w:br w:type="page"/>` (`<page-break>`) | 4,096-unit cap; 65,536 chars/unit; splits mid-paragraph explicit breaks; ignores `<w:lastRenderedPageBreak/>` soft breaks; counts tables and breaks independently |
| ODT, OTT | ODF `mimetype` check, properties, counts | Yes (offline, zero LibreOffice) | Top-level paragraph or table (`<table>`) | 4,096-unit cap; 65,536 chars/unit; counts tables independently; no page-break inference |
| DOC, DOT, RTF | OLE2 stream or `{\rtf` signature check, encryption check | Yes (offline, zero LibreOffice) | Logical top-level block or data table (`<table>`) | Independent one-based data table counters; 65,536 chars/unit |
| WordPerfect (`wpd`, `wp`, `wp5`, `wp6`) | Pure-Rust `\xFFWPC` or OLE2 `PerfectOffice_MAIN` prefix header and encryption check | Identification only (`readiness.extractable: "identification_only"`) | None | 64 KiB header/OLE2 prefix check; zero prose extraction; encrypted or legacy files fail closed on inspection without decoding body text |
| Markup (`org`, `adoc`, `asciidoc`, `dj`, `djot`, `rst`, `mdx`, `qmd`, `rmd`, `commonmark`, `markdown`, `doctags`) | Frontmatter/header properties and line counts (zero body prose) | Yes (pure-Rust GFM Markdown via `org`, `jotdown`, and upgraded RST/AsciiDoc parsers, WASM-safe) | Logical Markdown block (`DocumentBlock`) | 16 MiB window; 4,096 units; 65,536 chars/unit; safe link allowlist |
| OPML (`opml`) | `<opml>` `<head>` properties and `<outline>` counts (zero outline prose) | Yes (pure-Rust hierarchical GFM bullets, WASM-safe) | Top-level outline block (`DocumentBlock`) | 16 MiB window; 200,000 XML events; depth 32; safe link allowlist |
| Web (`html`, `htm`, `xhtml`, `xht`, `mhtml`) | `<head>` metadata (`<title>`, `<meta>`, `lang`) and structural block/table counts (zero body prose) | Yes (pure-Rust HTML5 via `html-to-markdown-rs` / `html5ever` and `mail-parser` MHTML, WASM-safe) | Logical Markdown block (`DocumentBlock`) | 16 MiB window; strips `<script>`, `<style>`, comments, and unsafe links |
| Email (`eml`, `msg`) | RFC 5322 MIME headers (`mail-parser`) or OLE2 MAPI properties + attachment filenames (zero body prose) | Yes (pure-Rust `mail-parser` EML and Xberg-ported OLE2 MSG with FAT-sector padding, MS-OXRTFCP LZFu RTF decompression, Windows codepages, FILETIME dates, and nested `.msg` attachments, WASM-safe) | Logical Markdown block (`DocumentBlock`) | 16 MiB window; 16 MIME nesting levels; 128 MIME parts; 256 MSG attachments; nested `.msg` depth cap 8; non-MSG attachments listed without auto-extraction |
| PPTX, PPTM, PPSX, PPSM, POTX, POTM | `[Content_Types].xml` check, slides, properties, counts | Yes (offline, zero LibreOffice) | Slide (`<slide>`) | Source slide order; speaker notes attached to owning slide; skipped or unreadable slides leave ordinal holes; 65,536 chars/slide |
| ODP, OTP | ODF `mimetype` check, slides, properties | Yes (offline, zero LibreOffice) | Slide (`<slide>`) | Source slide order; speaker notes attached to owning slide; skipped slides leave ordinal holes |
| PPT, PPS, POT | OLE2 compound stream check, encryption check | Yes (offline, zero LibreOffice) | Single `document` unit (no `<slide>` markers) | Bare `--pages N` saturates at 1 (exit 0); explicit ranges above 1 fail with exit 1 (`unsupported_binary_deck_selection`) |
| XLSX, XLSM, ODS | Streaming sheet visibility, dimensions, headers, and `structure.shape` (`multi_table`) | Bounded preview (native reader) | Worksheet (`<sheet name="...">` + GFM table) | Bounded native readers: 200,000 XML nodes, 262,144 cells, 64 MiB XML stream, 16,384 columns, 4,096 sheets; preview capped at 6 non-empty rows x 256 columns |
| XLS, XLSB | BIFF8 `BoundSheet8` / XLSB `BrtBundleSh` directory metadata (names, visibility, type) and encryption check | Bounded preview (offline, zero LibreOffice) | Worksheet (`<sheet name="...">` + GFM table) | Monotonic case-insensitive directory pairing; single-entry-only direct bind; legacy `MultiTable` shape deferred; preview capped at 6 non-empty rows x 256 columns |
| XLTX, XLTM, XLAM, OTS | Identified as unsupported spreadsheet templates/add-ins with worksheet names (zero cell values) | Not supported (`readiness.extractable: "unsupported"`) | Worksheet | Out of scope; `inspect` and `extract` exit 2 (`status: "unsupported"`) |
| XLT, XLA, DBF | BIFF8 `BoundSheet8` directory metadata (`.xlt`/`.xla`) or dBASE header + column descriptors (`.dbf`, zero row reads) | Identification only (`readiness.extractable: "identification_only"`) | Worksheet / Record / Column | Bounded header/field inspection; 4,096 fields for `.dbf` |
| Geospatial (`shp`, `shz`, `geojson`, `kml`, `kmz`, `gpx`, `gml`, `gpkg`, `gpkx`) | Bounded header/schema/feature-count inspection plus Shapefile bounding box, `.prj` WKT/WKT2 CRS/EPSG in `.shz`, and GeoTIFF 1.1 georeferencing on `.tif`/`.tiff` (zero geometry vertex prose) | Identification only (`readiness.extractable: "identification_only"`) | Record / XmlElement / Table | 100 B SHP header + 4,096 seeks; 16 MiB XML/GeoJSON cap; read-only GeoPackage `sqlite_schema` |
| CAD (`ifc`, `step`, `stp`, `igs`, `iges`, `dxf`) | Bounded ISO-10303-21 header, 80-column IGES section, or ASCII/Binary DXF header inspection | Identification only (`readiness.extractable: "identification_only"`) | Record | 64 KiB STEP/IFC header; 16 MiB entity scan window; zero geometry coordinate values |
| EPUB | Spine, manifest, OPF properties | Yes (offline, zero LibreOffice) | Spine item (`<chapter number="..." href="...">`) | 4,096 manifest and spine entries; XHTML parts only; preserves original spine ordinal and `href` through omissions and recovery |
| MOBI, AZW, AZW3, PRC | Headers, EXTH properties | Yes | Decoded text record | Uncompressed or PalmDOC only; 64 KiB/record; 32 MiB expanded |
| CSV, TSV | Streaming 256 MiB scan with headers, canonical column types, and byte telemetry | Preview only | Dataset row (`<sheet>` + GFM table) | 256 MiB inspect scan; 16,384 columns; 1 MiB header; 1 MiB extract preview |
| JSON | Streaming 256 MiB scan with `structure.shape`, wildcard `json_pointers`, and scalar counts | Preview only | Dataset preview | 256 MiB inspect scan; `16 MiB` single-range extract cap across native and byte/browser paths; >64-key map collapse; 1,024 heterogeneous keys; 16,384 AST nodes; 1 MiB key/path budget |
| JSONL, NDJSON | Streaming 256 MiB `record_stream` shape, record counts, and wildcard `json_pointers` | Identification only | Record | 256 MiB scan; 16 MiB line buffer; same AST and pointer budgets as JSON |
| XML | Element paths, namespaces, and `structure.shape` tree with `@attr` keys | Preview only | Dataset preview | 16 MiB input; 200,000 elements; depth 128; 16,384 AST nodes; 1 MiB path budget |
| YAML, YML | Streaming 256 MiB YAML 1.2 `tree` or `multi_doc` shape and scalar counts | Identification only | Document | 256 MiB scan; 1,024 anchors; 4,096 alias expansions; 64 multi-docs; depth 64 |
| TOML | Bounded `tree` shape and scalar counts | Identification only | None | 16 MiB UTF-8 slice cap; depth 64; 16,384 AST nodes; 1 MiB key budget |
| ZIP, CBZ, TAR, TAR.GZ, GZ, 7z | Central-directory / header entry listing, uncompressed byte totals, and unsafe path-traversal detection (`structure.archive.unsafe_paths` + `archive_unsafe_entry_paths` warning); CBZ image count | Identification only | Archive entry | Zero per-entry local-header seeks on ZIP; 4,096 entries; 64 MiB GZIP scan; 256 MiB declared cap |
| Subtitles (`vtt`, `srt`) | Cue count (`time_intervals`), track duration (`structure.audio.duration_ms`), and optional WebVTT title (zero cue text in `inspect`) | Yes (pure-Rust timestamped `TimeInterval` units emitting `<time>` markers, WASM-safe) | Time interval (`<time>`) | 16 MiB window; 65,536 cues; strips `NOTE`/`STYLE`/`REGION` blocks and cue HTML tags |
| RAR, CBR | Header listing only | Not supported | None | No decompression; 16384 headers |
| Apple iWork (Pages, Numbers, Key) | Native `.iwa` package marker detection plus embedded QuickLook preview metadata | Yes (Xberg-ported pure-Rust `.iwa` Snappy+Protobuf + full Numbers `TST.Tile` v1–v5 decoder; Pages & Keynote in full; Numbers 6x256 Markdown preview or full RFC 4180 export via `--format csv`; QuickLook fallback for preview-only packages) | Paragraph (`.pages`), Slide (`.key`), Worksheet preview (`.numbers`), or Derived preview fallback | 16 MiB per `.iwa` / 64 MiB total expansion; 512 members; 4,096 units; 1,048,576 cell cap; Markdown/JSON preview capped at 6 rows x 256 columns (`origin: "derived_preview"`); `--format csv` exports full sheets |
| DjVu (`djvu`, `djv`) | Identification | Identification only | None | No text, image, OCR, or page-count extraction |
| Parquet | Thrift footer schema, row count, row-group count, and `structure.shape` table | Identification only | Dataset row | 4 MiB footer seek cap; encrypted `PARE` footers rejected; extraction deferred |
| Apache Arrow IPC File (`arrow`, `feather` v2, `ipc`, `ARROW1\0\0`) | FlatBuffers `Footer` schema, `structure.shape` table, exact `record_batches`, and exact `rows` for `0..=5` batches within budget | Identification only | Record batch, Dataset row | 4 MiB + 18 B framing cap; 8 seeks; `> 5` batches or post-footer scan cap omit `rows` (`partial`, `shape_scan_cap_exceeded`); oversized footer returns `metadata_cap_exceeded` and `failed` (exit 1); zero payload reads in detection/parsing |
| Apache Arrow IPC Stream (`arrows`, `ipc`, `0xFFFFFFFF`, legacy length-prefixed) | FlatBuffers `Schema` message, `structure.shape` table, and frame hopping skipping `DictionaryBatch` row counts | Identification only | Record batch, Dataset row | 4 MiB framing cap; 256 seeks; post-schema scan cap keeps observed `record_batches` and omits `rows` (`partial`, `shape_scan_cap_exceeded`); length `> 4 MiB` with continuation or in-file legacy length returns `metadata_cap_exceeded`, while legacy length past EOF returns `arrow_ipc_malformed` (both `failed`, exit 1, no retained prefix); zero payload reads in detection/parsing |
| Apache Feather v1 (`feather`, `FEA1`) | FlatBuffers `CTable` schema, `structure.shape` table, and `CTable.num_rows` projected into `rows` | Identification only | Dataset row | 4 MiB + 12 B framing cap; 8 seeks; zero payload reads in detection/parsing |
| GGUF (`gguf`, extensionless `GGUF`) | LE v2–v3 and BE v3 binary header, KV metadata, tensor directory, and `structure.model` | Identification only | Tensor, Model shard | 64 MiB metadata; 4,096 seeks; 262,144 tensors; 65,536 KV entries; zero payload reads in detection/parsing |
| Safetensors (`safetensors`) | Streaming RFC 8259 JSON tensor directory, 22 wire dtypes, packed-quant checks, and `structure.model` | Identification only | Tensor, Model shard | 32 MiB header; 24 MiB retained budget; 262,144 tensors; 1,024 `__metadata__` entries; zero payload reads in detection/parsing |
| ONNX (`onnx`) | Protobuf `ModelProto` opsets, nodes, initializers, I/O descriptors, `MatMulNBits` logical `K * N`, `external_data`, and `structure.model` | Identification only | Tensor, Model shard | 16 MiB metadata; 16,384 seeks; depth 16; subgraph depth 4; 500,000 elements; seek-only payloads in detection/parsing |
| SQLite | Read-only `O_RDONLY` page-1 `sqlite_schema` tables, views, and DDL columns | Identification only | Table | 16 MiB read cap; 256 pages; `rows` omitted; zero WAL/SHM sidecars; non-SQLite `.db` unsupported |
| Audio (`mp3`, `m4a`, `aac`, `flac`, `wav`, `ogg`, `opus`, `aiff`) | Pure-Rust metadata-only inspection via `lofty` (zero FFmpeg): tags (title, artist, year, language) plus `structure.audio` (container, duration, sample rate, channels, bitrate) | Opt-in (`--asr`, `--extract-audio`) via FFmpeg | Time interval (`<time>`) | Requires FFmpeg for extract; `--asr` needs an ASR backend; `--extract-audio` requires `--output-dir` |
| Video (`mp4`, `mkv`, `mov`, `avi`, `webm`, `m4v`, `mpeg`) | Metadata-only identification | Opt-in (`--imagegrid`, `--asr`, `--extract-audio`) via FFmpeg | Time interval (`<time>`) for `--asr` | `--imagegrid` requires motion video and `-o` or `--output-dir` (250-tile custom cap); `--asr` and `--extract-audio` require an audio track |
| Other formats | Identification | Not supported | None | Report marks `status: "unsupported"` |

For audio and video files, `glassbox inspect` stays metadata-only and never spawns FFmpeg, contact sheets, or ASR.
Plain `glassbox extract FILE` without media flags also skips FFmpeg; pass `--imagegrid`, `--asr`, or `--extract-audio` to opt in. See [Content extraction](extract.md#media-extraction).

Plain text splits lines at `\n` and strips an immediately preceding `\r`.
A trailing newline does not add an empty unit; a final line without `\n` still counts.
Empty input has zero lines, and a leading byte-order mark is ignored.

Plain text reads stop at a 16 MiB window and cut cleanly on whole UTF-8 lines.
A file past 16 MiB reports partial availability rather than a fabricated total.
One extraction emits at most 65,536 selected units; withheld units are disclosed as truncated coverage.

## Dataset and workbook outputs: previews versus `--format csv`

CSV, TSV, JSON, XML, and workbooks (`.xlsx`, `.xlsm`, `.ods`, `.xls`, `.xlsb`, `.numbers`) stay bounded previews under `--format markdown`, `--format text`, and `--format json`.
Pass `--format csv` to export full RFC 4180 CSV tables from `.numbers`, `.xlsx`, `.xlsm`, `.xlsb`, `.xls`, `.ods`, `.csv`, and `.tsv` (bounded by reader memory and cell safety caps, honoring `--pages` sheet selection, and writing one `.csv` file per sheet under `--output-dir`).

All six workbook formats enforce the same Markdown/JSON preview ceiling:

- At most **6 non-empty rows** per worksheet (1 header row plus up to 5 data rows).
- At most **256 columns** per row.
- Original one-based sheet numbers and names preserved in `<sheet number="..." name="..."/>`.
- Provenance tagged with `origin: "derived_preview"`.
- Truncated rows, truncated columns, or omitted worksheets (hidden, empty, chart, unreadable, or ambiguous) set `status: "partial"` and exit 2.

For `.xls` and `.xlsb`, Glassbox reads `BoundSheet8` or `BrtBundleSh` directory entries and pairs named tables monotonically against unique case-insensitive directory names.
A bare table binds directly only when the workbook directory contains exactly one entry.
Ambiguous, duplicate, or out-of-order matches are omitted rather than guessed, and legacy `MultiTable` inspection shape classification remains deferred.
Spreadsheet templates (`.xltx`, `.xltm`, `.ots`) are out of scope and report `readiness.extractable: "unsupported"` with exit 2.
See [Content extraction](extract.md) for GFM table rendering.

## Schema-path budgets

JSON, JSONL/NDJSON, and XML inspection publishes schema names in `structure.names` and structural profiles in `structure.shape`.
Inspection never emits scalar or attribute values.
JSON and JSONL emit RFC 6901 `json_pointers` with `*` wildcards for arrays and collapsed maps under a 1 MiB cap.
XML keeps `xml_paths` and `xml_namespaces` alongside `structure.shape` under a 1 MiB path budget.
When a scan or AST cap stops collection, Glassbox emits the observed prefix with `partial` status.
Cap hits record a `shape_scan_cap_exceeded` or `metadata_cap_exceeded` warning diagnostic.

## Encryption

PDF security state appears in `structure.pdf` (`security_handler_revision` and `permissions`) and `readiness.encrypted`.
Verified effective PDF version (`structure.pdf.version`, computed numerically from `%PDF-M.N` header and catalog `/Version` override without downgrading) is emitted on ordinary unlocked PDFs and empty-password `accessible` encrypted PDFs, and omitted whenever unestablished (such as password-protected `locked` PDFs where the catalog cannot be read, malformed or truncated PDFs, and all non-PDFs).
Accessible encrypted PDFs open with an empty user password in pure-Rust `lopdf` and report `readiness.encrypted: "accessible"`.
Locked encrypted PDFs retain `readiness.extractable: "supported"` alongside `readiness.encrypted: "locked"`, distinguish parse failures from lock state, and leak zero page prose.
Confirmed encrypted Office, ODF, and binary workbook files report `readiness.encrypted: "locked"` while keeping format capability in `readiness.extractable`:

- OOXML `EncryptedPackage` OLE wrappers (for example, password-protected `.docx`, `.xlsx`, `.pptx`)
- BIFF8 `FILEPASS` records in `.xls`
- Word FIB `fEncrypted` flags in `.doc`
- Encrypted ODF manifests

When file headers cannot rule out encryption, Glassbox reports `readiness.encrypted: "unknown"`.
Encrypted Parquet files using `PARE` footer magic fail inspection cleanly and report `readiness.encrypted: "locked"`.
Encrypted MOBI text stays unavailable while embedded metadata is retained.
Confirmed locked files stop extraction immediately with `status: "failed"` and exit 1 without leaking prose.
Glassbox never bypasses passwords or DRM.

## Unsupported and identification-only inputs

Readiness (`readiness.extractable`) stays separate from operation `status` and CLI exit code.
Unknown formats report `file`, `format`, and hashing facts with `readiness.extractable: "unsupported"`, `status: "unsupported"`, and exit 2.
Fatal input, hashing, detection, or parser errors report `status: "failed"` and exit 1.

Identification-only formats report `readiness.extractable: "identification_only"`.
This group covers generic ZIP, CBZ, Parquet, Arrow IPC, Feather v1, GGUF, Safetensors, ONNX, SQLite, JSONL, NDJSON, YAML, TOML, WordPerfect (`.wpd`, `.wp`, `.wp5`, `.wp6`), geospatial formats (`.shp`, `.shz`, `.geojson`, `.kml`, `.kmz`, `.gpx`, `.gml`, `.gpkg`, `.gpkx`), CAD formats (`.ifc`, `.step`, `.stp`, `.igs`, `.iges`, `.dxf`), and legacy spreadsheet variants (`.xlt`, `.xla`, `.dbf`).
Exit codes follow final operation status: `complete` exits 0, `partial` or `unsupported` exits 2, and `failed` exits 1.
Metadata readers or finalization can set `partial` status.
Fatal errors return `failed` (exit 1), including fatal cap errors such as `metadata_cap_exceeded`.
For inspect-only AI models and Arrow/Feather files, `extract` returns `status: "unsupported"` (exit 2) with `extract_unsupported_format` and empty content units.
This applies whenever inspect-only routing succeeds, including warning-only `partial` metadata.
Fatal input, hashing, detection, or metadata failures make `extract` return `status: "failed"` (exit 1).
Non-SQLite `.db` files lack the 16-byte SQLite 3 header and return `status: "unsupported"` with exit 2.
DjVu reports `readiness.extractable: "identification_only"` with `status: "unsupported"` and exit 2.

## Safety cap inventory

All reader caps are fixed; no flag raises them.
Zero-payload guarantees apply to detection and structural parsing; see [Digest and sampled fingerprint](inspect.md#digest-and-sampled-fingerprint) for hashing reads.

- PDF (pure Rust, zero PDFium or Tesseract): `256 MiB` native aggregate byte ceiling (`64 MiB` browser pre-copy default, override up to `256 MiB`), `4,096` physical pages, `/Pages` tree depth `64`, `100,000` xref indirect objects, `65,536` structural visited nodes, `16 MiB` single / `64 MiB` total `/ObjStm` expansion (`100x` ratio guard above `64 KiB`), `256 MiB` native / `128 MiB` `wasm32` decoded-stream preflight for structural and text-bearing streams (covering `/ObjStm`, `/XRef`, `/Contents`, `/Form`, fonts, metadata, repeated `/Contents` occurrences, and non-exempt `/DecodeParms` predictor bounds; verified raster-only `/Subtype /Image` XObjects and attached `/SMask`, `/Mask`, `/Alternates`, and `/Thumb` images not referenced in non-image roles are exempt during text-only `inspect` and `extract`), unified GFM retention bounds (depth `32`, `100,000` events, `64 MiB` decoded Markdown bytes — closing markup cleanly with `selection.omitted: "safety_limit"`, `status: "partial"`, `completeness: "partial"`, and deterministic warning diagnostics `pdf_gfm_retention_limit` or `pdf_text_byte_cap`), `/PageLabels` validation (omitting oversized `> 64`-char, control-bearing, invalid, or ambiguous labels with warning `pdf_page_labels_malformed` rather than clipping, while preserving physical ordinals; per-page label strings appear in `extract`, not `inspect`), safe link allowlist (`http://`, `https://`, `mailto:`, safe `#fragment`), and raw HTML / forged-marker neutralization. Valid PDF `--thumbnail` requests return `pdf_thumbnail_unsupported` (`partial`, exit 2) without writing the target path; use `glassbox screenshot`.
- Transport parity and browser boundary: Both native file and portable byte/browser paths enforce the same `16 MiB` single-range cap for raster, JSON extract, and plain-text metadata, the `16,384 px` raster dimension cap, and the `256 MiB` physical ceiling (`64 MiB` default / `256 MiB` max override pre-copy cap in `glassbox-wasm`). Host-independent logical filename validation on byte/browser paths rejects empty strings, `> 1,024` UTF-8 bytes, `.`, `..`, `/`, `\`, `:` (drive/stream separator), control characters, and Unicode line/paragraph separators (`U+2028`, `U+2029`). Browser `glassbox-wasm` `pages` selectors and `maxChars`/`maxTokens` caps require exact JavaScript safe integers (`<= Number.MAX_SAFE_INTEGER`, `9,007,199,254,740,991` / `2^53 - 1`), rejecting larger values with `invalid_options` so `JSON.parse` never silently rounds requested ordinals.
- Container reader: 256 MiB physical input, separate 256 MiB declared ZIP expansion cap, 16 MiB per range, 64 MiB cumulative.
- Archives: 4,096 entries, duplicate-name checks, 16 MiB per entry, 256 MiB total; zero per-entry local-header seeks during ZIP listing.
- Spreadsheets: native `.xlsx`, `.xlsm`, and `.ods` readers bound work at 200,000 XML nodes, 262,144 cells, 1,048,576 rows, 64 MiB cumulative XML stream, 16,384 columns, 4,096 sheets, and 1 MiB headers. Binary `.xls` and `.xlsb` isolation enforces an 8 MiB aggregate retained preview-character cap, a 64 MiB cumulative isolation copy cap, and a 16-part VML drawing quota per XLSB sheet. Extraction across all five formats (`.xlsx`, `.xlsm`, `.ods`, `.xls`, `.xlsb`) caps previews at 6 non-empty rows and 256 columns per sheet.
- Streaming shape scans (CSV, TSV, JSON, JSONL, NDJSON, YAML): 256 MiB scanned bytes per file. JSONL buffers up to 16 MiB per line.
- CSV and TSV records: 16,384 columns, 1 MiB header cap, and 2 MiB per data row.
- TOML slice reader: 16 MiB UTF-8 input.
- Parquet Thrift footer: 4 MiB footer seek cap and 8 seeks.
- Arrow IPC File: 4 MiB + 18 B framing cap, 8 seeks, nested field depth 64, and 250,000 FlatBuffers steps. Exact row counting covers up to 5 record batches when all framed blocks fit the budget.
- Arrow IPC Stream: 4 MiB framing cap, 256 seeks, nested field depth 64, and 250,000 FlatBuffers steps.
- Feather v1: 4 MiB + 12 B framing cap, 8 seeks, and 250,000 FlatBuffers steps. It checks flat `CTable`/`Column`/`PrimitiveArray`/`TypeMetadata` bounds without a nested Arrow `Field` tree.
- GGUF header reader: 64 MiB metadata, 4,096 seeks, 262,144 tensors, and 65,536 KV entries (LE v2–v3 and BE v3). Tensor headers allow 8 dimensions, 4 KiB keys, and 1 KiB names.
- Safetensors header reader: 32 MiB JSON header, 24 MiB retained memory budget, and 262,144 tensors. Headers allow 1,024 `__metadata__` entries, 4 KiB keys, and rank 16.
- ONNX wire reader: 16 MiB metadata, 16,384 seeks, Protobuf depth 16, subgraph depth 4, and 500,000 elements. Retention allows 64 inputs and 64 outputs (separate caps), 64 opsets, 512 op types, and 256 unique `external_data` filenames. Name tables allow 65,536 initializer names (4 MiB) and 65,536 consumer roles (4 MiB).
- Model companions and cache: 4 MiB per JSON manifest, 64 KiB `README.md` YAML frontmatter, and 128 KiB retained index basenames. Shard verification caps at 512 shards. `DirCompanionCache` holds at most 64 directories and an 8 MiB aggregate memory budget (`COMPANION_CACHE_MAX_TOTAL_BYTES`). It bounds both transient companion parser buffers and retained cache entries with `O(1)` shared immutable hits. That budget spans all cached directories, index slots, shard tables, and sidecar stats. Each directory keeps separate 64-slot caches for index manifests, shard packages, and ONNX sidecar stats.
- SQLite catalog reader: 16 MiB total reads, 256 B-tree pages, 512 seeks, and 4,096 tables or views.
- Shape AST limits: 16,384 unique AST nodes, 1 MiB retained key bytes, and depth 64 (128 for XML).
- Object map collapse: objects above 64 keys collapse one-way into `map` at `>= 90%` homogeneity. Heterogeneous objects cap at 1,024 keys.
- YAML stream limits: 1,024 anchors (4 KiB max name), 4,096 alias expansions, and 64 distinct multi-document shapes.
- Images: 16,384 x 16,384 pixels, 128 MiB allocation.
- Plain text: 16 MiB read window, 65,536 emitted selected units.
- Office, ODF, RTF, and EPUB: 4,096-unit cap for DOCX and ODT; 65,536 characters per unit; Word tables nest at most 16 levels.
- Platform coverage: pure-Rust PDF, Office, and browser `glassbox-wasm` extraction are verified on Linux ARM64 (`glytchbot-1`), covered by the blocking Linux x86-64, Linux ARM64, and Ubuntu x86-64 `wasm` CI jobs (`.github/workflows/glassbox-ci.yml`), and remain non-blocking `UNTESTED` on macOS and Windows. See [`glassbox-wasm`](../crates/litx-wasm/README.md) for the browser worker capability boundary.
- Media extraction: 250-tile custom `--imagegrid` cap and 600-second lead-in VAD scan cap for `--asr short`. FFmpeg subprocess timeouts cap at 15 s or 30 s per call.

Every cap hit discloses the omission through a diagnostic, truncation marker, or partial status.

## Where to go next

- [CLI reference and parsing](cli.md) for all flags and exits.
- [Metadata inspection](inspect.md) for the full 24-format table and v3 readiness mapping.
- [Content extraction](extract.md) for `bodymatter:v1` markers and native selection.
- [OCR and troubleshooting](ocr-and-troubleshooting.md) for OCR behavior per format.
