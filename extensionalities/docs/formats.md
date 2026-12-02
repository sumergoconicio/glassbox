---
title: "Formats and limits"
type: "documentation"
content_type: "Guide"
schema: "chai.metadata/v2"
id: "01M8A8KCH859QZ4H83EXA9HRA7"
tags: ["formats", "limits", "identifies", "implies", "lists", "classifies", "overrides", "inconclusive", "longest", "decides"]
container_id: "01M8A8KCH8CGBADTAZR9N6G7K9"
---

# Formats and limits

Glassbox identifies files from a 64 KiB byte prefix and their filename suffix.
Format identification never implies extraction support.
This page lists the 23 canonical format types, per-format behavior, and fixed safety caps.

## Canonical `format.type` families

Schema v3 classifies every file into one of 23 lowercase `format.type` identifiers.
Conclusive byte detection overrides the filename suffix.
When byte detection is inconclusive, the longest known suffix decides (`tar.gz`, `tar.bz2`, `tar.xz`, and `tar.zst` match before single suffixes).
Unknown or missing suffixes map to `other`.

- `pdf` (`pdf`)
- `office_docs` (`doc`, `docx`, `odt`, `rtf`, `pages`)
- `presentations` (`ppt`, `pptx`, `odp`, `key`)
- `spreadsheets` (`xls`, `xlsx`, `xlsm`, `ods`, `numbers`)
- `text` (`txt`, `md`, `rst`, `tex`)
- `tabular_data` (`csv`, `tsv`, `parquet`, `arrow`)
- `structured_data` (`json`, `jsonl`, `ndjson`, `xml`, `yaml`, `yml`, `toml`)
- `images` (`jpg`, `jpeg`, `png`, `gif`, `webp`, `heic`, `avif`, `tif`, `tiff`, `bmp`)
- `vector_graphics` (`svg`, `eps`)
- `ebooks` (`epub`, `mobi`, `azw`, `azw3`, `prc`, `djvu`, `djv`)
- `comics` (`cbz`, `cbr`)
- `audio` (`mp3`, `m4a`, `aac`, `flac`, `wav`, `ogg`, `opus`, `aiff`)
- `video` (`mp4`, `mkv`, `mov`, `avi`, `webm`, `m4v`, `mpeg`)
- `archives` (`tar.gz`, `tar.bz2`, `tar.xz`, `tar.zst`, `zip`, `rar`, `7z`, `tar`, `gz`, `bz2`, `xz`, `zst`)
- `source_code` (`py`, `go`, `js`, `ts`, `jsx`, `tsx`, `java`, `c`, `cpp`, `rs`, `sh`, `sql`)
- `web` (`html`, `htm`, `css`, `mhtml`)
- `databases` (`sqlite`, `sqlite3`, `db`, `mdb`, `accdb`)
- `personal_info` (`eml`, `msg`, `mbox`, `ics`, `vcf`)
- `subtitles` (`srt`, `vtt`, `ass`)
- `fonts` (`ttf`, `otf`, `woff`, `woff2`)
- `3d_cad` (`stl`, `obj`, `gltf`, `glb`, `step`, `stp`, `dwg`, `dxf`)
- `applications` (`exe`, `msi`, `apk`, `deb`, `rpm`, `appimage`)
- `other` (unmapped or missing suffix)

`format.extension` keeps the literal normalized lowercase suffix without a leading dot, and is omitted when absent.
`format.extension_mismatch: true` appears only when conclusive byte detection disagrees with a known suffix family.
Valid aliases within the same family (such as `.jpg`/`.jpeg` or `.azw3`/MOBI) do not trigger a mismatch.

## Support matrix

| Input | Inspection | Extraction | Native unit | Boundaries |
| --- | --- | --- | --- | --- |
| PDF | Pages, geometry, security, text-layer and OCR readiness | Yes | Physical page (`<page>` with `/PageLabels`) | 4096 pages; 64 MiB text; 128 MiB OCR raster budget |
| Raster images | Image count, header check, pixel dimensions | Yes | One image unit | 16384 x 16384 decode bound; 128 MiB decode allocation |
| Plain text, Markdown, source code | Exact line count | Yes | Logical line | UTF-8 only; 16 MiB read window; 65536 emitted units |
| DOCX | Package parts, properties, counts | Yes | Top-level paragraph, table (`<table>`), or explicit `<w:br w:type="page"/>` (`<page-break>`) | 4096 blocks; 65536 chars/unit; ignores `<w:lastRenderedPageBreak/>` |
| PPTX | Slides, properties, counts | Yes | Slide (`<slide>`) | Relationship order; 65536 characters per slide |
| XLSX, XLSM | Streaming sheet visibility, dimensions, headers, and canonical column types in `structure.shape` | Yes | Worksheet (`<sheet name="...">` + GFM table) | 262,144 profiled cells; 64 MiB XML stream; 16,384 columns; 4,096 sheets |
| ODT | Properties, counts | Yes | Top-level paragraph or table (`<table>`) | Same atomic block rules as DOCX; no page-break inference |
| ODP | Slides, properties | Yes | Slide (`<slide>`) | Document order |
| ODS | Streaming sheet visibility, dimensions, headers, and canonical column types in `structure.shape` | Yes | Worksheet (`<sheet name="...">` + GFM table) | Same streaming spreadsheet caps as XLSX |
| EPUB | Spine, manifest, OPF properties | Yes | Spine item (`<chapter href="...">`) | 4096 manifest and spine entries; XHTML parts only |
| MOBI, AZW, AZW3, PRC | Headers, EXTH properties | Yes | Decoded text record | Uncompressed or PalmDOC only; 64 KiB/record; 32 MiB expanded |
| CSV, TSV | Streaming 256 MiB scan with headers, canonical column types, and byte telemetry | Preview only | Dataset row (`<sheet>` + GFM table) | 256 MiB inspect scan; 16,384 columns; 1 MiB header; 1 MiB extract preview |
| JSON | Streaming 256 MiB scan with `structure.shape`, wildcard `json_pointers`, and scalar counts | Preview only | Dataset preview | 256 MiB scan; >64-key map collapse; 1,024 heterogeneous keys; 16,384 AST nodes; 1 MiB key/path budget |
| JSONL, NDJSON | Streaming 256 MiB `record_stream` shape, record counts, and wildcard `json_pointers` | Identification only | Record | 256 MiB scan; 16 MiB line buffer; same AST and pointer budgets as JSON |
| XML | Element paths, namespaces, and `structure.shape` tree with `@attr` keys | Preview only | Dataset preview | 16 MiB input; 200,000 elements; depth 128; 16,384 AST nodes; 1 MiB path budget |
| YAML, YML | Streaming 256 MiB YAML 1.2 `tree` or `multi_doc` shape and scalar counts | Identification only | Document | 256 MiB scan; 1,024 anchors; 4,096 alias expansions; 64 multi-docs; depth 64 |
| TOML | Bounded `tree` shape and scalar counts | Identification only | None | 16 MiB UTF-8 slice cap; depth 64; 16,384 AST nodes; 1 MiB key budget |
| ZIP, CBZ | Central-directory-only entry names and counts; CBZ image count | Identification only | Archive entry | Zero per-entry local-header seeks; `"central-directory-declared"` provenance; local headers verified on member read; 4,096 entries; 16 MiB/entry; 256 MiB total |
| RAR, CBR | Header listing only | Not supported | None | No decompression; 16384 headers |
| Apple iWork (Pages, Numbers, Key) | Embedded previews | Preview only | Derived preview | No complete native decoder |
| DjVu (`djvu`, `djv`) | Identification | Identification only | None | No text, image, OCR, or page-count extraction |
| Parquet | Thrift footer schema, row count, row-group count, and `structure.shape` table | Identification only | Dataset row | 4 MiB footer seek cap; encrypted `PARE` footers rejected; extraction deferred |
| SQLite | Read-only `O_RDONLY` page-1 `sqlite_schema` tables, views, and DDL columns | Identification only | Table | 16 MiB read cap; 256 pages; `rows` omitted; zero WAL/SHM sidecars; non-SQLite `.db` unsupported |
| Audio (`mp3`, `m4a`, `aac`, `flac`, `wav`, `ogg`, `opus`, `aiff`) | Metadata-only identification | Opt-in (`--asr`, `--extract-audio`) via FFmpeg | Time interval (`<time>`) | Requires FFmpeg; `--asr` needs an ASR backend; `--extract-audio` requires `--output-dir` |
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

## Dataset outputs stay previews

CSV, TSV, JSON, XML, spreadsheets, and iWork outputs are bounded previews.
No flag converts them into full exports.
Extraction reports mark preview units with `origin: "derived_preview"` and `completeness: "partial"`.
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
Accessible encrypted PDFs open with PDFium and report `readiness.encrypted: "accessible"`.
Locked encrypted files report `readiness.encrypted: "locked"`.
Encrypted Parquet files using `PARE` footer magic fail inspection cleanly and report `readiness.encrypted: "locked"`.
Encrypted MOBI text stays unavailable while embedded metadata is retained.
Glassbox never bypasses passwords or DRM.

## Unsupported and identification-only inputs

Unknown formats still report `file`, `format`, and hashing facts with `readiness.extractable: "unsupported"` and exit 2.
Unreadable files report `status: "failed"` and exit 1.
Generic ZIP, CBZ, Parquet, SQLite, JSONL, NDJSON, YAML, and TOML complete inspection with exit 0 and `readiness.extractable: "identification_only"`.
Non-SQLite `.db` files lack the 16-byte SQLite 3 header and return `status: "unsupported"` with exit 2.
DjVu reports `readiness.extractable: "identification_only"` with `status: "unsupported"` and exit 2.

## Safety cap inventory

All reader caps are fixed; no flag raises them:

- PDF: 4,096 pages, 64 MiB decoded text, 128 MiB shared OCR staging.
- Container reader: 256 MiB physical input, 16 MiB per range, 64 MiB cumulative.
- Archives: 4,096 entries, 16 MiB per entry, 256 MiB total; zero per-entry local-header seeks during ZIP listing.
- Spreadsheets: 1,048,576 rows, 262,144 profiled cells, 64 MiB cumulative XML stream, 16,384 columns, 4,096 sheets, and 1 MiB headers.
- Streaming shape scans (CSV, TSV, JSON, JSONL, NDJSON, YAML): 256 MiB scanned bytes per file. JSONL buffers up to 16 MiB per line.
- CSV and TSV records: 16,384 columns, 1 MiB header cap, and 2 MiB per data row.
- TOML slice reader: 16 MiB UTF-8 input.
- Parquet Thrift footer: 4 MiB footer seek cap and 8 seeks.
- SQLite catalog reader: 16 MiB total reads, 256 B-tree pages, 512 seeks, and 4,096 tables or views.
- Shape AST limits: 16,384 unique AST nodes, 1 MiB retained key bytes, and depth 64 (128 for XML).
- Object map collapse: objects above 64 keys collapse one-way into `map` at `>= 90%` homogeneity. Heterogeneous objects cap at 1,024 keys.
- YAML stream limits: 1,024 anchors (4 KiB max name), 4,096 alias expansions, and 64 distinct multi-document shapes.
- Images: 16,384 x 16,384 pixels, 128 MiB allocation.
- Plain text: 16 MiB read window, 65,536 emitted selected units.
- DOCX and PPTX: 65,536 characters per unit; Word tables nest at most 16 levels.
- Media extraction: 250-tile custom `--imagegrid` cap, 600-second lead-in VAD scan cap for `--asr short`, and 15 s / 30 s per-call FFmpeg subprocess timeouts.

Every cap hit discloses the omission through a diagnostic, truncation marker, or partial status.

## Where to go next

- [CLI reference and parsing](cli.md) for all flags and exits.
- [Metadata inspection](inspect.md) for the full 23-format table and v3 readiness mapping.
- [Content extraction](extract.md) for `bodymatter:v1` markers and native selection.
- [OCR and troubleshooting](ocr-and-troubleshooting.md) for OCR behavior per format.
