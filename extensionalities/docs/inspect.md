---
title: "Metadata inspection"
type: "documentation"
content_type: "Runbook"
schema: "chai.metadata/v2"
id: "01M8A8KCH87VDMX2AY8PF3JAYG"
tags: ["metadata", "inspection", "pure-rust", "pdf", "thumbnails", "iwork", "readiness", "shape", "ai-models", "fingerprints"]
container_id: "01M8A8KCH8CGBADTAZR9N6G7K9"
---

# Metadata inspection

`glassbox inspect` reports what a file is without exposing content.
It returns file identity, format, embedded metadata, structure, and extraction readiness.
It never returns body text, row values, or OCR text.
Use [content extraction](extract.md) when you need document content.

## Report structure (schema v3)

Every inspect report uses `schema_version: 3` and `kind: "inspect"`.
It contains `status` (`complete`, `partial`, `unsupported`, or `failed`) and five keyed blocks:

- **`file`**: `path`, `name`, `bytes`, optional `sha256`, optional `fingerprint`, and optional `file_id`.
- **`format`**: `type`, optional `mime`, optional `extension`, and optional `extension_mismatch: true`.
- **`description`**: embedded properties (`title`, `authors`, `subject`, `keywords`, `language`, `created_at`, `modified_at`, and `software`). Serializes as `{}` when empty.
- **`structure`**: keyed `counts`, optional grouped `names`, optional `pdf` structural/catalog/security facts (version, geometry, encryption, forms/XFA, signatures, outlines, tagged status, annotations, JavaScript/OpenAction), optional `image` geometry, optional `exif` allowlisted EXIF/XMP tags, optional `office` active-content/triage signals (macros, comments, revisions, external links, embedded objects, charts, pivot tables, hidden slides, custom property keys), optional `geospatial` CRS/EPSG/bbox/GeoTIFF signals, optional `audio` header properties (container, duration, sample rate, channels, bitrate), optional `archive` sizing and unsafe-path signals, optional `shape` profile, and optional `model` metadata.
- **`readiness`**: single-hop routing flags (`extractable`, `encrypted`, `text_layer`, and `ocr`).

Glassbox omits `diagnostics` and `artifacts` when empty.
Glassbox omits `provenance` unless you pass `--verbose`.
No `next_step` or `advice` block appears in v3 reports.

## Format classification

`format.type` classifies every file into one of 25 lowercase identifiers.
Conclusive byte detection overrides the filename suffix.
Tier A magic probes match these signatures without reading weight or batch payloads:

- `GGUF` with little-endian v2 or v3, or big-endian v3 (including extensionless Ollama `sha256-*` blobs).
- Exact 8-byte `ARROW1\0\0` (Arrow IPC File) and 4-byte `FEA1` (Feather v1).
- `0xFFFFFFFF` Arrow IPC Stream continuation runs byte-first regardless of suffix, including `.onnx`. It requires a `16 B..=4 MiB` in-file length and a valid 4-byte FlatBuffers root offset at bytes `8..12`. The message bytes must validate as a zero-body `Schema`. Failed `0xFFFFFFFF` candidates never fall through to a generic 64 KiB payload read.
- Legacy length-prefixed Arrow IPC streams only for `.arrows` and `.ipc` extensions. The 4-byte length must be `16 B..=4 MiB`, divisible by 4, and fit inside the file. The bytes must validate as a zero-body `Schema` message.

Zero-payload guarantees apply to detection and structural parsing; hashing follows [Digest and sampled fingerprint](#digest-and-sampled-fingerprint).
When byte detection is inconclusive, the longest known suffix decides (`tar.gz` before `gz`).
Unknown or absent suffixes map to `other`.

`format.extension` keeps the literal normalized lowercase suffix without a leading dot.
Glassbox omits `format.extension` when a filename has no suffix.
`format.extension_mismatch: true` appears only when conclusive byte detection disagrees with a known suffix family.
Valid macro and template variants within the same family (such as `.docm`, `.dotx`, `.potm`, `.ott`, or `.otp`) do not trigger a false mismatch.
Before granting Office, OpenDocument, or RTF capability, metadata-only inspection verifies structural evidence without invoking `anydoc` or reading body prose or cell values:

- **OOXML packages**: verifies `[Content_Types].xml` entries for Word (`.docx`, `.docm`, `.dotx`, `.dotm`), presentations (`.pptx`, `.pptm`, `.ppsx`, `.ppsm`, `.potx`, `.potm`), and workbooks (`.xlsx`, `.xlsm`, `.xlsb`).
- **OpenDocument packages**: verifies ODF document and template `mimetype` declarations (`.odt`, `.ott`, `.odp`, `.otp`, `.ods`).
- **OLE2 compound files**: verifies compound directory streams for `.doc`, `.ppt`, `.pps`, `.pot`, `.xls`, and `EncryptedPackage` wrappers.
- **RTF files**: verifies the `{\rtf` header signature.

A generic ZIP with a container suffix such as `.docx` without valid Office structure classifies as `archives` and sets `extension_mismatch: true`.
Unsupported raster formats such as PSD classify as `images` and return `unsupported` status instead of failing inspection.

| `format.type` | Extensions (longest suffix first) |
| --- | --- |
| `pdf` | `pdf` |
| `office_docs` | `doc`, `dot`, `docx`, `docm`, `dotx`, `dotm`, `odt`, `ott`, `rtf`, `pages`, `wpd`, `wp`, `wp5`, `wp6` |
| `presentations` | `ppt`, `pptx`, `pptm`, `ppsx`, `ppsm`, `pps`, `pot`, `potx`, `potm`, `odp`, `otp`, `key` |
| `spreadsheets` | `xls`, `xlt`, `xla`, `xlsx`, `xlsm`, `xlsb`, `xltx`, `xltm`, `xlam`, `ods`, `ots`, `numbers`, `dbf` |
| `text` | `txt`, `md`, `markdown`, `commonmark`, `rst`, `tex`, `org`, `adoc`, `asciidoc`, `dj`, `djot`, `mdx`, `qmd`, `rmd`, `doctags` |
| `tabular_data` | `csv`, `tsv`, `parquet`, `arrow`, `feather`, `arrows`, `ipc` |
| `structured_data` | `json`, `jsonl`, `ndjson`, `xml`, `opml`, `yaml`, `yml`, `toml` |
| `images` | `jpg`, `jpeg`, `png`, `gif`, `webp`, `heic`, `avif`, `tif`, `tiff`, `bmp` |
| `vector_graphics` | `svg`, `eps` |
| `ebooks` | `epub`, `mobi`, `azw`, `azw3`, `prc`, `djvu`, `djv` |
| `comics` | `cbz`, `cbr` |
| `audio` | `mp3`, `m4a`, `aac`, `flac`, `wav`, `ogg`, `opus`, `aiff` |
| `video` | `mp4`, `mkv`, `mov`, `avi`, `webm`, `m4v`, `mpeg` |
| `archives` | `tar.gz`, `tar.bz2`, `tar.xz`, `tar.zst`, `zip`, `rar`, `7z`, `tar`, `gz`, `bz2`, `xz`, `zst` |
| `source_code` | `py`, `go`, `js`, `ts`, `jsx`, `tsx`, `java`, `c`, `cpp`, `rs`, `sh`, `sql` |
| `web` | `html`, `htm`, `xhtml`, `xht`, `css`, `mhtml` |
| `databases` | `sqlite`, `sqlite3`, `db`, `mdb`, `accdb` |
| `personal_info` | `eml`, `msg`, `mbox`, `ics`, `vcf` |
| `subtitles` | `srt`, `vtt`, `ass` |
| `fonts` | `ttf`, `otf`, `woff`, `woff2` |
| `3d_cad` | `stl`, `obj`, `gltf`, `glb`, `step`, `stp`, `dwg`, `dxf`, `ifc`, `igs`, `iges` |
| `applications` | `exe`, `msi`, `apk`, `deb`, `rpm`, `appimage` |
| `ai_models` | `safetensors`, `gguf`, `onnx` |
| `geospatial` | `shp`, `shz`, `geojson`, `kml`, `kmz`, `gpx`, `gml`, `gpkg`, `gpkx` |
| `other` | unmapped or missing suffix |

## Description and date normalization

`description` separates authoring tools from human authors.
Human authors stay in `description.authors`.
Tool names move to `description.software` (`application`, `creator_tool`, and `producer`).

Glassbox normalizes embedded `created_at` and `modified_at` timestamps without external dependencies:

- Full PDF (`D:...`) and ISO-8601 or W3CDTF timestamps normalize to RFC 3339.
- Valid partial dates (`YYYY`, `YYYY-MM`, `YYYY-MM-DD`) stay verbatim with zero diagnostics.
- Malformed or out-of-range dates stay verbatim and emit an info diagnostic `date_unnormalized`.

## Structure and readiness

`structure.counts` maps plural unit names to integer totals.
Document keys include `pages`, `sheets`, `slides`, `tables`, `chapters`, `paragraphs`, `blocks`, `lines`, `entries`, and `page_breaks`.
Dataset keys include `rows`, `columns`, `previews`, `images`, `scalars`, `elements`, `records`, and `documents`.
Model, Arrow, and media keys add `tensors`, `shards`, `record_batches`, and `time_intervals`.
`structure.names` appears only when non-empty.
It groups names under `sheets`, `columns`, `entries`, `xml_paths`, `xml_namespaces`, `json_pointers`, `documents`, and `embedded`.
These entries contain schema names and namespace URIs only, never cell or body values.

- **`json_pointers`**: slash-delimited schema pointers using RFC 6901 token escaping (`~` as `~0`, `/` as `~1`). Arrays and collapsed maps use `*` as a wildcard step (for example, `/items/*/id`, `/users/*/score`, and `/a.b` versus `/a/b`).
- **`xml_paths` and `xml_namespaces`**: slash-delimited element paths using generated `ns0`, `ns1`, ... prefixes for namespaced tags. `structure.names.xml_namespaces` maps each prefix to its exact namespace URI when an XML document declares namespaces.

For PDFs, pure-Rust structural inspection (`lopdf 0.42.0`, zero PDFium or prose reads) populates `structure.pdf` with verified physical page count, page size in points (scaled by `/UserUnit` with inherited geometry and rotation), `uniform_page_size`, security revision, permissions, and optional effective `version`, alongside allowlisted `/Info` fields in `description`.
`structure.pdf.version` is an optional `major.minor` string computed numerically from the `%PDF-M.N` header and catalog `/Version` override without downgrading.
Glassbox emits `structure.pdf.version` on ordinary unlocked PDFs and empty-password `accessible` encrypted PDFs, and omits it whenever unestablished (such as password-protected `locked` PDFs where the catalog cannot be read, malformed or truncated PDFs, and all non-PDFs).
During bounded structural analysis, inspection also validates the PDF `/PageLabels` number tree and emits a `metadata` warning diagnostic (`code: "pdf_page_labels_malformed"`) when labels are malformed, cyclic, oversized (`> 64` chars), control-bearing, or ambiguous.
Inspection does not emit per-page label strings (`structure.pdf` contains document-level version, geometry, and security facts only); verified per-page labels appear during [content extraction](extract.md) at `content.units[i].label` and in `bodymatter:v1` `<page>` markers.
Glassbox sets `uniform_page_size` to `true` only after scanning every page and finding matching sizes.
It sets `false` when observed sizes differ, and omits the field when scanning stops early or the PDF is locked.
Because metadata-only inspection never reads PDF page prose, it leaves unsubstantiated `readiness.text_layer` and `readiness.ocr` as `"unknown"` and distinguishes parse failures from confirmed lock state (`readiness.encrypted: "locked"`).
For raster images, `structure.image` reports `width_pixels` and `height_pixels` from header-first pure-Rust codecs without inferring DPI, and `structure.exif` emits allowlisted bounded EXIF/XMP metadata tags when present.

### Format-specific structure blocks (`pdf`, `office`, `geospatial`, `audio`, `archive`)

Inspection populates optional format-specific blocks under `structure` only when native structural signals are established (omitted otherwise):

- **`structure.pdf`**:
  - Core version and geometry: `version` (`string`, verified effective `major.minor`), `pages` (`u64`), `width_points` (`f32`), `height_points` (`f32`), `uniform_page_size` (`bool`).
  - Security: `security_handler_revision` (`i32`), `permissions` (`u64`).
  - Catalog and active-content triage: `tagged` (`bool`), `has_forms` (`bool`), `has_xfa` (`bool`), `has_signatures` (`bool`), `has_javascript` (`bool`), `has_open_action` (`bool`), `outlines` (`u64`), `form_fields` (`u64`), `annotations` (`map<string, u64>` mapping annotation subtype names to counts).
- **`structure.office`** (OOXML and ODF packages, content-free):
  - Active-content flags: `has_macros` (`bool`), `has_comments` (`bool`), `has_revisions` (`bool`), `has_external_links` (`bool`).
  - Structural counts and custom keys: `embedded_objects` (`u64`), `charts` (`u64`), `pivot_tables` (`u64`), `hidden_slides` (`u64`), `custom_property_keys` (`string[]`, property names only, never values).
- **`structure.geospatial`** (Shapefile, GeoJSON, KML/KMZ, GPX, GML, GeoPackage, GeoTIFF, `.prj`):
  - CRS and EPSG: `crs_type` (`string`), `crs_name` (`string`), `epsg` (`u32`), `projected_epsg` (`u32`), `geographic_epsg` (`u32`), `vertical_epsg` (`u32`).
  - Geometry and raster georeferencing: `raster_type` (`string`), `shape_type` (`string`), `bbox` (`[f64; 4]` as `[min_x, min_y, max_x, max_y]`), `pixel_scale` (`[f64; 3]`), `tiepoint_count` (`u64`).
- **`structure.audio`** (pure-Rust header inspection without spawning FFmpeg):
  - Stream properties: `container` (`string`), `duration_ms` (`u64`), `sample_rate_hz` (`u32`), `channels` (`u16`), `bitrate_kbps` (`u32`).
- **`structure.archive`** (bounded TAR, GZIP, GZIP+TAR, 7z, and ZIP directory inspection):
  - Container sizing and safety: `format` (`string`, e.g. `"TAR"`, `"GZIP"`, `"GZIP+TAR"`, `"7Z"`, `"ZIP"`), `uncompressed_bytes` (`u64`), `unsafe_paths` (`u64`, omitted when zero; emits `stage: "metadata"` warning `archive_unsafe_entry_paths` when `> 0`).

### Structural shape (`structure.shape`)

Structured formats automatically emit `structure.shape` without exposing scalar, cell, or sample values.
Non-structured formats omit `structure.shape` completely.

Five `kind` values organize structured profiles:

- `tree`: JSON, XML, TOML, and single-document YAML (`root`).
- `record_stream`: JSONL and NDJSON (`record_count`, `uniform`, and folded `root`).
- `multi_doc`: multi-document YAML (`document_count`, `uniform`, and `documents`).
- `table`: CSV, TSV, Parquet, Arrow IPC, and Feather v1 (`table`, plus optional nested `root` for nested schemas).
- `multi_table`: XLSX, XLSM, ODS, and SQLite (`tables`).

For binary workbooks (`.xls` and `.xlsb`), inspection reads only bounded BIFF8 `BoundSheet8` or XLSB `BrtBundleSh` sheet directory metadata (original sheet order, visibility, sheet type, and qualified sheet names).
It never reads cell values and leaves legacy `multi_table` shape classification deferred.

Arrow IPC File (`ARROW1\0\0`) counts exact `rows` for `0..=5` record batches under 8 seeks and 4 MiB + 18 B framing.
That budget covers the full framed scan: embedded `Schema`, dictionary frames, and record batches.
After footer parsing succeeds, `> 5` batches or scan budget hits retain footer `record_batches` and schema.
In those cases, Glassbox omits `rows`, sets `partial` status, and emits `shape_scan_cap_exceeded`.
An oversized IPC File footer returns `metadata_cap_exceeded` and `failed` (exit 1) with no retained prefix.

Arrow IPC Stream reports exact `rows` and `record_batches` on clean EOF or EOS within 256 seeks and 4 MiB framing.
It skips `DictionaryBatch` row counts while hopping frames.
If a post-schema stream scan exhausts its budget, Glassbox keeps observed `record_batches` and omits `rows`.
That capped scan sets `partial` status and emits `shape_scan_cap_exceeded`.
A length above 4 MiB returns `metadata_cap_exceeded` when framed with continuation or fitting inside remaining bytes.
An oversized legacy length extending past EOF returns `arrow_ipc_malformed`.
Both fatal cases return `failed` (exit 1) with no retained prefix.

Feather v1 (`FEA1`) reads the FlatBuffers `CTable` footer under 8 seeks and 4 MiB + 12 B framing.
It projects binary `CTable.num_rows` into the v3 count field `rows`.

Canonical types use `string`, `integer`, `float`, `boolean`, `null`, `object`, `array`, `map`, and `mixed`.
Observing both `integer` and `float` widens the type to `float`.
Null observations increment `null_count` and preserve any single non-null type.

Leaf telemetry records `count`, optional `null_count`, `min_bytes`, `max_bytes`, `median_bytes`, and `magnitude`.
A deterministic 64-sample Algorithm R reservoir (`SplitMix64`) computes identical `median_bytes` across runs.
Contiguous byte-length bands classify `max_bytes` as `short` (`<= 32 B`), `medium` (`33..=512 B`), or `text_dump` (`> 512 B`).

Objects with more than 64 distinct keys and at least 90% identical child structure collapse permanently into `map` nodes.
Collapsed maps emit `*` wildcards in `structure.names.json_pointers`.
Heterogeneous objects stop at 1,024 keys, set `truncated: true`, and mark the report `partial`.

### AI model metadata (`structure.model`)

AI model structural readers (`GGUF`, `Safetensors`, and `ONNX`) populate `structure.model` without reading weight payloads.
Hashing still follows [Digest and sampled fingerprint](#digest-and-sampled-fingerprint).
Glassbox omits `structure.model` and `structure.counts.tensors` whenever they are not populated.

`structure.model` carries `format` (`gguf`, `safetensors`, or `onnx`) plus optional fields when established:

- Core identity: `format_version`, `architecture`, `task`, `modalities` (`inputs` and `outputs`), and `capabilities`.
- Weights and precision: `parameter_count`, `quantization`, and `dtypes` (tensor counts by wire dtype).
- Model limits and provenance: `context_length`, `vocab_size`, `license`, `base_model`, and `huggingface_repo`.
- Packaging: `package_bytes`, `shard` (`index`, `count`, `complete`), `companion_files`, and `--verbose`-gated `sources`.
- ONNX graph summary (`onnx`): `opsets`, optional `node_count`, optional `initializer_count`, `inputs`, `outputs`, required boolean `external_weights`, and optional `io_truncated: true`.

ONNX omits `node_count` and `initializer_count` on a global traversal cap or an unsupported unpacked tensor payload.
Hitting the nested subgraph depth cap can leave external-data and consumer-role analysis incomplete while preserving root-graph totals.
ONNX omits empty maps or arrays and always emits `external_weights` whenever `onnx` is present.
Each ONNX input or output descriptor holds `name`, optional `dtype`, and optional `dims` (string array, omitted when empty).
Tensor totals appear in `structure.counts.tensors` when populated, and shard totals appear in `structure.counts.shards`.
Glassbox constrains `task`, `modalities`, and `capabilities` to closed vocabularies:

- `task` (12 values): `text_generation`, `feature_extraction`, `reranking`, `image_generation`, `video_generation`, `speech_recognition`, `text_to_speech`, `image_classification`, `object_detection`, `ocr`, `adapter`, `projector`.
- `modalities` (5 atomic tokens): `audio`, `embedding`, `image`, `text`, `video`.
- `capabilities` (5 tokens): `lora_adapter`, `quantized`, `reasoning`, `tool_use`, `vision_projector`.

Glassbox reports only proven parameter counts:

- **Safetensors**: omits `parameter_count` for unproven packed quantization layouts. Keeps native per-element FP8 counts and proven GPTQ (with `g_idx`) or AWQ (with `scales` or `bias`) counts.
- **ONNX**: computes logical `K * N` weight counts for `com.microsoft::MatMulNBits` and seek-skips opaque attributes and tensor payloads.

By default, Glassbox enriches AI models from a fixed sibling allowlist without calling `readdir`:

- JSON manifests (`<= 4 MiB` each): `config.json`, `adapter_config.json`, `model_index.json`, `tokenizer_config.json`, and lazy `tokenizer.json` (read only when `vocab_size` is missing).
- Safetensors shard index (`<= 4 MiB`): at most two deduplicated candidates in order — `<validated_checkpoint_prefix_or_file_stem>.safetensors.index.json`, then `model.safetensors.index.json`. The selected index must reference the inspected basename in `weight_map` to supply shard facts.
- Documentation and license: fence-stopped `README.md` YAML frontmatter (`<= 64 KiB`) and stat-only `LICENSE`.
- ONNX sidecars: confined same-directory stat-only checks for referenced `external_data` basenames (rejecting path separators or traversal).
- Glassbox never reads `quantize_config.json`.

Field merges follow strict precedence: `binary_header > sibling_config > readme_frontmatter > path_hint`.
Pass `--no-companions` to skip all sibling companion reads, shard `stat()` checks, and ONNX `external_data` stat checks.
`package_bytes` deduplicates aliased or hard-linked files by `(dev, ino)`.
Glassbox omits `package_bytes` on sharded ONNX models and incomplete shard sets.
When a candidate Safetensors index is unreadable, malformed, or exceeds 4 MiB, Glassbox treats sharding as unresolved.
Glassbox then omits `package_bytes` unless canonical shard filenames independently verify the complete shard set.
It never reports one shard's size as the whole package when sharding stays unresolved.
Pass `--verbose` to include `structure.model.sources` when tracked provenance exists for that report.

### Extraction readiness (`readiness`)

`readiness` summarizes extraction signals in four fields:

| Field | Values |
| --- | --- |
| `extractable` | `supported`, `identification_only`, `unsupported` |
| `encrypted` | `none`, `accessible`, `locked`, `unknown` |
| `text_layer` | `present`, `mixed`, `absent`, `not_applicable`, `unknown` |
| `ocr` | `not_needed`, `recommended`, `required`, `unknown` |

Non-textual containers (`audio`, `video`, `archives`, `databases`, `fonts`, `3d_cad`, `geospatial`, `applications`) report `text_layer: "not_applicable"` and `ocr: "not_needed"`.
Clean AI models (`ai_models`) and Arrow/Feather files report `extractable: "identification_only"` and `encrypted: "none"`.
They also report `text_layer: "unknown"` and `ocr: "not_needed"`.

Encryption state (`readiness.encrypted`) stays independent from format capability (`readiness.extractable`):

- **`locked`**: confirmed encryption from bounded headers — OOXML `EncryptedPackage` wrappers, BIFF8 `FILEPASS` records in `.xls`, Word FIB `fEncrypted` flags in `.doc`, encrypted ODF manifests, locked PDFs, or `PARE` Parquet footers. Format capability stays intact (for example, a locked `.docx`, `.doc`, or `.xls` reports `extractable: "supported"` alongside `encrypted: "locked"`).
- **`accessible`**: encrypted PDFs that open without a user password.
- **`none`**: formats verified unencrypted by their structural header or container check.
- **`unknown`**: formats where bounded header checks cannot rule out encryption.
- Out-of-scope spreadsheet templates (`.xltx`, `.xltm`, `.ots`) report `extractable: "unsupported"` and exit 2 (`status: "unsupported"`).

## Digest and sampled fingerprint

The default full-hash threshold is 128 MiB (`134,217,728` bytes).

- **At or below 128 MiB, or with `--full-hash`**: Glassbox streams the whole file through a 64 KiB buffer. It emits `file.sha256` matching `sha256sum` and omits `file.fingerprint`.
- **Above 128 MiB without `--full-hash`**: Glassbox computes a sampled fingerprint and emits `file.fingerprint`. It omits `file.sha256` and adds an info diagnostic `fingerprint_sampled` with message `"change detection used size and modification time only."`.

The `glassbox-sampled-sha256/v1` scheme computes SHA-256 over this exact byte sequence:

1. ASCII `glassbox-sampled-sha256/v1` followed by one `0x00` byte.
2. File byte length as an unsigned 64-bit big-endian integer.
3. Three 1 MiB samples in order: head (`0`), middle (`floor((bytes - 1 MiB) / 2)`), and tail (`bytes - 1 MiB`).
4. Before each sample's bytes: its offset (`u64` big-endian) and sample length (`u64` big-endian).

Glassbox rechecks file size, modification time, and identity before and after reading.
If the source changes during hashing, Glassbox withholds both `file.sha256` and `file.fingerprint` and emits `source_changed_during_hash`.
These checks do not create an immutable snapshot against concurrent writes.

## Status and exit codes

| Status | Meaning | Exit code |
| --- | --- | ---: |
| `complete` | Inspection finished cleanly | 0 |
| `partial` | Some facts hit caps or were unavailable | 2 |
| `unsupported` | Format identified; no metadata reader applies | 2 |
| `failed` | Input or reader failure | 1 |
| Invalid invocation | Bad flags or arguments | 64 |

Readiness (`readiness.extractable`) stays separate from operation `status` and CLI exit code.
Identification-only formats report `readiness.extractable: "identification_only"`.
This group covers archives (generic ZIP, CBZ, RAR, TAR, GZIP, 7z), structured and columnar containers (Parquet, Arrow IPC, Feather v1, SQLite, JSONL, NDJSON, YAML, TOML), AI models (GGUF, Safetensors, ONNX), WordPerfect (`.wpd`, `.wp`, `.wp5`, `.wp6`), geospatial containers (`.shp`, `.shz`, `.geojson`, `.kml`, `.kmz`, `.gpx`, `.gml`, `.gpkg`, `.gpkx`), CAD (`.ifc`, `.step`, `.stp`, `.igs`, `.iges`, `.dxf`), and legacy spreadsheet variants (`.dbf`, `.xlt`, `.xla`, `.xlam`).
Exit codes follow final operation status: `complete` exits 0, `partial` or `unsupported` exits 2, and `failed` exits 1.
Metadata readers or finalization can set `partial` status.
Fatal errors return `failed` (exit 1), including fatal cap errors such as `metadata_cap_exceeded`.
Non-SQLite `.db` files lack a SQLite 3 header and return `status: "unsupported"` with exit 2.
DjVu reports `readiness.extractable: "identification_only"` with `status: "unsupported"` and exit 2.

### Model and Arrow diagnostic codes

Model, Arrow/Feather, and input-handling stages emit typed content-free diagnostic codes:

| Area | Codes |
| --- | --- |
| Model headers and formats | `model_header_malformed`, `model_header_cap_exceeded`, `model_read_failed`, `model_io_error`, `model_format_unsupported`, `gguf_unknown_tensor_type`, `onnx_unpacked_payload_unsupported`, `model_external_data_unsafe_path`, `model_external_data_invalid_range`, `metadata_cap_exceeded` |
| Model companions and shards | `companion_cap_exceeded`, `companion_parse_failed`, `model_shard_incomplete`, `model_shard_mismatch`, `model_external_weights_missing` |
| Arrow and Feather | `arrow_footer_malformed`, `arrow_ipc_malformed`, `metadata_cap_exceeded`, `shape_scan_cap_exceeded` |
| Input, handle, and extract boundary | `input_symlink_rejected`, `source_handle_unavailable`, `source_rewind_failed`, `extract_unsupported_format` |

## Read a report

```sh
glassbox inspect /path/to/document.pdf --format text
```

JSON is the default output format.
Add `--pretty` for indented JSON, or `--verbose` to include reader `provenance`.
`--format text` prints a content-free summary starting with `Schema: 3`.
`--format markdown` prints a content-free summary starting with `# Glassbox inspection`.
Both summaries display `SHA-256` or `Fingerprint (glassbox-sampled-sha256/v1)` and omit empty sections.
When `structure.pdf.version` is established, both summaries print `Version: <M.N>` under `PDF geometry`.
When `structure.shape` is present, `--format text` and `--format markdown` include a compact `Shape` section.
The `Shape` section prints kind, top-level field, column, or table counts, map-collapse presence, and truncation status.
When `structure.model` is present, `--format text` and `--format markdown` include a `Model` section.
The `Model` section prints format, architecture, task, modalities, capabilities, parameters, quantization, and dtypes.
It also prints context length, vocabulary size, shard or ONNX facts, companion files, and `Sources` when `--verbose` is active.

## Thumbnails are opt-in

Ordinary inspection neither renders pages nor decodes image bodies.
Pass `--thumbnail PATH` to write one bounded thumbnail for eligible raster images or embedded raster previews.
Use `--thumbnail-max-edge N` to set the long-edge cap in pixels (default 320, range 1–4096).
Thumbnail generation uses pure-Rust image codecs and never runs OCR or body extraction.

- **PDF inputs**: `inspect --thumbnail` (and `extract --thumbnail`) on a valid PDF returns the otherwise valid report with a `thumbnail` warning (`code: "pdf_thumbnail_unsupported"`), `status: "partial"`, and exit 2. Glassbox never opens or modifies the destination path. Use `glassbox screenshot` to render PDF pages.
- **Apple iWork packages**: Glassbox prefers eligible embedded raster thumbnails (such as `QuickLook/Thumbnail.jpg` or `preview.jpg`). When `QuickLook/Preview.pdf` is the sole thumbnail source, Glassbox returns `pdf_thumbnail_unsupported` (`status: "partial"`, exit 2) with the destination untouched.

## Privacy

Inspect never outputs document bodies or row values.
Metadata alone can still reveal sensitive facts such as author names, file paths, or column names.
Handle inspection reports with the same care as the source files.

## Content flags are rejected

`glassbox inspect` rejects extraction flags: `--identify`, `--max-pages`, `--max-tokens`, `--max-chars`, `--probe-ocr`, `--no-ocr`, `--ocr-language`, `--packet`, and `--no-markers`.
It also rejects media extraction flags (`--imagegrid`, `--every-seconds`, `--quality`, `--performance`, `--imagegrid-format`, `--asr`, `--asr-*`, `--extract-audio`, `--no-frontmatter`); see [CLI migrations](cli.md#migrations).
Each rejection exits 64 and prints the equivalent `glassbox extract` command.
Place `--` before a path to end option parsing.
Use `glassbox inspect -- --no-markers` to inspect a file whose name starts with a flag.

## Where to go next

- [CLI reference and parsing](cli.md): complete flag tables and migrations.
- [Formats and limits](formats.md): format matrix and fixed caps.
- [Automation and directory inventories](automation.md): batch JSONL, directory scans, and saved artifacts.
- [Reports](reports.md): full v3 JSON examples and Rust API.
- [OCR and troubleshooting](ocr-and-troubleshooting.md): OCR behavior and common failures.
