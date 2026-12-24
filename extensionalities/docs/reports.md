---
title: "Reports and programmatic use"
type: "documentation"
content_type: "API Reference"
schema: "chai.metadata/v2"
id: "01M8A8KCH9J3719VX2989Q1VKD"
tags: ["reports", "schema-v3", "pdf", "ocr", "bodymatter", "byte-api", "wasm", "glassbox-wasm", "rust-api", "modelfit"]
container_id: "01M8A8KCH8CGBADTAZR9N6G7K9"
---

# Reports and programmatic use

Downstream inspection and extraction emit schema version 3 JSON reports (`schema_version: 3`).
The `kind` field separates `"inspect"` from `"extract"`.
Inspect, extract JSON (`metadata`), `--batch` JSONL (`report`), and directory inventory JSONL (`report`) all emit schema v3.
There is no `--schema 2` flag.
`glassbox calc modelfit --format json` emits a separate `ProjectionReport` schema version 1 document (`schema_version: 1`).
`glassbox parse` keeps upstream LiteParse output formats unchanged.

Strings containing `...` in the examples below are placeholders, not literal CLI output.

## Inspect report (schema v3)

```json
{
  "schema_version": 3,
  "kind": "inspect",
  "status": "complete",
  "file": {
    "path": "/in/report.pdf",
    "name": "report.pdf",
    "bytes": 482113,
    "sha256": "9f2c...",
    "file_id": "8:1"
  },
  "format": {
    "type": "pdf",
    "mime": "application/pdf",
    "extension": "pdf"
  },
  "description": {
    "title": "Annual Report",
    "authors": ["J. Doe"],
    "created_at": "2026-01-15T09:30:00Z",
    "software": {
      "producer": "PDF Producer"
    }
  },
  "structure": {
    "counts": {
      "pages": 12
    },
    "pdf": {
      "version": "1.7",
      "pages": 12,
      "width_points": 612.0,
      "height_points": 792.0,
      "uniform_page_size": true,
      "security_handler_revision": -1,
      "permissions": 4294967295
    }
  },
  "readiness": {
    "extractable": "supported",
    "encrypted": "none",
    "text_layer": "unknown",
    "ocr": "unknown"
  }
}
```

Key v3 inspect rules:

- **Content-free**: an inspect report never contains body text, row values, or OCR output. Pure-Rust PDF inspection (`lopdf`) leaves unsubstantiated `readiness.text_layer` and `readiness.ocr` as `"unknown"` rather than reading page prose.
- **Digest versus fingerprint**: files up to 128 MiB (or with `--full-hash`) emit `file.sha256`. Larger files omit `file.sha256`, emit `file.fingerprint` (`{"scheme": "glassbox-sampled-sha256/v1", "value": "..."}`), and add `fingerprint_sampled`. See [Metadata inspection](inspect.md#digest-and-sampled-fingerprint) for the byte framing.
- **Format and readiness separation**: `format.type` uses one of the 25 lowercase identifiers in [Metadata inspection](inspect.md#format-classification), including the 25th `geospatial` family (which reports `readiness.text_layer: "not_applicable"` and `readiness.ocr: "not_needed"`). `format.extension` is omitted when a filename has no suffix. `format.extension_mismatch: true` appears only on family disagreement. `readiness.encrypted` (`none`, `accessible`, `locked`, `unknown`) stays separate from `readiness.extractable` (`supported`, `identification_only`, `unsupported`) — confirmed locked Office or workbook files retain `extractable: "supported"` alongside `encrypted: "locked"`. Out-of-scope templates and add-ins (`.xltx`, `.xltm`, `.xlam`, `.ots`) report `extractable: "unsupported"`.
- **Conditional top-level keys**: `diagnostics` and `artifacts` are omitted when empty. `provenance` is omitted unless you pass `--verbose`. No `next_step` or `advice` block exists.
- **Geometry, PDF catalog, and format-specific structure blocks**:
  - `structure.pdf`: carries optional `version` (`string`, verified effective `major.minor` computed numerically from `%PDF-M.N` header and catalog `/Version` override without downgrading; emitted on unlocked and empty-password `accessible` PDFs, omitted when unestablished), physical geometry (`pages`, `width_points`, `height_points`, `uniform_page_size`), security (`security_handler_revision`, `permissions`), and Batch A/B catalog triage signals (`tagged`, `has_forms`, `has_xfa`, `has_signatures`, `has_javascript`, `has_open_action`, `outlines`, `form_fields`, `annotations` map of subtype to count). Inspection validates the PDF `/PageLabels` number tree and emits a `stage: "metadata"` warning (`code: "pdf_page_labels_malformed"`) when labels are malformed, cyclic, oversized (`> 64` chars), control-bearing, or ambiguous, without emitting per-page label strings (verified per-page labels appear during `extract` at `content.units[i].label` and `<page label="..."/>`).
  - `structure.office`: content-free OOXML/ODF active-content and triage signals (`has_macros`, `has_comments`, `has_revisions`, `has_external_links`, `embedded_objects`, `charts`, `pivot_tables`, `hidden_slides`, `custom_property_keys`).
  - `structure.geospatial`: content-free CRS, EPSG, geometry, and GeoTIFF metadata signals (`crs_type`, `crs_name`, `epsg`, `projected_epsg`, `geographic_epsg`, `vertical_epsg`, `raster_type`, `shape_type`, `bbox`, `pixel_scale`, `tiepoint_count`).
  - `structure.audio`: pure-Rust audio stream header properties (`container`, `duration_ms`, `sample_rate_hz`, `channels`, `bitrate_kbps`) inspected without spawning FFmpeg.
  - `structure.archive`: bounded archive sizing and path-safety signals (`format`, `uncompressed_bytes`, `unsafe_paths`), emitting warning `archive_unsafe_entry_paths` when `unsafe_paths > 0`.
  - Raster images add optional `structure.image` (`{"width_pixels": 640, "height_pixels": 400}`) with no inferred DPI and optional allowlisted `structure.exif` tags.
- **Structural shape**: structured formats add optional `structure.shape`. This covers JSON, JSONL/NDJSON, CSV/TSV, XLSX/XLSM/ODS, Parquet, Arrow IPC, Feather v1, SQLite, XML, YAML, and TOML. Non-structured formats omit `structure.shape`.
- **AI model metadata**: `GGUF`, `Safetensors`, and `ONNX` files add optional `structure.model` and optional `tensors` or `shards` in `structure.counts` when populated. Pass `--verbose` to emit `structure.model.sources` when tracked provenance exists. Non-model reports omit `structure.model`.

### Structured shape example (`structure.shape`)

Structured files emit `structure.shape` alongside `structure.counts` and `structure.names`:

```json
{
  "schema_version": 3,
  "kind": "inspect",
  "status": "complete",
  "file": {
    "path": "/in/events.jsonl",
    "name": "events.jsonl",
    "bytes": 54,
    "sha256": "4b1a..."
  },
  "format": {
    "type": "structured_data",
    "extension": "jsonl"
  },
  "description": {},
  "structure": {
    "counts": {
      "records": 2,
      "scalars": 4
    },
    "names": {
      "json_pointers": ["/id", "/note"]
    },
    "shape": {
      "kind": "record_stream",
      "record_count": 2,
      "uniform": true,
      "root": {
        "type": "object",
        "field_order": ["id", "note"],
        "fields": {
          "id": {
            "presence_count": 2,
            "shape": {
              "type": "scalar",
              "value_type": "integer",
              "telemetry": {
                "count": 2,
                "min_bytes": 1,
                "max_bytes": 1,
                "median_bytes": 1,
                "magnitude": "short"
              }
            }
          },
          "note": {
            "presence_count": 2,
            "shape": {
              "type": "scalar",
              "value_type": "string",
              "telemetry": {
                "count": 2,
                "min_bytes": 2,
                "max_bytes": 11,
                "median_bytes": 2,
                "magnitude": "short"
              }
            }
          }
        },
        "total_instances": 2
      }
    }
  },
  "readiness": {
    "extractable": "identification_only",
    "encrypted": "unknown",
    "text_layer": "unknown",
    "ocr": "unknown"
  }
}
```

The `kind` tag selects `tree`, `record_stream`, `multi_doc`, `table`, or `multi_table`.
Serialization omits false `truncated` flags and zero `null_count` values.
See [Metadata inspection](inspect.md#structural-shape-structureshape) for canonical types, magnitude bands, and map-collapse rules.

### AI model example (`structure.model`)

When populated, AI model files emit `structure.model` alongside optional `structure.counts.tensors` and `structure.counts.shards`.
This example comes from real `glassbox inspect` output on a two-shard BF16 Safetensors checkpoint.
Each shard holds two `[64, 64]` BF16 tensors (the capture replaces only the temporary directory prefix with `/models`):

```json
{
  "schema_version": 3,
  "kind": "inspect",
  "status": "complete",
  "file": {
    "path": "/models/models--org--demo-model/snapshots/main/model-00001-of-00002.safetensors",
    "name": "model-00001-of-00002.safetensors",
    "bytes": 16544,
    "sha256": "c29edbc335ecfb5e745f3d7a8bb305f31f2df812d1e4d66f513779c152006b5f",
    "file_id": "10302:127954"
  },
  "format": {
    "type": "ai_models",
    "mime": "application/x-safetensors",
    "extension": "safetensors"
  },
  "description": {},
  "structure": {
    "counts": {
      "shards": 2,
      "tensors": 2
    },
    "model": {
      "format": "safetensors",
      "architecture": "llama",
      "task": "text_generation",
      "modalities": {
        "inputs": ["text"],
        "outputs": ["text"]
      },
      "capabilities": ["tool_use"],
      "parameter_count": 8192,
      "quantization": "BF16",
      "dtypes": {
        "BF16": 2
      },
      "context_length": 8192,
      "vocab_size": 32000,
      "license": "apache-2.0",
      "huggingface_repo": "https://huggingface.co/org/demo-model",
      "package_bytes": 33090,
      "shard": {
        "index": 1,
        "count": 2,
        "complete": true
      },
      "companion_files": [
        "README.md",
        "config.json",
        "model.safetensors.index.json",
        "tokenizer_config.json"
      ]
    }
  },
  "readiness": {
    "extractable": "identification_only",
    "encrypted": "none",
    "text_layer": "unknown",
    "ocr": "not_needed"
  }
}
```

`parameter_count` counts the inspected shard (`8,192` BF16 elements = `16,384` weight bytes plus header in this `16,544`-byte shard).
`package_bytes` totals the verified deduplicated shard set (`33,090` bytes across both shards).
When a candidate Safetensors index is unreadable, malformed, or exceeds 4 MiB, sharding stays unresolved.
Glassbox then omits `package_bytes` unless canonical shard filenames independently verify the complete shard set.
`companion_files` sorts consulted sibling basenames in lexical byte order.

ONNX models add `structure.model.onnx` with required boolean `external_weights` plus optional `opsets`, `node_count`, `initializer_count`, `inputs`, `outputs`, and `io_truncated: true`.
ONNX omits `node_count` and `initializer_count` on a global traversal cap or an unsupported unpacked tensor payload.
Hitting the nested subgraph depth cap can leave external-data and consumer-role analysis incomplete while preserving root-graph totals.
ONNX omits empty maps or arrays and always emits `external_weights` whenever `onnx` is present.
Each `inputs` or `outputs` item holds `name`, optional `dtype`, and optional `dims` (`Vec<String>`, omitted when empty).
Pass `--verbose` to include `structure.model.sources` when tracked provenance exists for that report.
Each `sources` entry maps a field to `binary_header`, `sibling_config`, `readme_frontmatter`, or `path_hint`.
See [Metadata inspection](inspect.md#ai-model-metadata-structuremodel) for closed vocabularies, companion allowlists, and packed-quantization rules.

See [Metadata inspection](inspect.md) for every field rule and the 25-format table.

## Extract report (schema v3)

An extract report embeds the v3 inspect report under `metadata` and adds `selection` and `content`:

```json
{
  "schema_version": 3,
  "kind": "extract",
  "status": "partial",
  "completeness": "partial",
  "page_count": 5,
  "pages_needing_ocr": [4],
  "metadata": {
    "schema_version": 3,
    "kind": "inspect",
    "status": "complete",
    "file": {"path": "/in/report.pdf", "name": "report.pdf", "bytes": 482113, "sha256": "9f2c..."},
    "format": {"type": "pdf", "mime": "application/pdf", "extension": "pdf"},
    "description": {},
    "structure": {"counts": {"pages": 5}},
    "readiness": {"extractable": "supported", "encrypted": "none", "text_layer": "unknown", "ocr": "unknown"}
  },
  "selection": {
    "requested": {"mode": "all"},
    "unit": "physical_page",
    "available": {"unit": "physical_page", "value": 5, "source": "native_structure", "completeness": "exact"},
    "returned_indices": [1, 2, 3, 4, 5],
    "omitted": "none",
    "completeness": "partial"
  },
  "content": {
    "units": [
      {
        "unit_index": 1,
        "unit": "physical_page",
        "source_part": "page 1",
        "label": "i",
        "text": "...",
        "rows": [],
        "provenance": [],
        "completeness": "exact"
      },
      {
        "unit_index": 4,
        "unit": "physical_page",
        "source_part": "page 4",
        "label": "iv",
        "status": "ocr_needed",
        "text": null,
        "rows": [],
        "provenance": [],
        "completeness": "partial"
      }
    ]
  },
  "diagnostics": [
    {
      "stage": "ocr",
      "severity": "warning",
      "code": "needs_ocr",
      "message": "PDF page 4 requires OCR; use `glassbox parse` or external OCR",
      "unit_index": 4
    }
  ]
}
```

Key extract fields and v3 stability rules:

- **PDF-only top-level fields**: completed PDF extractions emit `page_count` (verified document total) and `pages_needing_ocr` (sorted one-based physical ordinals of selected pages requiring OCR; empty `[]` on clean extraction). Both fields are omitted on all non-PDF formats (including outer Apple iWork packages) and on fatal PDF failures.
- **PDF per-unit states (`content.units[].status`)**:
  - Verified blank page: `status: "blank"`, `text: ""`, `completeness: "exact"`, ordinary native marker.
  - Selected OCR-needed page: `status: "ocr_needed"`, `text: null`, `rows: []`, `provenance: []`, `completeness: "partial"`, retained in `selection.returned_indices`, accompanied by a `stage: "ocr"` warning (`code: "needs_ocr"`, `unit_index: N`) and column-zero Markdown marker `<!-- bodymatter:v1 <page number="4" label="iv" origin="native" completeness="partial" status="ocr_needed" placeholder="OCR needed."/> -->` (omitting `label` when unverified).
  - Consumer adoption (`V-PWA-07`): Glassbox ships this producer contract; downstream strict/permissive Markdown reader updates for the extended `status="ocr_needed" placeholder="OCR needed."` marker remain owned by external consumers outside Glassbox.
- **Schema v3 stability**: `content.units[].text` holds plain text (`null` on `ocr_needed` PDF slots), `content.units[].rows[].values` holds bounded tabular cells (up to 6 non-empty rows x 256 columns for workbooks), `content.units[].label` holds verified printed PDF page labels from `/PageLabels` (omitted when absent or unverified—Glassbox never emits clipped, oversized `> 64`-char, control-bearing, invalid, or ambiguous labels, instead preserving exact one-based physical ordinals and emitting `stage: "metadata"` warning `pdf_page_labels_malformed`) or verified worksheet names, `provenance` carries `origin` (`native`, `ocr`, `mixed`, or `derived_preview`), and `completeness` distinguishes `exact` vs `partial`.
- **Unified PDF GFM retention bounds**: PDF Markdown projection enforces depth `32`, `100,000` GFM events, and `64 MiB` decoded Markdown bytes under one unified retention outcome. Hitting any bound closes open markup cleanly and reports `selection.omitted: "safety_limit"`, `status: "partial"`, `completeness: "partial"`, and a deterministic warning diagnostic (`pdf_gfm_retention_limit` or `pdf_text_byte_cap`).
- **Private rich Markdown projection**: Rich GFM Markdown fragments stay internal to the extraction pipeline and are never serialized into v3 JSON. Reconstructing rich formatting from serialized JSON is outside scope.
- `selection.omitted`: `none`, `selection`, `safety_limit`, `partial_failure`, or `unsupported`.
- `selection.returned_indices`: exact one-based source positions of returned units (preserving ordinal holes when earlier source parts are skipped or omitted).
- `completeness`: source coverage of the report (`partial` for a subset even when `status` is `complete`).
- `content.units[].marker_index`: optional one-based source ordinal for independent DOCX `page-break` and Word/ODT/RTF `table` markers.
- `content.units[].start_ms`, `content.units[].end_ms`: optional inclusive start and exclusive end milliseconds for `time_interval` (`NativeUnit::TimeInterval`) subtitle (`.vtt`/`.srt`) and `--asr` units, omitted for non-timed units. `content.units` holds cue or stitched display text paired with each interval's raw `start_ms` and `end_ms` timestamps.
- Top-level `diagnostics` and `artifacts` are omitted when empty; top-level `provenance` is omitted unless `--verbose` is set.
- `artifacts[].kind`: `thumbnail`, `metadata_json`, `metadata_summary`, `extraction_json`, `markdown_content`, `contact_sheet`, or `audio_extract`.

Every diagnostic record contains `stage`, `severity`, `code`, `message`, and optional `unit_index`.
Media-pipeline failures and warnings use `stage: "media"` (`DiagnosticStage::Media`).

### Office, workbook, and recovery diagnostics

Offline Office, workbook, and recovery flows emit typed diagnostics without leaking protected body prose:

| Area | Diagnostic codes | Meaning |
| --- | --- | --- |
| Bounded native recovery | `native_fallback`, `native_fallback_failed`, `native_fallback_cap_exceeded`, `recovery_budget_cap` | Records at most one bounded native recovery attempt on an admitted modern package (initial reason, engine, recovered units, omissions) using remaining budgets. |
| Binary deck selection | `unsupported_binary_deck_selection` | Explicit `--pages` range reaching beyond unit 1 on binary `.ppt`, `.pps`, or `.pot` decks (`status: "failed"`, exit 1). |
| Caps and omissions | `modern_unit_cap_exceeded`, `plan_resource_cap_exceeded`, `correspondence_resource_cap`, `anydoc_resource_cap`, `anydoc_resource_limit`, `resource_cap_no_fallback`, `legacy_workbook_resource_cap`, `legacy_workbook_retention_cap`, `legacy_workbook_isolation_cap`, `legacy_workbook_vml_cap`, `legacy_workbook_cell_cap`, `legacy_workbook_record_cap` | Terminal cap hit or unmapped part omission (`status: "partial"`, exit 2) with verified units retained and no looser retry. |
| PDF OCR slots, retention, and thumbnails | `needs_ocr`, `pdf_unmapped_glyphs`, `pdf_thumbnail_unsupported`, `pdf_page_labels_malformed`, `pdf_gfm_retention_limit`, `pdf_text_byte_cap` | Selected scanned PDF pages (`status: "partial"`, exit 2), unmapped/broken-`/ToUnicode` glyph corruption (`pdf_unmapped_glyphs` warning or `ocr_needed`), standalone raster or image-only iWork extraction (`status: "unsupported"`, exit 2), unsupported PDF or PDF-only iWork `--thumbnail` (`status: "partial"`, exit 2, destination untouched -> `glassbox screenshot`), malformed/oversized/ambiguous `/PageLabels` omitting unverified labels while retaining physical ordinals, or unified PDF GFM retention bounds (depth `32`, `100,000` events, `64 MiB` bytes) closing markup cleanly (`selection.omitted: "safety_limit"`, `status: "partial"`, exit 2). |
| Spreadsheet CSV export warnings (11 warning classes) | `csv_output_truncated`, `csv_retained_text_cap_exceeded`, `workbook_sheet_cap_exceeded`, `shared_strings_truncated`, `csv_cell_cap_exceeded`, `uncached_formula_recovered`, `orphaned_shared_formula`, missing workbook relationship, non-tabular sheet omitted, unsafe relationship target, missing worksheet XML part | Content-free operational warnings surfaced in `CsvExport.warnings` (and `ExtractValue` `format: "csv"` `warnings: string[]`) when caps (including the 16 MiB cumulative retained cell-text ceiling `csv_retained_text_cap_exceeded` or a tightened caller budget), uncached or orphaned shared formulas, or omitted/malformed OOXML worksheet relationships leave export coverage partial (`truncated: true`). |
| Geospatial and archive inspection warnings | `archive_unsafe_entry_paths`, `shapefile_record_malformed`, `geopackage_schema_unreadable` | Unsafe archive entry paths (traversal or absolute roots), malformed Shapefile record headers, or unreadable GeoPackage SQLite catalogs (`stage: "metadata"`, `severity: "warning"`). |
| Encryption and admission | `confirmed_encrypted_package`, `confirmed_encrypted_workbook`, `confirmed_encrypted_odf`, `xlsb_invalid_container`, `legacy_workbook_admission_rejected`, `input_symlink_rejected` | Confirmed lock or admission rejection (`status: "failed"`, exit 1) before conversion with zero prose output. |

### Downstream exit codes (`inspect` and `extract`)

| Exit code | Report status | Typical causes |
| ---: | --- | --- |
| `0` | `complete` | Full document or requested subset succeeded cleanly (including clean PDF subsets with scans outside the slice, verified blank PDF pages, and bare `--pages N` saturating at 1 on binary decks). |
| `2` | `partial` or `unsupported` | Selected OCR-needed PDF pages (including all-scanned PDFs), standalone raster or image-only iWork `needs_ocr`, valid PDF or PDF-only iWork `--thumbnail` (`pdf_thumbnail_unsupported`), safety-limit truncation (including unified PDF GFM retention bounds), truncated 6x256 workbook preview, omitted sheets/slides/chapters, unit or resource cap hit, `native_fallback` with omissions, or unsupported format/template (`.xltx`, `.xltm`, `.ots`). |
| `1` | `failed` | Admission rejection, duplicate ZIP entries, confirmed encryption lock, invalid out-of-range or binary-deck selection (`unsupported_binary_deck_selection`), or fatal reader/I/O failure. |
| `64` | Invalid invocation | Malformed flags, conflicting options, or invalid `--pages` syntax (checked before opening files). |

Native CLI exit codes apply only to the `glassbox` executable.
Browser `glassbox-wasm` has no process exit code: every trustworthy document outcome (`complete`, `partial`, `unsupported`, and document-level `failed` reports) returns `{ ok: true, value }` carrying the canonical v3 report (`value.status` or `value.report.status`).
Only boundary or pre-copy admission failures where a trustworthy report cannot be produced return `{ ok: false, error: { code, message, field? } }`, and `init()` failures reject the returned promise.
See [Browser WebAssembly API (`glassbox-wasm`)](#browser-webassembly-api-glassbox-wasm) and [`crates/litx-wasm/README.md`](../crates/litx-wasm/README.md#return-types-and-error-boundary).

### Media extraction receipts (`media`)

`ExtractReportV3` adds an optional top-level `media` object only when at least one media stage produces a receipt.
When empty or absent, `media` is omitted so non-media v3 JSON reports stay byte-identical.

- `media.contact_sheet`: `output`, `duration_seconds`, `columns`, `rows`, `tiles`, `mode`, `preset`, `format`, `width_px`, `height_px`, `cell_width_px`, `cell_height_px`, `seek_seconds`, `reused_tiles`, `linear_seek_tiles`, and optional `every_seconds`.
- `media.asr`: `mode`, `backend`, `model`, `provider`, optional `protocol`, optional `language`, `duration_ms`, `sampled_ranges_ms`, `windows_attempted`, and `windows_succeeded`.
- `media.audio_extract`: `path`, `format`, and `duration_ms`.

## Inference calculator reports (`calc modelfit`)

`glassbox calc modelfit` emits either a 99-column text report (`--format text`, default) or a `ProjectionReport` JSON document (`--format json`).
It computes pure analytical roofline ceilings (`Theoretical`) and bottleneck-regime ranges (`Estimated`) from model metadata and hardware profiles.
It runs without empirical benchmark tables or local inference runtimes.

### Default text layout (99-column Jargon Firewall)

Default text output stays within 99 display columns and hides internal allocator and evidence enums behind plain labels.
It starts with a 3-field header:

- `Model:`: Display name, source path or repo ID, parameter count, plain architecture phrase, and optional `reasoning`. MoE headers show active parameters separately only when `active_params` is positive and below `total_params`. Otherwise, `Model:` prints one `<total> params` count.
- `Hardware:`: Host name, memory capacity summary, optional free disk space, and an override hint when GPU detection is partial.
- `Setup:`: Plain runner label, effective context length, chat count, and reference task basis. Capped context shows `(model max)`.

A 6-column table follows the header:

| Column | Width | Contents |
| --- | ---: | --- |
| `Version` | 24 | Quantization or artifact label. Marks the recommended row with `*` and adds engine tags with `--compare-engines`. |
| `Download` | 8 | Rounded compact size without `~` for observed artifacts, or `~`-prefixed for projected quantizations. Read `rows[].download_bytes` in JSON for exact bytes. |
| `Fit` | 24 | Plain verdict: `Fits (X.X GB free)`, `Tight fit (X.X GB free)`, `Slow (uses regular RAM)`, or `Does not fit`. |
| `Chat Length` | 11 | Max single-chat context length, plus `Q×<ctx>` when `--chats > 1`. On `Does not fit`, shows the shorter viable context when weights fit, or `-` when fixed memory exceeds capacity. |
| `Estimated` | 16 | Realistic per-sequence decode band (`low-high tok/s`) and task duration (`incl. thinking` for reasoning), `-` for `Does not fit`, or `Unknown`. |
| `Theoretical` | 11 | Hardware roofline per-sequence decode ceiling (`~X tok/s`), `-` for `Does not fit`, or `Unknown` when bandwidth is unknown. |

Example text output from a local 32.8B dense model evaluated with `--offline --host psychedervish`:

```text
Model: demo-model (/models/demo-model) · 32.8B params · dense transformer
Hardware: Apple M4 Pro (48 GB unified, 37.4 GB usable for AI)
Setup: Standard local runner (shared cache), 32K context, 1 chat · Task: 8K in + 4K out

Version                  Download Fit                      Chat Length Estimated        Theoretical
------------------------ -------- ------------------------ ----------- ---------------- -----------
Q4_0 (projected)         ~18 GB   Fits (14.1 GB free)      128K        6.8-9.2 tok/s    ~11 tok/s
                                                                       ~7-10 min
Q4_K_M (projected) *     ~19 GB   Fits (12.8 GB free)      128K        6.4-8.7 tok/s    ~11 tok/s
                                                                       ~7-10 min
Q8_0 (projected)         ~33 GB   Does not fit             25K         -                -

Best fit: Q4_K_M (projected) (~19 GB)
```

On `Does not fit` rows, `Chat Length` prints the shorter viable context when weights fit (`max_single_request_ctx > 0`).
It prints `-` only when fixed memory exceeds capacity (`max_single_request_ctx == 0`).
The footer prints `Best fit: <label> (<size>)` when a clean fit exists, plus remote disk-space warnings when needed.
When the recommended row (or every runnable row) omits `task_duration` with a plain reason, the footer adds a `Note:` line.
Pass `--verbose` to append `Verbose engineering details:` with pool peaks, headroom, `gpu_layers`, `alpha_gpu`, `evidence_source`, `regime_bounds`, prefill, and `ttft_ms`/`ttvt_ms`.

### `ProjectionReport` JSON (`schema_version: 1`)

Pass `--format json` to print one deterministic pretty-printed JSON object to stdout (`--verbose` does not change JSON output):

```json
{
  "schema_version": 1,
  "model": {
    "display_name": "demo-model",
    "source_ref": "/models/demo-model",
    "architecture_family": "qwen2",
    "total_params": 32763412480,
    "max_position_embeddings": 131072,
    "fit_completeness": "exact",
    "speed_completeness": "exact"
  },
  "hardware": {
    "profile_id": "psychedervish",
    "display_name": "Apple M4 Pro (48 GiB Unified)",
    "probe_confidence": "declarative_preset"
  },
  "setup": {
    "primary_allocator": "llama_cpp_unified",
    "compare_engines": false,
    "effective_ctx": 32768,
    "ctx_capped_to_model_max": false
  },
  "rows": [
    {
      "row_id": "projected:q4_k_m",
      "display_label": "Q4_K_M (projected)",
      "origin": "projected",
      "quant_id": "Q4_K_M",
      "artifact_id": null,
      "download_bytes": 20776098939,
      "disk_fits": null,
      "placement": {
        "allocator": "llama_cpp_unified",
        "verdict": "fits",
        "binding_pool_id": "unified",
        "headroom_bytes": 13787650375,
        "max_single_request_ctx": 131072,
        "guaranteed_ctx_at_concurrency": 131072
      },
      "speed": {
        "theoretical_per_seq_tok_s": 10.773692526754116,
        "estimated_per_seq_tok_s": {"low_tok_s": 6.408965810787063, "high_tok_s": 8.697882171782444},
        "task_duration_unavailable_reason": null,
        "evidence_source": "regime_estimated",
        "regime_bounds_used": ["gpu_sustained_kernel_eff_0.70_0.95"],
        "unknown_reason": null
      },
      "trade_off_note": "Mixed 4-bit and 6-bit k-quant with embedded scales; roughly 30% of BF16 weight size.",
      "warnings": []
    }
  ],
  "recommended_row_id": "projected:q4_k_m",
  "warnings": []
}
```

The JSON excerpt above omits secondary nested fields for brevity; live output emits every field listed below.

Top-level `ProjectionReport` fields:

- `schema_version`: Always integer `1`.
- `model`: Normalized `ModelGeometry` carrying identity, parameter counts, `hidden_size`, `vocab_size`, `vision_or_aux_bytes`, `layers`, and `max_position_embeddings`. It also carries completeness grades, `assumptions`, `observed_artifacts`, and `auxiliary_artifacts`.
- `hardware`: Active `HardwareProfile` (`profile_id`, `display_name`, `memory_topology`, `interconnect_bw_gb_s`, `interconnect_latency_us`, `nvme_read_gb_s`, `compute_ceilings`, `supported_hw_quants`, `free_disk_bytes`, `probe_confidence`, `notes`).
- `setup`: Resolved `SetupSummary` (`primary_allocator`, `compare_engines`, `workload`, `effective_ctx`, `ctx_capped_to_model_max`).
- `rows`: Ordered `ProjectionRow` array carrying `row_id`, `display_label`, `origin` (`observed` or `projected`), `quant_id`, `artifact_id`, `download_bytes`, `disk_fits`, `placement`, `speed`, `trade_off_note`, and `warnings`.
- `recommended_row_id`: Recommended `row_id` string, or `null` when no candidate fits cleanly.
- `warnings`: Array of report-level factual warning strings.

Key `ProjectionReport` contract rules:

- Byte and token counts serialize as exact integers.
- `model.observed_artifacts[].largest_tensor_bytes` holds the largest tensor size in bytes observed from GGUF headers for startup scratch sizing, or `null` when unavailable.
- `model.observed_artifacts[].uninspected_max_shard_bytes` holds the byte size of the largest uninspected shard file when GGUF header inspection is partial, or `null` otherwise. When set, startup scratch uses `max(largest_tensor_bytes, uninspected_max_shard_bytes)` as a provable upper bound. If `largest_tensor_is_lower_bound` is `true` without a shard size, startup scratch falls back to `resident_weight_bytes`.
- `model.observed_artifacts[].largest_tensor_is_lower_bound` is `true` when Glassbox inspects only part of a GGUF checkpoint, such as a remote split or header-capped package. Startup scratch then uses the provable upper bound from `uninspected_max_shard_bytes`, or falls back to `resident_weight_bytes`. It is `false` for complete local or remote GGUF inspections and for Safetensors artifacts.
- `rows[].placement` records `allocator`, `verdict` (`fits`, `tight_fit`, `ram_offload_slow`, `does_not_fit`), `tight_margin_bytes`, `binding_pool_id`, `headroom_bytes`, and per-pool budgets (`gpu_pools`, `unified_pool`, `host_ram`).
- `rows[].placement` also records `gpu_layers_offloaded`, `total_layers`, `alpha_gpu`, `max_single_request_ctx`, `guaranteed_ctx_at_concurrency`, and `notes`.
- Per-token and storage fields in `rows[].placement` include `kv_bytes_per_token_full`, `recurrent_state_per_seq_bytes`, `nvme_disk_footprint_bytes`, and `nvme_inference_fetch_bytes_per_step`.
- `rows[].speed` includes `theoretical_per_seq_tok_s`, `theoretical_aggregate_tok_s`, `theoretical_prefill_tok_s`, `estimated_per_seq_tok_s`, `estimated_aggregate_tok_s`, `estimated_prefill_tok_s`, `ttft_ms`, `ttvt_ms`, `task_duration`, `task_duration_unavailable_reason`, `evidence_source`, `regime_bounds_used`, and `unknown_reason`.
- `rows[].speed.task_duration_unavailable_reason` is a nullable plain string explaining why `task_duration` is `null` on a fitting row. It reports when the reference task exceeds the model's supported chat length or the configured `--ctx` length. When hardware bandwidth is unknown, it still reports that context shortfall alongside unavailable speed. Explicit `--task chat` uses the standard chat task (8K in + 4K out) without reasoning warnings. Explicit `--task reasoning` selects the reasoning task (20K in + 25K out); omitting `--task` auto-detects reasoning from model metadata.
- When host bandwidth is unknown, numeric speed fields serialize as `null` alongside a plain `unknown_reason` string.
- `evidence_source` uses `regime_estimated`, `ceiling_only`, or `unknown_bandwidth`.
- Populated speed forecasts emit `evidence_source: "regime_estimated"` with analytical bottleneck labels in `regime_bounds_used`.

Strict `schema_version: 1` reader compatibility:

- Pure-analytical `schema_version: 1` omits retired empirical calibration fields and measured evidence variants from `rows[].speed`.
- Current typed `v1` readers accept current reports and earlier analytical `v1` reports.
- Initial Milestone 1 typed readers reject current reports because `rows[].speed` omits the retired list field.
- Current typed readers reject archived reports with retired measured evidence variants. Update strict typed decoders before upgrading.

## Migration from v2 and legacy shapes

Schema v3 replaces v2 across all inspect, extract, batch, and directory inventory JSON outputs:

- **Flat keyed inspect envelope**: v2's nested `metadata.*` wrapper is replaced by top-level `status`, `file`, `format`, `description`, `structure`, and `readiness`.
- **Canonical `format.type`**: display strings (`"Office Docs"`, `"PDF"`) become 25 lowercase identifiers (`"office_docs"`, `"pdf"`, `"ai_models"`, `"geospatial"`). `format.extension` now preserves the literal suffix, and `format.extension_mismatch: true` replaces `format.disagreement`.
- **Separated digest fields**: full digests stay in `file.sha256`. Above 128 MiB, sampled hashes move to `file.fingerprint` unless `--full-hash` is set. `file.consistent` is removed.
- **Cleaner defaults**: empty `diagnostics` and `artifacts` are omitted, `advice` is removed, and `provenance` requires `--verbose`.
- **Clean Markdown**: `glassbox extract --format markdown` replaces synthetic headings and preamble with `bodymatter:v1` comments (or `--no-markers`).
- **Legacy content flags**: `inspect` rejects extraction flags with exit 64. See the rejected list in [Metadata inspection](inspect.md#content-flags-are-rejected). Use `extract`.

## Rust API

The `glassbox-inspect` crate exposes inspection, extraction, v3 projections, hashing policies, and `bodymatter:v1` formatting directly.

`MetadataReport` and `ExtractReport` use the legacy wrapper layout.
Serializing either struct directly emits `LEGACY_REPORT_SCHEMA_VERSION` (`schema_version: 2`).
Project them with `.to_v3(verbose)`, `inspect_to_v3`, or `extract_to_v3` to obtain `InspectReportV3` or `ExtractReportV3`.
Those v3 types and the `inspect` and `extract` commands emit `REPORT_SCHEMA_VERSION` (`schema_version: 3`).
`calc modelfit` emits `ProjectionReport` (`schema_version: 1`).

This example expects `document.txt` to contain at least ten UTF-8 lines:

```rust
use glassbox_inspect::{extract, inspect, reports};
use std::path::Path;

fn main() {
    let path = Path::new("document.txt");
    let raw = inspect(path, &reports::InspectOptions::default());
    let v3 = raw.to_v3(false);
    assert_eq!(v3.schema_version, 3);

    let options = reports::ExtractOptions {
        selection: glassbox_inspect::selection::parse_pages("3-7,10").unwrap(),
        ..reports::ExtractOptions::default()
    };
    let extracted = extract(path, &options);
    let extracted_v3 = extracted.to_v3(false);
    assert_eq!(extracted_v3.selection.returned_indices, vec![3, 4, 5, 6, 7, 10]);
}
```

Main public modules and symbols:

- **Native filesystem entry points**: `inspect(path, options) -> MetadataReport`, `inspect_with_policy(path, options, HashPolicy) -> MetadataReport`, `extract(path, options) -> ExtractReport`, `extract_with_policy(path, options, HashPolicy) -> ExtractReport`, and `extract_output(path, options) -> ExtractionOutput`.
- **Portable byte-backed entry points** (native and `wasm32-unknown-unknown`, zero filesystem I/O):
  - `inspect_bytes(bytes: &[u8], filename: &str, options: &ByteInspectOptions) -> MetadataReport`
  - `extract_bytes(bytes: &[u8], filename: &str, options: &ByteExtractOptions) -> ExtractionOutput`
  - `ByteInspectOptions` (`hash_policy`, `max_input_bytes`), `ByteExtractOptions` (`selection`, `max_tokens`, `max_chars`, `max_units`, `hash_policy`, `max_input_bytes`), `DEFAULT_BYTE_MAX_INPUT_BYTES` (`64 MiB` on `wasm32`), `MAX_BYTE_INPUT_BYTES` (`256 MiB` hard ceiling), and `validate_logical_filename(filename)`.
  - Logical filename rules: host-independent validation requires a non-empty UTF-8 basename (`<= 1,024` bytes), never `.` or `..`, with zero path separators (`/` or `\`), zero drive/stream separators (`:`), and zero control characters or Unicode line/paragraph separators (`U+2028`, `U+2029`). The validated basename populates v3 `file.path` and `file.name`; filesystem-only facts (such as `file.file_id`, local companion discovery, and thumbnail writes) are omitted while sharing the same full/sampled digest policies, v3 renderers, and transport bounds (`16 MiB` single-range cap for raster, JSON extract, and plain-text metadata; `16,384 px` raster dimension cap; `256 MiB` physical cap).
- `Inspector::with_budget(&SessionBudget)`, `Inspector::with_shared_budget(SharedWorkBudget)`, `Inspector::with_full_hash(bool)`, and `Inspector::with_hash_policy(HashPolicy)`.
- `reports` module: `REPORT_SCHEMA_VERSION` (`3`), `LEGACY_REPORT_SCHEMA_VERSION` (`2`), `InspectOptions` (including `allow_companions` and `companion_cache`), `ExtractOptions`, `MediaReceipt`, `ContactSheetReceipt`, `AsrReceipt`, and `AudioExtractReceipt`.
- `reports_v3` module: `InspectReportV3`, `ExtractReportV3`, `ModelStructureV3`, `ModelModalitiesV3`, `ModelShardV3`, `OnnxStructureV3`, `OnnxTensorDescV3`, `REPORT_SCHEMA_VERSION_V3` (`3`), `inspect_to_v3`, `extract_to_v3`, `normalize_metadata_date`, and `ALL_FORMAT_TYPES`.
- `models` module: `ModelFormatKind`, `ModelFactSource`, `ModelMetadata`, `ModelModalities`, `ModelShard`, `OnnxSummary`, `OnnxTensorDesc`, `DirCompanionCache`, and `DIR_COMPANION_CACHE_MAX_DIRS`.
- `shape` module: `ShapeProfile`, `ShapeNode`, `CanonicalType`, `LeafTelemetry`, `MagnitudeBand`, `FieldEntry`, `TabShape`, `ColumnShape`, `TabObjectKind`, `SheetVisibility`, `project_json_pointers`, and `structural_signature`.
- `hashing` module: `HashPolicy`, `DEFAULT_FULL_HASH_MAX_BYTES`, `SAMPLED_FINGERPRINT_SCHEME`, `hash_file_with_policy`, `NoMaterializeGuard`, `PinnedInspectSource`, `HfSnapshotLinkBinding`, `HfLeafAdmission`, `is_dataless_descriptor`, `admit_hf_snapshot_leaf`, and `open_admitted_hf_snapshot_leaf`.
- `bodymatter` module: `BodymatterMarker` (including `Time`), `format_marker`, `escape_attr`, `sanitize_body`, `escape_table_cell`, and `render_gfm_table`.
- `transcript_markdown` module: `GLASSBOX_TRANSCRIPT_SCHEMA` (`"glassbox:v1"`), `TranscriptRenderOptions`, `render_transcript_markdown`, and `generate_ulid`.
- `selection` module: `parse_pages`, `render_text`, `render_markdown`, `render_markdown_with_options(report, include_markers)`, `render_markdown_full(report, include_markers, include_frontmatter)`, and `render_markdown_with_companion`. Existing report-only calls stay compatible; rich Markdown projection is carried internally and never serialized into v3 JSON.
- `metadata` module: `summary`, `summary_markdown(report, verbose)`, and `summary_text(report, verbose)`.

## Browser WebAssembly API (`glassbox-wasm`)

`glassbox-wasm` (`extensionalities/crates/litx-wasm`) packages the pure-Rust `inspect_bytes` and `extract_bytes` core as a bundler-free ES module (`index.mjs`), TypeScript declarations (`index.d.ts`), and WebAssembly binary (`glassbox_wasm_bg.wasm`) delivered as CI artifact `glassbox-wasm-package` (registry publication is out of scope).

- **Initialization**: `await init(source?)` (alias `initGlassbox(source?)`) accepts an omitted sibling URL, string/`URL`, `Uint8Array`/`ArrayBuffer`, `Response`, or pre-compiled `WebAssembly.Module`.
- **Synchronous worker calls and `Result<T>` envelope**: `inspect(bytes, filename, options?) -> Result<InspectReportV3>` and `extract(bytes, filename, options?) -> Result<ExtractValue>`. Because browser execution has no process exit code, every trustworthy document outcome — `complete`, `partial` (selected OCR-needed PDF pages, safety-limit truncation), `unsupported` (standalone raster, image-only iWork), and document-level `failed` reports — returns `{ ok: true, value }` containing the canonical v3 report (`value.status` or `value.report.status`).
- **Typed `ExtractValue`**: `{ format: "markdown" | "text", output, report }`, report-only `{ format: "json", report }` (omitting any duplicated `output` string), or full spreadsheet export `{ format: "csv", output: string, sheets: CsvSheetV3[], total_sheets: number, truncated: boolean, warnings: string[] }` where each `CsvSheetV3` carries `{ index, name, rows, cols, csv }` and `warnings` carries content-free CSV operational warnings.
- **Pre-copy admission and error boundary**: JavaScript checks initialization, the `Uint8Array` type, the logical filename, and the options before it copies bytes into WebAssembly. Filename checks reject empty names, names above 1,024 UTF-8 bytes, `.`, `..`, path or drive separators, control characters, and Unicode line or paragraph separators. The `pages` option accepts integers up to `Number.MAX_SAFE_INTEGER` (`9,007,199,254,740,991`). The `maxChars` and `maxTokens` options accept positive integers up to the `wasm32` ceiling of `4,294,967,295`. The default input limit is 64 MiB, with a 256 MiB ceiling. Boundary failures return `{ ok: false, error: { code, message, field? } }` (`invalid_input`, `invalid_options`, `input_too_large`, or `internal_error`) with zero bytes copied. Initializer failures reject the `init()` promise.
- **Shared transport caps and boundary**: browser execution enforces the same `16 MiB` single-range cap (raster, JSON extract, plain-text metadata), `16,384 px` raster dimension cap, unified PDF GFM retention bounds (depth `32`, `100,000` events, `64 MiB` bytes), and `256 MiB` physical ceiling as native paths, while omitting local filesystem companions, directory inventory, thumbnail writes, FFmpeg media stages, and browser OCR. Route scanned PDF pages (`pages_needing_ocr`) to native `glassbox parse` or external OCR, and PDF rendering to `glassbox screenshot`.

See [`extensionalities/crates/litx-wasm/README.md`](../crates/litx-wasm/README.md) for the complete JavaScript/TypeScript reference and measured footprint.

## Build from source

Glassbox is not published to a package registry.
Depend on it from a local checkout:

```toml
[dependencies]
glassbox-inspect = { path = "extensionalities/crates/litx-inspect" }
```

Adjust the relative path to match your consumer's `Cargo.toml`.
Follow [Installation](installation.md) to build the `glassbox` executable.

## Where to go next

- [CLI reference and parsing](cli.md) for commands, flags, and exit codes.
- [Metadata inspection](inspect.md) and [Content extraction](extract.md) for field and marker rules.
- [Automation and directory inventories](automation.md) for batch and inventory envelopes.
