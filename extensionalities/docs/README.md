---
schema: "chai.metadata/v2"
id: "01M8A8KCH8CGBADTAZR9N6G7K9"
type: "documentation"
title: "Glassbox user documentation"
tags: ["glassbox", "documentation", "guides", "pure-rust", "pdf", "ocr", "wasm", "glassbox-wasm", "alpacacpp", "cli", "sysinfo"]
---
# Glassbox user documentation

Glassbox provides local parsing, metadata inspection, content extraction, local LLM fit calculation, and offline hardware and fleet telemetry (`sysinfo`).

Use these guides for the `glassbox` CLI or the browser package.
The `--help` output of your build is the authoritative reference for that build.
Open the [offline documentation portal](portal/index.html) from a local checkout to browse or search the guides.

- [Installation](installation.md) — build from source, prerequisites, pure-Rust and WASM toolchains, optional helpers, platforms, and build verification.
- [Optional dependencies](../DEPENDENCIES.md) — pure-Rust/WASM crate boundary plus cross-platform installer for 14 opt-in helpers, OCR language packs, `alpacacpp`, receipts, and `--run`.
- [CLI reference and parsing](cli.md) — pure-Rust `inspect`/`extract`, native OCR (`parse`) and PDF rendering (`screenshot`), `calc modelfit`, `sysinfo`, deprecated flags, and migrations.
- [Inference calculator (`calc modelfit`)](cli.md#inference-calculator-calc-modelfit) — check Hugging Face or local LLM memory fit, chat length, and speed before downloading ([report schema](reports.md#inference-calculator-reports-calc-modelfit)).
- [System telemetry and fleet inspection (`glassbox sysinfo`)](cli.md#system-telemetry-and-fleet-inspection-sysinfo) — inspect local hardware, sensors, power, and network posture offline, stream bounded watch/history/alerts, poll zero-install SSH/HTTP fleets, export `HardwareProfileRegistry` v1 profiles, run live `--fleet --fit`, and serve read-only snapshots.
- [Metadata inspection](inspect.md) — pure-Rust schema v3 reports, 25 format types (including `geospatial` and `ai_models`), `structure.{pdf,office,geospatial,audio,archive,exif,shape,model}` triage blocks, Arrow/Feather (`tabular_data`), fingerprints, and thumbnail rules.
- [Content extraction](extract.md) — pure-Rust PDF, Office, ODF, RTF, iWork, EPUB, email, web, markup, and subtitle extraction, `--format csv` full spreadsheet export, `bodymatter:v1` markers, PDF OCR-needed slots, recovery routes, and caps.
- [Browser WebAssembly package (`glassbox-wasm`)](../crates/litx-wasm/README.md) — bundler-free ESM + TypeScript worker API, `init`/`inspect`/`extract` (including `format: "csv"`), pre-copy limits, and native boundary.
- [Formats and limits](formats.md) — 25 families, support matrix, PDF structural/link caps, and fixed limits. Includes `geospatial`, `ai_models`, plus Arrow IPC and Feather under `tabular_data`.
- [Automation and directory inventories](automation.md) — batch JSONL, directory scans, offline `calc modelfit` CI checks, saved artifacts, native + WASM CI, sync, and build cleanup.
- [Reports and programmatic use](reports.md) — schema v3 inspect/extract JSON (including PDF `page_count` and `pages_needing_ocr`), `ProjectionReport` schema v1 JSON, Rust file and byte APIs, and browser package references.
- [OCR and troubleshooting](ocr-and-troubleshooting.md) — native OCR (`glassbox parse`) and PDF rendering (`glassbox screenshot`) recovery, language models, and common failures.

Start with [Installation](installation.md), then read the [CLI reference](cli.md).
The downstream [README](../README.md) stays the quick entry point.
