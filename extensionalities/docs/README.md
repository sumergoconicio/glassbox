---
schema: "chai.metadata/v2"
id: "01M8A8KCH8CGBADTAZR9N6G7K9"
type: "documentation"
title: "Glassbox user documentation"
tags: ["glassbox", "documentation", "guides", "unified", "output", "authoritative", "prerequisites", "platforms", "alpacacpp", "cross"]
---
# Glassbox user documentation

Glassbox provides local parsing, metadata inspection, and content extraction.

Use these guides for the unified `glassbox` CLI.
The `--help` output of your build is the authoritative reference for that build.

- [Installation](installation.md) — build from source, prerequisites, optional helpers, platforms, and build verification.
- [Optional dependencies](../DEPENDENCIES.md) — cross-platform installer for 14 opt-in helpers, OCR language packs, `alpacacpp`, receipts, and `--run`.
- [CLI reference and parsing](cli.md) — downstream commands, flags, upstream `parse`, and migration notes.
- [Metadata inspection](inspect.md) — schema v3 reports, 24 format types, AI models (`ai_models`), Arrow/Feather (`tabular_data`), fingerprints, and thumbnails.
- [Content extraction](extract.md) — native-unit selection, `bodymatter:v1` Markdown markers, OCR, and caps.
- [Formats and limits](formats.md) — 24 families, support matrix, and fixed caps. Includes `ai_models`, plus Arrow IPC and Feather under `tabular_data` alongside CSV, TSV, and Parquet.
- [Automation and directory inventories](automation.md) — batch JSONL, directory scans, saved artifacts, CI, sync, and build cleanup.
- [Reports and programmatic use](reports.md) — schema v3 JSON contracts, Rust API, and migrations.
- [OCR and troubleshooting](ocr-and-troubleshooting.md) — language models, OCR behavior, and common failures.

Start with [Installation](installation.md), then read the [CLI reference](cli.md).
The downstream [README](../README.md) stays the quick entry point.
