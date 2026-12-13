# Glassbox

> What's in the box?!

**Glassbox** parses, inspects, and extracts documents locally, and estimates local LLM hardware fit.
It runs locally without cloud services.
It builds on [LiteParse](https://github.com/run-llama/liteparse) and adds a local triage layer.

## Start in `extensionalities/`

Downstream source code, documentation, and tests live under [`extensionalities/`](../extensionalities/README.md).
The pinned MIT [`anydoc`](../firecrawl/anydoc/LICENSE) core lives under `firecrawl/anydoc/` and verifies offline against [`extensionalities/UPSTREAM.json`](../extensionalities/UPSTREAM.json).
That isolation keeps weekly upstream LiteParse syncs clean and leaves root upstream files untouched.

Read the [Glassbox workspace overview and quickstart](../extensionalities/README.md) to build from source and run your first inspection.

## Four jobs

| Job | Command | Result |
| --- | --- | --- |
| Parse documents like upstream LiteParse | `glassbox parse FILE [ARGS]` | Complete upstream behavior: commands, options, statuses, and files. |
| Triage a file without exposing content | `glassbox inspect PATH` | Schema v3 identity, SHA-256 or sampled fingerprint, 24 format types (including AI models and Arrow/Feather), metadata, structure, and readiness. Zero body, row, weight, or OCR output. |
| Extract document content offline | `glassbox extract PATH [--pages ...]` | Pure-Rust extraction for Office, ODF, RTF, EPUB, and PDF into GFM `bodymatter:v1` Markdown, plain text, or v3 JSON. The report identifies scanned PDF pages that need OCR. Run `glassbox parse` for native OCR. |
| Estimate local LLM fit | `glassbox calc modelfit TARGET` | 6-column memory fit, chat length, and speed table (or schema v1 JSON) for Hugging Face or local models without a local runtime. |

## Navigation

- [Glassbox workspace overview and quickstart](../extensionalities/README.md) — build instructions, quickstart command, and development checks.
- [User guides](../extensionalities/docs/README.md) — installation, CLI reference, metadata inspection, content extraction, formats, reports, automation, and troubleshooting.
- [Browser package](../extensionalities/crates/litx-wasm/README.md) — inspect and extract document bytes locally in a Web Worker.
- [Optional dependencies](../extensionalities/DEPENDENCIES.md) — cross-platform helper installer (`install-helpers.py`) for 14 opt-in tools, OCR language packs, and `alpacacpp`.
- [Upstream LiteParse documentation](../README.md) — untouched upstream repository README.
- [License](../LICENSE) — Apache License 2.0 (with pinned MIT [`anydoc`](../firecrawl/anydoc/LICENSE) attribution).
