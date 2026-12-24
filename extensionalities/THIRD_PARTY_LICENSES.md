# Third-Party Licenses and Upstream Attribution

Glassbox vendors or adapts MIT-licensed Rust code from the following upstream projects in addition to crates resolved via `Cargo.toml`.

## `firecrawl/anydoc` (MIT)

- Upstream repository: `firecrawl/anydoc` (tracked in [`UPSTREAM.json`](UPSTREAM.json), commit `6feb6c2aedd69b97fa8af112ffeb187dcf79986e`)
- License file: [`../firecrawl/anydoc/LICENSE`](../firecrawl/anydoc/LICENSE)
- Verified via `python3 extensionalities/scripts/sync_anydoc.py --check`.

## `xberg-io/xberg` (MIT)

Portions of the pure-Rust Outlook `.msg`, Apple iWork `.iwa` / Numbers `TST.Tile`, geospatial GeoTIFF / `.prj` CRS, and markup (Org / Djot / RST / AsciiDoc) decoders in `glassbox-inspect` were ported and adapted under the MIT License from [`xberg-io/xberg`](https://github.com/xberg-io/xberg) at commit `98d80248dad19d42c9fdcc3394ed67417046ae25`:

- [`crates/litx-inspect/src/email.rs`](crates/litx-inspect/src/email.rs): Outlook `.msg` CFB FAT-sector padding, MS-OXRTFCP LZFu/MELA compressed RTF decompression, RTF-to-plain-text stripping, Windows codepage mapping, FILETIME-to-ISO-8601 conversion, recipient storage parsing, and recursive nested `.msg` extraction (adapted from `crates/xberg/src/extraction/email/{msg,msg_props,rtf}.rs`).
- [`crates/litx-inspect/src/iwork_native.rs`](crates/litx-inspect/src/iwork_native.rs): Apple iWork `.iwa` Snappy framing, Pages document/annotation prioritization and deduplication, Keynote per-slide deduplication, and Numbers structured `TST.Tile` v1–v5 cell decoding including IEEE 754 Decimal128, wide offsets, dates, durations, strings, and rich text (adapted from `crates/xberg/src/extractors/iwork/`).
- [`crates/litx-inspect/src/geospatial.rs`](crates/litx-inspect/src/geospatial.rs): OGC GeoTIFF 1.1 IFD georeferencing parser and `.prj` WKT/WKT2 CRS parser (adapted from `crates/xberg/src/extraction/geotiff.rs` and `crates/xberg/src/extractors/shapefile/crs.rs`).
- [`crates/litx-inspect/src/markup.rs`](crates/litx-inspect/src/markup.rs): Org Mode AST traversal, Djot-to-HTML conversion pipeline, and reStructuredText / AsciiDoc structural block handling (adapted from `crates/xberg/src/extractors/`).

```text
MIT License

Copyright (c) 2025-2026 Kreuzberg / Xberg Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
