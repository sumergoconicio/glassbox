---
schema: "chai.metadata/v2"
id: "01M8A8KCH8ZRM84SE24T1C5X0E"
type: "documentation"
title: "Installation"
tags: ["installation", "rust", "pure-rust", "wasm", "glassbox-wasm", "toolchain", "tesseract", "platforms", "ci-artifact", "helpers"]
---
# Installation

Glassbox ships from source.
Build it with Cargo inside a checkout of the Glassbox repository.

## Prerequisites

### Native CLI (`glassbox-cli`, including `parse` OCR and `screenshot`)

- A current stable Rust toolchain. The shared build directory requires Cargo 1.91 or later.
- A C/C++ compiler, linker, and CMake.
- Tesseract and Leptonica development files.
- Tesseract language data for the languages you OCR with `glassbox parse`.

See the inherited [native build prerequisites](../../CONTRIBUTING.md#development-prerequisites) for platform details.
Do not disable Tesseract on `glassbox-cli` to make a build pass.
For runtime helpers and OCR language packs, see [Optional helper dependencies](#optional-helper-dependencies).

### Pure-Rust core (`glassbox-inspect`) and WebAssembly package (`glassbox-wasm`)

- Default `glassbox-inspect` and `glassbox-wasm` builds are pure Rust (`lopdf 0.42.0`, `pdf-inspector 1.14.2`, pinned MIT `anydoc 0.2.5`, 14 pure-Rust `image` codecs) and require zero PDFium, Tesseract, Leptonica, or C/C++ build dependencies.
- Building and testing `glassbox-wasm` locally additionally requires `rustup target add wasm32-unknown-unknown`, exact `wasm-bindgen-cli 0.2.130` (matching `extensionalities/Cargo.lock`), Node.js with pinned `typescript 5.9.3` (`npm ci --prefix extensionalities/scripts/wasm`), and Playwright Chromium (`1.62.0`) for the loopback worker harness. See [`glassbox-wasm`](../crates/litx-wasm/README.md).

## Build

Some build archives vary by CPU architecture.
A default `HOME` that already holds foreign-architecture Tesseract archives breaks native builds.
The fix is an isolated, architecture-specific build `HOME` under the downstream target directory.
The real Cargo, Rustup, and shared caches stay pinned at their original paths.
No cache is deleted. Missing dependencies and new native archives may still download.

From the repository root:

```sh
CARGO_HOME="${CARGO_HOME:-$HOME/.cargo}"
RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.rustup}"
XDG_CACHE_HOME="${XDG_CACHE_HOME:-$HOME/.cache}"
BUILD_HOME="$PWD/extensionalities/target/build-home-$(uname -m)"
mkdir -p "$BUILD_HOME"
env HOME="$BUILD_HOME" CARGO_HOME="$CARGO_HOME" RUSTUP_HOME="$RUSTUP_HOME" \
  XDG_CACHE_HOME="$XDG_CACHE_HOME" CARGO_TARGET_DIR="$PWD/extensionalities/target" \
  cargo build --locked --release --manifest-path extensionalities/Cargo.toml --bin glassbox
GLASSBOX="$PWD/extensionalities/target/release/glassbox"
```

The recipe captures the real cache paths before changing `HOME`.
It creates the build `HOME` if needed; it never deletes existing caches.
The build downloads dependencies, including PDFium.
This command builds `glassbox` without building the `litx` compatibility executable.
The repository Cargo config shares compiled dependencies and intermediates under `target/` for upstream LiteParse, Glassbox, and spikes inside the checkout. Final Glassbox executables stay under `extensionalities/target/`.
See [Local build cleanup](automation.md#local-build-cleanup) for isolated verification runs.

This recipe follows the setup used for the current local ARM64 builds.
A complete fresh-machine installation, with new network downloads and prerequisite installs, has not been validated yet.

### Build the CLI without LiteParse

Use this build for local document inspection and extraction, model configuration, or LLM memory estimates without linking LiteParse, PDFium, or Tesseract.
Keep its output in a separate target directory so both builds are easy to find.

```sh
GLASSBOX_LEAN_TARGET="$PWD/extensionalities/target/lean"
CARGO_TARGET_DIR="$GLASSBOX_LEAN_TARGET" CARGO_BUILD_BUILD_DIR="$GLASSBOX_LEAN_TARGET" \
  cargo build --locked --release --manifest-path extensionalities/Cargo.toml \
  -p glassbox-cli --bin glassbox --no-default-features
"$GLASSBOX_LEAN_TARGET/release/glassbox" inspect extensionalities/fixtures/hello.txt --format text
```

The inspection exits 0 and prints a summary beginning with `Schema: 3`.
Use the default build above for `parse`, `screenshot`, `defaults`, or the default Whisper and OCRia media backends.

## Offline builds

Fetch all dependencies before going offline.
Cargo fetch alone does not populate native build caches.
Complete a build with the same build `HOME` and target directory before going offline.
Prepare the OCR language data in the same step.
Set `TESSDATA_PREFIX` to your language-data directory when it is not found automatically.

## Optional FFmpeg linking

The optional `ffmpeg-link` feature links against system FFmpeg libraries.
It requires their pkg-config files, including `libavutil.pc`.
Without them, use the default build.
This feature is not fully verified yet.

## Platform coverage

Local development tests Glassbox on Linux ARM64 (aarch64).
The blocking Glassbox CI workflow targets Linux x64 (`ubuntu-24.04`) and Linux ARM64 (`ubuntu-24.04-arm`) for native builds, plus a mandatory Ubuntu x86-64 `wasm` job (`WebAssembly browser checks`) that compiles `wasm32-unknown-unknown`, type-checks declarations, runs the headless Chromium Web Worker harness, and uploads the `glassbox-wasm-package` CI artifact.
macOS Apple Silicon (`macos-latest`) runs non-blocking on demand through `.github/workflows/glassbox-macos-ci.yml` or local macOS verification.
Linux and macOS support private artifact saving and directory inventory.
Other platforms report these operations as unsupported and remain unverified.

On macOS, install native OCR dependencies with Homebrew before building:

```sh
brew install tesseract leptonica
export TESSDATA_PREFIX="$(brew --prefix)/share/tessdata"
```

## Verify the build

```sh
"$GLASSBOX" --help
"$GLASSBOX" defaults
"$GLASSBOX" inspect extensionalities/fixtures/hello.txt --format text
```

`--help` lists `parse`, `inspect`, `extract`, `models`, `calc`, and `defaults`.
`defaults` prints the upstream library default configuration as JSON.
The fixture inspection exits 0 and prints a plain-text summary starting with `Schema: 3`.

## Optional helper dependencies

Use [the helper installer](../scripts/install-helpers.py) with Python 3 from the repository root to manage optional runtime tools.
It handles 14 opt-in helpers in three tiers plus pinned `tessdata_fast` packs for OCR.

- **Invoked by Glassbox or upstream `parse`:** `libreoffice` (upstream `parse` only; `glassbox extract` needs no LibreOffice), `ffmpeg`, `imagemagick`, and Tesseract language packs.
- **Document and PDF companions:** `chromium`, `qpdf`, and `poppler`.
- **Companion and local-engine tools:** `typst`, `duckdb`, `pandoc`, `exiftool`, `7zz`, `yt-dlp`, `tree-sitter`, and `alpacacpp`.

Run the script without `--apply` to preview actions, release digests, and build flags in read-only mode.
Add `--apply` on an interactive terminal to confirm and execute the displayed plan.
The installer writes a schema v2 receipt at `~/.config/glassbox/helpers.json` and never edits shell startup files.
Use `--run` to launch commands with owned tool paths and `TESSDATA_PREFIX`.
Use `--update` and `--prune` to upgrade or clean up managed tool versions.

Read [Optional dependencies](../DEPENDENCIES.md) for the OS source matrix, CLI flags, `alpacacpp` GPU backends and flavors, trust rules, and verification status.

## Distribution

This project currently publishes no Glassbox packages to crates.io, npm, or PyPI.
Build the native CLI from source, or download the verified `glassbox-wasm-package` ESM + TypeScript + `.wasm` bundle uploaded by the `wasm` job in `.github/workflows/glassbox-ci.yml` (see [`glassbox-wasm`](../crates/litx-wasm/README.md)).
Published LiteParse packages install upstream tools, not Glassbox.
Upstream code, license, and attribution stay in the repository root.

## Optional Magika 2 detector

The `magika` feature pins Magika `2.0.0-rc.0`. This prerelease uses its bundled CPU model through tract.
Magika needs no ONNX Runtime library and performs no runtime downloads.
It adds a statistical claim without replacing the verified file identity.
The claim records the engine and backend. Confidence scores are omitted.
LiteParse retains OCRia and its `ort` `2.0.0-rc.15` dependency. Tesseract remains enabled.
OCRia still requires its separate local models and runtime.
Use `glassbox parse models --help` for upstream model commands. The `ocr-serve` build feature forwards upstream server support.
These commands retain upstream download behavior when the user explicitly requests model installation.
