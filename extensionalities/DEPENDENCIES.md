# Optional dependencies

Install only the helpers that your workflows require.
Use [the helper installer](scripts/install-helpers.py) with Python 3 from the repository root.
On Windows, use your available Python command, such as `py -3`.
Pure-Rust `glassbox inspect`, `glassbox extract`, and `glassbox-wasm` require zero PDFium, Tesseract, or LibreOffice runtime dependencies.
Native `glassbox parse` bundles Tesseract OCR in the binary (needing only language data packs), and `glassbox screenshot` uses PDFium for PDF page rendering.
Docker and Gotenberg deployments stay outside this installer.

## Pure-Rust core and WebAssembly dependency boundary

Default builds of `glassbox-inspect` and `glassbox-wasm` resolve only pure-Rust crates on both native and `wasm32-unknown-unknown` targets (zero `liteparse`, `pdfium-sys`, `tesseract-rs`, `leptonica-sys`, `ravif`, `rav1e`, `cc`, `cmake`, or `bindgen` dependencies):

- **PDF inspection and extraction**: exact pins `lopdf = "=0.42.0"` (with `wasm_js` on `wasm32`) and `pdf-inspector = "=1.14.2"`. The former `crates/pdf-inspector-stub` patch is removed.
- **Offline Office, ODF, RTF, and EPUB parsing**: byte-identical pinned MIT `firecrawl/anydoc` (`0.2.5`, commit `6feb6c2aedd69b97fa8af112ffeb187dcf79986e`, 79 files). Verify custody offline with `python3 -B extensionalities/scripts/sync_anydoc.py --check` against [`UPSTREAM.json`](UPSTREAM.json).
- **Raster image metadata and thumbnails**: 14 pure-Rust `image` (`0.25`) codecs (`bmp`, `dds`, `exr`, `ff`, `gif`, `hdr`, `ico`, `jpeg`, `png`, `pnm`, `qoi`, `tga`, `tiff`, `webp`).
- **Browser WebAssembly package (`glassbox-wasm`)**: pinned to `wasm-bindgen = "=0.2.130"` (`wasm-bindgen-cli 0.2.130`), verified in CI on Ubuntu x86-64 with `typescript 5.9.3` and Playwright Chromium `1.62.0` (`extensionalities/scripts/wasm/`) with zero native PDF or OCR packages installed. See [`crates/litx-wasm/README.md`](crates/litx-wasm/README.md).

## Dependency tiers

Glassbox organizes optional helpers into three tiers by actual usage.

### Invoked by Glassbox

Glassbox CLI routes or upstream LiteParse invoke these tools directly during document conversion, media handling, or native OCR (`glassbox parse`):

- **`libreoffice`**: Converts Office documents in headless mode for upstream `glassbox parse` (`glassbox extract` needs no LibreOffice). On Linux, the installer adds `which` when absent (`debianutils` on APT, `which` on DNF and Pacman).
- **`ffmpeg`**: Processes audio and video files and supplies `ffprobe` for media metadata and native media extraction (`--imagegrid`, `--asr`, `--extract-audio`).
- **`imagemagick`**: Converts and edits still images. Detection probes `magick` first on Unix and Windows, then `convert` on Unix for ImageMagick 6.
- **Tesseract language packs**: Supply `tessdata_fast` OCR data for native `glassbox parse` from pinned revision [87416418](https://github.com/tesseract-ocr/tessdata_fast/tree/87416418657359cb625c412a48b6e1d6d41c29bd). Selecting any language also includes English (`eng`) as the baseline.

### Document & PDF companions

Glassbox Rust code does not invoke these tools today.
Install them only for external inspection, rendering, or PDF workflows.

- **`chromium`**: Headless browser and web-to-PDF rendering.
- **`qpdf`**: Structural PDF inspection and transformation.
- **`poppler`**: PDF utilities such as `pdftoppm` and `pdfinfo`.

### Companion & local-engine tools

Install these optional tools for document publishing, data queries, archives, media capture, or local LLM inference.

- **`typst`**: Fast markup-based typesetting compiler.
- **`duckdb`**: Embedded analytical SQL engine.
- **`pandoc`**: Universal document format converter.
- **`exiftool`**: Metadata reader and writer for media and documents.
- **`7zz`**: 7-Zip archive CLI.
- **`yt-dlp`**: Media downloader CLI.
- **`tree-sitter`**: Tree-sitter parser generator and syntax-tree CLI.
- **`alpacacpp`**: Local [Alpaca.cpp](https://github.com/sumergoconicio/alpacacpp) inference and extension tools (`llama-cli`, `llama-server`, `llama-mtmd-cli`, `alpaca-clairic-head`, `alpaca-clairic-live`), supporting `upstream` (`ggml-org/llama.cpp`) and `bonsai` (`PrismML-Eng/llama.cpp`) flavors.

## OS and distro source matrix

Legend: **N** = native package, **G** = GitHub release asset, **B** = source build, **M** = manual guidance.

| Helper | `apt-get` (Debian / Ubuntu) | `dnf` (Fedora) | `pacman` (Arch) | `brew` (macOS) | `winget` (Windows) |
| --- | --- | --- | --- | --- | --- |
| `libreoffice` | **N** `libreoffice` (+ `debianutils` if `which` missing) | **N** `libreoffice` (+ `which` if missing) | **N** `libreoffice-still` (+ `which` if missing) | **N** cask `libreoffice` | **N** `TheDocumentFoundation.LibreOffice` |
| `ffmpeg` | **N** `ffmpeg` | **N** `ffmpeg-free` | **N** `ffmpeg` | **N** `ffmpeg` | **N** `Gyan.FFmpeg` |
| `imagemagick` | **N** `imagemagick` | **N** `ImageMagick` | **N** `imagemagick` | **N** `imagemagick` | **N** `ImageMagick.ImageMagick` |
| `chromium` | Debian: **N** `chromium`; Ubuntu: **M** | **N** `chromium` | **N** `chromium` | **N** cask `google-chrome` | **N** `Google.Chrome` |
| `qpdf` | **N** `qpdf` | **N** `qpdf` | **N** `qpdf` | **N** `qpdf` | **N** `QPDF.QPDF` |
| `poppler` | **N** `poppler-utils` | **N** `poppler-utils` | **N** `poppler` | **N** `poppler` | **M** (`oschwartz10612.Poppler` with `--source native`) |
| `typst` | **G** `typst/typst` | **G** `typst/typst` | **N** `typst` | **N** `typst` | **N** `Typst.Typst` |
| `duckdb` | **G** `duckdb/duckdb` | **G** `duckdb/duckdb` | **N** `duckdb` | **N** `duckdb` | **N** `DuckDB.cli` |
| `pandoc` | **N** `pandoc` | **N** `pandoc-cli` | **N** `pandoc-cli` | **N** `pandoc` | **N** `JohnMacFarlane.Pandoc` |
| `exiftool` | **N** `libimage-exiftool-perl` | **N** `perl-Image-ExifTool` | **N** `perl-image-exiftool` | **N** `exiftool` | **N** `OliverBetz.ExifTool` |
| `7zz` | **N** `7zip` | **N** `7zip` | **N** `7zip` | **N** `sevenzip` | **N** `7zip.7zip` |
| `yt-dlp` | **G** `yt-dlp/yt-dlp` | **G** `yt-dlp/yt-dlp` | **N** `yt-dlp` | **N** `yt-dlp` | **G** `yt-dlp/yt-dlp` |
| `tree-sitter` | **G** `tree-sitter/tree-sitter` (`tree-sitter-cli` with `--source native`) | **N** `tree-sitter-cli` | **N** `tree-sitter-cli` | **N** `tree-sitter-cli` | **N** `tree-sitter.tree-sitter-cli` |
| `alpacacpp` | **B** release or `main` | **B** release or `main` | **B** release or `main` | **B** release or `main` | **B** release or `main` |

### Platform caveats

- **Ubuntu `chromium`**: Ubuntu ships `chromium-browser` as a snap transitional package. The installer prints manual guidance when absent and reuses existing Chrome or Chromium as `detected`.
- **Fedora `ffmpeg`**: Fedora provides `ffmpeg-free`, which omits some patented codecs.
- **Fedora `pandoc`**: Fedora provides the CLI in package `pandoc-cli` (verified correction from `pandoc`).
- **Windows `poppler`**: The default plan prints manual guidance. Pass `--source native` to install the community WinGet package `oschwartz10612.Poppler`.
- **`7zz` binaries**: Detection probes `7zz` first and then `7z`. Homebrew `sevenzip` installs `7zz`; APT, DNF, Pacman, and WinGet install `7z`.
- **Linux `yt-dlp`, `duckdb`, and `typst`**: `yt-dlp` and `duckdb` select glibc assets on glibc Linux and musl assets on musl Linux. `typst` uses its statically linked musl build on Linux.
- **Debian and Ubuntu `tree-sitter`**: APT ships older `tree-sitter-cli` releases (`0.20.8` on Ubuntu 24.04, `0.22.6` on Debian 13). APT hosts default to official GitHub releases and still accept `--source native`.
- **Linux APT and `sudo`**: Plans that install APT packages run `apt-get update` once. Non-root Linux runs prefix package commands with `sudo`.

## CLI reference and examples

Running the installer without `--apply` stays read-only.
Preview mode probes local binaries, reads the receipt, and queries GitHub release metadata.
Adding `--apply` prints the plan and prompts on an interactive TTY for exact `yes` input.
When a Vulkan alternative appears, the prompt also accepts `vulkan`.
Any other input or non-interactive stdin cancels the run with exit code 1.

### CLI flags

| Flag | Choices / Argument | Default | Purpose |
| --- | --- | --- | --- |
| `helpers` | Any of the 14 catalog names | *(none)* | Helpers to detect, install, update, or prune. |
| `--apply` | Boolean flag | Off | Prompt on a TTY and execute the displayed plan. |
| `--receipt` | `PATH` | `~/.config/glassbox/helpers.json` | Receipt file for saved helper paths and metadata. |
| `--tessdata-dir` | `PATH` | `<receipt-dir>/tessdata` | Destination directory for downloaded Tesseract language packs. |
| `--tess-lang` | `CODE` (repeatable) | *(none)* | Download a `tessdata_fast` pack; automatically adds `eng`. |
| `--tess-sha256` | `CODE=HEX` (repeatable) | *(none)* | Expected SHA-256 hex digest for each downloaded language pack. |
| `--run` | `COMMAND [ARGS...]` | *(none)* | Launch a command with owned helper paths and `TESSDATA_PREFIX`. |
| `--update` | Boolean flag | Off | Preview or apply updates for requested or recorded helpers. |
| `--prune` | Boolean flag | Off | Preview or remove older owned versions and leftover staging directories. |
| `--source` | `native`, `github` | Catalog matrix | Override the default install source for requested helpers. |
| `--tools-dir` | `PATH` | OS default | Root directory for managed `github` and `build` tools. |
| `--alpaca-backend` | `auto`, `cpu`, `vulkan`, `cuda`, `metal` | `auto` | Compute backend for building or installing `alpacacpp`. |
| `--alpaca-source` | `build`, `prebuilt` | `build` | Override `alpacacpp` source (`prebuilt` is gated until release assets exist). |
| `--alpaca-flavor` | `upstream`, `bonsai` | `upstream` | Select Alpaca.cpp engine flavor (`upstream` for `ggml-org/llama.cpp`, `bonsai` for PrismML `PQ2_0`/`PTQ1_0`). |

Catalog helper names: `libreoffice`, `ffmpeg`, `imagemagick`, `chromium`, `qpdf`, `poppler`, `typst`, `duckdb`, `pandoc`, `exiftool`, `7zz`, `yt-dlp`, `tree-sitter`, `alpacacpp`.

### Common examples

Preview core Glassbox helpers and OCR language packs:

```sh
python3 extensionalities/scripts/install-helpers.py libreoffice imagemagick ffmpeg --tess-lang ara --tess-lang chi_sim
```

Apply an install with verified language digests:

```sh
python3 extensionalities/scripts/install-helpers.py libreoffice --tess-lang ara --tess-sha256 eng=<sha256> --tess-sha256 ara=<sha256> --apply
```

Install managed companion tools:

```sh
python3 extensionalities/scripts/install-helpers.py typst duckdb yt-dlp --apply
```

Preview `alpacacpp` with explicit backend or flavor overrides:

```sh
python3 extensionalities/scripts/install-helpers.py alpacacpp --alpaca-backend vulkan
python3 extensionalities/scripts/install-helpers.py alpacacpp --alpaca-flavor bonsai
```

Launch Glassbox or LiteParse using the saved environment:

```sh
python3 extensionalities/scripts/install-helpers.py --run glassbox parse document.docx --no-ocr
python3 extensionalities/scripts/install-helpers.py --run lit parse document.docx --no-ocr
python3 extensionalities/scripts/install-helpers.py --run glassbox parse scan.pdf --ocr-language ara
```

Place `--receipt` or `--tools-dir` before `--run` when using custom locations.
Use an absolute path for `glassbox` or `lit` if the binary sits outside your `PATH`.

### Update rules (`--update`)

Pass `--update` with helper names to update specific tools, or pass bare `--update` to check all recorded helpers.
Update behavior depends on the ownership recorded in the receipt:

| Receipt `source` | `--update` behavior |
| --- | --- |
| `github` | Previews `installed -> latest` and performs a verified staged swap. |
| `build` | Previews `installed -> latest` and rebuilds with the recorded backend and flavor unless `--alpaca-backend` or `--alpaca-flavor` overrides them. |
| `native` | Previews the package manager upgrade command with no version claim. |
| `detected` | Prints `Externally managed — skipped` and leaves reused host tools untouched. |

### Prune rules (`--prune`)

Run `--prune` to list removable managed directories under `--tools-dir`.
The installer retains the active version plus one previous version for each owned helper.
It lists older owned version directories and leftover `.staging-*` directories.
Add `--apply` and type `yes` on a TTY to delete listed directories.
Pruning never touches `detected` or `native` tools.
You cannot combine `--prune` with install, update, or tessdata flags.

```sh
python3 extensionalities/scripts/install-helpers.py --prune
python3 extensionalities/scripts/install-helpers.py --prune --apply
```

## `alpacacpp` builds, flavors, and GPU backends

On all supported platforms (Linux, macOS, and Windows), `alpacacpp` builds from [sumergoconicio/alpacacpp](https://github.com/sumergoconicio/alpacacpp).
The installer prefers the latest stable GitHub release (`releases/latest`) when present.
When no release is published yet, it resolves `origin/main` via the GitHub commits API (`main-<12-hex>`) and verifies the exact 40-character commit SHA before checkout.
Builds configure `extensionalities/CMakeLists.txt` with `-DALPACA_FLAVOR=<flavor>`, `-DLLAMA_BUILD_COMMON=ON`, `-DLLAMA_BUILD_TOOLS=ON`, `-DLLAMA_BUILD_SERVER=ON`, and relocatable RPATH (`$ORIGIN` on Linux, `@loader_path` on macOS).
Each build compiles five targets in parallel (`-j` set to CPU count): `llama-cli`, `llama-server`, `llama-mtmd-cli`, `alpaca-clairic-head`, and `alpaca-clairic-live`.

- **`upstream` flavor (default)**: Builds the primary `ggml-org/llama.cpp` backbone with a shallow clone (`--depth 1`).
- **`bonsai` flavor (`--alpaca-flavor bonsai`)**: Builds the `PrismML-Eng/llama.cpp` overlay (`PQ2_0` / `PTQ1_0` kernels). This flavor uses a full Git clone (so `extensionalities/scripts/bonsai_sync.py` can materialize `ggml_merge_base`) and requires Python 3 during CMake configure.

Prebuilt mode (`--alpaca-source prebuilt`) is gated with manual guidance until `sumergoconicio/alpacacpp` publishes GitHub release assets.

### Backend auto-detection

When `--alpaca-backend` is `auto`, the installer selects the first matching backend:

- **macOS `arm64`**: `metal`.
- **macOS `x64`**: `cpu`.
- **Linux and Windows**: `cuda` when `nvidia-smi` reports a driver, then `vulkan` when the Vulkan loader exists, then `cpu`.

### Missing CUDA toolkit and Vulkan alternative

When the plan selects CUDA, the installer probes `nvcc` on `PATH`, `/usr/local/cuda/bin/nvcc`, `/opt/cuda/bin/nvcc`, `CUDA_HOME`, and `CUDA_PATH`.
If `nvcc` is missing on Linux, behavior depends on the package manager:

- **APT (Debian / Ubuntu)**: Adds `nvidia-cuda-toolkit` (multi-GB download). Debian requires the `non-free` APT component.
- **Pacman (Arch)**: Adds `cuda` (multi-GB download, installs `/opt/cuda/bin/nvcc`).
- **DNF (Fedora)**: Prints manual guidance. The installer never adds NVIDIA's external DNF repository.

Whenever a CUDA build needs a missing toolkit, the preview also displays a complete Vulkan alternative.
During `--apply`, type `yes` for the CUDA plan or `vulkan` for the Vulkan alternative.
Scripted runs can select Vulkan directly with `--alpaca-backend vulkan`.

### Smoke test

After building `alpacacpp`, the installer runs `llama-cli --version`.
For GPU backends (`cuda`, `vulkan`, `metal`), it also runs `llama-cli --list-devices`.
At least one matching GPU device must appear.
Zero matching devices aborts activation with a diagnostic message and no unpreviewed fallback.

## Managed layout, receipts, and trust boundary

### Managed tool layout

Managed `github` and `build` tools live in versioned directories:

- **Linux and macOS**: `~/.local/share/glassbox/tools/<helper>/<version>/`
- **Windows**: `%LOCALAPPDATA%\glassbox\tools\<helper>\<version>\`

New installs stage inside `<helper>/.staging-<random>/`, verify binaries, and rename into `<version>/`.
Activation occurs only when the receipt updates atomically.
Any failure leaves the active version and receipt unchanged.

### Receipt v2 and `--run` `PATH` rules

The receipt lives at `~/.config/glassbox/helpers.json` on all operating systems.
Schema v2 adds `schema: 2` and a `helpers` map while keeping v1 keys (`libreoffice`, `tessdata`, `tessdata_revision`).
Existing v1 receipts remain valid.

When you run `--run`, the launcher prepends only owned `github` and `build` directories plus LibreOffice.
It preserves catalog order, removes duplicates, and skips directories already on `PATH`.
It never prepends `detected` or `native` directories, so system paths never shadow active virtualenvs.
It also sets `TESSDATA_PREFIX` when the receipt records a `tessdata` directory.
Outside `--run`, the installer prints a `PATH` hint after managed installs and never edits shell startup files.

### Trust boundary and archive safety

Downloads from GitHub releases use HTTPS transport only and require the `sha256` `digest` field from the GitHub API.
Missing or malformed digests fail closed before download.
This check verifies integrity served by GitHub, not cryptographic signatures from the publisher.
Unauthenticated calls to the GitHub API share a limit of 60 requests per hour per IP address.

The installer extracts tar archives with Python's `tarfile` `filter="data"`.
This filter keeps relative in-bundle symlinks for shared libraries and rejects escaping links.
ZIP extraction rejects symlink entries, absolute paths, and `..` path traversal.
Tar extraction requires Python `3.10.12+`, `3.11.4+`, or `3.12+`.
The installer checks this Python floor only for helpers that extract tar archives.

## Verification status

Read-only queries verified package IDs across APT, DNF, Pacman, Homebrew, and WinGet on `2026-11-30` and `2026-12-01`.
Live installer checks ran on `2026-12-01` with isolated receipts and tool directories.

| Platform / Scope | Status | Evidence summary |
| --- | --- | --- |
| Ubuntu 24.04 `aarch64` host (`glytchbot-1`, NVIDIA CUDA 13.0) | **Verified live** (`2026-12-02`) | Full catalog previews reused existing Chrome and host tools as `detected`. Live `--apply`, `--run`, `--prune`, and reuse passed for `yt-dlp`, `duckdb`, `typst`, and `tree-sitter`. `--update` passed for `typst` and `tree-sitter`, and `alpacacpp` CUDA (`upstream` and `bonsai`) and Vulkan previews passed. |
| macOS 26.7.2 Apple Silicon `arm64` host (`psychedervish`, Homebrew) | **Verified live** (`2026-12-01`) | Full catalog previews detected Chrome, Homebrew tools, and existing `llama-cli`. Live `--source github --apply`, `--run`, `--update`, `--prune`, and reuse passed for `yt-dlp`, `duckdb`, `typst`, and `tree-sitter`, plus Metal source-build preview. |
| Debian 13 `trixie` (`debian:stable`, `aarch64` container) | **Verified live** (`2026-12-01`) | The refreshed 14-helper preview selected GitHub `tree-sitter`, glibc `yt-dlp` and `duckdb`, and static musl `typst`. Live native `--apply` and schema v2 receipts passed for `qpdf`, `poppler`, `pandoc`, `exiftool`, and `7zz`. |
| Fedora 45 (`fedora:latest`, `aarch64` container) | **Verified live** (`2026-12-01`) | The refreshed 14-helper preview planned `tree-sitter-cli` and selected glibc `yt-dlp` and `duckdb` plus static musl `typst`. It also added missing `which`, noted `ffmpeg-free`, and planned `pandoc-cli`. Live native `--apply` passed for `qpdf`, `poppler`, `pandoc-cli`, `exiftool`, and `7zz`. |
| Ubuntu 24.04 (`ubuntu:24.04`, `aarch64` container) | **Verified live** (`2026-12-01`) | The Ubuntu `chromium` manual snap gate passed preview and `--apply` exit checks. Native APT previews passed for `qpdf`, `poppler`, `pandoc`, `exiftool`, and `7zz`. |
| Arch Linux (`archlinux:latest` container) | **Waived** (metadata verified) | `archlinux:latest` lacks an `arm64` manifest on the `aarch64` host. The operator waived the container run. The official Arch Linux Package JSON API verified all Arch package IDs. |
| Windows (`winget`) | **UNTESTED** (live) | Offline unit tests cover Windows installs; live installs remain untested. Manifest checks in `winget-pkgs` verified all WinGet package IDs. |
| End-to-end `alpacacpp` source builds (including `bonsai` flavor) | **UNTESTED** (live `--apply`) | Live previews on `glytchbot-1` (`2026-12-02`) verified `sumergoconicio/alpacacpp` `main` commit resolution (`main-4d5b0ec6c8a8`), `upstream` and `bonsai` CMake plans, and gated `prebuilt` guidance. Offline unit tests cover full source builds, `bonsai` full-clone checks, and prebuilts. |

## Copyable prompt for an installation agent

> Set up optional Glassbox dependencies on this computer.
> First ask which workflows, helper tiers, and OCR languages I need.
> Use the three tiers from `extensionalities/DEPENDENCIES.md`.
> Tier 1 (Invoked by Glassbox): `libreoffice`, `ffmpeg`, `imagemagick`, and Tesseract language packs.
> Tier 2 (Document & PDF companions): `chromium`, `qpdf`, and `poppler`.
> Tier 3 (Companion & local-engine tools): `typst`, `duckdb`, `pandoc`, `exiftool`, `7zz`, `yt-dlp`, `tree-sitter`, and `alpacacpp`.
> Detect the OS, architecture, package manager, and any working requested helpers.
> Reuse working host tools and keep them recorded as `detected`.
>
> Run `python3 extensionalities/scripts/install-helpers.py` without `--apply` first to preview the exact plan.
> Pass setup flags only as needed: `--receipt`, `--tessdata-dir`, `--tess-lang`, `--tess-sha256`, `--source {native,github}`, and `--tools-dir`.
> Use `--alpaca-backend {auto,cpu,vulkan,cuda,metal}`, `--alpaca-flavor {upstream,bonsai}`, `--alpaca-source {build,prebuilt}`, `--update`, `--prune`, and `--run` as needed.
> Show me all previewed commands, release URLs, SHA-256 digests, build flags, any Vulkan alternative, target directories, and the receipt path.
> Wait for my explicit approval before installing packages, downloading data, building `alpacacpp`, or pruning directories.
>
> Skip Docker, Gotenberg, external package repositories, and persistent shell startup edits.
> For Tesseract, download only approved language packs plus the English baseline from the pinned `tessdata_fast` revision.
> Verify each downloaded language pack with `--tess-sha256`.
> When a CUDA toolkit is missing for `alpacacpp`, show both the CUDA plan and the Vulkan alternative.
> Ask whether I want to answer `yes` or `vulkan`.
>
> After approval, run `--apply` and verify each installed helper.
> Confirm LibreOffice with `--headless --version`, managed tools via `--run`, and `alpacacpp` via `--version` and `--list-devices` for GPU backends.
> Smoke-test `glassbox parse` and `lit parse` through `--run` when local CLIs and fixtures exist.
> Run read-only `--update` or `--prune` previews only if I ask for maintenance.
> Report installed and reused helpers, versions, saved paths, exact `--run` syntax, and any checks that could not run.
