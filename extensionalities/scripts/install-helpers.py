#!/usr/bin/env python3
"""Preview and optionally install selected Glassbox helper dependencies."""

import argparse
import contextlib
import ctypes.util
from dataclasses import dataclass, replace
import errno
try:
    import fcntl
except ImportError:
    fcntl = None
import fnmatch
import gzip
import hashlib
import hmac
import http.client
import json
import lzma
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
from urllib.parse import urlparse
import urllib.request
import zipfile
import zlib


TESSDATA_REVISION = "87416418657359cb625c412a48b6e1d6d41c29bd"
TESSDATA_BASE = f"https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/{TESSDATA_REVISION}"
MAX_PACK_BYTES = 64 * 1024 * 1024
DEFAULT_ASSET_MAX_BYTES = 512 * 1024 * 1024
ALPACACPP_ASSET_MAX_BYTES = 2 * 1024 * 1024 * 1024
LLAMACPP_ASSET_MAX_BYTES = ALPACACPP_ASSET_MAX_BYTES
MAX_ARCHIVE_MEMBERS = 10_000
_TAR_STREAM_SLACK_BYTES = 64 * 1024 * 1024
GITHUB_API_MAX_BYTES = 8 * 1024 * 1024
GITHUB_API_BASE = "https://api.github.com"
DOWNLOAD_CHUNK_BYTES = 64 * 1024
PROBE_TIMEOUT_SECONDS = 30
_WINDOWS_RESERVED_NAMES = frozenset({
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})
TESSDATA_SHA256: dict[str, str] = {}
LANG_CODE_RE = re.compile(r"[a-z]{3}(?:_[A-Za-z]+)*")
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_GITHUB_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_GITHUB_DIGEST_RE = re.compile(r"^sha256:([0-9a-fA-F]{64})$")
_OS_NORMALIZATION: dict[str, str] = {
    "linux": "linux",
    "darwin": "darwin",
    "windows": "windows",
}
_ARCH_NORMALIZATION: dict[str, str] = {
    "x86_64": "x86_64",
    "amd64": "x86_64",
    "x64": "x86_64",
    "aarch64": "aarch64",
    "arm64": "aarch64",
}
_TAR_SUFFIX_TYPES: tuple[tuple[str, str], ...] = (
    (".tar.gz", "tar.gz"),
    (".tgz", "tar.gz"),
    (".tar.xz", "tar.xz"),
    (".txz", "tar.xz"),
)
SUPPORTED_MANAGERS: tuple[str, ...] = ("apt-get", "dnf", "pacman", "brew", "winget")
_LINUX_MANAGERS: tuple[str, ...] = ("apt-get", "dnf", "pacman")
_DISTRO_FAMILY_TOKENS: dict[str, str] = {
    "debian": "debian",
    "ubuntu": "debian",
    "fedora": "fedora",
    "rhel": "fedora",
    "centos": "fedora",
    "arch": "arch",
}
_DISTRO_PREFERRED_MANAGER: dict[str, str] = {
    "debian": "apt-get",
    "fedora": "dnf",
    "arch": "pacman",
}
_OS_PATH_ENV_VARS: tuple[str, ...] = ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")
_ENV_PLACEHOLDER_RE = re.compile(r"\{([^{}]+)\}")
_WIN_VERSION_DIR_RE = re.compile(r"^\d+(?:\.\d+){1,3}$")
_VALUE_FLAGS = frozenset({
    "--receipt",
    "--tessdata-dir",
    "--tess-lang",
    "--tess-sha256",
    "--tools-dir",
    "--alpaca-backend",
    "--alpaca-source",
    "--alpaca-flavor",
    "--llama-backend",
    "--source",
    "--llama-source",
})
RECEIPT_SCHEMA_VERSION = 2
VALID_RECEIPT_SOURCES = frozenset({"detected", "native", "github", "build"})
OWNED_RECEIPT_SOURCES = frozenset({"github", "build"})
ALPACACPP_REPO = "sumergoconicio/alpacacpp"
ALPACACPP_GIT_URL = "https://github.com/sumergoconicio/alpacacpp.git"
ALPACACPP_DEFAULT_BRANCH = "main"
ALPACACPP_TARGETS: tuple[str, ...] = (
    "llama-cli",
    "llama-server",
    "llama-mtmd-cli",
    "alpaca-clairic-head",
    "alpaca-clairic-live",
)
HELPER_ALIASES: dict[str, str] = {"llamacpp": "alpacacpp"}
LLAMACPP_REPO = ALPACACPP_REPO
LLAMACPP_GIT_URL = ALPACACPP_GIT_URL
LLAMACPP_TARGETS = ALPACACPP_TARGETS
_VALID_ALPACA_FLAVORS = frozenset({"upstream", "bonsai"})
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_LLAMA_BUILD_TAG_RE = re.compile(r"^b[0-9]+$")
_LLAMA_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
_NVIDIA_CUDA_RE = re.compile(r"CUDA\s+Version:\s*(\d+)\.(\d+)", re.IGNORECASE)
_LINUX_VULKAN_LIB_DIRS: tuple[str, ...] = (
    "/usr/lib",
    "/usr/lib64",
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib/aarch64-linux-gnu",
    "/lib",
    "/lib64",
    "/lib/x86_64-linux-gnu",
    "/lib/aarch64-linux-gnu",
)
_LINUX_VULKAN_HEADERS: tuple[str, ...] = (
    "/usr/include/vulkan/vulkan.h",
    "/usr/local/include/vulkan/vulkan.h",
)
_LLAMA_BACKEND_DEVICE_RES: dict[str, re.Pattern[str]] = {
    "cuda": re.compile(r"^\s*CUDA\d+\s*:", re.IGNORECASE),
    "vulkan": re.compile(r"^\s*Vulkan\d+\s*:", re.IGNORECASE),
    "metal": re.compile(r"^\s*(?:MTL\d+|Metal\d*)\s*:", re.IGNORECASE),
}
_VALID_LLAMA_BACKENDS = frozenset({"auto", "cpu", "vulkan", "cuda", "metal"})


@dataclass(frozen=True)
class Host:
    """Resolved host OS, architecture, Linux distro family, and package manager."""

    system: str
    machine: str
    distro_family: str | None
    manager: str | None
    is_root: bool
    manager_path: str | None = None
    distro_id: str | None = None
    libc: str | None = None


@dataclass(frozen=True)
class NativePackage:
    """Native package specification for one package manager."""

    packages: tuple[str, ...]
    cask: bool = False
    note: str | None = None


@dataclass(frozen=True)
class GithubSpec:
    """GitHub release asset matching and archive extraction metadata."""

    repo: str
    asset_patterns: dict[str, str | tuple[str, ...]]
    binaries: tuple[str, ...]
    archive_type: str


@dataclass(frozen=True)
class DownloadOptions:
    """Bounds, HTTP opener, and display label for verified HTTPS downloads."""

    limit: int = DEFAULT_ASSET_MAX_BYTES
    opener: object | None = None
    label: str | None = None


@dataclass(frozen=True)
class ExtractOptions:
    """Archive type override and extracted byte ceiling for ``extract_archive``."""

    archive_type: str | None = None
    max_bytes: int = DEFAULT_ASSET_MAX_BYTES


@dataclass(frozen=True)
class ReleaseAsset:
    """Metadata and optional SHA-256 digest for one GitHub release asset."""

    name: str
    url: str
    sha256: str | None
    size: int | None = None


@dataclass(frozen=True)
class Release:
    """Resolved stable GitHub release tag and its downloadable assets."""

    repo: str
    tag: str
    assets: tuple[ReleaseAsset, ...]


@dataclass(frozen=True)
class StageRequest:
    """Target managed tools directory, helper name, and version for staging."""

    tools_dir: Path
    helper: str
    version: str


@dataclass(frozen=True)
class _StreamRequest:
    """Validated HTTPS download request parameters for streaming helpers."""

    url: str
    limit: int
    opener: object | None
    label: str


@dataclass(frozen=True)
class Helper:
    """Declarative catalog entry for detecting and installing one helper."""

    name: str
    tier: str
    probes: tuple[str, ...]
    os_paths: dict[str, tuple[str, ...]]
    version_argv: tuple[str, ...]
    marker: str | None
    native: dict[str, NativePackage | None]
    default_source: dict[str, str]
    github: GithubSpec | None = None
    prerequisites: tuple[str, ...] = ()
    windows_probes: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Detected:
    """Verified local helper executable path and reported version string."""

    path: str
    version: str | None


@dataclass(frozen=True)
class PlannedDownload:
    """Planned verified GitHub release asset download and managed destination."""

    repo: str
    tag: str
    asset: ReleaseAsset
    tools_dir: Path
    archive_type: str = "auto"


@dataclass(frozen=True)
class PruneTarget:
    """One removable managed directory identified by ``plan_prune``."""

    helper: str
    path: Path
    reason: str


@dataclass(frozen=True)
class LlamaProbe:
    """Side-effect-free host probe results for llama.cpp backend and toolchain planning."""

    cuda_driver: tuple[int, ...] | None = None
    nvcc_path: str | None = None
    vulkan_loader: bool = False
    glslc_path: str | None = None
    vulkan_headers: bool = False
    compiler_path: str | None = None
    cmake_path: str | None = None
    git_path: str | None = None
    vulkan_dev_lib: bool = False


@dataclass(frozen=True)
class LlamaBuildPlan:
    """Planned local CMake source build of a verified Alpaca.cpp release tag or branch commit."""

    tag: str
    commit: str
    backend: str
    cmake_flags: tuple[str, ...]
    targets: tuple[str, ...]
    tools_dir: Path
    nvcc_dir: str | None = None
    ref: str | None = None
    flavor: str = "upstream"


@dataclass(frozen=True)
class LlamaPrebuiltPlan:
    """Planned prebuilt Alpaca.cpp release download resolved from stable nightly-tag.txt."""

    tag: str
    commit: str
    build_tag: str
    backend: str
    assets: tuple[ReleaseAsset, ...]
    tools_dir: Path


AlpacaProbe = LlamaProbe
AlpacaBuildPlan = LlamaBuildPlan
AlpacaPrebuiltPlan = LlamaPrebuiltPlan


@dataclass(frozen=True)
class _LlamaAssetQuery:
    """Normalized query inputs for matching prebuilt Alpaca.cpp release assets."""

    host: Host
    build_tag: str
    backend: str
    cuda_driver: tuple[int, ...] | None = None


@dataclass(frozen=True)
class _LlamaBuildSpec:
    """Bundled parameters for constructing an Alpaca.cpp source-build ``Step``."""

    tag: str
    commit: str
    backend: str
    probe: LlamaProbe
    tools_dir: Path
    update: bool = False
    installed_tag: str | None = None
    ref: str | None = None
    flavor: str = "upstream"


@dataclass(frozen=True)
class PlanOptions:
    """User-supplied planning options passed to ``plan_helper``."""

    update: bool = False
    source: str | None = None
    tools_dir: Path | None = None
    alpaca_backend: str = "auto"
    alpaca_source: str | None = None
    alpaca_flavor: str = "upstream"
    receipt: dict | None = None
    opener: object | None = None
    alpaca_backend_explicit: bool = False
    alpaca_flavor_explicit: bool = False
    llama_backend: str | None = None
    llama_source: str | None = None
    llama_backend_explicit: bool = False


@dataclass(frozen=True)
class Step:
    """Planned setup step for one helper."""

    helper: str
    action: str
    commands: tuple[tuple[str, ...], ...] = ()
    source: str | None = None
    downloads: tuple = ()
    build: object | None = None
    alternative: object | None = None
    notes: tuple[str, ...] = ()
    status: str = ""


PREREQUISITE_PACKAGES: dict[str, dict[str, NativePackage]] = {
    "which": {
        "apt-get": NativePackage(("debianutils",)),
        "dnf": NativePackage(("which",)),
        "pacman": NativePackage(("which",)),
    },
}


CATALOG: dict[str, Helper] = {
    "libreoffice": Helper(
        name="libreoffice",
        tier="glassbox",
        probes=("libreoffice", "soffice"),
        os_paths={
            "Darwin": ("/Applications/LibreOffice.app/Contents/MacOS/soffice",),
            "Windows": (
                "{ProgramFiles}/LibreOffice/program/soffice.com",
                "{ProgramFiles(x86)}/LibreOffice/program/soffice.com",
            ),
        },
        version_argv=("--headless", "--version"),
        marker=None,
        native={
            "apt-get": NativePackage(("libreoffice",)),
            "dnf": NativePackage(("libreoffice",)),
            "pacman": NativePackage(("libreoffice-still",)),
            "brew": NativePackage(("libreoffice",), cask=True),
            "winget": NativePackage(("TheDocumentFoundation.LibreOffice",)),
        },
        default_source={manager: "native" for manager in SUPPORTED_MANAGERS},
        prerequisites=("which",),
    ),
    "ffmpeg": Helper(
        name="ffmpeg",
        tier="glassbox",
        probes=("ffmpeg",),
        os_paths={},
        version_argv=("-version",),
        marker=None,
        native={
            "apt-get": NativePackage(("ffmpeg",)),
            "dnf": NativePackage(
                ("ffmpeg-free",),
                note="Fedora ships ffmpeg-free, which omits some patented codecs.",
            ),
            "pacman": NativePackage(("ffmpeg",)),
            "brew": NativePackage(("ffmpeg",)),
            "winget": NativePackage(("Gyan.FFmpeg",)),
        },
        default_source={manager: "native" for manager in SUPPORTED_MANAGERS},
    ),
    "imagemagick": Helper(
        name="imagemagick",
        tier="glassbox",
        probes=("magick", "convert"),
        windows_probes=("magick",),
        os_paths={},
        version_argv=("-version",),
        marker="ImageMagick",
        native={
            "apt-get": NativePackage(("imagemagick",)),
            "dnf": NativePackage(("ImageMagick",)),
            "pacman": NativePackage(("imagemagick",)),
            "brew": NativePackage(("imagemagick",)),
            "winget": NativePackage(("ImageMagick.ImageMagick",)),
        },
        default_source={manager: "native" for manager in SUPPORTED_MANAGERS},
    ),
    "chromium": Helper(
        name="chromium",
        tier="pdf-companion",
        probes=("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"),
        os_paths={
            "Darwin": (
                "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                "/Applications/Chromium.app/Contents/MacOS/Chromium",
            ),
            "Windows": (
                "{ProgramFiles}/Google/Chrome/Application/chrome.exe",
                "{ProgramFiles(x86)}/Google/Chrome/Application/chrome.exe",
                "{LOCALAPPDATA}/Google/Chrome/Application/chrome.exe",
            ),
        },
        version_argv=("--version",),
        marker=None,
        native={
            "apt-get": NativePackage(("chromium",)),
            "dnf": NativePackage(("chromium",)),
            "pacman": NativePackage(("chromium",)),
            "brew": NativePackage(("google-chrome",), cask=True),
            "winget": NativePackage(("Google.Chrome",)),
        },
        default_source={manager: "native" for manager in SUPPORTED_MANAGERS},
    ),
    "qpdf": Helper(
        name="qpdf",
        tier="pdf-companion",
        probes=("qpdf",),
        os_paths={},
        version_argv=("--version",),
        marker=None,
        native={
            "apt-get": NativePackage(("qpdf",)),
            "dnf": NativePackage(("qpdf",)),
            "pacman": NativePackage(("qpdf",)),
            "brew": NativePackage(("qpdf",)),
            "winget": NativePackage(("QPDF.QPDF",)),
        },
        default_source={manager: "native" for manager in SUPPORTED_MANAGERS},
    ),
    "poppler": Helper(
        name="poppler",
        tier="pdf-companion",
        probes=("pdftoppm", "pdfinfo"),
        os_paths={},
        version_argv=("-v",),
        marker=None,
        native={
            "apt-get": NativePackage(("poppler-utils",)),
            "dnf": NativePackage(("poppler-utils",)),
            "pacman": NativePackage(("poppler",)),
            "brew": NativePackage(("poppler",)),
            "winget": NativePackage(
                ("oschwartz10612.Poppler",),
                note="Community WinGet build (oschwartz10612.Poppler); requires explicit --source native.",
            ),
        },
        default_source={
            "apt-get": "native",
            "dnf": "native",
            "pacman": "native",
            "brew": "native",
            "winget": "manual",
        },
    ),
    "typst": Helper(
        name="typst",
        tier="companion",
        probes=("typst",),
        os_paths={},
        version_argv=("--version",),
        marker=None,
        native={
            "apt-get": None,
            "dnf": None,
            "pacman": NativePackage(("typst",)),
            "brew": NativePackage(("typst",)),
            "winget": NativePackage(("Typst.Typst",)),
        },
        default_source={
            "apt-get": "github",
            "dnf": "github",
            "pacman": "native",
            "brew": "native",
            "winget": "native",
        },
        github=GithubSpec(
            repo="typst/typst",
            asset_patterns={
                "linux_x86_64": ("typst-x86_64-unknown-linux-musl.tar.xz",),
                "linux_aarch64": (
                    "typst-aarch64-unknown-linux-musl.tar.xz",
                    "typst-aarch64-unknown-linux-gnu.tar.xz",
                ),
                "darwin_aarch64": ("typst-aarch64-apple-darwin.tar.xz",),
                "darwin_x86_64": ("typst-x86_64-apple-darwin.tar.xz",),
                "windows_x86_64": ("typst-x86_64-pc-windows-msvc.zip",),
                "windows_aarch64": (
                    "typst-aarch64-pc-windows-msvc.zip",
                    "typst-x86_64-pc-windows-msvc.zip",
                ),
            },
            binaries=("typst",),
            archive_type="auto",
        ),
    ),
    "duckdb": Helper(
        name="duckdb",
        tier="companion",
        probes=("duckdb",),
        os_paths={},
        version_argv=("--version",),
        marker=None,
        native={
            "apt-get": None,
            "dnf": None,
            "pacman": NativePackage(("duckdb",)),
            "brew": NativePackage(("duckdb",)),
            "winget": NativePackage(("DuckDB.cli",)),
        },
        default_source={
            "apt-get": "github",
            "dnf": "github",
            "pacman": "native",
            "brew": "native",
            "winget": "native",
        },
        github=GithubSpec(
            repo="duckdb/duckdb",
            asset_patterns={
                "linux_x86_64": (
                    "duckdb-cli-linux-amd64.tar.gz",
                    "duckdb_cli-linux-amd64.tar.gz",
                    "duckdb-cli-linux-amd64.zip",
                    "duckdb_cli-linux-amd64.zip",
                    "duckdb-cli-linux-amd64-musl.tar.gz",
                    "duckdb_cli-linux-amd64-musl.tar.gz",
                    "duckdb-cli-linux-x86_64-musl.tar.gz",
                ),
                "linux_musl_x86_64": (
                    "duckdb-cli-linux-amd64-musl.tar.gz",
                    "duckdb_cli-linux-amd64-musl.tar.gz",
                    "duckdb-cli-linux-x86_64-musl.tar.gz",
                    "duckdb-cli-linux-amd64.tar.gz",
                    "duckdb_cli-linux-amd64.tar.gz",
                    "duckdb-cli-linux-amd64.zip",
                    "duckdb_cli-linux-amd64.zip",
                ),
                "linux_aarch64": (
                    "duckdb-cli-linux-arm64.tar.gz",
                    "duckdb_cli-linux-arm64.tar.gz",
                    "duckdb-cli-linux-aarch64.tar.gz",
                    "duckdb-cli-linux-arm64.zip",
                    "duckdb_cli-linux-arm64.zip",
                    "duckdb-cli-linux-arm64-musl.tar.gz",
                    "duckdb_cli-linux-arm64-musl.tar.gz",
                    "duckdb-cli-linux-aarch64-musl.tar.gz",
                ),
                "linux_musl_aarch64": (
                    "duckdb-cli-linux-arm64-musl.tar.gz",
                    "duckdb_cli-linux-arm64-musl.tar.gz",
                    "duckdb-cli-linux-aarch64-musl.tar.gz",
                    "duckdb-cli-linux-arm64.tar.gz",
                    "duckdb_cli-linux-arm64.tar.gz",
                    "duckdb-cli-linux-aarch64.tar.gz",
                    "duckdb-cli-linux-arm64.zip",
                    "duckdb_cli-linux-arm64.zip",
                ),
                "darwin_aarch64": (
                    "duckdb-cli-osx-universal.tar.gz",
                    "duckdb_cli-osx-universal.tar.gz",
                    "duckdb-cli-osx-universal.zip",
                    "duckdb_cli-osx-universal.zip",
                    "duckdb-cli-darwin-arm64.tar.gz",
                    "duckdb-cli-darwin-aarch64.tar.gz",
                    "duckdb-cli-darwin-arm64.zip",
                    "duckdb-cli-darwin-aarch64.zip",
                ),
                "darwin_x86_64": (
                    "duckdb-cli-osx-universal.tar.gz",
                    "duckdb_cli-osx-universal.tar.gz",
                    "duckdb-cli-osx-universal.zip",
                    "duckdb_cli-osx-universal.zip",
                    "duckdb-cli-darwin-amd64.tar.gz",
                    "duckdb-cli-darwin-x86_64.tar.gz",
                    "duckdb-cli-darwin-amd64.zip",
                    "duckdb-cli-darwin-x86_64.zip",
                ),
                "windows_x86_64": (
                    "duckdb-cli-windows-amd64.zip",
                    "duckdb_cli-windows-amd64.zip",
                ),
                "windows_aarch64": (
                    "duckdb-cli-windows-arm64.zip",
                    "duckdb_cli-windows-arm64.zip",
                    "duckdb-cli-windows-amd64.zip",
                    "duckdb_cli-windows-amd64.zip",
                ),
            },
            binaries=("duckdb",),
            archive_type="auto",
        ),
    ),
    "pandoc": Helper(
        name="pandoc",
        tier="companion",
        probes=("pandoc",),
        os_paths={},
        version_argv=("--version",),
        marker=None,
        native={
            "apt-get": NativePackage(("pandoc",)),
            "dnf": NativePackage(("pandoc-cli",)),
            "pacman": NativePackage(("pandoc-cli",)),
            "brew": NativePackage(("pandoc",)),
            "winget": NativePackage(("JohnMacFarlane.Pandoc",)),
        },
        default_source={manager: "native" for manager in SUPPORTED_MANAGERS},
    ),
    "exiftool": Helper(
        name="exiftool",
        tier="companion",
        probes=("exiftool",),
        os_paths={
            "Linux": ("/usr/bin/vendor_perl/exiftool",),
        },
        version_argv=("-ver",),
        marker=None,
        native={
            "apt-get": NativePackage(("libimage-exiftool-perl",)),
            "dnf": NativePackage(("perl-Image-ExifTool",)),
            "pacman": NativePackage(("perl-image-exiftool",)),
            "brew": NativePackage(("exiftool",)),
            "winget": NativePackage(("OliverBetz.ExifTool",)),
        },
        default_source={manager: "native" for manager in SUPPORTED_MANAGERS},
    ),
    "7zz": Helper(
        name="7zz",
        tier="companion",
        probes=("7zz", "7z"),
        os_paths={
            "Windows": (
                "{ProgramFiles}/7-Zip/7z.exe",
                "{ProgramFiles(x86)}/7-Zip/7z.exe",
            ),
        },
        version_argv=("--help",),
        marker="7-Zip",
        native={
            "apt-get": NativePackage(("7zip",)),
            "dnf": NativePackage(("7zip",)),
            "pacman": NativePackage(("7zip",)),
            "brew": NativePackage(("sevenzip",)),
            "winget": NativePackage(("7zip.7zip",)),
        },
        default_source={manager: "native" for manager in SUPPORTED_MANAGERS},
    ),
    "yt-dlp": Helper(
        name="yt-dlp",
        tier="companion",
        probes=("yt-dlp",),
        os_paths={},
        version_argv=("--version",),
        marker=None,
        native={
            "apt-get": None,
            "dnf": None,
            "pacman": NativePackage(("yt-dlp",)),
            "brew": NativePackage(("yt-dlp",)),
            "winget": None,
        },
        default_source={
            "apt-get": "github",
            "dnf": "github",
            "pacman": "native",
            "brew": "native",
            "winget": "github",
        },
        github=GithubSpec(
            repo="yt-dlp/yt-dlp",
            asset_patterns={
                "linux_x86_64": ("yt-dlp_linux", "yt-dlp_musllinux"),
                "linux_musl_x86_64": ("yt-dlp_musllinux", "yt-dlp_linux"),
                "linux_aarch64": ("yt-dlp_linux_aarch64", "yt-dlp_musllinux_aarch64"),
                "linux_musl_aarch64": ("yt-dlp_musllinux_aarch64", "yt-dlp_linux_aarch64"),
                "darwin": ("yt-dlp_macos",),
                "windows_x86_64": ("yt-dlp_win.zip", "yt-dlp.exe"),
                "windows_aarch64": (
                    "yt-dlp_win_arm64.zip",
                    "yt-dlp_arm64.exe",
                    "yt-dlp_win.zip",
                ),
            },
            binaries=("yt-dlp",),
            archive_type="auto",
        ),
    ),
    "tree-sitter": Helper(
        name="tree-sitter",
        tier="companion",
        probes=("tree-sitter",),
        os_paths={},
        version_argv=("--version",),
        marker=None,
        native={
            "apt-get": NativePackage(("tree-sitter-cli",)),
            "dnf": NativePackage(("tree-sitter-cli",)),
            "pacman": NativePackage(("tree-sitter-cli",)),
            "brew": NativePackage(("tree-sitter-cli",)),
            "winget": NativePackage(("tree-sitter.tree-sitter-cli",)),
        },
        default_source={
            "apt-get": "github",
            "dnf": "native",
            "pacman": "native",
            "brew": "native",
            "winget": "native",
        },
        github=GithubSpec(
            repo="tree-sitter/tree-sitter",
            asset_patterns={
                "linux_x86_64": ("tree-sitter-cli-linux-x64.zip",),
                "linux_aarch64": ("tree-sitter-cli-linux-arm64.zip",),
                "darwin_aarch64": ("tree-sitter-cli-macos-arm64.zip",),
                "darwin_x86_64": ("tree-sitter-cli-macos-x64.zip",),
                "windows_x86_64": ("tree-sitter-cli-windows-x64.zip",),
                "windows_aarch64": (
                    "tree-sitter-cli-windows-arm64.zip",
                    "tree-sitter-cli-windows-x64.zip",
                ),
            },
            binaries=("tree-sitter",),
            archive_type="auto",
        ),
    ),
    "alpacacpp": Helper(
        name="alpacacpp",
        tier="companion",
        probes=("llama-cli", "llama-server"),
        os_paths={},
        version_argv=("--version",),
        marker=None,
        native={manager: None for manager in SUPPORTED_MANAGERS},
        default_source={
            "apt-get": "build",
            "dnf": "build",
            "pacman": "build",
            "brew": "build",
            "winget": "build",
        },
    ),
}


def canonical_helper_name(helper_name: str) -> str:
    """Resolve compatibility helper aliases (such as ``llamacpp``) to their catalog name."""
    return HELPER_ALIASES.get(helper_name, helper_name)


def _effective_alpaca_backend(opts: PlanOptions) -> tuple[str, bool]:
    """Return ``(backend, is_explicit)`` honoring both ``alpaca_*`` and legacy ``llama_*`` fields."""
    explicit = opts.alpaca_backend_explicit or opts.llama_backend_explicit
    if opts.llama_backend is not None and not opts.alpaca_backend_explicit and opts.alpaca_backend == "auto":
        return opts.llama_backend, explicit
    return opts.alpaca_backend, explicit


def _effective_alpaca_source(opts: PlanOptions) -> str | None:
    """Return the effective Alpaca.cpp source override from ``alpaca_source`` or ``llama_source``."""
    return opts.alpaca_source if opts.alpaca_source is not None else opts.llama_source


def _validate_alpaca_flavor(flavor: str) -> str:
    """Validate an Alpaca.cpp engine flavor (``upstream`` or ``bonsai``)."""
    if flavor not in _VALID_ALPACA_FLAVORS:
        raise ValueError(f"unsupported Alpaca.cpp flavor: {flavor!r}")
    return flavor


def _alpaca_stage_version(tag: str, flavor: str) -> str:
    """Return the managed version directory name for ``tag`` and ``flavor``."""
    return f"{tag}-{flavor}" if flavor != "upstream" else tag


def _parse_os_release_info(text: str) -> tuple[str | None, str | None]:
    """Parse ``/etc/os-release`` text into ``(distro_family, distro_id)``."""
    fields: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        fields[key.strip()] = value
    distro_id = fields.get("ID", "").strip().lower() or None
    tokens: list[str] = [distro_id] if distro_id else []
    tokens.extend(fields.get("ID_LIKE", "").lower().split())
    for token in tokens:
        if family := _DISTRO_FAMILY_TOKENS.get(token):
            return family, distro_id
    return None, distro_id


def _is_ubuntu_apt_host(host: Host) -> bool:
    """Return whether ``host`` is an Ubuntu APT host where ``chromium-browser`` is a snap stub."""
    return host.manager == "apt-get" and host.distro_id == "ubuntu"


def _manager_candidates(system: str, distro_family: str | None) -> tuple[str, ...]:
    """Return supported package manager names in probe order for a host OS."""
    if system == "Linux":
        preferred = _DISTRO_PREFERRED_MANAGER.get(distro_family) if distro_family else None
        if preferred:
            return (preferred, *(name for name in _LINUX_MANAGERS if name != preferred))
        return _LINUX_MANAGERS
    if system == "Darwin":
        return ("brew",)
    if system == "Windows":
        return ("winget",)
    return ()


def _windows_path_dirs() -> list[str]:
    """Return non-empty unquoted directory entries from ``PATH``."""
    raw = os.environ.get("PATH", "")
    if not raw:
        return []
    return [cleaned for item in raw.split(os.pathsep) if (cleaned := item.strip().strip('"'))]


def _is_in_cwd(found: str, cwd: str) -> bool:
    """Return whether executable path ``found`` sits directly inside ``cwd``."""
    if os.name != "nt" and not Path(found).is_absolute():
        win_path = PureWindowsPath(found)
        if win_path.is_absolute() or win_path.drive:
            return False
        if "\\" in found:
            return str(win_path.parent) == "."
    parent = Path(found).parent
    return str(_normalize_for_containment(parent)) == str(_normalize_for_containment(Path(cwd)))


def _search_windows_explicit_path(name: str) -> str | None:
    """Search explicit ``PATH`` directories for ``name`` using ``PATHEXT``, excluding implicit CWD."""
    if not name or os.path.dirname(name) or "\\" in name:
        return None
    raw_pathext = os.environ.get("PATHEXT", "")
    exts = [
        ext if ext.startswith(".") else f".{ext}"
        for part in (raw_pathext or ".COM;.EXE;.BAT;.CMD").split(";")
        if (ext := part.strip())
    ]
    if not exts:
        exts = [".COM", ".EXE", ".BAT", ".CMD"]
    ext_variants = list(dict.fromkeys(v for ext in exts for v in (ext.lower(), ext, ext.upper())))
    candidates = [name] if any(name.lower().endswith(ext.lower()) for ext in exts) else []
    candidates.extend(f"{name}{ext}" for ext in ext_variants)
    for directory in _windows_path_dirs():
        for candidate_name in candidates:
            candidate = os.path.join(directory, candidate_name)
            if os.path.isfile(candidate) and (os.name != "nt" or os.access(candidate, os.X_OK)):
                return os.path.abspath(candidate)
    return None


def _which_no_cwd(name: str, system: str) -> str | None:
    """Locate ``name`` on ``PATH``, discarding Windows implicit current-directory hits."""
    found = shutil.which(name)
    if found is None or (system != "Windows" and sys.platform != "win32"):
        return found
    try:
        cwd = os.getcwd()
    except OSError:
        return found
    if not _is_in_cwd(found, cwd):
        return found
    path_dirs = _windows_path_dirs()
    if "." in path_dirs:
        return found
    cwd_norm = str(_normalize_for_containment(Path(cwd)))
    explicit_dirs = {str(_normalize_for_containment(Path(entry))) for entry in path_dirs if entry != "."}
    if cwd_norm in explicit_dirs:
        return found
    return _search_windows_explicit_path(name)


def _detect_linux_libc(system: str) -> str | None:
    """Detect the active Linux C library (``'glibc'``, ``'musl'``, or ``None``)."""
    if system != "Linux":
        return None
    try:
        lib = platform.libc_ver()[0].lower()
    except OSError:
        lib = ""
    if lib in ("glibc", "musl"):
        return lib
    try:
        if any(Path("/lib").glob("ld-musl-*.so.1")):
            return "musl"
    except OSError:
        return None
    return None


def _build_host(system: str, machine: str, os_release: Path) -> Host:
    """Assemble a ``Host`` record for the given OS, arch, and os-release file."""
    distro_family: str | None = None
    distro_id: str | None = None
    if system == "Linux":
        try:
            text = os_release.read_text(encoding="utf-8", errors="replace")
            distro_family, distro_id = _parse_os_release_info(text)
        except OSError:
            distro_family, distro_id = None, None
    manager: str | None = None
    manager_path: str | None = None
    for candidate in _manager_candidates(system, distro_family):
        if found := _which_no_cwd(candidate, system):
            manager = candidate
            manager_path = found
            break
    is_root = system != "Windows" and hasattr(os, "geteuid") and os.geteuid() == 0
    return Host(
        system=system,
        machine=machine,
        distro_family=distro_family,
        manager=manager,
        is_root=is_root,
        manager_path=manager_path,
        distro_id=distro_id,
        libc=_detect_linux_libc(system),
    )


def resolve_host(os_release: Path = Path("/etc/os-release")) -> Host:
    """Resolve the current host OS, architecture, Linux distro family, and manager.

    Args:
        os_release: Path to the Linux ``os-release`` metadata file.

    Returns:
        A frozen ``Host`` describing the current machine.
    """
    return _build_host(platform.system(), platform.machine(), os_release)


def _host_for_system(system: str) -> Host:
    """Build a ``Host`` record for an explicit OS name (compatibility helper)."""
    return _build_host(system, platform.machine(), Path("/etc/os-release"))


def _first_nonempty_line(stdout: str, stderr: str) -> str | None:
    """Return the first non-blank line from captured stdout or stderr."""
    for stream in (stdout, stderr):
        for line in stream.splitlines():
            stripped = line.strip()
            if stripped:
                return stripped
    return None


def _probe_version(argv, marker=None, timeout: int = PROBE_TIMEOUT_SECONDS) -> tuple[bool, str | None]:
    """Run a helper version command and return ``(ok, version_line)``."""
    try:
        result = subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return False, None
    if result.returncode != 0:
        return False, None
    stdout = result.stdout if isinstance(result.stdout, str) else ""
    stderr = result.stderr if isinstance(result.stderr, str) else ""
    if marker is not None and marker not in stdout and marker not in stderr:
        return False, None
    return True, _first_nonempty_line(stdout, stderr)


def verified(argv, marker=None):
    """Run ``argv`` and return whether it exits 0 and matches ``marker``."""
    ok, _ = _probe_version(argv, marker=marker)
    return ok


def _active_probes(host: Host, helper: Helper) -> tuple[str, ...]:
    """Return active executable probe names for ``helper`` on ``host``."""
    if host.system == "Windows" and helper.windows_probes is not None:
        return helper.windows_probes
    return helper.probes


def _valid_abs_env_path(var: str) -> str | None:
    """Return a non-empty, absolute, traversal-free env var path, or ``None``."""
    value = os.environ.get(var, "").strip()
    if not value or "\x00" in value:
        return None
    if not (PureWindowsPath(value).is_absolute() or Path(value).is_absolute()):
        return None
    if ".." in Path(value).parts or ".." in PureWindowsPath(value).parts:
        return None
    return value


def _valid_host_env_path(var: str, system: str) -> str | None:
    """Return a non-empty, host-appropriate, absolute, traversal-free env var path."""
    value = os.environ.get(var, "").strip()
    if not value or "\x00" in value:
        return None
    if system == "Windows":
        if not PureWindowsPath(value).is_absolute() or ";" in value:
            return None
    elif not Path(value).is_absolute() or os.pathsep in value:
        return None
    if ".." in Path(value).parts or ".." in PureWindowsPath(value).parts:
        return None
    return value


def _expand_os_template(template: str) -> Path | None:
    """Expand known ``{VAR}`` placeholders in one pass, or return ``None`` if invalid."""
    missing = False

    def _replace(match: re.Match) -> str:
        nonlocal missing
        var = match.group(1)
        if var not in _OS_PATH_ENV_VARS:
            missing = True
            return ""
        value = _valid_abs_env_path(var)
        if value is None:
            missing = True
            return ""
        return value

    candidate = _ENV_PLACEHOLDER_RE.sub(_replace, template)
    return None if missing else Path(candidate)


def _expand_os_paths(host: Host, helper: Helper) -> list[Path]:
    """Expand OS-specific and WinGet Links candidate paths for ``helper`` on ``host``."""
    expanded: list[Path] = []
    for template in helper.os_paths.get(host.system, ()):
        if (path := _expand_os_template(template)) is not None:
            expanded.append(path)
    if host.system == "Windows":
        if local_app_data := _valid_abs_env_path("LOCALAPPDATA"):
            links_dir = Path(local_app_data) / "Microsoft" / "WinGet" / "Links"
            for probe in _active_probes(host, helper):
                exe = probe if probe.lower().endswith(".exe") else f"{probe}.exe"
                expanded.append(links_dir / exe)
    return expanded


def _detect_windows_chromium(candidate: str) -> Detected | None:
    """Verify a Windows Chrome executable without spawning its GUI process."""
    path = Path(candidate)
    try:
        if not path.is_file():
            return None
    except OSError:
        return None
    best: tuple[tuple[int, ...], str] | None = None
    try:
        entries = list(path.parent.iterdir())
    except OSError:
        entries = []
    for entry in entries:
        if not _WIN_VERSION_DIR_RE.fullmatch(entry.name):
            continue
        try:
            is_dir = entry.is_dir()
        except OSError:
            continue
        if is_dir:
            key = tuple(int(part) for part in entry.name.split("."))
            if best is None or key > best[0]:
                best = (key, entry.name)
    return Detected(path=os.path.abspath(candidate), version=best[1] if best else None)


def detect(host: Host, helper: Helper) -> Detected | None:
    """Detect and verify a working local executable for ``helper`` on ``host``.

    Args:
        host: Resolved ``Host`` metadata.
        helper: Catalog ``Helper`` specification to probe.

    Returns:
        A ``Detected`` record with absolute path and first version line, or ``None``.
    """
    probe_names = _active_probes(host, helper)
    candidates: list[str] = [found for name in probe_names if (found := _which_no_cwd(name, host.system))]
    candidates.extend(str(path) for path in _expand_os_paths(host, helper))
    win_chromium = host.system == "Windows" and helper.name == "chromium"
    for candidate in dict.fromkeys(candidates):
        if win_chromium:
            if found := _detect_windows_chromium(candidate):
                return found
            continue
        ok, version = _probe_version((candidate, *helper.version_argv), marker=helper.marker)
        if ok:
            return Detected(path=os.path.abspath(candidate), version=version)
    return None


def _linux_privilege_prefix(host: Host) -> tuple[str, ...] | None:
    """Return ``()`` for root, ``(sudo,)`` when available, or ``None`` if unusable."""
    if host.is_root:
        return ()
    sudo = _which_no_cwd("sudo", host.system)
    return (sudo,) if sudo else None


@dataclass(frozen=True)
class _NativeCommandSpec:
    """Normalized package list and mode flags for formatting native manager commands."""

    packages: tuple[str, ...]
    cask: bool = False
    upgrade: bool = False


def _format_native_commands(
    host: Host,
    spec: _NativeCommandSpec,
) -> tuple[tuple[str, ...], ...] | None:
    """Format native package manager install or upgrade command tuples for ``host``."""
    if not spec.packages or host.manager is None:
        return None
    manager_bin = host.manager_path or host.manager
    verb = "upgrade" if spec.upgrade else "install"
    if host.manager in _LINUX_MANAGERS:
        prefix = _linux_privilege_prefix(host)
        if prefix is None:
            return None
        if host.manager == "apt-get":
            action = ("install", "--only-upgrade") if spec.upgrade else ("install",)
            return ((*prefix, manager_bin, "update"), (*prefix, manager_bin, *action, *spec.packages))
        if host.manager == "dnf":
            return ((*prefix, manager_bin, verb, *spec.packages),)
        return ((*prefix, manager_bin, "-S", "--needed", *spec.packages),)
    if host.manager == "brew":
        flags = (verb, "--cask") if spec.cask else (verb,)
        return ((manager_bin, *flags, *spec.packages),)
    if host.manager == "winget":
        return tuple(
            (manager_bin, verb, "--source", "winget", "--exact", "--id", pkg)
            for pkg in spec.packages
        )
    return None


def native_command(
    host: Host,
    helper: Helper,
    extra_packages: tuple[str, ...] = (),
) -> tuple[tuple[str, ...], ...] | None:
    """Build native package manager command tuples for installing ``helper``.

    Args:
        host: Resolved ``Host`` record specifying the active package manager.
        helper: Catalog ``Helper`` entry to install.
        extra_packages: Additional prerequisite packages to install alongside ``helper``.

    Returns:
        Tuple of command argv tuples, or ``None`` when native install is unavailable.
    """
    if host.manager is None or (helper.name == "chromium" and _is_ubuntu_apt_host(host)):
        return None
    pkg_spec = helper.native.get(host.manager)
    if pkg_spec is None:
        return None
    packages = tuple(dict.fromkeys((*pkg_spec.packages, *extra_packages)))
    return _format_native_commands(host, _NativeCommandSpec(packages=packages, cask=pkg_spec.cask))


def native_upgrade_command(
    host: Host,
    helper: Helper,
) -> tuple[tuple[str, ...], ...] | None:
    """Build native package manager command tuples for upgrading ``helper``.

    Args:
        host: Resolved ``Host`` record specifying the active package manager.
        helper: Catalog ``Helper`` entry to upgrade.

    Returns:
        Tuple of command argv tuples, or ``None`` when native upgrade is unavailable.
    """
    if host.manager is None or (helper.name == "chromium" and _is_ubuntu_apt_host(host)):
        return None
    pkg_spec = helper.native.get(host.manager)
    if pkg_spec is None:
        return None
    packages = tuple(dict.fromkeys(pkg_spec.packages))
    return _format_native_commands(
        host,
        _NativeCommandSpec(packages=packages, cask=pkg_spec.cask, upgrade=True),
    )


def package_command(system, helper):
    """Return the native package install argv for ``helper`` on ``system``."""
    entry = CATALOG.get(helper)
    if entry is None:
        return None
    commands = native_command(_host_for_system(system), entry)
    return commands[-1] if commands else None


def find_libreoffice(system):
    """Return the absolute path to a verified LibreOffice binary, or ``None``."""
    detected = detect(_host_for_system(system), CATALOG["libreoffice"])
    return detected.path if detected else None


def _is_darwin_system_root_alias(prefix: Path) -> bool:
    """Return whether ``prefix`` is macOS's root-owned ``/tmp`` or ``/var`` alias."""
    if sys.platform != "darwin" or prefix not in (Path("/tmp"), Path("/var")):
        return False
    try:
        return os.lstat(prefix).st_uid == 0 and os.readlink(prefix) == f"private/{prefix.name}"
    except OSError:
        return False


def _check_symlink_prefix(prefix: Path, allow_darwin_alias: bool) -> None:
    """Raise ``ValueError`` if ``prefix`` is a disallowed symbolic link."""
    if prefix.is_symlink() and not (allow_darwin_alias and _is_darwin_system_root_alias(prefix)):
        raise ValueError(f"refusing symbolic-link path component: {prefix}")


def reject_symlinks(path: Path) -> Path:
    """Normalize a path lexically and reject any existing symlink component.

    Args:
        path: Candidate file or directory path, optionally starting with ``~``.

    Returns:
        The lexically normalized absolute ``Path`` without dereferencing symlinks.

    Raises:
        ValueError: If any traversed or normalized existing path component is a symlink.
    """
    expanded = Path(os.path.expanduser(str(path)))
    raw_abs = expanded if expanded.is_absolute() else Path.cwd() / expanded
    parts = raw_abs.parts
    if parts:
        prefix = Path(parts[0])
        last_index = len(parts) - 1
        for index, part in enumerate(parts[1:], start=1):
            if part == ".":
                continue
            if part == "..":
                _check_symlink_prefix(prefix, allow_darwin_alias=True)
                prefix = prefix.parent
                continue
            prefix = prefix / part
            _check_symlink_prefix(prefix, allow_darwin_alias=index < last_index)
    normalized = Path(os.path.abspath(str(raw_abs)))
    for parent in reversed(normalized.parents):
        _check_symlink_prefix(parent, allow_darwin_alias=True)
    _check_symlink_prefix(normalized, allow_darwin_alias=False)
    return normalized


def read_receipt(receipt: Path) -> dict:
    """Read and validate a helper receipt JSON object without following symlinks.

    Args:
        receipt: Path to the helper receipt JSON file.

    Returns:
        The parsed JSON object as a ``dict``.

    Raises:
        ValueError: If ``receipt`` traverses or is a symlink, is not a regular file,
            contains invalid JSON, or does not decode to a JSON object.
        OSError: If ``receipt`` does not exist or cannot be opened or read.
    """
    receipt = reject_symlinks(receipt)
    st = os.lstat(receipt)
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"refusing symbolic-link receipt: {receipt}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"helper receipt must be a regular file: {receipt}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(receipt, flags)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise ValueError(f"refusing symbolic-link receipt: {receipt}") from error
        raise
    try:
        fd_stat = os.fstat(fd)
        if not stat.S_ISREG(fd_stat.st_mode):
            raise ValueError(f"helper receipt must be a regular file: {receipt}")
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            fd = -1
            raw = handle.read()
    finally:
        if fd >= 0:
            os.close(fd)
    settings = json.loads(raw)
    if not isinstance(settings, dict):
        raise ValueError("helper receipt must be a JSON object")
    return settings


@dataclass(frozen=True)
class ReceiptTarget:
    """Receipt file path paired with an optional managed tools directory."""

    path: Path
    tools_dir: Path | None = None


def receipt_key(helper_name: str) -> str:
    """Normalize a catalog helper name to its underscore-separated receipt key."""
    return helper_name.replace("-", "_")


def default_tools_dir(system: str | None = None) -> Path:
    """Return the default managed tools root directory for ``system``."""
    target_system = platform.system() if system is None else system
    if target_system == "Windows":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data and (
            PureWindowsPath(local_app_data).is_absolute() or Path(local_app_data).is_absolute()
        ):
            return Path(local_app_data) / "glassbox" / "tools"
        return Path.home() / "AppData" / "Local" / "glassbox" / "tools"
    return Path.home() / ".local" / "share" / "glassbox" / "tools"


def _resolve_tools_dir(tools_dir: Path | None, system: str | None = None) -> Path:
    """Return the validated managed tools directory, rejecting symlink components."""
    if tools_dir is not None:
        return reject_symlinks(tools_dir)
    return reject_symlinks(default_tools_dir() if system is None else default_tools_dir(system))


def _require_tools_dir_no_pathsep(tools_dir: Path) -> Path:
    """Reject managed tools directories containing ``os.pathsep``."""
    if os.pathsep in str(tools_dir):
        raise ValueError(f"tools directory must not contain {os.pathsep!r}: {tools_dir}")
    return tools_dir


def _normalize_for_containment(path: Path) -> Path:
    """Normalize ``path`` for cross-platform lexical containment checks."""
    text = os.path.normcase(os.path.abspath(os.path.expanduser(str(path))))
    if sys.platform == "darwin":
        folded = text.casefold()
        for alias in ("/tmp", "/var"):
            private_prefix = f"/private{alias}"
            if folded == private_prefix or folded.startswith(private_prefix + "/"):
                folded = alias + folded[len(private_prefix):]
                break
        text = folded
    return Path(text)


def _is_within_dir(path: Path, root: Path) -> bool:
    """Return whether ``path`` is lexically inside ``root`` without resolving symlinks."""
    norm_path = _normalize_for_containment(path)
    norm_root = _normalize_for_containment(root)
    try:
        norm_path.relative_to(norm_root)
        return True
    except ValueError:
        return False


def _validate_helper_key(key: object, label: str) -> str:
    """Validate that a receipt helper key is a safe, whitespace-free path segment."""
    validated = _validate_path_segment(key, label, forbid_leading_dot=True)
    if any(ch.isspace() for ch in validated):
        raise ValueError(f"{label} must be a non-empty string without whitespace")
    return validated


def _parse_abs_receipt_path(raw: object, label: str) -> Path:
    """Parse and validate an absolute receipt path string without ``..`` segments."""
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"receipt {label} must be a non-empty string")
    parsed = Path(raw)
    if not parsed.is_absolute():
        raise ValueError(f"receipt {label} path must be absolute: {raw}")
    if ".." in parsed.parts:
        raise ValueError(f"receipt {label} path must not contain '..': {raw}")
    return parsed


def _stat_regular_file(path: Path, label: str, nofollow: bool) -> Path:
    """Verify ``path`` exists as a regular file, refusing symlinks when ``nofollow`` is true."""
    stat_fn = os.lstat if nofollow else os.stat
    try:
        st = stat_fn(path)
    except FileNotFoundError:
        raise FileNotFoundError(f"recorded {label} executable is missing: {path}") from None
    if nofollow and stat.S_ISLNK(st.st_mode):
        raise ValueError(f"refusing symbolic-link {label} path: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"recorded {label} path must be a regular file: {path}")
    return path


def _validate_entry_structure(entry: object) -> tuple[str, Path]:
    """Validate receipt helper entry fields and return ``(source, path)``."""
    if not isinstance(entry, dict):
        raise ValueError("receipt helper entry must be a JSON object")
    source = entry.get("source")
    if not isinstance(source, str) or source not in VALID_RECEIPT_SOURCES:
        raise ValueError(f"invalid receipt helper source: {source!r}")
    helper_path = _parse_abs_receipt_path(entry.get("path"), "helper 'path'")
    if os.pathsep in str(helper_path.parent):
        raise ValueError(
            f"receipt helper parent directory must not contain {os.pathsep!r}: {helper_path.parent}"
        )
    return source, helper_path


def validate_helper_entry(entry: dict, tools_dir: Path | None = None) -> Path:
    """Validate a receipt helper entry's metadata, symlink rules, and regular file target.

    Args:
        entry: Receipt helper mapping containing ``path`` and ``source``.
        tools_dir: Optional managed tools directory; defaults to ``default_tools_dir()``.

    Returns:
        Validated absolute ``Path`` to the helper executable.

    Raises:
        ValueError: If ``entry`` is malformed, uses an unknown ``source``, has a
            relative or non-regular ``path``, or traverses a symlink for an owned
            helper or path inside ``tools_dir``.
        FileNotFoundError: If the target executable does not exist.
    """
    source, helper_path = _validate_entry_structure(entry)
    effective_tools_dir = _resolve_tools_dir(tools_dir)
    enforce_nofollow = source in OWNED_RECEIPT_SOURCES or _is_within_dir(helper_path, effective_tools_dir)
    if enforce_nofollow:
        helper_path = reject_symlinks(helper_path)
    return _stat_regular_file(helper_path, "helper", nofollow=enforce_nofollow)


def _validate_v2_settings(settings: dict) -> dict:
    """Validate v1/v2 receipt ``schema`` and ``helpers`` entries and return a shallow copy."""
    if "schema" in settings:
        schema = settings["schema"]
        if isinstance(schema, bool) or not isinstance(schema, int) or schema < 1:
            raise ValueError(f"invalid receipt schema version: {schema!r}")
        if schema > RECEIPT_SCHEMA_VERSION:
            raise ValueError(f"unsupported receipt schema version: {schema!r}")
    if "helpers" not in settings:
        result = dict(settings)
        result["helpers"] = {}
        return result
    raw_helpers = settings["helpers"]
    if not isinstance(raw_helpers, dict):
        raise ValueError("receipt 'helpers' must be a JSON object")
    helpers: dict[str, dict] = {}
    for key, entry in raw_helpers.items():
        validated_key = _validate_helper_key(key, "receipt helper key")
        _validate_entry_structure(entry)
        helpers[validated_key] = dict(entry)
    result = dict(settings)
    result["helpers"] = helpers
    return result


def read_v2(receipt: Path) -> dict:
    """Read a v1 or v2 helper receipt and validate its schema and ``helpers`` structure.

    Args:
        receipt: Non-symlink path to the helper receipt JSON file.

    Returns:
        Parsed receipt dictionary with all top-level keys preserved and ``helpers``
        defaulted to ``{}`` for v1 receipts.

    Raises:
        ValueError: If the receipt JSON, ``schema``, or any ``helpers`` entry is invalid.
        OSError: If ``receipt`` does not exist or cannot be read.
    """
    return _validate_v2_settings(read_receipt(receipt))


def _receipt_helper_entry(receipt: dict | None, helper_name: str) -> dict | None:
    """Return the receipt entry for ``helper_name``, checking legacy aliases when absent."""
    helpers = (receipt or {}).get("helpers")
    if not isinstance(helpers, dict):
        return None
    canonical = canonical_helper_name(helper_name)
    entry = helpers.get(receipt_key(canonical))
    if isinstance(entry, dict):
        return entry
    for alias, target in HELPER_ALIASES.items():
        if target == canonical:
            legacy = helpers.get(receipt_key(alias))
            if isinstance(legacy, dict):
                return legacy
    return None


def _merge_v2_entry(settings: dict, helper_name: str, entry: dict) -> dict:
    """Merge one validated helper entry into a v2 receipt mapping and sync ``libreoffice``."""
    key = receipt_key(helper_name)
    helpers = dict(settings.get("helpers", {}))
    stored_entry = dict(entry)
    helpers[key] = stored_entry
    for alias, target in HELPER_ALIASES.items():
        if key == receipt_key(target):
            helpers.pop(receipt_key(alias), None)
    updated = dict(settings)
    updated["schema"] = RECEIPT_SCHEMA_VERSION
    updated["helpers"] = helpers
    if key == "libreoffice":
        updated["libreoffice"] = stored_entry["path"]
    return updated


def write_entry(target: Path | ReceiptTarget, helper_name: str, entry: dict) -> dict:
    """Validate and atomically persist one helper entry into a v2 receipt.

    Args:
        target: Non-symlink receipt ``Path`` or ``ReceiptTarget`` with custom ``tools_dir``.
        helper_name: Catalog or receipt helper name (hyphens normalized to underscores).
        entry: Helper metadata mapping containing at least ``path`` and ``source``.

    Returns:
        The updated v2 receipt mapping written to ``target``.

    Raises:
        ValueError: If ``target``, ``helper_name``, or ``entry`` fails validation.
        FileNotFoundError: If ``entry["path"]`` does not exist.
        OSError: If reading or atomically writing the receipt fails.
    """
    if isinstance(target, ReceiptTarget):
        receipt_path, tools_dir = target.path, target.tools_dir
    else:
        receipt_path, tools_dir = target, None
    receipt_path = reject_symlinks(receipt_path)
    validated_name = _validate_helper_key(helper_name, "helper name")
    validated_path = validate_helper_entry(entry, tools_dir=tools_dir)
    try:
        settings = read_v2(receipt_path)
    except FileNotFoundError:
        settings = {"helpers": {}}
    stored_entry = dict(entry)
    stored_entry["path"] = str(validated_path)
    updated = _merge_v2_entry(settings, validated_name, stored_entry)
    atomic_write(receipt_path, (json.dumps(updated, indent=2) + "\n").encode("utf-8"))
    return updated


def parse_sha256_overrides(entries) -> dict[str, str]:
    """Parse repeatable ``CODE=HEX`` SHA-256 override arguments.

    Args:
        entries: Iterable of ``CODE=HEX`` strings from ``--tess-sha256``.

    Returns:
        Mapping from language code to lowercase 64-character SHA-256 hex digest.

    Raises:
        ValueError: If any entry is missing ``=``, has an invalid language code,
            or has a digest that is not 64 hexadecimal characters.
    """
    overrides: dict[str, str] = {}
    for entry in entries:
        code, sep, digest = entry.partition("=")
        if not sep or not LANG_CODE_RE.fullmatch(code) or not SHA256_RE.fullmatch(digest):
            raise ValueError(
                "--tess-sha256 must use CODE=<64-hex> with a valid language code and SHA-256 digest"
            )
        overrides[code] = digest.lower()
    return overrides


def missing_languages(directory: Path, languages):
    """Return language codes whose ``.traineddata`` packs are missing or empty.

    Args:
        directory: Destination tessdata directory to inspect without following symlinks.
        languages: Iterable of Tesseract language codes to check.

    Returns:
        List of language codes that are not present as nonempty regular files.

    Raises:
        ValueError: If ``directory`` contains a symlink component or a target pack is a symlink.
    """
    directory = reject_symlinks(directory)
    missing = []
    for lang in languages:
        target = directory / f"{lang}.traineddata"
        try:
            st = target.lstat()
        except FileNotFoundError:
            missing.append(lang)
            continue
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"refusing symbolic-link language pack: {target}")
        if not (stat.S_ISREG(st.st_mode) and st.st_size > 0):
            missing.append(lang)
    return missing


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """HTTP redirect handler that permits redirects only to ``https://`` targets."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Validate a redirect target uses HTTPS before delegating to ``HTTPRedirectHandler``.

        Args:
            req: Original ``urllib.request.Request``.
            fp: Response file-like object.
            code: HTTP status code.
            msg: HTTP status reason phrase.
            headers: Response headers mapping.
            newurl: Resolved redirect destination URL.

        Returns:
            New ``urllib.request.Request`` built by the superclass.

        Raises:
            ValueError: If ``newurl`` does not use the ``https`` scheme.
        """
        if urlparse(newurl).scheme != "https":
            raise ValueError(f"refusing non-HTTPS redirect: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _validate_sha256(sha256: str, label: str) -> str:
    """Validate a 64-character hexadecimal SHA-256 digest and return it lowercase."""
    if not isinstance(sha256, str) or not SHA256_RE.fullmatch(sha256):
        raise ValueError(f"invalid SHA-256 digest for {label}")
    return sha256.lower()


def _validate_download_request(url: str, options: DownloadOptions) -> _StreamRequest:
    """Validate HTTPS URL and positive byte ceiling before opening a download."""
    label = options.label or "download"
    if not isinstance(url, str) or urlparse(url).scheme != "https":
        raise ValueError(f"refusing non-HTTPS download URL: {url}")
    if isinstance(options.limit, bool) or not isinstance(options.limit, int) or options.limit <= 0:
        raise ValueError(f"invalid download size limit for {label}")
    return _StreamRequest(
        url=url,
        limit=options.limit,
        opener=options.opener,
        label=label,
    )


def _parse_content_length(headers, label: str) -> int | None:
    """Parse and validate an optional HTTP ``Content-Length`` header."""
    raw = headers.get("Content-Length") if headers is not None else None
    if raw is None:
        return None
    try:
        expected_len = int(raw.strip())
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(f"invalid Content-Length header for {label}") from error
    if expected_len < 0:
        raise ValueError(f"invalid Content-Length header for {label}")
    return expected_len


def _stream_https_body(request: _StreamRequest, sink) -> tuple[int, str]:
    """Stream an HTTPS response into ``sink``, returning ``(byte_count, sha256_hex)``."""
    active_opener = (
        request.opener
        if request.opener is not None
        else urllib.request.build_opener(_HttpsOnlyRedirectHandler)
    )
    with active_opener.open(request.url, timeout=30) as response:
        final_url = response.geturl()
        if urlparse(final_url).scheme != "https":
            raise ValueError(f"refusing non-HTTPS final URL: {final_url}")
        expected_len = _parse_content_length(response.headers, request.label)
        if expected_len is not None and expected_len > request.limit:
            raise ValueError(f"invalid download size for {request.label}")
        hasher = hashlib.sha256()
        total = 0
        read_cap = request.limit + 1
        try:
            while total < read_cap:
                chunk = response.read(min(DOWNLOAD_CHUNK_BYTES, read_cap - total))
                if not chunk:
                    break
                sink(chunk)
                hasher.update(chunk)
                total += len(chunk)
        except http.client.IncompleteRead as error:
            raise ValueError(f"incomplete download for {request.label}") from error
    if total == 0 or total > request.limit or (expected_len is not None and total != expected_len):
        raise ValueError(f"invalid download size for {request.label}")
    return total, hasher.hexdigest()


def _atomic_write_via(target: Path, writer, mode: int | None = None) -> None:
    """Write via ``writer`` to a sibling temp file, closing before cleanup and replace."""
    target = reject_symlinks(target)
    if os.path.lexists(target) and stat.S_ISDIR(os.lstat(target).st_mode):
        raise ValueError(f"refusing to overwrite directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    reject_symlinks(target.parent)
    tmp_handle = tempfile.NamedTemporaryFile(dir=target.parent, delete=False)
    tmp_path = Path(tmp_handle.name)
    try:
        writer(tmp_handle)
        if mode is not None and os.name != "nt":
            os.fchmod(tmp_handle.fileno(), mode)
        tmp_handle.close()
        reject_symlinks(target)
        if os.path.lexists(target) and stat.S_ISDIR(os.lstat(target).st_mode):
            raise ValueError(f"refusing to overwrite directory: {target}")
        tmp_path.replace(target)
    finally:
        if not tmp_handle.closed:
            tmp_handle.close()
        tmp_path.unlink(missing_ok=True)


def verified_download(
    url: str,
    sha256: str,
    options: DownloadOptions | None = None,
) -> bytes:
    """Download HTTPS bytes with size, Content-Length, and SHA-256 verification.

    Args:
        url: HTTPS source URL to fetch.
        sha256: Expected 64-character hexadecimal SHA-256 digest.
        options: Optional ``DownloadOptions`` overriding size limit, opener, or label.

    Returns:
        The verified response payload bytes.

    Raises:
        ValueError: If the digest is malformed or mismatched, the URL or final URL
            is not HTTPS, the body is truncated/empty/oversized, or
            ``Content-Length`` is invalid or mismatched.
        OSError: On network transport errors.
    """
    opts = options if options is not None else DownloadOptions()
    label = opts.label or "download"
    expected = _validate_sha256(sha256, label)
    request = _validate_download_request(url, replace(opts, label=label))
    chunks: list[bytes] = []
    _, actual_digest = _stream_https_body(request, chunks.append)
    if not hmac.compare_digest(actual_digest, expected):
        raise ValueError(f"SHA-256 mismatch for {label}")
    return b"".join(chunks)


def verified_download_file(
    dest: Path,
    asset: ReleaseAsset,
    options: DownloadOptions | None = None,
) -> Path:
    """Stream an HTTPS ``ReleaseAsset`` to a temp file, verify SHA-256, and replace ``dest``.

    Args:
        dest: Non-symlink destination file path.
        asset: ``ReleaseAsset`` with HTTPS URL and required 64-hex SHA-256 digest.
        options: Optional ``DownloadOptions`` overriding size limit, opener, or label.

    Returns:
        The normalized destination ``Path``.

    Raises:
        ValueError: If ``asset.sha256`` is missing or mismatched, ``dest`` traverses
            a symlink or is a directory, or download size/HTTPS checks fail.
        OSError: On network or filesystem failures.
    """
    base_opts = options if options is not None else DownloadOptions()
    label = base_opts.label or asset.name
    opts = replace(base_opts, label=label)
    if asset.sha256 is None:
        raise ValueError(f"missing SHA-256 digest for {label}")
    expected = _validate_sha256(asset.sha256, label)
    request = _validate_download_request(asset.url, opts)
    if asset.size is not None and (
        isinstance(asset.size, bool)
        or not isinstance(asset.size, int)
        or asset.size < 0
        or asset.size > request.limit
    ):
        raise ValueError(f"invalid download size for {label}")
    dest = reject_symlinks(dest)
    if os.path.lexists(dest) and stat.S_ISDIR(os.lstat(dest).st_mode):
        raise ValueError(f"refusing to overwrite directory: {dest}")

    def _write_verified(handle) -> None:
        _, actual_digest = _stream_https_body(request, handle.write)
        if not hmac.compare_digest(actual_digest, expected):
            raise ValueError(f"SHA-256 mismatch for {label}")

    _atomic_write_via(dest, _write_verified)
    return dest


def fetch_language(directory: Path, language: str, expected_sha256: str | None = None, opener=None):
    """Download, SHA-256 verify, and atomically write a Tesseract language pack.

    Args:
        directory: Non-symlink destination directory for ``.traineddata`` files.
        language: Tesseract language code (such as ``eng`` or ``ara``).
        expected_sha256: Optional 64-character hex SHA-256 digest override. Falls back
            to ``TESSDATA_SHA256`` when omitted.
        opener: Optional ``urllib.request.OpenerDirector`` for testing; defaults to an
            HTTPS-only redirect opener.

    Returns:
        None.

    Raises:
        ValueError: If no valid SHA-256 digest is available, any URL or redirect is not
            HTTPS, the download is truncated or exceeds ``MAX_PACK_BYTES``, the
            ``Content-Length`` header is invalid or mismatched, the SHA-256 digest does
            not match, or a destination path component is a symlink.
        OSError: On network transport or filesystem errors.
    """
    expected = expected_sha256 or TESSDATA_SHA256.get(language)
    if not expected:
        raise ValueError(
            f"no pinned SHA-256 digest for {language}; pass --tess-sha256 {language}=<64-hex>"
        )
    _validate_sha256(expected, language)
    directory = reject_symlinks(directory)
    target = reject_symlinks(directory / f"{language}.traineddata")
    url = f"{TESSDATA_BASE}/{target.name}"
    options = DownloadOptions(limit=MAX_PACK_BYTES, opener=opener, label=target.name)
    data = verified_download(url, expected, options)
    reject_symlinks(directory)
    reject_symlinks(target)
    atomic_write(target, data)


def _github_opener(opener: object | None):
    """Return ``opener`` when supplied, else an HTTPS-only opener for GitHub API calls."""
    if opener is not None:
        return opener
    api_opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler)
    api_opener.addheaders = [
        ("Accept", "application/vnd.github+json"),
        ("User-Agent", "glassbox-install-helpers"),
    ]
    return api_opener


def _validate_github_repo(repo: str) -> str:
    """Validate that ``repo`` has safe ``owner/name`` syntax with no path traversal."""
    if not isinstance(repo, str) or not _GITHUB_REPO_RE.fullmatch(repo):
        raise ValueError(f"invalid GitHub repository: {repo!r}")
    owner, _, name = repo.partition("/")
    if owner in (".", "..") or name in (".", ".."):
        raise ValueError(f"invalid GitHub repository: {repo!r}")
    return repo


def _validate_path_segment(name: object, label: str, forbid_leading_dot: bool = False) -> str:
    """Validate one cross-platform filename or managed layout segment."""
    if (
        not isinstance(name, str)
        or not name
        or name != name.strip()
        or (forbid_leading_dot and name.startswith("."))
        or name == "."
        or name.endswith(".")
        or any(bad in name for bad in ("/", "\\", "\x00", ":", ";", ".."))
        or any(ord(ch) < 32 for ch in name)
        or PureWindowsPath(name).drive
        or name.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES
    ):
        raise ValueError(f"invalid {label}: {name!r}")
    return name


def _parse_release_asset(raw: object, repo: str) -> ReleaseAsset:
    """Validate and parse one GitHub release asset JSON entry."""
    if not isinstance(raw, dict):
        raise ValueError(f"invalid GitHub release asset entry for {repo}")
    name = _validate_path_segment(raw.get("name"), f"release asset name in {repo}")
    url = raw.get("browser_download_url")
    if not isinstance(url, str) or urlparse(url).scheme != "https":
        raise ValueError(f"refusing non-HTTPS asset URL for {name} in {repo}")
    digest = raw.get("digest")
    sha256: str | None = None
    if digest is not None:
        if not isinstance(digest, str) or not (match := _GITHUB_DIGEST_RE.fullmatch(digest)):
            raise ValueError(f"invalid release asset digest for {name} in {repo}: {digest!r}")
        sha256 = match.group(1).lower()
    raw_size = raw.get("size")
    if raw_size is None:
        asset_size = None
    elif isinstance(raw_size, int) and not isinstance(raw_size, bool) and raw_size >= 0:
        asset_size = raw_size
    else:
        raise ValueError(f"invalid release asset size for {name} in {repo}: {raw_size!r}")
    return ReleaseAsset(name=name, url=url, sha256=sha256, size=asset_size)


def _fetch_github_json(url: str, opener, label: str) -> dict:
    """Fetch an HTTPS GitHub API URL with bounded size and decode a JSON object."""
    options = DownloadOptions(
        limit=GITHUB_API_MAX_BYTES,
        opener=_github_opener(opener),
        label=label,
    )
    chunks: list[bytes] = []
    _stream_https_body(_validate_download_request(url, options), chunks.append)
    try:
        payload = json.loads(b"".join(chunks).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid GitHub API JSON for {label}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"GitHub API payload must be a JSON object for {label}")
    return payload


def _parse_release_payload(payload: dict, repo: str, allow_prerelease: bool) -> Release:
    """Validate and parse a GitHub release JSON object into a ``Release``."""
    for flag in ("draft", "prerelease"):
        flag_val = payload.get(flag, False)
        if not isinstance(flag_val, bool):
            raise ValueError(f"invalid GitHub release '{flag}' field for {repo}")
        if flag_val and (flag == "draft" or not allow_prerelease):
            raise ValueError(f"refusing draft or prerelease GitHub release for {repo}")
    tag = payload.get("tag_name")
    if not isinstance(tag, str) or not tag.strip() or tag != tag.strip():
        raise ValueError(f"GitHub release missing valid tag_name for {repo}")
    raw_assets = payload.get("assets")
    if not isinstance(raw_assets, list):
        raise ValueError(f"GitHub release 'assets' must be a list for {repo}")
    assets = tuple(_parse_release_asset(item, repo) for item in raw_assets)
    return Release(repo=repo, tag=tag, assets=assets)


def resolve_release(repo: str, opener=None) -> Release:
    """Fetch and validate the latest stable GitHub release for ``repo``.

    Args:
        repo: GitHub repository identifier in ``owner/name`` format.
        opener: Optional URL opener for testing; defaults to an HTTPS-only opener.

    Returns:
        A frozen ``Release`` containing ``tag`` and validated ``ReleaseAsset`` records.

    Raises:
        ValueError: If ``repo`` is invalid, the response fails HTTPS/size/JSON checks,
            the release is a draft or prerelease, ``tag_name`` is missing, or any
            asset metadata or non-null ``digest`` is malformed.
        OSError: On network transport errors.
    """
    validated_repo = _validate_github_repo(repo)
    url = f"{GITHUB_API_BASE}/repos/{validated_repo}/releases/latest"
    payload = _fetch_github_json(url, opener, f"GitHub release {validated_repo}")
    return _parse_release_payload(payload, validated_repo, allow_prerelease=False)


def _validate_llama_tag(tag: str) -> str:
    """Validate a llama.cpp tag segment, forbidding leading '-' and URL/shell metacharacters."""
    validated = _validate_layout_segment(tag, "version")
    if validated.startswith("-"):
        raise ValueError(f"invalid llama.cpp tag starting with '-': {tag!r}")
    if not _LLAMA_TAG_RE.fullmatch(validated):
        raise ValueError(f"invalid llama.cpp tag characters: {tag!r}")
    return validated


def resolve_release_by_tag(repo: str, tag: str, opener=None) -> Release:
    """Fetch and validate a specific GitHub release tag (allows pinned prerelease builds)."""
    validated_repo = _validate_github_repo(repo)
    safe_tag = _validate_llama_tag(tag)
    quoted_tag = urllib.parse.quote(safe_tag, safe="")
    url = f"{GITHUB_API_BASE}/repos/{validated_repo}/releases/tags/{quoted_tag}"
    payload = _fetch_github_json(url, opener, f"GitHub release {validated_repo}@{safe_tag}")
    release = _parse_release_payload(payload, validated_repo, allow_prerelease=True)
    if release.tag != safe_tag:
        raise ValueError(f"GitHub release tag mismatch for {validated_repo}: expected {safe_tag}, got {release.tag}")
    return release


def resolve_llama_commit(tag: str, opener=None) -> str:
    """Resolve an Alpaca.cpp release tag or branch ref to its 40-char lowercase commit SHA."""
    safe_ref = _validate_llama_tag(tag)
    quoted_ref = urllib.parse.quote(safe_ref, safe="")
    url = f"{GITHUB_API_BASE}/repos/{ALPACACPP_REPO}/commits/{quoted_ref}"
    payload = _fetch_github_json(url, opener, f"Alpaca.cpp commit {safe_ref}")
    sha = payload.get("sha")
    if not isinstance(sha, str) or not _COMMIT_SHA_RE.fullmatch(sha.lower()):
        raise ValueError(f"invalid commit SHA returned for {ALPACACPP_REPO}@{safe_ref}: {sha!r}")
    return sha.lower()


resolve_alpaca_commit = resolve_llama_commit


def resolve_alpaca_revision(opener=None) -> tuple[str, str, str, Release | None]:
    """Resolve latest stable Alpaca.cpp release tag, or fall back to verified ``main`` commit."""
    try:
        release = resolve_release(ALPACACPP_REPO, opener=opener)
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        commit = resolve_llama_commit(ALPACACPP_DEFAULT_BRANCH, opener=opener)
        version = f"{ALPACACPP_DEFAULT_BRANCH}-{commit[:12]}"
        return version, ALPACACPP_DEFAULT_BRANCH, commit, None
    tag = _validate_llama_tag(release.tag)
    commit = resolve_llama_commit(tag, opener=opener)
    return tag, tag, commit, release


def _normalize_host_platform(host: Host) -> tuple[str, str]:
    """Normalize ``(host.system, host.machine)`` into ``(os_key, arch_key)``."""
    os_key = _OS_NORMALIZATION.get(host.system.lower())
    if os_key is None:
        raise ValueError(f"unsupported host OS for GitHub release: {host.system!r}")
    arch_key = _ARCH_NORMALIZATION.get(host.machine.lower())
    if arch_key is None:
        raise ValueError(f"unsupported host architecture for GitHub release: {host.machine!r}")
    return os_key, arch_key


def _spec_asset_patterns(spec: GithubSpec, host: Host) -> tuple[str, ...]:
    """Resolve ordered asset glob patterns for ``host`` from ``spec``."""
    os_key, arch_key = _normalize_host_platform(host)
    platform_key = f"{os_key}_{arch_key}"
    keys: list[str] = []
    if os_key == "linux" and host.libc == "musl":
        keys.append(f"linux_musl_{arch_key}")
    keys.extend((platform_key, os_key))
    matched_key = next((key for key in keys if key in spec.asset_patterns), None)
    if matched_key is None:
        raise ValueError(f"no release asset pattern for {platform_key} in {spec.repo}")
    raw = spec.asset_patterns[matched_key]
    if isinstance(raw, str) and raw:
        return (raw,)
    if isinstance(raw, tuple) and raw and all(isinstance(p, str) and p for p in raw):
        return raw
    raise ValueError(f"invalid release asset pattern for {matched_key} in {spec.repo}")


def match_asset(release: Release, spec: GithubSpec, host: Host) -> ReleaseAsset:
    """Select the single matching ``ReleaseAsset`` for ``host`` and verify its digest.

    Evaluates configured patterns for ``linux_musl_<arch>`` (on musl Linux hosts),
    ``<os>_<arch>``, and ``<os>`` in order so libc-appropriate builds win before
    fallbacks. Fails closed if matching is ambiguous, absent, non-HTTPS, or
    missing a valid SHA-256 digest.

    Args:
        release: Resolved ``Release`` containing candidate assets.
        spec: ``GithubSpec`` mapping host platforms to ordered filename glob patterns.
        host: Resolved ``Host`` describing OS and machine architecture.

    Returns:
        The matched ``ReleaseAsset`` with a validated 64-hex ``sha256`` digest.

    Raises:
        ValueError: If the host platform is unsupported, no pattern matches, a
            pattern matches multiple assets, or the matched asset lacks a valid
            SHA-256 digest.
    """
    patterns = _spec_asset_patterns(spec, host)
    matched: ReleaseAsset | None = None
    for pattern in patterns:
        hits = [asset for asset in release.assets if fnmatch.fnmatchcase(asset.name, pattern)]
        if len(hits) > 1:
            names = ", ".join(asset.name for asset in hits)
            raise ValueError(f"ambiguous release asset match for {pattern!r}: {names}")
        if len(hits) == 1:
            matched = hits[0]
            break
    if matched is None:
        raise ValueError(f"no release asset matching {patterns!r} in {release.repo} ({release.tag})")
    return _require_verified_asset(matched)


def require_safe_tar_python(version_info=None) -> None:
    """Verify Python meets the version floor for safe ``tarfile`` ``data`` filtering.

    Requires Python 3.10.12+, 3.11.4+, or 3.12+ (and ``tarfile.data_filter`` when
    checking the live interpreter). Invoked only during tar extraction.

    Args:
        version_info: Optional ``(major, minor, micro, ...)`` tuple for testing;
            defaults to ``sys.version_info``.

    Raises:
        ValueError: If the Python version does not support safe tar ``data`` filtering.
    """
    ver = tuple(sys.version_info[:3] if version_info is None else version_info[:3])
    supported = (
        (3, 10, 12) <= ver < (3, 11, 0)
        or (3, 11, 4) <= ver < (3, 12, 0)
        or ver >= (3, 12, 0)
    )
    if not supported or (version_info is None and not hasattr(tarfile, "data_filter")):
        version_str = ".".join(str(part) for part in ver)
        raise ValueError(
            f"Python {version_str} is unsupported for safe tar archive extraction; "
            "requires Python 3.10.12+, 3.11.4+, or 3.12+ with tarfile data filter"
        )


def _infer_archive_type(name: str) -> str | None:
    """Infer supported archive type from ``name`` suffix, or return ``None``."""
    lower_name = name.lower()
    for suffix, kind in _TAR_SUFFIX_TYPES:
        if lower_name.endswith(suffix):
            return kind
    if lower_name.endswith(".zip"):
        return "zip"
    return None


def _resolve_archive_type(archive: Path, archive_type: str | None) -> str:
    """Resolve and validate the archive type from ``archive_type`` or filename suffix."""
    if archive_type is not None:
        if archive_type not in ("tar.gz", "tar.xz", "zip", "single"):
            raise ValueError(f"unsupported archive type: {archive_type!r}")
        return archive_type
    inferred = _infer_archive_type(archive.name)
    if inferred is not None:
        return inferred
    raise ValueError(f"cannot infer archive type for {archive.name}; pass archive_type explicitly")


class _BoundedStream:
    """File-like wrapper capping cumulative bytes read from a decompressed stream."""

    def __init__(self, stream, limit: int) -> None:
        self._stream = stream
        self._limit = limit
        self._total = 0

    def read(self, size: int = -1) -> bytes:
        remaining = self._limit - self._total
        to_read = remaining + 1 if size is None or size < 0 else min(size, remaining + 1)
        data = self._stream.read(to_read)
        self._total += len(data)
        if self._total > self._limit:
            raise ValueError("tar archive exceeds maximum decompressed size")
        return data

    def close(self) -> None:
        self._stream.close()


class _ArchivePaths:
    """Track normalized and casefolded archive paths to block collisions and symlink parents."""

    def __init__(self) -> None:
        self.files: set[str] = set()
        self.dirs: set[str] = set()
        self.symlink_keys: set[str] = set()
        self.symlink_targets: dict[str, tuple[tuple[str, ...], str]] = {}
        self.raw_symlink_checks: list[tuple[tuple[str, ...], str]] = []
        self.parent_dirs: set[str] = set()
        self.dir_exact: dict[str, str] = {}

    def register(self, parts: tuple[str, ...], kind: str) -> str:
        """Register an archive entry and raise ``ValueError`` on collision or symlink parent."""
        rel = "/".join(parts)
        rel_cf = rel.casefold()
        for idx in range(1, len(parts)):
            prefix = "/".join(parts[:idx])
            prefix_cf = prefix.casefold()
            if prefix_cf in self.files or prefix_cf in self.symlink_keys:
                raise ValueError(f"archive member conflicts with non-directory parent: {rel!r}")
            if prefix_cf in self.dir_exact and self.dir_exact[prefix_cf] != prefix:
                raise ValueError(f"archive directory case collision: {rel!r}")
            self.dir_exact[prefix_cf] = prefix
            self.parent_dirs.add(prefix_cf)
        if kind == "dir":
            if rel_cf in self.files or rel_cf in self.symlink_keys or rel_cf in self.dirs:
                raise ValueError(f"conflicting or duplicate archive directory: {rel!r}")
            if rel_cf in self.dir_exact and self.dir_exact[rel_cf] != rel:
                raise ValueError(f"archive directory case collision: {rel!r}")
            self.dirs.add(rel_cf)
            self.dir_exact[rel_cf] = rel
            return rel_cf
        if rel_cf in self.files or rel_cf in self.symlink_keys or rel_cf in self.dirs or rel_cf in self.parent_dirs:
            raise ValueError(f"conflicting or duplicate archive member: {rel!r}")
        if kind == "symlink":
            self.symlink_keys.add(rel_cf)
        else:
            self.files.add(rel_cf)
        return rel_cf


@dataclass(frozen=True)
class _FileWriteSpec:
    """Extraction byte budget, execute bit, and rollback list for one extracted file."""

    remaining: int
    is_exec: bool
    created: list[Path]
    mode: int | None = None


@dataclass
class _TarExtractState:
    """Mutable tracking state for one bounded streaming tar extraction."""

    dest: Path
    paths: _ArchivePaths
    created: list[Path]
    max_bytes: int = DEFAULT_ASSET_MAX_BYTES
    extracted_total: int = 0
    member_count: int = 0


def _parse_archive_member_parts(name: str, kind_label: str, allow_empty: bool = False) -> tuple[str, ...]:
    """Validate an archive member path and return normalized relative path segments."""
    if not name or "\x00" in name or "\\" in name or name.startswith("/"):
        raise ValueError(f"unsafe {kind_label} member path: {name!r}")
    if PurePosixPath(name).is_absolute() or PureWindowsPath(name).is_absolute() or PureWindowsPath(name).drive:
        raise ValueError(f"unsafe absolute {kind_label} member path: {name!r}")
    raw_parts = [part for part in name.split("/") if part]
    if not raw_parts:
        raise ValueError(f"unsafe {kind_label} member path: {name!r}")
    for part in raw_parts:
        if part == ".." or ":" in part or PureWindowsPath(part).drive:
            raise ValueError(f"unsafe {kind_label} member segment: {name!r}")
    parts = tuple(part for part in raw_parts if part != ".")
    if not parts and not allow_empty:
        raise ValueError(f"unsafe {kind_label} member path: {name!r}")
    return parts


def _ensure_dir_tracked(dest: Path, parts: tuple[str, ...], created: list[Path]) -> Path:
    """Ensure relative directory ``parts`` exist under ``dest`` without traversing symlinks."""
    current = dest
    for part in parts:
        current = current / part
        if not _is_within_dir(current, dest):
            raise ValueError(f"archive directory escapes extraction destination: {current}")
        if os.path.lexists(current):
            st = os.lstat(current)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                raise ValueError(f"refusing non-directory or symlink parent: {current}")
        else:
            os.mkdir(current, 0o755)
            created.append(current)
    return current


def _rollback_created(created: list[Path]) -> None:
    """Remove newly created extraction files, symlinks, and directories in reverse order."""
    for path in reversed(created):
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            continue
        try:
            os.rmdir(path) if stat.S_ISDIR(st.st_mode) else os.unlink(path)
        except OSError:
            try:
                if not stat.S_ISLNK(st.st_mode):
                    os.chmod(path, 0o700 if stat.S_ISDIR(st.st_mode) else 0o600)
                os.rmdir(path) if stat.S_ISDIR(st.st_mode) else os.unlink(path)
            except OSError:
                pass


def _copy_bounded(src, dst, remaining: int) -> int:
    """Stream bytes from ``src`` to ``dst`` without exceeding ``remaining`` bytes."""
    written = 0
    while True:
        chunk = src.read(min(DOWNLOAD_CHUNK_BYTES, remaining - written + 1))
        if not chunk:
            return written
        written += len(chunk)
        if written > remaining:
            raise ValueError(
                f"archive exceeds maximum extracted size ({remaining} bytes remaining)"
            )
        dst.write(chunk)


def _write_extracted_file(target: Path, src, spec: _FileWriteSpec) -> int:
    """Create a new regular file without following symlinks, stream bounded bytes, and apply mode."""
    if os.path.lexists(target):
        raise ValueError(f"refusing to overwrite existing extraction target: {target}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(target, flags, 0o600)
    except OSError as error:
        if error.errno in (errno.EEXIST, errno.ELOOP):
            raise ValueError(f"unsafe extraction target: {target}") from error
        raise
    spec.created.append(target)
    try:
        with os.fdopen(fd, "wb") as dst:
            fd = -1
            written = _copy_bounded(src, dst, spec.remaining)
            if os.name != "nt":
                file_mode = stat.S_IMODE(spec.mode) if spec.mode is not None else (0o755 if spec.is_exec else 0o644)
                os.fchmod(dst.fileno(), file_mode)
            return written
    finally:
        if fd >= 0:
            os.close(fd)


def _verify_tar_symlink(
    parts: tuple[str, ...],
    linkname: str,
    symlinks: dict[str, tuple[tuple[str, ...], str]],
) -> None:
    """Validate relative tar symlink syntax and verify chained resolution stays inside dest."""
    if (
        not linkname
        or "\x00" in linkname
        or "\\" in linkname
        or ":" in linkname
        or linkname.startswith("/")
        or PurePosixPath(linkname).is_absolute()
        or PureWindowsPath(linkname).is_absolute()
        or PureWindowsPath(linkname).drive
    ):
        raise ValueError(f"unsafe tar symlink target: {'/'.join(parts)!r} -> {linkname!r}")
    current = list(parts[:-1])
    pending = [seg for seg in linkname.split("/") if seg and seg != "."]
    hops = 0
    while pending:
        seg = pending.pop(0)
        if seg == "..":
            if not current:
                raise ValueError(f"tar symlink escapes extraction destination: {'/'.join(parts)!r}")
            current.pop()
            continue
        current.append(seg)
        cur_cf = "/".join(current).casefold()
        if cur_cf in symlinks:
            hops += 1
            if hops > 40:
                raise ValueError(f"tar symlink loop detected: {'/'.join(parts)!r}")
            current.pop()
            target_segs = [s for s in symlinks[cur_cf][1].split("/") if s and s != "."]
            pending = target_segs + pending


def _validate_tar_member(
    member: tarfile.TarInfo,
    state: _TarExtractState,
) -> tuple[tuple[str, ...], str, tarfile.TarInfo] | None:
    """Validate one tar member against ADR-003 data filter and strict security rules."""
    if member.islnk():
        raise ValueError(f"refusing hardlink tar member: {member.name!r}")
    if member.sparse is not None or any(key.startswith("GNU.sparse") for key in member.pax_headers):
        raise ValueError(f"refusing sparse tar member: {member.name!r}")
    if not (member.isreg() or member.isdir() or member.issym()):
        raise ValueError(f"refusing special tar member: {member.name!r}")
    if member.size < 0:
        raise ValueError(f"invalid negative tar member size: {member.name!r}")
    raw_kind = "dir" if member.isdir() else ("symlink" if member.issym() else "file")
    _parse_archive_member_parts(member.name, "tar", allow_empty=(raw_kind == "dir"))
    filtered = tarfile.data_filter(member, str(state.dest))
    if filtered is None:
        return None
    kind = "dir" if filtered.isdir() else ("symlink" if filtered.issym() else "file")
    parts = _parse_archive_member_parts(filtered.name, "tar", allow_empty=(kind == "dir"))
    if not parts:
        return None
    target = state.dest.joinpath(*parts)
    if not _is_within_dir(target, state.dest) or target == state.dest:
        raise ValueError(f"tar member escapes extraction destination: {filtered.name!r}")
    rel_cf = state.paths.register(parts, kind)
    if kind == "symlink":
        state.paths.symlink_targets[rel_cf] = (parts, filtered.linkname)
        if member.linkname != filtered.linkname:
            state.paths.raw_symlink_checks.append((parts, member.linkname))
        for linkname in dict.fromkeys((member.linkname, filtered.linkname)):
            _verify_tar_symlink(parts, linkname, state.paths.symlink_targets)
            resolved = Path(os.path.normpath(os.path.join(str(target.parent), linkname)))
            if not _is_within_dir(resolved, state.dest):
                raise ValueError(f"tar symlink escapes extraction destination: {filtered.name!r}")
    return parts, kind, filtered


def _extract_one_tar_member(
    tf: tarfile.TarFile,
    member: tarfile.TarInfo,
    state: _TarExtractState,
) -> None:
    """Validate and extract one tar member into ``state.dest`` with rollback tracking."""
    validated = _validate_tar_member(member, state)
    if validated is None:
        return
    parts, kind, filtered = validated
    target = state.dest.joinpath(*parts)
    if kind == "dir":
        _ensure_dir_tracked(state.dest, parts, state.created)
        return
    _ensure_dir_tracked(state.dest, parts[:-1], state.created)
    if kind == "symlink":
        if os.path.lexists(target):
            raise ValueError(f"refusing to overwrite existing extraction target: {target}")
        os.symlink(filtered.linkname, target)
        state.created.append(target)
        return
    remaining = state.max_bytes - state.extracted_total
    if filtered.size > remaining:
        raise ValueError(f"tar archive exceeds maximum extracted size ({state.max_bytes} bytes)")
    src = tf.extractfile(filtered)
    if src is None:
        raise ValueError(f"unable to read tar file member: {filtered.name!r}")
    with src:
        spec = _FileWriteSpec(
            remaining=remaining,
            is_exec=bool(filtered.mode & 0o111),
            created=state.created,
            mode=filtered.mode,
        )
        state.extracted_total += _write_extracted_file(target, src, spec)


def _open_bounded_tar_stream(raw, kind: str, max_bytes: int) -> _BoundedStream:
    """Wrap a raw archive file handle in a bounded gzip or xz decompression stream."""
    decomp = gzip.GzipFile(fileobj=raw, mode="rb") if kind in ("tar.gz", "r:gz") else lzma.LZMAFile(raw, mode="rb")
    return _BoundedStream(decomp, max_bytes + _TAR_STREAM_SLACK_BYTES)


def _extract_tar_archive(archive: Path, dest: Path, opts: ExtractOptions) -> None:
    """Safely stream-extract a gzip or xz tar archive with bounded reads and rollback."""
    require_safe_tar_python()
    state = _TarExtractState(dest=dest, paths=_ArchivePaths(), created=[], max_bytes=opts.max_bytes)
    tar_errors = (tarfile.FilterError, tarfile.TarError, EOFError, lzma.LZMAError, zlib.error, gzip.BadGzipFile)
    try:
        with open(archive, "rb") as raw, contextlib.closing(
            _open_bounded_tar_stream(raw, opts.archive_type or "tar.gz", opts.max_bytes)
        ) as bounded:
            with tarfile.open(fileobj=bounded, mode="r|") as tf:
                while (member := tf.next()) is not None:
                    state.member_count += 1
                    if state.member_count > MAX_ARCHIVE_MEMBERS:
                        raise ValueError(f"tar archive exceeds maximum member count ({MAX_ARCHIVE_MEMBERS})")
                    _extract_one_tar_member(tf, member, state)
        for parts, linkname in (*state.paths.symlink_targets.values(), *state.paths.raw_symlink_checks):
            _verify_tar_symlink(parts, linkname, state.paths.symlink_targets)
    except BaseException as error:
        _rollback_created(state.created)
        if isinstance(error, tar_errors):
            raise ValueError(f"unsafe or invalid tar archive: {error}") from error
        raise


def _validate_zip_member(info: zipfile.ZipInfo, dest: Path) -> tuple[tuple[str, ...], bool]:
    """Validate one ZIP member path, mode bits, and containment inside ``dest``."""
    file_type = stat.S_IFMT(info.external_attr >> 16)
    if file_type == stat.S_IFLNK:
        raise ValueError(f"refusing symbolic-link zip member: {info.filename}")
    if file_type not in (0, stat.S_IFREG, stat.S_IFDIR):
        raise ValueError(f"refusing special zip member: {info.filename}")
    if info.is_dir() and file_type == stat.S_IFREG:
        raise ValueError(f"malformed directory zip member: {info.filename}")
    if info.file_size < 0:
        raise ValueError(f"invalid negative zip member size: {info.filename}")
    is_dir = info.is_dir() or file_type == stat.S_IFDIR
    parts = _parse_archive_member_parts(info.filename, "zip", allow_empty=is_dir)
    if parts:
        target = dest.joinpath(*parts)
        if not _is_within_dir(target, dest) or target == dest:
            raise ValueError(f"zip member escapes extraction destination: {info.filename}")
        reject_symlinks(target)
    return parts, is_dir


def _plan_zip_extraction(
    infos: list[zipfile.ZipInfo],
    dest: Path,
    max_bytes: int,
) -> list[tuple[zipfile.ZipInfo, tuple[str, ...], bool]]:
    """Pre-validate ZIP members for count, collisions, paths, and declared size ceiling."""
    if len(infos) > MAX_ARCHIVE_MEMBERS:
        raise ValueError(f"zip archive exceeds maximum member count ({MAX_ARCHIVE_MEMBERS})")
    paths = _ArchivePaths()
    plan: list[tuple[zipfile.ZipInfo, tuple[str, ...], bool]] = []
    declared_total = 0
    for info in infos:
        parts, is_dir = _validate_zip_member(info, dest)
        if not parts:
            continue
        paths.register(parts, "dir" if is_dir else "file")
        if not is_dir:
            declared_total += info.file_size
            if declared_total > max_bytes:
                raise ValueError(
                    f"zip archive exceeds maximum extracted size ({max_bytes} bytes)"
                )
        plan.append((info, parts, is_dir))
    return plan


def _extract_zip_archive(archive: Path, dest: Path, max_bytes: int) -> None:
    """Pre-validate all ZIP members and safely stream-extract into ``dest`` with rollback."""
    created: list[Path] = []
    zip_errors = (
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
        zlib.error,
        lzma.LZMAError,
        EOFError,
        RuntimeError,
        NotImplementedError,
    )
    try:
        with zipfile.ZipFile(archive, "r") as zf:
            plan = _plan_zip_extraction(zf.infolist(), dest, max_bytes)
            extracted_total = 0
            for info, parts, is_dir in plan:
                if is_dir:
                    _ensure_dir_tracked(dest, parts, created)
                    continue
                _ensure_dir_tracked(dest, parts[:-1], created)
                target = dest.joinpath(*parts)
                unix_mode = (info.external_attr >> 16) & 0o777
                spec = _FileWriteSpec(
                    remaining=max_bytes - extracted_total,
                    is_exec=bool(unix_mode & 0o111),
                    created=created,
                )
                with zf.open(info, "r") as src:
                    extracted_total += _write_extracted_file(target, src, spec)
    except BaseException as error:
        _rollback_created(created)
        if isinstance(error, zip_errors):
            raise ValueError(f"unsafe or invalid zip archive: {error}") from error
        raise


def _extract_single_file(archive: Path, dest: Path, max_bytes: int) -> Path:
    """Stream a verified single-file binary atomically into ``dest`` with mode ``0o755``."""
    name = _validate_path_segment(archive.name, "single-file asset name")
    target = reject_symlinks(dest / name)
    if not _is_within_dir(target, dest) or target == dest:
        raise ValueError(f"single-file asset escapes extraction destination: {name!r}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(archive, flags)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise ValueError(f"refusing symbolic-link archive: {archive}") from error
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"single-file asset must be a regular file: {archive}")
        if st.st_size > max_bytes:
            raise ValueError(f"single-file asset exceeds maximum size ({max_bytes} bytes)")
        with os.fdopen(fd, "rb") as src:
            fd = -1
            _atomic_write_via(
                target,
                lambda dst: _copy_bounded(src, dst, max_bytes),
                mode=0o755,
            )
    finally:
        if fd >= 0:
            os.close(fd)
    return target


def extract_archive(archive: Path, dest: Path, archive_type: str | ExtractOptions | None = None) -> Path:
    """Safely extract a tar/zip archive or install a single-file binary into ``dest``.

    Args:
        archive: Non-symlink regular file path to extract or copy.
        dest: Non-symlink destination directory (created if absent).
        archive_type: Optional explicit type string, ``ExtractOptions``, or ``None``.

    Returns:
        ``dest`` for archive types, or ``dest / archive.name`` for ``"single"``.
    """
    if isinstance(archive_type, ExtractOptions):
        raw_type, max_bytes = archive_type.archive_type, archive_type.max_bytes
    else:
        raw_type, max_bytes = archive_type, DEFAULT_ASSET_MAX_BYTES
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError(f"invalid extraction size limit: {max_bytes!r}")
    archive = _stat_regular_file(reject_symlinks(archive), "archive", nofollow=True)
    dest = reject_symlinks(dest)
    if os.path.lexists(dest) and not stat.S_ISDIR(os.lstat(dest).st_mode):
        raise ValueError(f"extraction destination must be a directory: {dest}")
    kind = _resolve_archive_type(archive, raw_type)
    if kind in ("tar.gz", "tar.xz"):
        require_safe_tar_python()
    if kind == "single":
        _validate_path_segment(archive.name, "single-file asset name")
    if not os.path.lexists(dest):
        dest.mkdir(parents=True, exist_ok=True)
        dest = reject_symlinks(dest)
    if kind in ("tar.gz", "tar.xz"):
        _extract_tar_archive(archive, dest, ExtractOptions(archive_type=kind, max_bytes=max_bytes))
        return dest
    if kind == "zip":
        _extract_zip_archive(archive, dest, max_bytes)
        return dest
    return _extract_single_file(archive, dest, max_bytes)


def _validate_layout_segment(segment: str, label: str) -> str:
    """Validate one managed layout path segment (helper name or version)."""
    return _validate_path_segment(segment, f"managed layout {label}", forbid_leading_dot=True)


def _verify_staging_dir(staging_dir: Path) -> None:
    """Confirm ``staging_dir`` still exists as a non-symlink directory."""
    st = os.lstat(staging_dir)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"staging directory is no longer a valid directory: {staging_dir}")


@contextlib.contextmanager
def _promotion_lock(helper_dir: Path):
    """Serialize promotions inside ``helper_dir`` on POSIX via an advisory lock."""
    if fcntl is None or os.name == "nt":
        yield
        return
    lock_path = reject_symlinks(helper_dir / ".promote.lock")
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    fd, locked, acquired = -1, False, False
    try:
        for _ in range(16):
            locked = False
            fd = os.open(lock_path, flags, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                locked = True
                if os.fstat(fd).st_ino == os.lstat(lock_path).st_ino:
                    acquired = True
                    break
            except FileNotFoundError:
                pass
            try:
                if locked:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
                fd, locked = -1, False
        if not acquired:
            raise OSError(f"unable to acquire promotion lock in {helper_dir}")
        yield
    finally:
        if fd >= 0:
            if acquired:
                try:
                    if os.fstat(fd).st_ino == os.lstat(lock_path).st_ino:
                        os.unlink(lock_path)
                except OSError:
                    pass
            try:
                if locked:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


def _promote_staging_dir(helper_dir: Path, staging_dir: Path, version_seg: str) -> Path:
    """Promote ``staging_dir`` by same-parent rename without overwriting existing versions."""
    with _promotion_lock(helper_dir):
        for suffix in range(1, 10000):
            name = version_seg if suffix == 1 else f"{version_seg}-{suffix}"
            final_dir = helper_dir / name
            if not _is_within_dir(final_dir, helper_dir) or final_dir == helper_dir:
                raise ValueError(f"promoted version directory escapes helper root: {final_dir}")
            if os.path.lexists(final_dir):
                continue
            try:
                staging_dir.rename(final_dir)
                return final_dir
            except OSError as error:
                if error.errno in (errno.EEXIST, errno.ENOTEMPTY) or os.path.lexists(final_dir):
                    continue
                raise
    raise OSError(f"unable to allocate unique version directory for {version_seg} in {helper_dir}")


def _relax_entry_perm(path: Path) -> bool:
    """Relax owner permissions on one non-symlink entry; return whether it is a directory."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return False
    is_dir = stat.S_ISDIR(st.st_mode)
    try:
        os.chmod(path, 0o700 if is_dir else 0o600)
    except OSError:
        pass
    return is_dir


def _relax_tree_perms(root: Path) -> None:
    """Walk non-symlink entries under ``root``, relaxing owner perms before descending."""
    if not _relax_entry_perm(root):
        return
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    entry_path = Path(entry.path)
                    if _relax_entry_perm(entry_path):
                        stack.append(entry_path)
        except OSError:
            continue


def _chmod_and_retry_remove(staging_dir: Path, func, path_str: str) -> None:
    """Relax owner permissions on non-symlink entries within ``staging_dir`` and retry safe removals."""
    target = Path(path_str)
    if not _is_within_dir(target, staging_dir):
        return
    try:
        for candidate in (target.parent, target):
            if _is_within_dir(candidate, staging_dir) and os.path.lexists(candidate):
                _relax_entry_perm(candidate)
        if func in (os.unlink, os.rmdir, os.remove):
            func(path_str)
    except OSError:
        pass


def _rmtree_staging(staging_dir: Path) -> None:
    """Remove ``staging_dir`` reliably, relaxing read-only permissions inside it."""
    if not os.path.lexists(staging_dir):
        return
    try:
        shutil.rmtree(staging_dir)
    except PermissionError:
        _relax_tree_perms(staging_dir)
        try:
            if sys.version_info >= (3, 12):
                shutil.rmtree(
                    staging_dir,
                    onexc=lambda func, path, _exc: _chmod_and_retry_remove(staging_dir, func, path),
                )
            else:
                shutil.rmtree(
                    staging_dir,
                    onerror=lambda func, path, _exc_info: _chmod_and_retry_remove(staging_dir, func, path),
                )
        except OSError:
            pass
    except OSError:
        pass


def stage_and_promote(request: StageRequest, populate) -> Path:
    """Stage a managed helper in ``.staging-*`` and promote it by same-parent rename.

    Args:
        request: ``StageRequest`` specifying ``tools_dir``, ``helper``, and ``version``.
        populate: Callable accepting ``staging_dir: Path`` that downloads, extracts,
            and verifies the helper inside ``staging_dir``.

    Returns:
        The promoted version directory ``Path`` under ``<tools_dir>/<helper>/``.

    Raises:
        ValueError: If ``tools_dir``, ``helper``, or ``version`` is invalid or
            traverses a symlink, or if ``populate`` raises ``ValueError``.
        OSError: On directory creation or promotion failures.
    """
    helper_seg = _validate_layout_segment(request.helper, "helper")
    version_seg = _validate_layout_segment(request.version, "version")
    tools_dir = reject_symlinks(request.tools_dir)
    if os.path.lexists(tools_dir) and not stat.S_ISDIR(os.lstat(tools_dir).st_mode):
        raise ValueError(f"managed tools root must be a directory: {tools_dir}")
    helper_dir = reject_symlinks(tools_dir / helper_seg)
    if not _is_within_dir(helper_dir, tools_dir) or helper_dir == tools_dir:
        raise ValueError(f"managed helper directory escapes tools root: {helper_dir}")
    if os.path.lexists(helper_dir) and not stat.S_ISDIR(os.lstat(helper_dir).st_mode):
        raise ValueError(f"managed helper path must be a directory: {helper_dir}")
    helper_dir.mkdir(parents=True, exist_ok=True)
    helper_dir = reject_symlinks(helper_dir)
    staging_dir = Path(tempfile.mkdtemp(prefix=".staging-", dir=helper_dir))
    try:
        populate(staging_dir)
        reject_symlinks(helper_dir)
        _verify_staging_dir(staging_dir)
        return _promote_staging_dir(helper_dir, staging_dir, version_seg)
    except BaseException:
        _rmtree_staging(staging_dir)
        raise


def activate(target: Path | ReceiptTarget, helper_name: str, entry: dict) -> dict:
    """Atomically activate a promoted helper version by writing the v2 receipt entry.

    Args:
        target: Non-symlink receipt ``Path`` or ``ReceiptTarget`` with custom ``tools_dir``.
        helper_name: Catalog or receipt helper name (hyphens normalized to underscores).
        entry: Helper metadata mapping containing at least ``path`` and ``source``.

    Returns:
        The updated v2 receipt mapping persisted to ``target``.

    Raises:
        ValueError: If ``target``, ``helper_name``, or ``entry`` fails validation.
        FileNotFoundError: If ``entry["path"]`` does not exist.
        OSError: If reading or atomically writing the receipt fails.
    """
    return write_entry(target, helper_name, entry)


def atomic_write(target: Path, data: bytes):
    """Write bytes atomically to a non-symlink target path via a sibling temp file.

    Args:
        target: Destination file path that must not traverse or be a symlink.
        data: Raw bytes to persist.

    Returns:
        None.

    Raises:
        ValueError: If ``target`` or any existing parent component is a symlink.
        OSError: If directory creation, temporary file writing, or replacement fails.
    """
    _atomic_write_via(target, lambda handle: handle.write(data))


def _validate_top_level_libreoffice(settings: dict, tools_dir: Path | None) -> Path | None:
    """Validate optional top-level ``libreoffice`` path in a receipt."""
    if "libreoffice" not in settings or settings["libreoffice"] is None:
        return None
    office_path = _parse_abs_receipt_path(settings["libreoffice"], "'libreoffice'")
    if os.pathsep in str(office_path.parent):
        raise ValueError(
            f"receipt 'libreoffice' parent directory must not contain {os.pathsep!r}: {office_path.parent}"
        )
    effective_tools_dir = _resolve_tools_dir(tools_dir)
    enforce_nofollow = _is_within_dir(office_path, effective_tools_dir)
    if enforce_nofollow:
        office_path = reject_symlinks(office_path)
    return _stat_regular_file(office_path, "LibreOffice", nofollow=enforce_nofollow)


def _validate_tessdata_dir(settings: dict) -> Path | None:
    """Validate optional ``tessdata`` directory path in a receipt."""
    if "tessdata" not in settings or settings["tessdata"] is None:
        return None
    tessdata_path = _parse_abs_receipt_path(settings["tessdata"], "'tessdata'")
    tessdata_path = reject_symlinks(tessdata_path)
    try:
        st = os.lstat(tessdata_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"recorded tessdata directory is missing: {tessdata_path}") from None
    if not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"recorded tessdata path must be a directory: {tessdata_path}")
    return tessdata_path


def _collect_run_path_dirs(settings: dict, tools_dir: Path | None) -> list[str]:
    """Validate receipt helpers and return ordered directories to prepend to ``PATH``."""
    office_path = _validate_top_level_libreoffice(settings, tools_dir)
    helpers = settings.get("helpers", {})
    catalog_keys = [receipt_key(name) for name in CATALOG if receipt_key(name) in helpers]
    seen_keys = set(catalog_keys)
    ordered_keys = catalog_keys + [key for key in helpers if key not in seen_keys]
    dirs: list[str] = []
    if office_path is not None and "libreoffice" not in helpers:
        dirs.append(str(office_path.parent))
    for key in ordered_keys:
        entry = helpers[key]
        helper_path = validate_helper_entry(entry, tools_dir=tools_dir)
        if key == "libreoffice" and office_path is not None:
            top_norm = os.path.normcase(os.path.abspath(str(office_path)))
            helper_norm = os.path.normcase(os.path.abspath(str(helper_path)))
            if top_norm != helper_norm:
                raise ValueError("receipt top-level 'libreoffice' disagrees with 'helpers.libreoffice.path'")
        if entry["source"] in OWNED_RECEIPT_SOURCES or key == "libreoffice":
            dirs.append(str(helper_path.parent))
    return list(dict.fromkeys(dirs))


def _normalize_path_entry(item: str) -> str:
    """Normalize one ``PATH`` entry for cross-platform deduplication."""
    cleaned = item.strip('"') if os.name == "nt" else item
    return os.path.normcase(os.path.normpath(cleaned))


def _prepend_path(existing_path: str, candidate_dirs: list[str]) -> str | None:
    """Prepend deduplicated directories absent from ``existing_path``, or return ``None``."""
    existing_norm = (
        {_normalize_path_entry(item) for item in existing_path.split(os.pathsep) if item}
        if existing_path
        else set()
    )
    to_prepend: list[str] = []
    seen_norm = set(existing_norm)
    for directory in candidate_dirs:
        if os.pathsep in directory:
            raise ValueError(f"PATH directory must not contain {os.pathsep!r}: {directory}")
        norm_dir = _normalize_path_entry(directory)
        if norm_dir in seen_norm:
            continue
        seen_norm.add(norm_dir)
        to_prepend.append(directory)
    if not to_prepend:
        return None
    if existing_path:
        return os.pathsep.join([*to_prepend, existing_path])
    return os.pathsep.join(to_prepend)


def run_with_helpers(receipt: Path, command, tools_dir: Path | None = None):
    """Run a command with validated helper ``PATH`` overlays and ``TESSDATA_PREFIX``.

    Args:
        receipt: Path to a non-symlink helper receipt JSON object file.
        command: Non-empty sequence of command arguments to execute.
        tools_dir: Optional managed tools directory used for symlink enforcement.

    Returns:
        Exit status code returned by the child process.

    Raises:
        ValueError: If the receipt, ``tools_dir``, or any helper/``libreoffice``/
            ``tessdata`` field is invalid, relative, non-regular, or traverses symlinks.
        FileNotFoundError: If a recorded helper executable or ``tessdata`` directory
            does not exist.
        OSError: If the receipt cannot be read or the child process cannot be launched.
    """
    validated_tools_dir = _resolve_tools_dir(tools_dir)
    settings = read_v2(receipt)
    env = dict(os.environ)
    candidate_dirs = _collect_run_path_dirs(settings, validated_tools_dir)
    updated_path = _prepend_path(env.get("PATH", ""), candidate_dirs)
    if updated_path is not None:
        env["PATH"] = updated_path
    tessdata_path = _validate_tessdata_dir(settings)
    if tessdata_path is not None:
        env["TESSDATA_PREFIX"] = str(tessdata_path)
    return subprocess.run(command, env=env).returncode


def find_imagemagick(system):
    """Return the absolute path to a verified ImageMagick binary, or ``None``."""
    detected = detect(_host_for_system(system), CATALOG["imagemagick"])
    return detected.path if detected else None


_DEFAULT_FIND_LIBREOFFICE = find_libreoffice
_DEFAULT_FIND_IMAGEMAGICK = find_imagemagick
_DEFAULT_PACKAGE_COMMAND = package_command


def _missing_prerequisite_packages(host: Host, helper: Helper) -> tuple[str, ...]:
    """Return missing Linux prerequisite package names required by ``helper``."""
    if host.system != "Linux" or host.manager is None:
        return ()
    extra: list[str] = []
    for prereq in helper.prerequisites:
        if _which_no_cwd(prereq, host.system) is not None:
            continue
        pkg_spec = PREREQUISITE_PACKAGES.get(prereq, {}).get(host.manager)
        if pkg_spec:
            extra.extend(pkg_spec.packages)
    return tuple(dict.fromkeys(extra))


def _helper_notes(host: Host, helper: Helper) -> tuple[str, ...]:
    """Collect preview-time caveat notes for ``helper`` on ``host``."""
    if host.manager is not None:
        pkg_spec = helper.native.get(host.manager)
        if pkg_spec and pkg_spec.note:
            return (pkg_spec.note,)
    return ()


def _detect_with_compat(host: Host, helper: Helper) -> Detected | None:
    """Detect ``helper`` while honoring legacy monkeypatches in baseline tests."""
    if helper.name == "libreoffice" and find_libreoffice is not _DEFAULT_FIND_LIBREOFFICE:
        found = find_libreoffice(host.system)
        return Detected(path=found, version=None) if found else None
    if helper.name == "imagemagick" and find_imagemagick is not _DEFAULT_FIND_IMAGEMAGICK:
        found = find_imagemagick(host.system)
        return Detected(path=found, version=None) if found else None
    return detect(host, helper)


def _resolve_plan_source(host: Host, helper: Helper, opts: PlanOptions) -> str:
    """Choose the install source for a missing ``helper`` on ``host``."""
    if opts.source is None and package_command is not _DEFAULT_PACKAGE_COMMAND:
        return "native"
    alpaca_source = _effective_alpaca_source(opts)
    if helper.name == "alpacacpp" and alpaca_source is not None:
        return "github" if alpaca_source == "prebuilt" else "build"
    if opts.source is not None:
        return opts.source
    if host.manager is not None:
        return helper.default_source.get(host.manager, "manual")
    return "manual"


def _manual_action_message(host: Host, helper: Helper, selected_source: str) -> str:
    """Return manual-action guidance text for an unsupported or manual plan source."""
    if helper.name == "chromium" and _is_ubuntu_apt_host(host) and selected_source == "native":
        return (
            "Manual action required. Ubuntu packages chromium-browser as a snap transitional "
            "package; install Google Chrome or Chromium manually to reuse it"
        )
    if helper.name == "poppler" and host.manager == "winget" and selected_source == "manual":
        return (
            "Manual action required. Poppler has no official Windows package; install manually "
            "or rerun with --source native to use community build oschwartz10612.Poppler"
        )
    if selected_source == "github":
        return "Manual action required. No GitHub release source is configured for this helper"
    if selected_source == "build":
        return "Manual action required. No source build is configured for this helper"
    if selected_source == "native" and host.manager is not None and helper.native.get(host.manager) is None:
        return f"Manual action required. No native package is configured for {helper.name} on {host.manager}"
    return "Manual action required. This host needs a supported package manager"


def _plan_native_step(host: Host, helper: Helper) -> Step | None:
    """Build a native install ``Step`` for ``helper``, or ``None`` when unavailable."""
    if package_command is not _DEFAULT_PACKAGE_COMMAND:
        legacy_cmd = package_command(host.system, helper.name)
        commands = (tuple(legacy_cmd),) if legacy_cmd else None
    else:
        extra_pkgs = _missing_prerequisite_packages(host, helper)
        commands = native_command(host, helper, extra_packages=extra_pkgs)
    if not commands:
        return None
    return Step(
        helper.name,
        "Install using the system package manager",
        commands=commands,
        source="native",
        notes=_helper_notes(host, helper),
        status="install",
    )


def _is_owned_receipt_path(helper_name: str, detected_path: str, receipt: dict | None) -> str | None:
    """Return the owned receipt source if ``detected_path`` matches an owned entry, else ``None``."""
    entry = _receipt_helper_entry(receipt, helper_name)
    if not isinstance(entry, dict) or entry.get("source") not in OWNED_RECEIPT_SOURCES:
        return None
    recorded = entry.get("path")
    if not isinstance(recorded, str):
        return None
    norm_det = _normalize_for_containment(Path(detected_path))
    norm_rec = _normalize_for_containment(Path(recorded))
    if norm_det == norm_rec or norm_det.parent == norm_rec.parent:
        return entry["source"]
    return None


def _detect_owned_entry(helper: Helper, opts: PlanOptions, host: Host) -> Step | None:
    """Return an ``Available at`` step if an owned receipt binary is healthy and matches ``opts.source``."""
    if opts.update:
        return None
    entry = _receipt_helper_entry(opts.receipt, helper.name)
    if not isinstance(entry, dict) or entry.get("source") not in OWNED_RECEIPT_SOURCES:
        return None
    tools_dir = _resolve_tools_dir(opts.tools_dir, host.system)
    try:
        recorded = validate_helper_entry(entry, tools_dir=tools_dir)
    except FileNotFoundError:
        return None
    if opts.source not in (None, entry["source"]):
        return None
    if helper.name == "alpacacpp":
        alpaca_source = _effective_alpaca_source(opts)
        if alpaca_source is not None:
            wanted_source = "github" if alpaca_source == "prebuilt" else "build"
            if entry["source"] != wanted_source:
                return None
        backend, backend_explicit = _effective_alpaca_backend(opts)
        if backend_explicit and backend not in ("auto", entry.get("backend")):
            return None
        if opts.alpaca_flavor_explicit and opts.alpaca_flavor != entry.get("flavor", "upstream"):
            return None
    ok, _ = _probe_version((str(recorded), *helper.version_argv), marker=helper.marker)
    if not ok:
        return None
    return Step(helper.name, f"Available at {recorded}", source=entry["source"], status="available")


def _probe_cuda_driver(host: Host) -> tuple[int, ...] | None:
    """Probe ``nvidia-smi`` without side effects and return ``(major, minor)`` CUDA version."""
    smi = _which_no_cwd("nvidia-smi", host.system)
    if smi is None and host.system == "Windows":
        sysroot = _valid_abs_env_path("SystemRoot") or r"C:\Windows"
        candidate = Path(sysroot) / "System32" / "nvidia-smi.exe"
        try:
            smi = str(candidate) if candidate.is_file() else None
        except OSError:
            smi = None
    if smi is None:
        return None
    try:
        result = subprocess.run((smi,), capture_output=True, text=True, errors="replace", timeout=8)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    combined = f"{result.stdout or ''}\n{result.stderr or ''}"
    match = _NVIDIA_CUDA_RE.search(combined)
    return (int(match.group(1)), int(match.group(2))) if match else None


def _probe_nvcc(host: Host) -> str | None:
    """Locate ``nvcc`` on PATH, standard CUDA toolkit directories, or ``CUDA_HOME``/``CUDA_PATH``."""
    pathsep = ";" if host.system == "Windows" else os.pathsep
    if found := _which_no_cwd("nvcc", host.system):
        found_abs = os.path.abspath(found)
        if pathsep not in str(Path(found_abs).parent):
            return found_abs
    exe = "nvcc.exe" if host.system == "Windows" else "nvcc"
    candidates: list[Path] = []
    if host.system != "Windows":
        candidates.extend((Path("/usr/local/cuda/bin/nvcc"), Path("/opt/cuda/bin/nvcc")))
    for var in ("CUDA_HOME", "CUDA_PATH"):
        if base := _valid_host_env_path(var, host.system):
            candidates.append(Path(base) / "bin" / exe)
    for candidate in candidates:
        if pathsep in str(candidate.parent):
            continue
        try:
            if candidate.is_file() and (host.system == "Windows" or os.access(candidate, os.X_OK)):
                return os.path.abspath(str(candidate))
        except OSError:
            continue
    return None


def _probe_vulkan_dev_lib(host: Host) -> bool:
    """Return whether unversioned ``libvulkan.so`` link library is present on Linux."""
    if host.system != "Linux":
        return False
    for directory in _LINUX_VULKAN_LIB_DIRS:
        try:
            if (Path(directory) / "libvulkan.so").exists():
                return True
        except OSError:
            continue
    return False


def _probe_vulkan_loader(host: Host) -> bool:
    """Return whether a Vulkan runtime loader library is present on ``host``."""
    if host.system == "Windows":
        sysroot = _valid_abs_env_path("SystemRoot") or r"C:\Windows"
        try:
            return (Path(sysroot) / "System32" / "vulkan-1.dll").is_file()
        except OSError:
            return False
    if host.system == "Linux":
        for directory in _LINUX_VULKAN_LIB_DIRS:
            try:
                if (Path(directory) / "libvulkan.so.1").exists():
                    return True
            except OSError:
                continue
        try:
            return bool(ctypes.util.find_library("vulkan"))
        except OSError:
            return False
    return False


def _probe_compiler(host: Host) -> str | None:
    """Return a detected C++ compiler path (or Xcode CLT path on macOS), else ``None``."""
    if host.system == "Darwin":
        try:
            res = subprocess.run(("xcode-select", "-p"), capture_output=True, text=True, errors="replace", timeout=8)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if res.returncode != 0 or not (res.stdout or "").strip():
            return None
        return _which_no_cwd("clang++", host.system) or _which_no_cwd("c++", host.system) or res.stdout.strip()
    compilers = ("cl", "c++", "g++", "clang++") if host.system == "Windows" else ("c++", "g++", "clang++")
    for name in compilers:
        if found := _which_no_cwd(name, host.system):
            return found
    return None


def probe_llama_env(host: Host) -> LlamaProbe:
    """Run side-effect-free GPU and build toolchain probes for ``llama.cpp`` on ``host``."""
    vulkan_headers = False
    if host.system == "Linux":
        for header in _LINUX_VULKAN_HEADERS:
            try:
                if Path(header).is_file():
                    vulkan_headers = True
                    break
            except OSError:
                continue
    return LlamaProbe(
        cuda_driver=_probe_cuda_driver(host),
        nvcc_path=_probe_nvcc(host),
        vulkan_loader=_probe_vulkan_loader(host),
        glslc_path=_which_no_cwd("glslc", host.system),
        vulkan_headers=vulkan_headers,
        compiler_path=_probe_compiler(host),
        cmake_path=_which_no_cwd("cmake", host.system),
        git_path=_which_no_cwd("git", host.system),
        vulkan_dev_lib=_probe_vulkan_dev_lib(host),
    )


def select_llama_backend(host: Host, requested: str, probe: LlamaProbe) -> str:
    """Select the ``llama.cpp`` compute backend from explicit request or host probes."""
    if requested not in _VALID_LLAMA_BACKENDS:
        raise ValueError(f"unsupported llama.cpp backend: {requested!r}")
    if requested != "auto":
        if requested == "metal" and host.system != "Darwin":
            raise ValueError("llama.cpp backend 'metal' is only supported on macOS")
        return requested
    if host.system == "Darwin":
        arch = _ARCH_NORMALIZATION.get(host.machine.lower(), host.machine.lower())
        return "metal" if arch == "aarch64" else "cpu"
    if probe.cuda_driver is not None:
        return "cuda"
    if probe.vulkan_loader:
        return "vulkan"
    return "cpu"


def _require_verified_asset(asset: ReleaseAsset) -> ReleaseAsset:
    """Confirm ``asset`` uses HTTPS and carries a valid 64-hex SHA-256 digest."""
    if asset.sha256 is None or not SHA256_RE.fullmatch(asset.sha256):
        raise ValueError(f"release asset missing required sha256 digest: {asset.name}")
    if urlparse(asset.url).scheme != "https":
        raise ValueError(f"refusing non-HTTPS release asset URL: {asset.url}")
    return asset


def _llama_prebuilt_platform(host: Host) -> tuple[str, str, str]:
    """Map ``host`` to upstream ``(os_token, arch_token, archive_ext)`` for llama.cpp prebuilts."""
    os_key, arch_key = _normalize_host_platform(host)
    os_map = {"windows": ("win", "zip"), "linux": ("ubuntu", "tar.gz"), "darwin": ("macos", "tar.gz")}
    arch_map = {"x86_64": "x64", "aarch64": "arm64"}
    os_tok, ext = os_map[os_key]
    return os_tok, arch_map[arch_key], ext


def _match_cuda_prebuilt(
    release: Release,
    query: _LlamaAssetQuery,
    plat: tuple[str, str, str],
) -> tuple[ReleaseAsset, ...]:
    """Select the highest driver-compatible CUDA prebuilt archive and matching ``cudart`` archive."""
    if query.cuda_driver is None:
        raise ValueError("cannot select CUDA llama.cpp prebuilt without a detected NVIDIA driver CUDA version")
    os_tok, arch_tok, ext = plat
    build_esc = re.escape(query.build_tag)
    main_re = re.compile(rf"^llama-{build_esc}-bin-{os_tok}-cuda-(\d+(?:\.\d+)*)-{arch_tok}\.{re.escape(ext)}$")
    compatible: list[tuple[tuple[int, ...], str, ReleaseAsset]] = []
    for asset in release.assets:
        if match := main_re.fullmatch(asset.name):
            ver_str = match.group(1)
            ver_tuple = tuple(int(part) for part in ver_str.split("."))
            if ver_tuple <= query.cuda_driver:
                compatible.append((ver_tuple, ver_str, asset))
    if not compatible:
        driver_str = ".".join(str(part) for part in query.cuda_driver)
        raise ValueError(f"no CUDA prebuilt compatible with driver CUDA {driver_str} in {release.tag}")
    best_ver = max(item[0] for item in compatible)
    top = [item for item in compatible if item[0] == best_ver]
    if len(top) > 1:
        raise ValueError(f"ambiguous CUDA prebuilt assets for version {top[0][1]} in {release.tag}")
    _, ver_str, main_asset = top[0]
    cudart_re = re.compile(
        rf"^cudart-llama(?:-{build_esc})?-bin-{os_tok}-cuda-{re.escape(ver_str)}-{arch_tok}\.{re.escape(ext)}$"
    )
    cudart_hits = [asset for asset in release.assets if cudart_re.fullmatch(asset.name)]
    if len(cudart_hits) != 1:
        raise ValueError(f"missing or ambiguous cudart archive for CUDA {ver_str} in {release.tag}")
    return (_require_verified_asset(main_asset), _require_verified_asset(cudart_hits[0]))


def _match_llama_prebuilt_assets(release: Release, query: _LlamaAssetQuery) -> tuple[ReleaseAsset, ...]:
    """Match the verified prebuilt archive(s) for ``query`` inside ``release``."""
    plat = _llama_prebuilt_platform(query.host)
    if query.backend == "cuda":
        return _match_cuda_prebuilt(release, query, plat)
    os_tok, arch_tok, ext = plat
    build_esc = re.escape(query.build_tag)
    ext_esc = re.escape(ext)
    if query.backend == "vulkan":
        pattern = rf"^llama-{build_esc}-bin-{os_tok}-vulkan-{arch_tok}\.{ext_esc}$"
    elif query.backend == "cpu":
        if os_tok == "win":
            pattern = rf"^llama-{build_esc}-bin-win-cpu-{arch_tok}\.zip$"
        else:
            pattern = rf"^llama-{build_esc}-bin-{os_tok}(?:-cpu)?-{arch_tok}\.{ext_esc}$"
    elif query.backend == "metal":
        if os_tok != "macos":
            raise ValueError("llama.cpp backend 'metal' is only supported on macOS")
        pattern = rf"^llama-{build_esc}-bin-macos(?:-metal)?-{arch_tok}\.tar\.gz$"
    else:
        raise ValueError(f"unsupported llama.cpp backend: {query.backend!r}")
    regex = re.compile(pattern)
    hits = [asset for asset in release.assets if regex.fullmatch(asset.name)]
    if len(hits) != 1:
        raise ValueError(f"no unique prebuilt asset for {os_tok}/{query.backend}/{arch_tok} in {release.tag}")
    return (_require_verified_asset(hits[0]),)


def _resolve_llama_prebuilt(
    stable: Release,
    query: _LlamaAssetQuery,
    opener,
) -> tuple[str, tuple[ReleaseAsset, ...]]:
    """Verify ``nightly-tag.txt`` from ``stable`` and resolve its matching ``bNNNNN`` assets."""
    pointers = [asset for asset in stable.assets if asset.name == "nightly-tag.txt"]
    if len(pointers) != 1 or pointers[0].sha256 is None:
        raise ValueError("stable llama.cpp release missing verified nightly-tag.txt pointer")
    ptr = _require_verified_asset(pointers[0])
    raw = verified_download(
        ptr.url,
        ptr.sha256,
        DownloadOptions(limit=1024 * 1024, opener=opener, label="nightly-tag.txt"),
    )
    build_tag = raw.decode("utf-8", errors="strict").strip()
    if not _LLAMA_BUILD_TAG_RE.fullmatch(build_tag):
        raise ValueError(f"malformed llama.cpp nightly-tag.txt build tag: {build_tag!r}")
    build_release = resolve_release_by_tag(ALPACACPP_REPO, build_tag, opener=opener)
    assets = _match_llama_prebuilt_assets(build_release, replace(query, build_tag=build_tag))
    return build_tag, assets


def _llama_cmake_flags(host: Host, backend: str, flavor: str = "upstream") -> tuple[str, ...]:
    """Return verified CMake configure flags for ``backend`` and ``flavor`` on ``host``."""
    safe_flavor = _validate_alpaca_flavor(flavor)
    flags = [
        f"-DALPACA_FLAVOR={safe_flavor}",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DLLAMA_BUILD_COMMON=ON",
        "-DLLAMA_BUILD_TOOLS=ON",
        "-DLLAMA_BUILD_SERVER=ON",
    ]
    if backend == "cpu":
        flags.append("-DGGML_NATIVE=ON")
        if host.system == "Darwin":
            flags.append("-DGGML_METAL=OFF")
    elif backend == "vulkan":
        flags.append("-DGGML_VULKAN=ON")
        if host.system == "Darwin":
            flags.append("-DGGML_METAL=OFF")
    elif backend == "cuda":
        flags.append("-DGGML_CUDA=ON")
    elif backend == "metal":
        pass
    else:
        raise ValueError(f"unsupported Alpaca.cpp backend: {backend!r}")
    if host.system == "Linux":
        flags.extend((
            "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
            "-DCMAKE_INSTALL_RPATH=$ORIGIN",
            "-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON",
        ))
    elif host.system == "Darwin":
        flags.extend((
            "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
            "-DCMAKE_INSTALL_RPATH=@loader_path",
            "-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON",
        ))
    return tuple(flags)


def _llama_toolchain_packages(host: Host, probe: LlamaProbe) -> tuple[tuple[str, ...], str | None]:
    """Return ``(missing_native_packages, manual_guidance)`` for C++/CMake/git build tools."""
    missing = {
        "compiler": probe.compiler_path is None,
        "cmake": probe.cmake_path is None,
        "git": probe.git_path is None,
    }
    if host.system == "Darwin":
        if missing["compiler"]:
            return (), "Install the Xcode Command Line Tools (xcode-select --install) before building alpacacpp"
        pkgs = tuple(name for name in ("cmake", "git") if missing[name])
        if pkgs and host.manager != "brew":
            return (), f"Install missing build tools manually ({', '.join(pkgs)})"
        return pkgs, None
    compiler_pkg = {"apt-get": "build-essential", "dnf": "gcc-c++", "pacman": "base-devel"}.get(host.manager or "")
    if compiler_pkg:
        pkgs_list: list[str] = []
        if missing["compiler"]:
            pkgs_list.append(compiler_pkg)
        if missing["cmake"]:
            pkgs_list.append("cmake")
        if missing["git"]:
            pkgs_list.append("git")
        return tuple(pkgs_list), None
    if any(missing.values()):
        return (), "Install a C++ compiler, CMake, and git manually before building alpacacpp"
    return (), None


def _llama_vulkan_packages(host: Host, probe: LlamaProbe) -> tuple[str, ...]:
    """Return missing Linux Vulkan loader/header/shader-compiler package names."""
    pkgs: list[str] = []
    if host.manager == "apt-get":
        if not probe.vulkan_loader:
            pkgs.append("libvulkan1")
        if not probe.vulkan_headers:
            pkgs.append("libvulkan-dev")
        if not probe.glslc_path:
            pkgs.append("glslc")
    elif host.manager == "dnf":
        if not probe.vulkan_loader:
            pkgs.append("vulkan-loader")
        if not probe.vulkan_dev_lib:
            pkgs.append("vulkan-loader-devel")
        if not probe.vulkan_headers:
            pkgs.append("vulkan-headers")
        if not probe.glslc_path:
            pkgs.append("glslc")
    elif host.manager == "pacman":
        if not probe.vulkan_loader:
            pkgs.append("vulkan-icd-loader")
        if not probe.vulkan_headers:
            pkgs.append("vulkan-headers")
        if not probe.glslc_path:
            pkgs.append("shaderc")
    return tuple(dict.fromkeys(pkgs))


def _format_llama_probe_summary(probe: LlamaProbe) -> str:
    """Format a compact detected-toolchain and GPU SDK summary line for preview notes."""
    driver = ".".join(str(p) for p in probe.cuda_driver) if probe.cuda_driver else "none"
    return (
        f"Detected toolchain — compiler: {probe.compiler_path or 'missing'}, "
        f"cmake: {probe.cmake_path or 'missing'}, git: {probe.git_path or 'missing'}, "
        f"cuda driver: {driver}, nvcc: {probe.nvcc_path or 'missing'}, "
        f"vulkan loader: {'yes' if probe.vulkan_loader else 'no'}, "
        f"vulkan headers: {'yes' if probe.vulkan_headers else 'no'}, "
        f"glslc: {probe.glslc_path or 'missing'}"
    )


def _plan_llama_missing_nvcc(
    host: Host,
    spec: _LlamaBuildSpec,
) -> tuple[tuple[str, ...], Step | None, tuple[str, ...], str | None]:
    """Plan CUDA toolkit packages or manual guidance plus the Vulkan alternative when ``nvcc`` is absent."""
    vulkan_alt = _build_llama_source_step(host, replace(spec, backend="vulkan"))
    if host.manager == "apt-get":
        notes = ["Installing nvidia-cuda-toolkit is a multi-GB download."]
        if host.distro_id == "debian":
            notes.append("Debian requires the non-free APT component for nvidia-cuda-toolkit.")
        return ("nvidia-cuda-toolkit",), vulkan_alt, tuple(notes), None
    if host.manager == "pacman":
        notes = ("Installing cuda is a multi-GB download and installs /opt/cuda/bin/nvcc.",)
        return ("cuda",), vulkan_alt, notes, None
    if host.manager == "dnf":
        manual = (
            "Manual action required. Install the NVIDIA CUDA toolkit manually "
            "(Fedora requires NVIDIA's external repository), or type 'vulkan' to apply the Vulkan alternative."
        )
    else:
        manual = (
            "Manual action required. Install the NVIDIA CUDA toolkit manually, "
            "or type 'vulkan' to apply the Vulkan alternative."
        )
    return (), vulkan_alt, (), manual


def _format_llama_packages(
    host: Host,
    packages: tuple[str, ...],
    alternative: Step | None,
) -> tuple[tuple[tuple[str, ...], ...], Step | None]:
    """Format native package commands for Alpaca.cpp deps, or return a manual fallback ``Step``."""
    if not packages:
        return (), None
    formatted = _format_native_commands(host, _NativeCommandSpec(packages=packages))
    if formatted is not None:
        return formatted, None
    pkg_list = ", ".join(packages)
    manual = Step(
        "alpacacpp",
        f"Manual action required. Install missing build packages as root or with sudo: {pkg_list}",
        source="manual",
        alternative=alternative,
        status="manual",
    )
    return (), manual


def _build_llama_source_step(host: Host, spec: _LlamaBuildSpec) -> Step:
    """Assemble a complete Alpaca.cpp source-build ``Step`` (with optional Vulkan alternative)."""
    safe_flavor = _validate_alpaca_flavor(spec.flavor)
    notes: list[str] = [_format_llama_probe_summary(spec.probe)]
    if safe_flavor == "bonsai":
        notes.append(
            "Bonsai flavor builds PrismML PQ2_0/PTQ1_0 kernels and requires a full Git clone "
            "and Python 3 during CMake configure."
        )
    toolchain_pkgs, manual_reason = _llama_toolchain_packages(host, spec.probe)
    if manual_reason is not None:
        return Step(
            "alpacacpp", f"Manual action required. {manual_reason}", source="manual", notes=tuple(notes), status="manual"
        )
    extra_pkgs: list[str] = list(toolchain_pkgs)
    alternative: Step | None = None
    if spec.backend == "vulkan":
        extra_pkgs.extend(_llama_vulkan_packages(host, spec.probe))
    elif spec.backend == "cuda" and spec.probe.nvcc_path is None:
        cuda_pkgs, alternative, cuda_notes, manual_cuda = _plan_llama_missing_nvcc(host, spec)
        notes.extend(cuda_notes)
        if manual_cuda is not None:
            return Step(
                "alpacacpp", manual_cuda, source="manual", alternative=alternative, notes=tuple(notes), status="manual"
            )
        extra_pkgs.extend(cuda_pkgs)
    commands, manual_step = _format_llama_packages(host, tuple(dict.fromkeys(extra_pkgs)), alternative)
    if manual_step is not None:
        return replace(manual_step, notes=tuple(notes))
    build_plan = LlamaBuildPlan(
        tag=spec.tag,
        commit=spec.commit,
        backend=spec.backend,
        cmake_flags=_llama_cmake_flags(host, spec.backend, safe_flavor),
        targets=ALPACACPP_TARGETS,
        tools_dir=spec.tools_dir,
        nvcc_dir=str(Path(spec.probe.nvcc_path).parent) if spec.probe.nvcc_path else None,
        ref=spec.ref or spec.tag,
        flavor=safe_flavor,
    )
    flavor_suffix = f", {safe_flavor}" if safe_flavor != "upstream" else ""
    action = (
        f"Update {spec.installed_tag} -> {spec.tag} (build {spec.backend}{flavor_suffix})"
        if spec.update and spec.installed_tag
        else f"Build {spec.tag} from source ({spec.backend}{flavor_suffix})"
    )
    return Step(
        "alpacacpp",
        action,
        commands=commands,
        source="build",
        build=build_plan,
        alternative=alternative,
        notes=tuple(notes),
        status="update" if spec.update else "install",
    )


def _resolve_llama_mode(host: Host, options: PlanOptions) -> str:
    """Choose ``'build'`` or ``'prebuilt'`` for ``alpacacpp`` (defaults to ``'build'`` on all OSes)."""
    alpaca_source = _effective_alpaca_source(options)
    if alpaca_source == "prebuilt":
        return "prebuilt"
    if alpaca_source == "build":
        return "build"
    if options.source == "github":
        return "prebuilt"
    if options.update:
        entry = _receipt_helper_entry(options.receipt, "alpacacpp")
        if isinstance(entry, dict) and entry.get("source") == "github":
            return "prebuilt"
        if isinstance(entry, dict) and entry.get("source") == "build":
            return "build"
    return "build"


def _plan_llama_prebuilt_step(
    host: Host,
    spec: _LlamaBuildSpec,
    release_opener: tuple[Release | None, object],
) -> Step:
    """Resolve ``nightly-tag.txt`` and build a prebuilt ``Step``, or gate with manual guidance when absent."""
    release, active_opener = release_opener
    if release is None or not release.assets:
        return Step(
            "alpacacpp",
            f"Manual action required. No prebuilt GitHub release assets are published yet for "
            f"{ALPACACPP_REPO}; rerun with --alpaca-source build (the default) to build from source",
            source="manual",
            status="manual",
        )
    query = _LlamaAssetQuery(host=host, build_tag="", backend=spec.backend, cuda_driver=spec.probe.cuda_driver)
    build_tag, assets = _resolve_llama_prebuilt(release, query, active_opener)
    prebuilt_plan = LlamaPrebuiltPlan(
        tag=spec.tag,
        commit=spec.commit,
        build_tag=build_tag,
        backend=spec.backend,
        assets=assets,
        tools_dir=spec.tools_dir,
    )
    action = (
        f"Update {spec.installed_tag} -> {spec.tag} (prebuilt {build_tag}, {spec.backend})"
        if spec.update and spec.installed_tag
        else f"Install {spec.tag} prebuilt ({build_tag}, {spec.backend})"
    )
    return Step(
        "alpacacpp", action, source="github", build=prebuilt_plan, status="update" if spec.update else "install"
    )


def _offline_llama_step(mode: str, update: bool) -> Step:
    """Return a static offline ``alpacacpp`` step when no HTTP opener is supplied."""
    status = "update" if update else "install"
    if mode == "prebuilt":
        return Step(
            "alpacacpp",
            f"{'Update' if update else 'Install'} from official GitHub release ({ALPACACPP_REPO})",
            source="github",
            status=status,
        )
    return Step(
        "alpacacpp",
        f"{'Update build' if update else 'Build'} from latest Alpaca.cpp release or main commit",
        source="build",
        status=status,
    )


def llama_plan(host: Host, options: PlanOptions, opener=None) -> Step:
    """Plan an Alpaca.cpp source build or gated prebuilt installation/update."""
    active_opener = opener if opener is not None else options.opener
    mode = _resolve_llama_mode(host, options)
    if active_opener is None:
        return _offline_llama_step(mode, options.update)
    entry = _receipt_helper_entry(options.receipt, "alpacacpp")
    owned = entry if isinstance(entry, dict) and entry.get("source") in OWNED_RECEIPT_SOURCES else None
    installed_tag = owned.get("version") if (options.update and owned) else None
    recorded_backend = owned.get("backend") if (options.update and owned) else None
    recorded_flavor = owned.get("flavor", "upstream") if (options.update and owned) else "upstream"
    requested_backend_opt, backend_explicit = _effective_alpaca_backend(options)
    use_recorded = not backend_explicit and isinstance(recorded_backend, str) and bool(recorded_backend)
    requested_backend = recorded_backend if use_recorded else requested_backend_opt
    flavor = _validate_alpaca_flavor(
        options.alpaca_flavor
        if options.alpaca_flavor_explicit or not (options.update and owned)
        else (recorded_flavor if isinstance(recorded_flavor, str) and recorded_flavor else "upstream")
    )
    tag, ref, commit, release = resolve_alpaca_revision(opener=active_opener)
    probe = probe_llama_env(host)
    backend = select_llama_backend(host, requested_backend, probe)
    wanted_source = "github" if mode == "prebuilt" else "build"
    if (
        options.update
        and owned is not None
        and installed_tag == tag
        and wanted_source == owned["source"]
        and (not backend_explicit or backend == recorded_backend)
        and (wanted_source != "build" or flavor == recorded_flavor)
    ):
        return Step("alpacacpp", f"Up to date ({installed_tag})", source=owned["source"], status="up_to_date")
    tools_dir = _require_tools_dir_no_pathsep(_resolve_tools_dir(options.tools_dir, host.system))
    spec = _LlamaBuildSpec(
        tag=tag,
        commit=commit,
        backend=backend,
        probe=probe,
        tools_dir=tools_dir,
        update=options.update,
        installed_tag=installed_tag,
        ref=ref,
        flavor=flavor,
    )
    if mode == "prebuilt":
        return _plan_llama_prebuilt_step(host, spec, (release, active_opener))
    return _build_llama_source_step(host, spec)


alpaca_plan = llama_plan
probe_alpaca_env = probe_llama_env
select_alpaca_backend = select_llama_backend


def _llama_build_env(plan: LlamaBuildPlan) -> dict[str, str]:
    """Build subprocess environment for CMake, adding ``nvcc``'s directory to ``PATH`` for CUDA."""
    env = dict(os.environ)
    if plan.backend != "cuda":
        return env
    live_nvcc = _probe_nvcc(Host(platform.system(), platform.machine(), None, None, False))
    nvcc_dir = str(Path(live_nvcc).parent) if live_nvcc else plan.nvcc_dir
    if nvcc_dir:
        updated = _prepend_path(env.get("PATH", ""), [nvcc_dir])
        if updated is not None:
            env["PATH"] = updated
    return env


def _copy_staged_bin_entry(src_entry: Path, dst_entry: Path, bin_dir: Path) -> None:
    """Copy a regular build artifact or safe in-bundle relative symlink into ``bin_dir``."""
    st = os.lstat(src_entry)
    if stat.S_ISLNK(st.st_mode):
        link_target = os.readlink(src_entry)
        if (
            not link_target
            or "\x00" in link_target
            or os.path.isabs(link_target)
            or "\\" in link_target
            or ":" in link_target
            or PurePosixPath(link_target).is_absolute()
            or PureWindowsPath(link_target).is_absolute()
            or PureWindowsPath(link_target).drive
        ):
            raise ValueError(f"refusing unsafe build symlink {src_entry.name} -> {link_target!r}")
        resolved = Path(os.path.normpath(os.path.join(str(dst_entry.parent), link_target)))
        norm_resolved = _normalize_for_containment(resolved)
        if (
            not _is_within_dir(resolved, bin_dir)
            or norm_resolved == _normalize_for_containment(bin_dir)
            or norm_resolved == _normalize_for_containment(dst_entry)
        ):
            raise ValueError(f"refusing escaping build symlink {src_entry.name} -> {link_target!r}")
        os.symlink(link_target, dst_entry)
        return
    if stat.S_ISREG(st.st_mode):
        shutil.copy2(src_entry, dst_entry)


def _collect_llama_build_outputs(build_dir: Path, bin_dir: Path, targets: tuple[str, ...]) -> Path:
    """Copy built ``llama.cpp`` binaries/libraries into ``bin_dir`` and return staged ``llama-cli``."""
    release_bin = build_dir / "bin" / "Release"
    src_bin = reject_symlinks(release_bin if os.path.lexists(release_bin) else build_dir / "bin")
    if not src_bin.is_dir():
        raise ValueError(f"llama.cpp build output directory missing: {src_bin}")
    bin_dir = reject_symlinks(bin_dir)
    bin_dir.mkdir(parents=True, exist_ok=True)
    for entry in sorted(src_bin.iterdir(), key=lambda p: p.name):
        safe_name = _validate_path_segment(entry.name, "build output")
        _copy_staged_bin_entry(entry, bin_dir / safe_name, bin_dir)
    found: dict[str, Path] = {}
    for target in targets:
        for name in (target, f"{target}.exe"):
            cand = bin_dir / name
            if _is_staged_regular_binary(cand, bin_dir):
                found[target] = cand
                break
        if target not in found:
            raise ValueError(f"expected llama.cpp build target missing: {target}")
    return found["llama-cli"]


def _parse_available_device_lines(text: str) -> list[str] | None:
    """Return indented device lines immediately following an ``Available devices:`` header."""
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        if line.strip().lower() == "available devices:":
            devices: list[str] = []
            for follow in lines[idx + 1 :]:
                if not follow.strip() or not follow[0].isspace():
                    break
                devices.append(follow)
            return devices
    return None


def _smoke_test_llama(cli_path: Path, backend: str) -> None:
    """Run ``llama-cli --version`` and (for GPU backends) ``--list-devices`` inside staging."""
    hint = "Try --alpaca-backend vulkan or --alpaca-backend cpu."
    try:
        ver = subprocess.run((str(cli_path), "--version"), capture_output=True, text=True, errors="replace", timeout=15)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError(f"Alpaca.cpp smoke test (--version) failed: {error}. {hint}") from error
    if ver.returncode != 0:
        raise ValueError(f"Alpaca.cpp smoke test (--version) exited {ver.returncode}. {hint}")
    device_re = _LLAMA_BACKEND_DEVICE_RES.get(backend)
    if device_re is None:
        return
    try:
        devs = subprocess.run(
            (str(cli_path), "--list-devices"), capture_output=True, text=True, errors="replace", timeout=15
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError(f"Alpaca.cpp smoke test (--list-devices) failed: {error}. {hint}") from error
    if devs.returncode != 0:
        raise ValueError(f"Alpaca.cpp smoke test (--list-devices) exited {devs.returncode}. {hint}")
    device_lines = _parse_available_device_lines(devs.stdout or "")
    if device_lines is None:
        device_lines = _parse_available_device_lines(devs.stderr or "") or []
    if not any(device_re.match(line) for line in device_lines):
        raise ValueError(f"Alpaca.cpp smoke test found zero {backend} devices. {hint}")


def _merge_extra_staging_tree(src_root: Path, dst_dir: Path) -> None:
    """Safely merge regular files and in-bundle symlinks from an auxiliary archive into ``dst_dir``."""
    dst_dir = reject_symlinks(dst_dir)
    stack = [src_root]
    while stack:
        current = stack.pop()
        for entry in sorted(current.iterdir(), key=lambda p: p.name):
            st = os.lstat(entry)
            if stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode):
                stack.append(entry)
                continue
            safe_name = _validate_path_segment(entry.name, "prebuilt file")
            target = dst_dir / safe_name
            if not _is_within_dir(target, dst_dir) or target.parent != dst_dir:
                raise ValueError(f"auxiliary prebuilt file escapes destination: {entry.name}")
            if os.path.lexists(target):
                continue
            if stat.S_ISLNK(st.st_mode):
                _copy_staged_bin_entry(entry, target, dst_dir)
            elif stat.S_ISREG(st.st_mode):
                entry.replace(target)


def _stage_prebuilt_extras(staging: Path, cli_dir: Path, extras_opener: tuple[tuple[ReleaseAsset, ...], object]) -> None:
    """Download, verify, extract, and merge auxiliary prebuilt archives (such as ``cudart``)."""
    extras, opener = extras_opener
    for extra in extras:
        dl_opts = DownloadOptions(limit=LLAMACPP_ASSET_MAX_BYTES, opener=opener, label=extra.name)
        extra_dl = verified_download_file(staging / extra.name, extra, dl_opts)
        extra_dir = Path(tempfile.mkdtemp(prefix=".extra-", dir=staging))
        try:
            extract_archive(extra_dl, extra_dir, ExtractOptions(max_bytes=LLAMACPP_ASSET_MAX_BYTES))
            extra_dl.unlink()
            _merge_extra_staging_tree(extra_dir, cli_dir)
        finally:
            _rmtree_staging(extra_dir)


def _clone_and_verify_llama_source(
    src_dir: Path,
    ref: str,
    expected_commit: str,
    shallow: bool = True,
) -> None:
    """Clone ``ref`` with ``--no-checkout``, verify ``HEAD`` commit, then checkout safely."""
    git_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    git_guard = ("-c", f"core.hooksPath={os.devnull}", "-c", "submodule.recurse=false")
    depth_args = ("--depth", "1") if shallow else ()
    subprocess.run(
        (
            "git", *git_guard, "-c", "protocol.file.allow=never",
            "clone", "--no-checkout", *depth_args, "--branch", ref, "--", ALPACACPP_GIT_URL, str(src_dir),
        ),
        check=True, env=git_env,
    )
    rev = subprocess.run(
        ("git", "-C", str(src_dir), "rev-parse", "HEAD"),
        capture_output=True, text=True, errors="replace", check=True, timeout=15, env=git_env,
    )
    actual_commit = (rev.stdout or "").strip().lower()
    if not _COMMIT_SHA_RE.fullmatch(actual_commit) or not hmac.compare_digest(actual_commit, expected_commit):
        raise ValueError(f"Alpaca.cpp commit mismatch for {ref}: expected {expected_commit}, got {actual_commit}")
    subprocess.run(
        ("git", *git_guard, "-C", str(src_dir), "checkout", "--force", "HEAD"),
        check=True, env=git_env,
    )


def _apply_llama_source_build(plan: LlamaBuildPlan, target_obj: ReceiptTarget) -> Path:
    """Clone, verify commit, build ``extensionalities/``, smoke test, promote, and activate."""
    tag = _validate_llama_tag(plan.tag)
    ref = _validate_llama_tag(plan.ref or plan.tag)
    flavor = _validate_alpaca_flavor(plan.flavor)
    expected_commit = plan.commit.lower()
    if not _COMMIT_SHA_RE.fullmatch(expected_commit):
        raise ValueError(f"invalid expected Alpaca.cpp commit SHA: {plan.commit!r}")
    _require_tools_dir_no_pathsep(plan.tools_dir)
    staged_rel: list[Path] = []

    def _populate(staging: Path) -> None:
        src_dir, build_dir, bin_dir = staging / "src", staging / "build", staging / "bin"
        _clone_and_verify_llama_source(src_dir, ref, expected_commit, shallow=(flavor != "bonsai"))
        cmake_src = src_dir / "extensionalities"
        if not (cmake_src / "CMakeLists.txt").is_file():
            raise ValueError(f"Alpaca.cpp checkout missing extensionalities/CMakeLists.txt for {ref}")
        if flavor == "bonsai" and not (cmake_src / "bonsai" / "manifest.json").is_file():
            raise ValueError(
                f"Alpaca.cpp revision {tag} does not include extensionalities/bonsai/manifest.json "
                "required for --alpaca-flavor bonsai"
            )
        build_env = _llama_build_env(plan)
        subprocess.run(
            ("cmake", "-S", str(cmake_src), "-B", str(build_dir), *plan.cmake_flags),
            check=True,
            env=build_env,
        )
        jobs = str(os.cpu_count() or 1)
        subprocess.run(
            ("cmake", "--build", str(build_dir), "--config", "Release", "--target", *plan.targets, "-j", jobs),
            check=True, env=build_env,
        )
        cli_path = _collect_llama_build_outputs(build_dir, bin_dir, plan.targets)
        _rmtree_staging(src_dir)
        _rmtree_staging(build_dir)
        _smoke_test_llama(cli_path, plan.backend)
        staged_rel.append(cli_path.relative_to(staging))

    stage_ver = _alpaca_stage_version(tag, flavor)
    final_dir = stage_and_promote(StageRequest(plan.tools_dir, "alpacacpp", stage_ver), _populate)
    try:
        final_cli = _stat_regular_file(reject_symlinks(final_dir / staged_rel[0]), "alpacacpp", nofollow=True)
        entry = {
            "path": str(final_cli),
            "source": "build",
            "version": tag,
            "ref": ref,
            "commit": expected_commit,
            "backend": plan.backend,
            "flavor": flavor,
            "build_flags": list(plan.cmake_flags),
        }
        activate(target_obj, "alpacacpp", entry)
    except BaseException:
        _rmtree_staging(final_dir)
        raise
    return final_cli


def _apply_llama_prebuilt(plan: LlamaPrebuiltPlan, target_obj: ReceiptTarget, opener=None) -> Path:
    """Download, verify, extract, smoke test, promote, and activate a prebuilt Alpaca.cpp release."""
    tag = _validate_llama_tag(plan.tag)
    build_tag = _validate_llama_tag(plan.build_tag)
    expected_commit = plan.commit.lower()
    if not _COMMIT_SHA_RE.fullmatch(expected_commit) or not plan.assets:
        raise ValueError("invalid Alpaca.cpp prebuilt plan")
    _require_tools_dir_no_pathsep(plan.tools_dir)
    staged_rel: list[Path] = []

    def _populate(staging: Path) -> None:
        main_asset = plan.assets[0]
        dl_opts = DownloadOptions(limit=ALPACACPP_ASSET_MAX_BYTES, opener=opener, label=main_asset.name)
        main_dl = verified_download_file(staging / main_asset.name, main_asset, dl_opts)
        extract_archive(main_dl, staging, ExtractOptions(max_bytes=ALPACACPP_ASSET_MAX_BYTES))
        main_dl.unlink()
        cli_names = ("llama-cli.exe", "llama-cli") if os.name == "nt" else ("llama-cli", "llama-cli.exe")
        rel_cli = _find_staged_binary(staging, cli_names, "Linux")
        cli_path = staging / rel_cli
        _stage_prebuilt_extras(staging, cli_path.parent, (plan.assets[1:], opener))
        if os.name != "nt":
            os.chmod(cli_path, 0o755)
        _smoke_test_llama(cli_path, plan.backend)
        staged_rel.append(rel_cli)

    final_dir = stage_and_promote(StageRequest(plan.tools_dir, "alpacacpp", build_tag), _populate)
    try:
        final_cli = _stat_regular_file(reject_symlinks(final_dir / staged_rel[0]), "alpacacpp", nofollow=True)
        entry = {
            "path": str(final_cli),
            "source": "github",
            "version": tag,
            "commit": expected_commit,
            "build": build_tag,
            "backend": plan.backend,
            "assets": [{"name": asset.name, "sha256": asset.sha256} for asset in plan.assets],
        }
        activate(target_obj, "alpacacpp", entry)
    except BaseException:
        _rmtree_staging(final_dir)
        raise
    return final_cli


def llama_build(step: Step, receipt_target: Path | ReceiptTarget, opener=None) -> Path:
    """Execute a planned Alpaca.cpp source build or prebuilt install and activate the receipt."""
    plan = step.build
    if not isinstance(plan, (LlamaBuildPlan, LlamaPrebuiltPlan)):
        raise ValueError("llama_build requires a Step with LlamaBuildPlan or LlamaPrebuiltPlan")
    target_obj = (
        receipt_target
        if isinstance(receipt_target, ReceiptTarget)
        else ReceiptTarget(receipt_target, plan.tools_dir)
    )
    if isinstance(plan, LlamaBuildPlan):
        return _apply_llama_source_build(plan, target_obj)
    return _apply_llama_prebuilt(plan, target_obj, opener=opener)


alpaca_build = llama_build


def _plan_github_step(host: Host, helper: Helper, opts: PlanOptions) -> Step:
    """Build a GitHub release install or update ``Step`` with validated tag and tools_dir."""
    spec = helper.github
    verb = "Update" if opts.update else "Install"
    status = "update" if opts.update else "install"
    if spec is None:
        return Step(helper.name, f"{verb} from official GitHub release", source="github", status=status)
    if opts.opener is None:
        noun = "GitHub release" if opts.update else "official GitHub release"
        return Step(helper.name, f"{verb} from {noun} ({spec.repo})", source="github", status=status)
    release = resolve_release(spec.repo, opener=opts.opener)
    tag = _validate_layout_segment(release.tag, "version")
    entry = (opts.receipt or {}).get("helpers", {}).get(receipt_key(helper.name))
    installed = (entry.get("version") if isinstance(entry, dict) else None) or "unknown"
    if opts.update and installed == tag:
        return Step(helper.name, f"Up to date ({installed})", source="github", status="up_to_date")
    asset = match_asset(release, spec, host)
    tools_dir = _require_tools_dir_no_pathsep(_resolve_tools_dir(opts.tools_dir, host.system))
    download = PlannedDownload(
        repo=spec.repo,
        tag=tag,
        asset=asset,
        tools_dir=tools_dir,
        archive_type=spec.archive_type,
    )
    action = f"Update {installed} -> {tag}" if opts.update else f"Install {tag} from GitHub release ({spec.repo})"
    return Step(helper.name, action, source="github", downloads=(download,), status=status)


def _plan_update_step(host: Host, helper: Helper, opts: PlanOptions) -> Step | None:
    """Plan an ownership-scoped update for ``helper``, or return ``None`` for normal install."""
    entry = _receipt_helper_entry(opts.receipt, helper.name)
    if entry is None:
        if _detect_with_compat(host, helper) is not None:
            return Step(helper.name, "Externally managed — skipped", source="detected", status="skipped")
        return None
    source = entry.get("source")
    if source == "detected":
        return Step(helper.name, "Externally managed — skipped", source="detected", status="skipped")
    if source == "native":
        cmds = native_upgrade_command(host, helper)
        if cmds:
            return Step(
                helper.name,
                "Upgrade using the system package manager",
                commands=cmds,
                source="native",
                notes=_helper_notes(host, helper),
                status="update",
            )
        return Step(helper.name, _manual_action_message(host, helper, "native"), source="manual", status="manual")
    if helper.name == "alpacacpp" and source in OWNED_RECEIPT_SOURCES:
        return llama_plan(host, opts, opts.opener)
    if source == "github":
        return _plan_github_step(host, helper, opts)
    if source == "build":
        return Step(helper.name, "Update build from latest release or main commit", source="build", status="update")
    return None


def plan_helper(host: Host, helper: Helper, options: PlanOptions | None = None) -> Step:
    """Plan detection, installation, or update for one catalog ``helper`` on ``host``.

    Args:
        host: Resolved ``Host`` metadata.
        helper: Catalog ``Helper`` specification.
        options: Optional ``PlanOptions`` controlling source overrides and settings.

    Returns:
        A frozen ``Step`` describing the detected path, install/upgrade commands,
        downloads, or manual action.
    """
    opts = options if options is not None else PlanOptions()
    if opts.update:
        if update_step := _plan_update_step(host, helper, opts):
            return update_step
        opts = replace(opts, update=False)

    if owned_step := _detect_owned_entry(helper, opts, host):
        return owned_step

    detected = _detect_with_compat(host, helper)
    if detected is not None:
        owned_source = _is_owned_receipt_path(helper.name, detected.path, opts.receipt)
        if owned_source is None:
            return Step(helper.name, f"Available at {detected.path}", source="detected", status="available")

    selected_source = _resolve_plan_source(host, helper, opts)
    if selected_source == "native":
        if step := _plan_native_step(host, helper):
            return step
    elif helper.name == "alpacacpp" and selected_source in ("build", "github"):
        return llama_plan(host, opts, opts.opener)
    elif selected_source == "github" and (
        helper.github is not None or "github" in helper.default_source.values()
    ):
        return _plan_github_step(host, helper, opts)
    return Step(helper.name, _manual_action_message(host, helper, selected_source), source="manual", status="manual")


def plan(helper, system):
    """Plan setup for a named ``helper`` on ``system`` (compatibility wrapper)."""
    return plan_helper(_host_for_system(system), CATALOG[canonical_helper_name(helper)], PlanOptions())


def _is_apt_update_command(command: tuple[str, ...]) -> bool:
    """Return whether ``command`` is an ``apt-get update`` invocation."""
    return len(command) >= 2 and command[-1] == "update" and Path(command[-2]).name == "apt-get"


def _dedupe_apt_update(steps: list[Step]) -> tuple[Step, ...]:
    """Keep at most one ``apt-get update`` command across a sequence of steps."""
    seen_update = False
    deduped: list[Step] = []
    for step in steps:
        kept: list[tuple[str, ...]] = []
        for command in step.commands:
            if _is_apt_update_command(command):
                if seen_update:
                    continue
                seen_update = True
            kept.append(command)
        if len(kept) != len(step.commands):
            step = replace(step, commands=tuple(kept))
        deduped.append(step)
    return tuple(deduped)


def _split_run_args(raw_argv: list[str]) -> tuple[list[str], list[str] | None]:
    """Split CLI arguments at the ``--run`` option and extract the trailing command.

    Walks ``raw_argv`` while skipping values consumed by flags in ``_VALUE_FLAGS``,
    stops scanning if a bare ``--`` appears before ``--run``, and strips at
    most one leading ``--`` separator immediately after ``--run``.

    Args:
        raw_argv: Sequence of raw CLI argument strings without the program name.

    Returns:
        A ``(before, run_command)`` tuple where ``before`` contains tokens
        preceding ``--run`` and ``run_command`` is the command token list (or
        ``None`` when ``--run`` was not provided as an option).

    Raises:
        None.
    """
    index = 0
    while index < len(raw_argv):
        token = raw_argv[index]
        if token == "--":
            break
        if token in _VALUE_FLAGS:
            index += 2
            continue
        if token == "--run":
            before = raw_argv[:index]
            after = raw_argv[index + 1:]
            if after and after[0] == "--":
                after = after[1:]
            return before, after
        if token.startswith("--run="):
            before = raw_argv[:index]
            value = token.split("=", 1)[1]
            after = ([value] if value else []) + raw_argv[index + 1:]
            if after and after[0] == "--":
                after = after[1:]
            return before, after
        index += 1
    return raw_argv, None


@dataclass(frozen=True)
class _ApplyContext:
    """Bundled plan display and execution state for ``main``."""

    host: Host
    helpers: tuple[str, ...]
    steps: tuple[Step, ...]
    commands: tuple[tuple[str, ...], ...]
    receipt: Path
    tessdata: Path
    languages: tuple[str, ...]
    missing: tuple[str, ...]
    sha256_overrides: dict[str, str]
    record: bool
    tools_dir: Path | None = None
    opener: object | None = None
    update: bool = False
    raw_steps: tuple[Step, ...] = ()


@dataclass(frozen=True)
class _GithubStageSpec:
    """Inputs for staging and verifying one GitHub release download."""

    helper: Helper
    download: PlannedDownload
    host: Host
    opener: object | None = None


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``install-helpers.py``."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("helpers", nargs="*", choices=(*CATALOG.keys(), *HELPER_ALIASES.keys()))
    parser.add_argument("--apply", action="store_true", help="Ask for approval before applying the displayed plan")
    parser.add_argument("--receipt", type=Path, default=Path.home() / ".config/glassbox/helpers.json")
    parser.add_argument("--tessdata-dir", type=Path, help="Destination for selected Tesseract language packs")
    parser.add_argument(
        "--tess-lang",
        action="append",
        default=[],
        metavar="CODE",
        help="Download a tessdata_fast language pack. Repeat for several languages",
    )
    parser.add_argument(
        "--tess-sha256",
        action="append",
        default=[],
        metavar="CODE=HEX",
        help="Expected SHA-256 hex digest for a downloaded language pack. Repeat per language",
    )
    parser.add_argument("--update", action="store_true", help="Preview or apply updates for installed helpers")
    parser.add_argument("--prune", action="store_true", help="Preview or remove older managed tool versions")
    parser.add_argument(
        "--source",
        choices=("native", "github"),
        help="Override the default install source for requested helpers",
    )
    parser.add_argument("--tools-dir", type=Path, help="Directory for managed tool installs")
    parser.add_argument(
        "--alpaca-backend",
        dest="alpaca_backend",
        choices=("auto", "cpu", "vulkan", "cuda", "metal"),
        default=None,
        help="Backend to select when building or installing Alpaca.cpp",
    )
    parser.add_argument(
        "--llama-backend",
        dest="alpaca_backend",
        choices=("auto", "cpu", "vulkan", "cuda", "metal"),
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--alpaca-source",
        dest="alpaca_source",
        choices=("build", "prebuilt"),
        help="Override the default install source for Alpaca.cpp",
    )
    parser.add_argument(
        "--llama-source",
        dest="alpaca_source",
        choices=("build", "prebuilt"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--alpaca-flavor",
        choices=("upstream", "bonsai"),
        default=None,
        help="Alpaca.cpp engine flavor to build (upstream or bonsai; defaults to upstream)",
    )
    parser.add_argument("--run", nargs=argparse.REMAINDER, help="Launch a command with the saved helper environment")
    return parser


def _is_invalid_run_combo(args: argparse.Namespace, run_command: list[str]) -> bool:
    """Return whether ``--run`` was paired with empty command or install options."""
    return (
        not run_command
        or bool(args.helpers)
        or args.apply
        or bool(args.tess_lang)
        or bool(args.tess_sha256)
        or args.tessdata_dir is not None
        or args.update
        or args.prune
        or args.source is not None
        or args.alpaca_source is not None
        or args.alpaca_backend is not None
        or args.alpaca_flavor is not None
    )


def _is_invalid_prune_combo(args: argparse.Namespace) -> bool:
    """Return whether ``--prune`` was paired with incompatible install or update flags."""
    return (
        args.update
        or bool(args.tess_lang)
        or bool(args.tess_sha256)
        or args.tessdata_dir is not None
        or args.source is not None
        or args.alpaca_source is not None
        or args.alpaca_backend is not None
        or args.alpaca_flavor is not None
    )


def _print_step_details(step: Step, indent: str = "  ") -> None:
    """Print commands, downloads, Alpaca.cpp build/prebuilt metadata, notes, and alternatives."""
    for command in step.commands:
        print(f"{indent}{list(command)!r}")
    for download in step.downloads:
        dest = download.tools_dir / step.helper / download.tag
        print(f"{indent}release: {download.tag} ({download.asset.name})")
        print(f"{indent}url: {download.asset.url}")
        print(f"{indent}sha256: {download.asset.sha256}")
        print(f"{indent}dest: {dest}")
    if isinstance(step.build, LlamaBuildPlan):
        ref = step.build.ref or step.build.tag
        ref_kind = "tag" if ref == step.build.tag else "branch"
        stage_ver = _alpaca_stage_version(step.build.tag, step.build.flavor)
        print(f"{indent}source: {ALPACACPP_GIT_URL} {ref_kind} {ref} (commit {step.build.commit[:12]})")
        print(f"{indent}flavor: {step.build.flavor}")
        print(f"{indent}backend: {step.build.backend}")
        print(f"{indent}cmake source: extensionalities")
        print(f"{indent}cmake flags: {' '.join(step.build.cmake_flags)}")
        print(f"{indent}targets: {', '.join(step.build.targets)}")
        print(f"{indent}dest: {step.build.tools_dir / step.helper / stage_ver}")
    elif isinstance(step.build, LlamaPrebuiltPlan):
        print(
            f"{indent}release: {step.build.tag} (commit {step.build.commit[:12]}, "
            f"build {step.build.build_tag}, backend {step.build.backend})"
        )
        for asset in step.build.assets:
            print(f"{indent}asset: {asset.name}")
            print(f"{indent}url: {asset.url}")
            print(f"{indent}sha256: {asset.sha256}")
        print(f"{indent}dest: {step.build.tools_dir / step.helper / step.build.build_tag}")
    for note in step.notes:
        print(f"{indent}Note: {note}")
    if isinstance(step.alternative, Step):
        print(f"{indent}Vulkan alternative: {step.alternative.action}")
        _print_step_details(step.alternative, indent=indent + "  ")


def _print_plan(ctx: _ApplyContext) -> None:
    """Print the preview of planned helper steps, tessdata packs, and receipt target."""
    for step in ctx.steps:
        print(f"{step.helper} — {step.action}")
        _print_step_details(step)
    for code in ctx.languages:
        suffix = f"download {TESSDATA_BASE}/{code}.traineddata" if code in ctx.missing else "already available"
        print(f"tessdata {code} — {suffix} in {ctx.tessdata}")
    if ctx.record:
        print(f"Save parse environment to {ctx.receipt}")


def _canonical_binary_name(binary: str, system: str) -> str:
    """Return the platform executable filename (appending ``.exe`` on Windows)."""
    if system == "Windows" and not binary.lower().endswith(".exe"):
        return f"{binary}.exe"
    return binary


def _is_staged_regular_binary(candidate: Path, staging: Path) -> bool:
    """Return whether ``candidate`` is a non-symlink regular file strictly inside ``staging``."""
    if not _is_within_dir(candidate, staging) or not os.path.lexists(candidate):
        return False
    try:
        reject_symlinks(candidate)
        st = os.lstat(candidate)
    except (ValueError, OSError):
        return False
    return stat.S_ISREG(st.st_mode)


def _find_staged_binary(staging: Path, binaries: tuple[str, ...], system: str) -> Path:
    """Locate the expected staged regular binary and return its path relative to ``staging``."""
    names = tuple(_canonical_binary_name(name, system) for name in binaries)
    subdirs: list[Path] = []
    for entry in sorted(staging.iterdir(), key=lambda p: p.name):
        st = os.lstat(entry)
        if stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode):
            subdirs.append(entry)
    candidates: list[Path] = []
    for exe in names:
        candidates.append(staging / exe)
        candidates.append(staging / "bin" / exe)
        for subdir in subdirs:
            candidates.append(subdir / exe)
            candidates.append(subdir / "bin" / exe)
    for candidate in candidates:
        if _is_staged_regular_binary(candidate, staging):
            return candidate.relative_to(staging)
    raise ValueError(f"expected binary {names!r} not found in staged release")


def _extract_or_place_single(staging: Path, downloaded: Path, spec: _GithubStageSpec) -> None:
    """Extract a downloaded archive into ``staging`` or move a single binary to its canonical name."""
    is_archive = (
        (_infer_archive_type(downloaded.name) is not None)
        if spec.download.archive_type == "auto"
        else spec.download.archive_type != "single"
    )
    if is_archive:
        archive_type = None if spec.download.archive_type == "auto" else spec.download.archive_type
        extract_archive(downloaded, staging, archive_type=archive_type)
        downloaded.unlink()
        return
    canonical = _canonical_binary_name(spec.helper.github.binaries[0], spec.host.system)
    target = reject_symlinks(staging / canonical)
    if downloaded != target:
        if os.path.lexists(target):
            raise ValueError(f"refusing to overwrite existing staged file: {target}")
        downloaded.replace(target)
    if os.name != "nt":
        os.chmod(target, 0o755)


def _apply_github_step(ctx: _ApplyContext, step: Step) -> None:
    """Download, stage, verify, promote, and activate one planned GitHub release helper."""
    helper = CATALOG[step.helper]
    download = step.downloads[0]
    spec = _GithubStageSpec(helper=helper, download=download, host=ctx.host, opener=ctx.opener)
    staged_rel: list[Path] = []

    def _populate(staging: Path) -> None:
        dl_opts = DownloadOptions(opener=spec.opener, label=download.asset.name)
        downloaded = verified_download_file(staging / download.asset.name, download.asset, dl_opts)
        _extract_or_place_single(staging, downloaded, spec)
        rel_bin = _find_staged_binary(staging, helper.github.binaries, ctx.host.system)
        staged_bin = staging / rel_bin
        if os.name != "nt":
            os.chmod(staged_bin, 0o755)
        ok, _ = _probe_version((str(staged_bin), *helper.version_argv), marker=helper.marker)
        if not ok:
            raise ValueError(f"staged {helper.name} binary failed version verification")
        staged_rel.append(rel_bin)

    final_dir = stage_and_promote(StageRequest(download.tools_dir, helper.name, download.tag), _populate)
    try:
        final_bin = _stat_regular_file(reject_symlinks(final_dir / staged_rel[0]), helper.name, nofollow=True)
        entry = {
            "path": str(final_bin),
            "source": "github",
            "version": download.tag,
            "assets": [{"name": download.asset.name, "sha256": download.asset.sha256}],
        }
        activate(ReceiptTarget(ctx.receipt, download.tools_dir), helper.name, entry)
    except BaseException:
        _rmtree_staging(final_dir)
        raise
    print(f"Installed {helper.name} {download.tag} at {final_bin}")
    print(f"PATH hint: add {final_bin.parent} to PATH or run with --run")


def _apply_github_steps(ctx: _ApplyContext) -> bool:
    """Execute each planned GitHub download step independently; return whether any failed."""
    failed = False
    for step in ctx.steps:
        if not step.downloads:
            continue
        try:
            _apply_github_step(ctx, step)
        except (ValueError, OSError) as error:
            print(f"{step.helper}: {error}", file=sys.stderr)
            failed = True
    return failed


def _record_one_helper(
    ctx: _ApplyContext,
    name: str,
    step: Step | None,
) -> tuple[dict[str, str] | None, bool]:
    """Detect and validate one applied helper; return ``(entry, missing)``."""
    if step is not None and (
        step.source not in ("detected", "native")
        or (ctx.update and step.source == "detected")
    ):
        return None, False
    detected = _detect_with_compat(ctx.host, CATALOG[name])
    if detected is None:
        label = "LibreOffice" if name == "libreoffice" else name
        print(f"{label} was not found after setup.", file=sys.stderr)
        return None, True
    source = "detected" if step is not None and step.source == "detected" else "native"
    entry: dict[str, str] = {"path": detected.path, "source": source}
    if detected.version:
        entry["version"] = detected.version
    validated = validate_helper_entry(entry, tools_dir=ctx.tools_dir)
    entry["path"] = str(validated)
    if name == "libreoffice":
        print(f"LibreOffice executable: {validated}")
    return entry, False


def _read_existing_receipt(receipt: Path) -> dict | None:
    """Read an existing v1/v2 receipt, or return ``None`` if absent."""
    try:
        return read_v2(receipt)
    except FileNotFoundError:
        return None


def _record_apply_receipt(ctx: _ApplyContext) -> bool:
    """Persist post-apply helper and tessdata settings; return whether any helper failed."""
    existing = _read_existing_receipt(ctx.receipt)
    settings = {} if existing is None else existing
    step_by_helper = {step.helper: step for step in ctx.steps}
    missing_helper = False
    wrote_helper = False
    updated = False
    first_error: Exception | None = None
    for name in ctx.helpers:
        try:
            entry, missing = _record_one_helper(ctx, name, step_by_helper.get(name))
        except (ValueError, FileNotFoundError) as error:
            print(f"{name}: {error}", file=sys.stderr)
            missing_helper = True
            if first_error is None:
                first_error = error
            continue
        if missing:
            missing_helper = True
        elif entry is not None:
            settings = _merge_v2_entry(settings, name, entry)
            wrote_helper = True
            updated = True
    if ctx.languages:
        settings.update(tessdata=str(ctx.tessdata), tessdata_revision=TESSDATA_REVISION)
        updated = True
    if updated:
        if not wrote_helper and "schema" not in settings and not settings.get("helpers"):
            settings.pop("helpers", None)
        atomic_write(ctx.receipt, (json.dumps(settings, indent=2) + "\n").encode("utf-8"))
    elif first_error is not None:
        raise first_error
    return missing_helper


def _active_version_dir(helper_dir: Path, entry: dict) -> Path | None:
    """Return the direct child directory of ``helper_dir`` containing ``entry['path']``."""
    raw_path = entry.get("path")
    if not isinstance(raw_path, str) or not raw_path:
        return None
    entry_path = Path(raw_path)
    if not entry_path.is_absolute() or not _is_within_dir(entry_path, helper_dir):
        return None
    rel = _normalize_for_containment(entry_path).relative_to(_normalize_for_containment(helper_dir))
    if len(rel.parts) < 2:
        return None
    return helper_dir / rel.parts[0]


def _collect_active_version_dirs(effective_tools: Path, receipt: dict) -> set[Path]:
    """Return normalized depth-2 active version directories across all owned receipt entries."""
    norm_tools = _normalize_for_containment(effective_tools)
    active: set[Path] = set()
    raw_helpers = receipt.get("helpers", {})
    if not isinstance(raw_helpers, dict):
        return active
    for entry in raw_helpers.values():
        if not isinstance(entry, dict) or entry.get("source") not in OWNED_RECEIPT_SOURCES:
            continue
        raw_path = entry.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            continue
        entry_path = Path(raw_path)
        if not entry_path.is_absolute() or not _is_within_dir(entry_path, effective_tools):
            continue
        rel = _normalize_for_containment(entry_path).relative_to(norm_tools)
        if len(rel.parts) >= 3:
            active.add(_normalize_for_containment(effective_tools / rel.parts[0] / rel.parts[1]))
    return active


def _prune_helper_dir(
    helper_name: str,
    helper_dir: Path,
    active_dirs: set[Path],
) -> list[PruneTarget]:
    """Collect removable older versions and ``.staging-*`` directories in ``helper_dir``."""
    other_versions: list[tuple[int, str, Path]] = []
    staging_targets: list[PruneTarget] = []
    for child in sorted(helper_dir.iterdir(), key=lambda p: p.name):
        st = os.lstat(child)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            continue
        if child.name.startswith(".staging-"):
            staging_targets.append(PruneTarget(helper_name, child, "leftover staging directory"))
            continue
        if child.name.startswith(".") or not active_dirs:
            continue
        if _normalize_for_containment(child) in active_dirs:
            continue
        other_versions.append((st.st_mtime_ns, child.name, child))
    other_versions.sort(key=lambda item: (item[0], item[1]), reverse=True)
    targets = [
        PruneTarget(helper_name, old_dir, "older managed version")
        for _, _, old_dir in other_versions[1:]
    ]
    targets.extend(staging_targets)
    return targets


def plan_prune(
    tools_dir: Path,
    receipt: dict,
    helpers: tuple[str, ...] = (),
) -> list[PruneTarget]:
    """Plan removable older managed version and staging directories without deleting anything.

    Args:
        tools_dir: Managed tools root directory (must not traverse symlinks).
        receipt: Parsed receipt dictionary containing ``helpers`` entries.
        helpers: Optional tuple of helper names to restrict pruning to.

    Returns:
        Deterministic list of ``PruneTarget`` records for owned helpers only.
    """
    validated_tools = reject_symlinks(tools_dir)
    raw_helpers = receipt.get("helpers", {})
    if not isinstance(raw_helpers, dict):
        raise ValueError("receipt 'helpers' must be a JSON object")
    wanted = {receipt_key(canonical_helper_name(name)) for name in helpers}
    key_to_name = {receipt_key(name): name for name in CATALOG}
    grouped: dict[str, list[dict]] = {}
    for key, entry in raw_helpers.items():
        norm_key = receipt_key(_validate_helper_key(key, "receipt helper key"))
        canon_key = receipt_key(canonical_helper_name(norm_key))
        if wanted and canon_key not in wanted and norm_key not in wanted:
            continue
        if isinstance(entry, dict) and entry.get("source") in OWNED_RECEIPT_SOURCES:
            grouped.setdefault(norm_key, []).append(entry)
    targets: list[PruneTarget] = []
    for norm_key, entries in grouped.items():
        helper_name = _validate_layout_segment(key_to_name.get(norm_key, norm_key), "helper")
        helper_dir = validated_tools / helper_name
        if helper_dir.parent != validated_tools or not _is_within_dir(helper_dir, validated_tools):
            raise ValueError(f"managed helper directory escapes tools root: {helper_dir}")
        if not os.path.lexists(helper_dir):
            continue
        helper_dir = reject_symlinks(helper_dir)
        if helper_dir.parent != validated_tools or not _is_within_dir(helper_dir, validated_tools):
            raise ValueError(f"managed helper directory escapes tools root: {helper_dir}")
        if not stat.S_ISDIR(os.lstat(helper_dir).st_mode):
            continue
        active_dirs = {
            _normalize_for_containment(active_dir)
            for entry in entries
            if (active_dir := _active_version_dir(helper_dir, entry)) is not None
        }
        targets.extend(_prune_helper_dir(helper_name, helper_dir, active_dirs))
    return targets


def _remove_prune_target(target_path: Path) -> None:
    """Remove one validated prune directory, relaxing non-symlink perms on ``PermissionError``."""
    try:
        shutil.rmtree(target_path)
    except PermissionError:
        _relax_tree_perms(target_path)
        shutil.rmtree(target_path)
    if os.path.lexists(target_path):
        raise OSError(f"prune target still exists after removal: {target_path}")


def _validate_prune_target(
    target_path: Path,
    effective_tools: Path,
    active_dirs: set[Path],
) -> Path:
    """Verify ``target_path`` is a non-symlink depth-2 non-active directory under ``effective_tools``."""
    validated = reject_symlinks(target_path)
    if validated.parent.parent != effective_tools or not _is_within_dir(validated, effective_tools):
        raise ValueError(f"prune target must be a depth-2 managed directory: {validated}")
    if _normalize_for_containment(validated) in active_dirs:
        raise ValueError(f"refusing to prune active version directory: {validated}")
    st = os.lstat(validated)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"refusing to prune non-directory or symlink: {validated}")
    return validated


def _run_prune(args: argparse.Namespace, receipt: Path) -> int:
    """Preview and optionally remove prunable managed tool directories after confirmation."""
    existing = _read_existing_receipt(receipt)
    if existing is None:
        print("Nothing to prune.")
        return 0
    effective_tools = _resolve_tools_dir(args.tools_dir)
    targets = plan_prune(effective_tools, existing, tuple(dict.fromkeys(args.helpers)))
    if not targets:
        print("Nothing to prune.")
        return 0
    for target in targets:
        print(f"Prune {target.helper} — remove {target.path} ({target.reason})")
    if not args.apply:
        return 0
    if not sys.stdin.isatty() or input("Type yes to prune the listed directories: ") != "yes":
        print("Prune canceled.")
        return 1
    active_dirs = _collect_active_version_dirs(effective_tools, existing)
    failed = False
    for target in targets:
        try:
            validated = _validate_prune_target(target.path, effective_tools, active_dirs)
            _remove_prune_target(validated)
        except (OSError, ValueError) as error:
            print(f"Failed to prune {target.path}: {error}", file=sys.stderr)
            failed = True
    return 1 if failed else 0


def _resolve_update_helpers(args: argparse.Namespace, receipt: Path) -> tuple[list[str], bool]:
    """Select recorded catalog helpers for bare ``--update``; return ``(helpers, empty_update)``."""
    if not (args.update and not args.helpers and not args.tess_lang):
        return [canonical_helper_name(name) for name in args.helpers], False
    existing = _read_existing_receipt(receipt)
    recorded = {
        receipt_key(canonical_helper_name(key))
        for key in (existing or {}).get("helpers", {}).keys()
    }
    selected = [name for name in CATALOG if receipt_key(name) in recorded]
    if not selected:
        print("No recorded helpers to update.")
        return [], True
    return selected, False


def _should_record_steps(steps: tuple[Step, ...], languages: tuple[str, ...], update: bool) -> bool:
    """Return whether applying ``steps`` (or a Vulkan alternative) writes to the receipt."""
    has_recordable = any(
        step.source == "native" or (step.source == "detected" and not update)
        for step in steps
    )
    has_managed = any(
        step.downloads
        or step.build is not None
        or (isinstance(step.alternative, Step) and (step.alternative.downloads or step.alternative.build is not None))
        for step in steps
    )
    return has_recordable or has_managed or bool(languages)


def _confirm_apply_plan(ctx: _ApplyContext) -> _ApplyContext | None:
    """Prompt for confirmation (supporting ``vulkan`` when an alternative is shown)."""
    has_downloads = any(step.downloads for step in ctx.steps)
    has_builds = any(step.build is not None for step in ctx.steps)
    has_vulkan_alt = any(step.alternative is not None for step in ctx.steps)
    if not (ctx.commands or ctx.missing or ctx.record or has_downloads or has_builds or has_vulkan_alt):
        return ctx
    if not sys.stdin.isatty():
        print("Installation canceled.")
        return None
    if has_vulkan_alt:
        answer = input(
            "Type yes to apply the displayed plan, or vulkan to apply it with the Vulkan alternative: "
        )
        if answer == "vulkan":
            source_steps = ctx.raw_steps or ctx.steps
            swapped = _dedupe_apt_update(
                [step.alternative if isinstance(step.alternative, Step) else step for step in source_steps]
            )
            commands = tuple(command for step in swapped for command in step.commands)
            record = _should_record_steps(swapped, ctx.languages, ctx.update)
            return replace(ctx, steps=swapped, commands=commands, record=record)
        if answer != "yes":
            print("Installation canceled.")
            return None
        return ctx
    if input("Type yes to apply the displayed plan: ") != "yes":
        print("Installation canceled.")
        return None
    return ctx


def _apply_llama_steps(ctx: _ApplyContext) -> bool:
    """Execute each planned ``llama.cpp`` build or prebuilt step independently."""
    failed = False
    for step in ctx.steps:
        if not isinstance(step.build, (LlamaBuildPlan, LlamaPrebuiltPlan)):
            continue
        try:
            target = ReceiptTarget(ctx.receipt, step.build.tools_dir)
            final_cli = llama_build(step, target, opener=ctx.opener)
            flavor_note = (
                f", {step.build.flavor}"
                if isinstance(step.build, LlamaBuildPlan) and step.build.flavor != "upstream"
                else ""
            )
            print(f"Installed {step.helper} {step.build.tag} ({step.build.backend}{flavor_note}) at {final_cli}")
            print(f"PATH hint: add {final_cli.parent} to PATH or run with --run")
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            print(f"{step.helper}: {error}", file=sys.stderr)
            failed = True
    return failed


def _step_status(step: Step) -> str:
    """Return the typed ``Step.status``, inferring a fallback from ``step.action`` if unset."""
    if step.status:
        return step.status
    if step.action.startswith("Available at "):
        return "available"
    if step.action.startswith("Up to date "):
        return "up_to_date"
    if step.action.startswith("Manual action required"):
        return "manual"
    if step.action.startswith("Externally managed"):
        return "skipped"
    return "install"


def _apply_plan(ctx: _ApplyContext) -> int:
    """Confirm and apply the previewed helper plan, updating the receipt."""
    selected = _confirm_apply_plan(ctx)
    if selected is None:
        return 1
    for command in selected.commands:
        subprocess.run(command, check=True)
    for code in missing_languages(selected.tessdata, selected.missing):
        fetch_language(selected.tessdata, code, expected_sha256=selected.sha256_overrides.get(code))
    failed = bool(selected.record and _record_apply_receipt(selected))
    if _apply_llama_steps(selected):
        failed = True
    if _apply_github_steps(selected):
        failed = True
    unimplemented = [
        step.helper
        for step in selected.steps
        if _step_status(step) not in ("available", "up_to_date", "skipped", "manual")
        and step.build is None
        and not step.downloads
        and (
            step.source == "build"
            or (step.source == "github" and CATALOG[step.helper].github is None)
        )
    ]
    if unimplemented:
        print(
            f"Automatic installation is not yet implemented for {', '.join(unimplemented)}.",
            file=sys.stderr,
        )
        failed = True
    manual = [step.helper for step in selected.steps if _step_status(step) == "manual"]
    if manual:
        print(f"Manual setup still required for {', '.join(manual)}.")
        failed = True
    return 1 if failed else 0


def _prepare_plan_context(
    args: argparse.Namespace,
    receipt: Path,
    sha256_overrides: dict[str, str],
) -> _ApplyContext:
    """Resolve host, plan all requested helpers, and bundle apply context."""
    host = resolve_host()
    tessdata = reject_symlinks(args.tessdata_dir or receipt.parent / "tessdata")
    languages = tuple(dict.fromkeys(["eng", *args.tess_lang])) if args.tess_lang else ()
    missing = tuple(missing_languages(tessdata, languages))
    existing_receipt = _read_existing_receipt(receipt)
    opener = _github_opener(None)
    options = PlanOptions(
        update=args.update,
        source=args.source,
        tools_dir=args.tools_dir,
        alpaca_backend=args.alpaca_backend or "auto",
        alpaca_backend_explicit=args.alpaca_backend is not None,
        alpaca_source=args.alpaca_source,
        alpaca_flavor=args.alpaca_flavor or "upstream",
        alpaca_flavor_explicit=args.alpaca_flavor is not None,
        receipt=existing_receipt,
        opener=opener,
    )
    selected_helpers = tuple(dict.fromkeys(canonical_helper_name(name) for name in args.helpers))
    raw_steps = tuple(plan_helper(host, CATALOG[name], options) for name in selected_helpers)
    steps = _dedupe_apt_update(list(raw_steps))
    commands = tuple(command for step in steps for command in step.commands)
    record = _should_record_steps(steps, languages, args.update)
    return _ApplyContext(
        host=host,
        helpers=selected_helpers,
        steps=steps,
        commands=commands,
        receipt=receipt,
        tessdata=tessdata,
        languages=languages,
        missing=missing,
        sha256_overrides=sha256_overrides,
        record=record,
        tools_dir=args.tools_dir,
        opener=opener,
        update=args.update,
        raw_steps=raw_steps,
    )


def main(argv=None):
    """Parse CLI options, preview or apply helper installs, or run with saved helpers."""
    parser = _build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    before, run_command = _split_run_args(raw_argv)
    args = parser.parse_args(before)
    if run_command is None and args.run is not None:
        parser.error("--run needs a command and cannot be combined with installation")
    args.tools_dir = reject_symlinks(args.tools_dir) if args.tools_dir is not None else None
    if run_command is not None:
        if _is_invalid_run_combo(args, run_command):
            parser.error("--run needs a command and cannot be combined with installation")
        receipt_path = reject_symlinks(args.receipt)
        if args.tools_dir is not None:
            return run_with_helpers(receipt_path, run_command, tools_dir=args.tools_dir)
        return run_with_helpers(receipt_path, run_command)
    receipt = reject_symlinks(args.receipt)
    if args.prune:
        if _is_invalid_prune_combo(args):
            parser.error("--prune cannot be combined with install, update, or tessdata options")
        return _run_prune(args, receipt)
    args.helpers, empty_update = _resolve_update_helpers(args, receipt)
    if empty_update:
        return 0
    if not (args.helpers or args.tess_lang):
        parser.error("select a helper or pass --tess-lang CODE")
    if any(not LANG_CODE_RE.fullmatch(code) for code in args.tess_lang):
        parser.error("--tess-lang must be a language code such as eng, ara or chi_sim")
    try:
        sha256_overrides = parse_sha256_overrides(args.tess_sha256)
    except ValueError as error:
        parser.error(str(error))

    ctx = _prepare_plan_context(args, receipt, sha256_overrides)
    _print_plan(ctx)
    return _apply_plan(ctx) if args.apply else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1)
