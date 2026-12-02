"""Offline unit tests for catalog, host resolution, planning, and CLI flags (V-HI-01, V-HI-02, V-HI-06)."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

try:
    from ._install_helpers_test_support import load_install_helpers
except ImportError:
    from _install_helpers_test_support import load_install_helpers


_EXPECTED_TIERS: dict[str, str] = {
    "libreoffice": "glassbox",
    "ffmpeg": "glassbox",
    "imagemagick": "glassbox",
    "chromium": "pdf-companion",
    "qpdf": "pdf-companion",
    "poppler": "pdf-companion",
    "typst": "companion",
    "duckdb": "companion",
    "pandoc": "companion",
    "exiftool": "companion",
    "7zz": "companion",
    "yt-dlp": "companion",
    "tree-sitter": "companion",
    "alpacacpp": "companion",
}

_EXPECTED_NATIVE_PACKAGES: dict[str, dict[str, tuple[tuple[str, ...], bool] | None]] = {
    "libreoffice": {
        "apt-get": (("libreoffice",), False),
        "dnf": (("libreoffice",), False),
        "pacman": (("libreoffice-still",), False),
        "brew": (("libreoffice",), True),
        "winget": (("TheDocumentFoundation.LibreOffice",), False),
    },
    "ffmpeg": {
        "apt-get": (("ffmpeg",), False),
        "dnf": (("ffmpeg-free",), False),
        "pacman": (("ffmpeg",), False),
        "brew": (("ffmpeg",), False),
        "winget": (("Gyan.FFmpeg",), False),
    },
    "imagemagick": {
        "apt-get": (("imagemagick",), False),
        "dnf": (("ImageMagick",), False),
        "pacman": (("imagemagick",), False),
        "brew": (("imagemagick",), False),
        "winget": (("ImageMagick.ImageMagick",), False),
    },
    "chromium": {
        "apt-get": (("chromium",), False),
        "dnf": (("chromium",), False),
        "pacman": (("chromium",), False),
        "brew": (("google-chrome",), True),
        "winget": (("Google.Chrome",), False),
    },
    "qpdf": {
        "apt-get": (("qpdf",), False),
        "dnf": (("qpdf",), False),
        "pacman": (("qpdf",), False),
        "brew": (("qpdf",), False),
        "winget": (("QPDF.QPDF",), False),
    },
    "poppler": {
        "apt-get": (("poppler-utils",), False),
        "dnf": (("poppler-utils",), False),
        "pacman": (("poppler",), False),
        "brew": (("poppler",), False),
        "winget": (("oschwartz10612.Poppler",), False),
    },
    "typst": {
        "apt-get": None,
        "dnf": None,
        "pacman": (("typst",), False),
        "brew": (("typst",), False),
        "winget": (("Typst.Typst",), False),
    },
    "duckdb": {
        "apt-get": None,
        "dnf": None,
        "pacman": (("duckdb",), False),
        "brew": (("duckdb",), False),
        "winget": (("DuckDB.cli",), False),
    },
    "pandoc": {
        "apt-get": (("pandoc",), False),
        "dnf": (("pandoc-cli",), False),
        "pacman": (("pandoc-cli",), False),
        "brew": (("pandoc",), False),
        "winget": (("JohnMacFarlane.Pandoc",), False),
    },
    "exiftool": {
        "apt-get": (("libimage-exiftool-perl",), False),
        "dnf": (("perl-Image-ExifTool",), False),
        "pacman": (("perl-image-exiftool",), False),
        "brew": (("exiftool",), False),
        "winget": (("OliverBetz.ExifTool",), False),
    },
    "7zz": {
        "apt-get": (("7zip",), False),
        "dnf": (("7zip",), False),
        "pacman": (("7zip",), False),
        "brew": (("sevenzip",), False),
        "winget": (("7zip.7zip",), False),
    },
    "yt-dlp": {
        "apt-get": None,
        "dnf": None,
        "pacman": (("yt-dlp",), False),
        "brew": (("yt-dlp",), False),
        "winget": None,
    },
    "tree-sitter": {
        "apt-get": (("tree-sitter-cli",), False),
        "dnf": (("tree-sitter-cli",), False),
        "pacman": (("tree-sitter-cli",), False),
        "brew": (("tree-sitter-cli",), False),
        "winget": (("tree-sitter.tree-sitter-cli",), False),
    },
    "alpacacpp": {
        "apt-get": None,
        "dnf": None,
        "pacman": None,
        "brew": None,
        "winget": None,
    },
}

_EXPECTED_DEFAULT_SOURCES: dict[str, dict[str, str]] = {
    "libreoffice": {"apt-get": "native", "dnf": "native", "pacman": "native", "brew": "native", "winget": "native"},
    "ffmpeg": {"apt-get": "native", "dnf": "native", "pacman": "native", "brew": "native", "winget": "native"},
    "imagemagick": {"apt-get": "native", "dnf": "native", "pacman": "native", "brew": "native", "winget": "native"},
    "chromium": {"apt-get": "native", "dnf": "native", "pacman": "native", "brew": "native", "winget": "native"},
    "qpdf": {"apt-get": "native", "dnf": "native", "pacman": "native", "brew": "native", "winget": "native"},
    "poppler": {"apt-get": "native", "dnf": "native", "pacman": "native", "brew": "native", "winget": "manual"},
    "typst": {"apt-get": "github", "dnf": "github", "pacman": "native", "brew": "native", "winget": "native"},
    "duckdb": {"apt-get": "github", "dnf": "github", "pacman": "native", "brew": "native", "winget": "native"},
    "pandoc": {"apt-get": "native", "dnf": "native", "pacman": "native", "brew": "native", "winget": "native"},
    "exiftool": {"apt-get": "native", "dnf": "native", "pacman": "native", "brew": "native", "winget": "native"},
    "7zz": {"apt-get": "native", "dnf": "native", "pacman": "native", "brew": "native", "winget": "native"},
    "yt-dlp": {"apt-get": "github", "dnf": "github", "pacman": "native", "brew": "native", "winget": "github"},
    "tree-sitter": {"apt-get": "github", "dnf": "native", "pacman": "native", "brew": "native", "winget": "native"},
    "alpacacpp": {"apt-get": "build", "dnf": "build", "pacman": "build", "brew": "build", "winget": "build"},
}


class CatalogCompletenessTests(unittest.TestCase):
    """Verify V-HI-01 and V-HI-06 catalog invariants across all 14 helpers and 5 managers."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def test_catalog_complete(self):
        """Confirm all 14 helpers define tiers, verified package IDs, and sources for all 5 managers."""
        expected_managers = ("apt-get", "dnf", "pacman", "brew", "winget")
        self.assertEqual(self.mod.SUPPORTED_MANAGERS, expected_managers)
        self.assertEqual(tuple(self.mod.CATALOG.keys()), tuple(_EXPECTED_TIERS.keys()))
        self.assertEqual(len(self.mod.CATALOG), 14)
        self.assertNotIn("which", self.mod.CATALOG)
        self.assertIn("which", self.mod.PREREQUISITE_PACKAGES)

        for key, helper in self.mod.CATALOG.items():
            with self.subTest(helper=key):
                self.assertEqual(helper.name, key)
                self.assertEqual(helper.tier, _EXPECTED_TIERS[key])
                self.assertTrue(helper.probes)
                self.assertTrue(helper.version_argv)
                self.assertEqual(set(helper.native.keys()), set(expected_managers))
                self.assertEqual(helper.default_source, _EXPECTED_DEFAULT_SOURCES[key])
                for manager in expected_managers:
                    expected_pkg = _EXPECTED_NATIVE_PACKAGES[key][manager]
                    actual_pkg = helper.native[manager]
                    if expected_pkg is None:
                        self.assertIsNone(actual_pkg)
                    else:
                        self.assertIsNotNone(actual_pkg)
                        self.assertEqual((actual_pkg.packages, actual_pkg.cask), expected_pkg)


class HostResolutionTests(unittest.TestCase):
    """Verify ``resolve_host()`` across Linux distro families, macOS, Windows, and root state."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def test_resolve_host_linux_distros_and_root_flag(self):
        """Confirm Debian, Ubuntu, Fedora, Arch, unknown, distro_id, and root resolution."""
        cases = [
            ("debian", "ID=debian\n", {"apt-get": "/usr/bin/apt-get"}, 1000, "debian", "debian", "apt-get", False),
            ("ubuntu", 'ID=ubuntu\nID_LIKE="debian"\n', {"apt-get": "/usr/bin/apt-get"}, 0, "debian", "ubuntu", "apt-get", True),
            ("fedora", "ID=fedora\n", {"apt-get": "/usr/bin/apt-get", "dnf": "/usr/bin/dnf"}, 1000, "fedora", "fedora", "dnf", False),
            ("arch", "ID=arch\n", {"pacman": "/usr/bin/pacman"}, 0, "arch", "arch", "pacman", True),
            ("unknown", "ID=alpine\n", {}, 1000, None, "alpine", None, False),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for name, content, bins, uid, family, distro_id, manager, is_root in cases:
                with self.subTest(case=name):
                    os_release = Path(tmp) / f"{name}.os-release"
                    os_release.write_text(content, encoding="utf-8")
                    with (
                        mock.patch.object(self.mod.platform, "system", return_value="Linux"),
                        mock.patch.object(self.mod.platform, "machine", return_value="x86_64"),
                        mock.patch.object(self.mod.shutil, "which", side_effect=bins.get),
                        mock.patch.object(self.mod.os, "geteuid", return_value=uid, create=True),
                    ):
                        host = self.mod.resolve_host(os_release=os_release)
                    self.assertEqual(host.system, "Linux")
                    self.assertEqual(host.machine, "x86_64")
                    self.assertEqual(host.distro_family, family)
                    self.assertEqual(host.distro_id, distro_id)
                    self.assertEqual(host.manager, manager)
                    self.assertEqual(host.manager_path, bins.get(manager) if manager else None)
                    self.assertEqual(host.is_root, is_root)

    def test_resolve_host_missing_os_release_falls_back_to_manager_scan(self):
        """Confirm missing ``/etc/os-release`` still detects available Linux package managers."""
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing-os-release"
            with (
                mock.patch.object(self.mod.platform, "system", return_value="Linux"),
                mock.patch.object(self.mod.platform, "machine", return_value="aarch64"),
                mock.patch.object(
                    self.mod.shutil,
                    "which",
                    side_effect=lambda name: "/usr/bin/apt-get" if name == "apt-get" else None,
                ),
                mock.patch.object(self.mod.os, "geteuid", return_value=1000, create=True),
            ):
                host = self.mod.resolve_host(os_release=missing)
            self.assertIsNone(host.distro_family)
            self.assertEqual(host.manager, "apt-get")
            self.assertEqual(host.manager_path, "/usr/bin/apt-get")

    def test_resolve_host_macos_and_windows(self):
        """Confirm macOS selects brew and Windows selects winget with ``is_root=False``."""
        with (
            mock.patch.object(self.mod.platform, "system", return_value="Darwin"),
            mock.patch.object(self.mod.platform, "machine", return_value="arm64"),
            mock.patch.object(
                self.mod.shutil,
                "which",
                side_effect=lambda name: "/opt/homebrew/bin/brew" if name == "brew" else None,
            ),
            mock.patch.object(self.mod.os, "geteuid", return_value=501, create=True),
        ):
            mac = self.mod.resolve_host()
        self.assertEqual(mac.system, "Darwin")
        self.assertIsNone(mac.distro_family)
        self.assertEqual(mac.manager, "brew")
        self.assertEqual(mac.manager_path, "/opt/homebrew/bin/brew")
        self.assertFalse(mac.is_root)

        with (
            mock.patch.object(self.mod.platform, "system", return_value="Windows"),
            mock.patch.object(self.mod.platform, "machine", return_value="AMD64"),
            mock.patch.object(
                self.mod.shutil,
                "which",
                side_effect=lambda name: r"C:\WindowsApps\winget.exe" if name == "winget" else None,
            ),
            mock.patch.object(self.mod.os, "geteuid", return_value=0, create=True),
        ):
            win = self.mod.resolve_host()
        self.assertEqual(win.system, "Windows")
        self.assertIsNone(win.distro_family)
        self.assertEqual(win.manager, "winget")
        self.assertFalse(win.is_root)


    def test_resolve_host_non_utf8_os_release_does_not_crash(self):
        """Confirm invalid UTF-8 bytes in ``os-release`` decode safely with replacement."""
        with tempfile.TemporaryDirectory() as tmp:
            os_release = Path(tmp) / "os-release"
            os_release.write_bytes(b'ID=ubuntu\nPRETTY_NAME="Ubuntu \xff\xfe"\n')
            with (
                mock.patch.object(self.mod.platform, "system", return_value="Linux"),
                mock.patch.object(self.mod.platform, "machine", return_value="x86_64"),
                mock.patch.object(
                    self.mod.shutil,
                    "which",
                    side_effect=lambda name: "/usr/bin/apt-get" if name == "apt-get" else None,
                ),
                mock.patch.object(self.mod.os, "geteuid", return_value=1000, create=True),
            ):
                host = self.mod.resolve_host(os_release=os_release)
        self.assertEqual(host.distro_family, "debian")
        self.assertEqual(host.manager, "apt-get")


class DetectionTests(unittest.TestCase):
    """Verify generic ``detect(host, helper)`` probing, markers, and OS paths."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def test_detect_imagemagick_checks_marker_and_windows_probes(self):
        """Confirm Unix checks ``magick``/``convert`` with marker, while Windows checks only ``magick``."""
        unix_host = self.mod.Host("Linux", "x86_64", "debian", "apt-get", False)
        win_host = self.mod.Host("Windows", "AMD64", None, "winget", False)
        helper = self.mod.CATALOG["imagemagick"]

        probed_names: list[str] = []

        def fake_which_unix(name: str):
            probed_names.append(name)
            return "/usr/bin/convert" if name == "convert" else None

        with (
            mock.patch.object(self.mod.shutil, "which", side_effect=fake_which_unix),
            mock.patch.object(
                self.mod.subprocess,
                "run",
                return_value=mock.Mock(returncode=0, stdout="Version: ImageMagick 6.9.12\n", stderr=""),
            ),
        ):
            found = self.mod.detect(unix_host, helper)
        self.assertEqual(probed_names, ["magick", "convert"])
        self.assertIsNotNone(found)
        self.assertEqual(found.path, "/usr/bin/convert")
        self.assertEqual(found.version, "Version: ImageMagick 6.9.12")

        probed_win: list[str] = []

        def fake_which_win(name: str):
            probed_win.append(name)
            return None

        with mock.patch.object(self.mod.shutil, "which", side_effect=fake_which_win):
            self.assertIsNone(self.mod.detect(win_host, helper))
        self.assertEqual(probed_win, ["magick"])

    def test_detect_libreoffice_os_paths_on_macos_and_windows(self):
        """Confirm macOS bundle path and Windows ProgramFiles paths are probed when off PATH."""
        mac_host = self.mod.Host("Darwin", "arm64", None, "brew", False)
        win_host = self.mod.Host("Windows", "AMD64", None, "winget", False)
        helper = self.mod.CATALOG["libreoffice"]

        with (
            mock.patch.object(self.mod.shutil, "which", return_value=None),
            mock.patch.object(
                self.mod.subprocess,
                "run",
                return_value=mock.Mock(returncode=0, stdout="LibreOffice 24.8.0\n", stderr=""),
            ) as run_mock,
        ):
            mac_found = self.mod.detect(mac_host, helper)
        self.assertIsNotNone(mac_found)
        self.assertEqual(mac_found.path, "/Applications/LibreOffice.app/Contents/MacOS/soffice")
        self.assertEqual(mac_found.version, "LibreOffice 24.8.0")
        self.assertEqual(
            run_mock.call_args.args[0],
            ("/Applications/LibreOffice.app/Contents/MacOS/soffice", "--headless", "--version"),
        )

        with (
            mock.patch.object(self.mod.shutil, "which", return_value=None),
            mock.patch.dict(os.environ, {"ProgramFiles": "/fake/ProgramFiles"}, clear=True),
            mock.patch.object(
                self.mod.subprocess,
                "run",
                return_value=mock.Mock(returncode=0, stdout="LibreOffice 24.8.0\n", stderr=""),
            ),
        ):
            win_found = self.mod.detect(win_host, helper)
        self.assertIsNotNone(win_found)
        self.assertEqual(win_found.path, "/fake/ProgramFiles/LibreOffice/program/soffice.com")

    def test_detect_handles_non_utf8_probe_output_without_crashing(self):
        """Confirm invalid UTF-8 bytes from a failing or succeeding probe do not crash ``detect``."""
        host = self.mod.Host("Linux", "x86_64", "debian", "apt-get", False)
        failing_helper = self.mod.Helper(
            name="badprobe",
            tier="glassbox",
            probes=("badprobe",),
            os_paths={},
            version_argv=("-c", "import sys; sys.stdout.buffer.write(b'\\xff\\xfe\\n'); sys.exit(1)"),
            marker=None,
            native={},
            default_source={},
        )
        passing_helper = self.mod.Helper(
            name="okprobe",
            tier="glassbox",
            probes=("okprobe",),
            os_paths={},
            version_argv=("-c", "import sys; sys.stdout.buffer.write(b'tool \\xff 1.0\\n')"),
            marker=None,
            native={},
            default_source={},
        )
        with mock.patch.object(self.mod.shutil, "which", return_value=sys.executable):
            self.assertIsNone(self.mod.detect(host, failing_helper))
            found = self.mod.detect(host, passing_helper)
        self.assertIsNotNone(found)
        self.assertIn("tool", found.version)
        self.assertIn("1.0", found.version)


_EXPECTED_NATIVE_COMMANDS: dict[tuple[str, str], tuple[tuple[str, ...], ...]] = {
    ("apt-root", "libreoffice"): (
        ("/usr/bin/apt-get", "update"),
        ("/usr/bin/apt-get", "install", "libreoffice"),
    ),
    ("apt-user", "libreoffice"): (
        ("/usr/bin/sudo", "/usr/bin/apt-get", "update"),
        ("/usr/bin/sudo", "/usr/bin/apt-get", "install", "libreoffice"),
    ),
    ("dnf", "libreoffice"): (("/usr/bin/sudo", "/usr/bin/dnf", "install", "libreoffice"),),
    ("pacman", "libreoffice"): (
        ("/usr/bin/sudo", "/usr/bin/pacman", "-S", "--needed", "libreoffice-still"),
    ),
    ("brew", "libreoffice"): (("/opt/homebrew/bin/brew", "install", "--cask", "libreoffice"),),
    ("winget", "libreoffice"): (
        ("winget", "install", "--source", "winget", "--exact", "--id", "TheDocumentFoundation.LibreOffice"),
    ),
    ("apt-root", "ffmpeg"): (
        ("/usr/bin/apt-get", "update"),
        ("/usr/bin/apt-get", "install", "ffmpeg"),
    ),
    ("apt-user", "ffmpeg"): (
        ("/usr/bin/sudo", "/usr/bin/apt-get", "update"),
        ("/usr/bin/sudo", "/usr/bin/apt-get", "install", "ffmpeg"),
    ),
    ("dnf", "ffmpeg"): (("/usr/bin/sudo", "/usr/bin/dnf", "install", "ffmpeg-free"),),
    ("pacman", "ffmpeg"): (("/usr/bin/sudo", "/usr/bin/pacman", "-S", "--needed", "ffmpeg"),),
    ("brew", "ffmpeg"): (("/opt/homebrew/bin/brew", "install", "ffmpeg"),),
    ("winget", "ffmpeg"): (
        ("winget", "install", "--source", "winget", "--exact", "--id", "Gyan.FFmpeg"),
    ),
    ("apt-root", "imagemagick"): (
        ("/usr/bin/apt-get", "update"),
        ("/usr/bin/apt-get", "install", "imagemagick"),
    ),
    ("apt-user", "imagemagick"): (
        ("/usr/bin/sudo", "/usr/bin/apt-get", "update"),
        ("/usr/bin/sudo", "/usr/bin/apt-get", "install", "imagemagick"),
    ),
    ("dnf", "imagemagick"): (("/usr/bin/sudo", "/usr/bin/dnf", "install", "ImageMagick"),),
    ("pacman", "imagemagick"): (("/usr/bin/sudo", "/usr/bin/pacman", "-S", "--needed", "imagemagick"),),
    ("brew", "imagemagick"): (("/opt/homebrew/bin/brew", "install", "imagemagick"),),
    ("winget", "imagemagick"): (
        ("winget", "install", "--source", "winget", "--exact", "--id", "ImageMagick.ImageMagick"),
    ),
}


def _matrix_hosts(mod):
    """Build representative ``Host`` instances covering all five supported managers."""
    return {
        "apt-root": mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get"),
        "apt-user": mod.Host("Linux", "x86_64", "debian", "apt-get", False, "/usr/bin/apt-get"),
        "dnf": mod.Host("Linux", "x86_64", "fedora", "dnf", False, "/usr/bin/dnf"),
        "pacman": mod.Host("Linux", "x86_64", "arch", "pacman", False, "/usr/bin/pacman"),
        "brew": mod.Host("Darwin", "arm64", None, "brew", False, "/opt/homebrew/bin/brew"),
        "winget": mod.Host("Windows", "AMD64", None, "winget", False, "winget"),
    }


class PlannerMatrixTests(unittest.TestCase):
    """Verify V-HI-01 planner outputs across all helpers, managers, sudo states, and overrides."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def test_plan_helper_all_helpers_across_all_five_managers(self):
        """Confirm every helper × manager combination plans the expected native commands."""
        hosts = _matrix_hosts(self.mod)
        fake_which = lambda name: {"sudo": "/usr/bin/sudo", "which": "/usr/bin/which"}.get(name)
        with (
            mock.patch.object(self.mod, "detect", return_value=None),
            mock.patch.object(self.mod.shutil, "which", side_effect=fake_which),
        ):
            for (host_key, helper_name), expected_cmds in _EXPECTED_NATIVE_COMMANDS.items():
                with self.subTest(host=host_key, helper=helper_name):
                    step = self.mod.plan_helper(
                        hosts[host_key],
                        self.mod.CATALOG[helper_name],
                        self.mod.PlanOptions(),
                    )
                    self.assertEqual(step.helper, helper_name)
                    self.assertEqual(step.source, "native")
                    self.assertEqual(step.action, "Install using the system package manager")
                    self.assertEqual(step.commands, expected_cmds)
                    if (host_key, helper_name) == ("dnf", "ffmpeg"):
                        self.assertTrue(any("ffmpeg-free" in note for note in step.notes))
                    else:
                        self.assertEqual(step.notes, ())

    def test_plan_helper_no_sudo_and_unsupported_host_yield_manual(self):
        """Confirm missing sudo falls back to manual for native defaults, and unsupported host for all."""
        no_sudo_hosts = [
            self.mod.Host("Linux", "x86_64", "debian", "apt-get", False, "/usr/bin/apt-get", "debian"),
            self.mod.Host("Linux", "x86_64", "fedora", "dnf", False, "/usr/bin/dnf", "fedora"),
            self.mod.Host("Linux", "x86_64", "arch", "pacman", False, "/usr/bin/pacman", "arch"),
            self.mod.Host("FreeBSD", "amd64", None, None, False, None),
        ]
        with (
            mock.patch.object(self.mod, "detect", return_value=None),
            mock.patch.object(self.mod.shutil, "which", return_value=None),
        ):
            for host in no_sudo_hosts:
                for name, helper in self.mod.CATALOG.items():
                    with self.subTest(host=host.manager or host.system, helper=name):
                        step = self.mod.plan_helper(host, helper, self.mod.PlanOptions())
                        default_src = helper.default_source.get(host.manager, "manual") if host.manager else "manual"
                        expected = "manual" if default_src in ("native", "manual") else default_src
                        self.assertEqual(step.source, expected)
                        self.assertEqual(step.commands, ())
                        if expected == "manual":
                            self.assertTrue(step.action.startswith("Manual action required"))

    def test_plan_helper_returns_detected_when_present(self):
        """Confirm detected local tools return ``source='detected'`` with no commands."""
        host = self.mod.Host("Linux", "x86_64", "debian", "apt-get", False, "/usr/bin/apt-get")
        with mock.patch.object(
            self.mod,
            "detect",
            return_value=self.mod.Detected(path="/usr/bin/ffmpeg", version="ffmpeg version 7.0"),
        ):
            step = self.mod.plan_helper(host, self.mod.CATALOG["ffmpeg"], self.mod.PlanOptions())
        self.assertEqual(step.source, "detected")
        self.assertEqual(step.action, "Available at /usr/bin/ffmpeg")
        self.assertEqual(step.commands, ())

    def test_plan_honors_monkeypatched_package_command_without_detected_manager(self):
        """Confirm ``plan('libreoffice', 'Windows')`` uses monkeypatched ``package_command``."""
        with (
            mock.patch.object(self.mod, "detect", return_value=None),
            mock.patch.object(self.mod.shutil, "which", return_value=None),
            mock.patch.object(self.mod, "package_command", return_value=["echo", "install"]),
        ):
            step = self.mod.plan("libreoffice", "Windows")
        self.assertEqual(step.source, "native")
        self.assertEqual(step.commands, (("echo", "install"),))
        self.assertEqual(step.action, "Install using the system package manager")

        with (
            mock.patch.object(self.mod, "detect", return_value=None),
            mock.patch.object(self.mod.shutil, "which", return_value=None),
            mock.patch.object(self.mod, "package_command", return_value=None),
        ):
            manual_step = self.mod.plan("libreoffice", "Windows")
        self.assertEqual(manual_step.source, "manual")
        self.assertEqual(manual_step.commands, ())


class LinuxPrerequisitesAndAptUpdateTests(unittest.TestCase):
    """Verify V-HI-02 Linux ``which`` prerequisite and ``apt-get update`` preview/deduping."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def test_libreoffice_adds_which_prerequisite_when_missing_on_linux(self):
        """Confirm missing ``which`` adds ``debianutils`` on APT and ``which`` on DNF/Pacman."""
        cases = [
            (
                self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get"),
                (
                    ("/usr/bin/apt-get", "update"),
                    ("/usr/bin/apt-get", "install", "libreoffice", "debianutils"),
                ),
            ),
            (
                self.mod.Host("Linux", "x86_64", "fedora", "dnf", True, "/usr/bin/dnf"),
                (("/usr/bin/dnf", "install", "libreoffice", "which"),),
            ),
            (
                self.mod.Host("Linux", "x86_64", "arch", "pacman", True, "/usr/bin/pacman"),
                (("/usr/bin/pacman", "-S", "--needed", "libreoffice-still", "which"),),
            ),
        ]
        with (
            mock.patch.object(self.mod, "detect", return_value=None),
            mock.patch.object(self.mod.shutil, "which", return_value=None),
        ):
            for host, expected_cmds in cases:
                with self.subTest(manager=host.manager):
                    step = self.mod.plan_helper(host, self.mod.CATALOG["libreoffice"], self.mod.PlanOptions())
                    self.assertEqual(step.source, "native")
                    self.assertEqual(step.commands, expected_cmds)

    def test_libreoffice_omits_which_prerequisite_on_macos_and_windows(self):
        """Confirm macOS and Windows never add Linux ``which`` prerequisites."""
        non_linux = [
            (
                self.mod.Host("Darwin", "arm64", None, "brew", False, "/opt/homebrew/bin/brew"),
                (("/opt/homebrew/bin/brew", "install", "--cask", "libreoffice"),),
            ),
            (
                self.mod.Host("Windows", "AMD64", None, "winget", False, "winget"),
                (("winget", "install", "--source", "winget", "--exact", "--id", "TheDocumentFoundation.LibreOffice"),),
            ),
        ]
        with (
            mock.patch.object(self.mod, "detect", return_value=None),
            mock.patch.object(self.mod.shutil, "which", return_value=None),
        ):
            for host, expected_cmds in non_linux:
                with self.subTest(system=host.system):
                    step = self.mod.plan_helper(host, self.mod.CATALOG["libreoffice"], self.mod.PlanOptions())
                    self.assertEqual(step.commands, expected_cmds)

    def test_main_deduplicates_apt_get_update_across_multiple_apt_helpers(self):
        """Confirm previewing multiple APT helpers emits ``apt-get update`` exactly once."""
        host = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get")
        stdout = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "helpers.json"
            with (
                mock.patch.object(self.mod, "resolve_host", return_value=host),
                mock.patch.object(self.mod, "detect", return_value=None),
                mock.patch.object(self.mod.shutil, "which", return_value=None),
                contextlib.redirect_stdout(stdout),
            ):
                rc = self.mod.main(["libreoffice", "ffmpeg", "imagemagick", "--receipt", str(receipt)])
        self.assertEqual(rc, 0)
        output = stdout.getvalue()
        self.assertEqual(output.count("['/usr/bin/apt-get', 'update']"), 1)
        self.assertIn("['/usr/bin/apt-get', 'install', 'libreoffice', 'debianutils']", output)
        self.assertIn("['/usr/bin/apt-get', 'install', 'ffmpeg']", output)
        self.assertIn("['/usr/bin/apt-get', 'install', 'imagemagick']", output)


class PreviewParityAndCliFlagsTests(unittest.TestCase):
    """Verify preview output parity and new CLI flags / ``_VALUE_FLAGS`` handling."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def test_preview_output_parity_for_brew_and_fedora_note(self):
        """Confirm migrated helpers keep expected preview format and display Fedora note."""
        brew_host = self.mod.Host("Darwin", "arm64", None, "brew", False, "/opt/homebrew/bin/brew")
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "helpers.json"
            stdout = io.StringIO()
            with (
                mock.patch.object(self.mod, "resolve_host", return_value=brew_host),
                mock.patch.object(self.mod, "detect", return_value=None),
                contextlib.redirect_stdout(stdout),
            ):
                rc = self.mod.main(["libreoffice", "ffmpeg", "--receipt", str(receipt)])
        self.assertEqual(rc, 0)
        expected_lines = [
            "libreoffice — Install using the system package manager",
            "  ['/opt/homebrew/bin/brew', 'install', '--cask', 'libreoffice']",
            "ffmpeg — Install using the system package manager",
            "  ['/opt/homebrew/bin/brew', 'install', 'ffmpeg']",
            f"Save parse environment to {receipt}",
        ]
        self.assertEqual(stdout.getvalue().splitlines(), expected_lines)

        fedora_host = self.mod.Host("Linux", "x86_64", "fedora", "dnf", True, "/usr/bin/dnf")
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "helpers.json"
            stdout = io.StringIO()
            with (
                mock.patch.object(self.mod, "resolve_host", return_value=fedora_host),
                mock.patch.object(self.mod, "detect", return_value=None),
                contextlib.redirect_stdout(stdout),
            ):
                rc = self.mod.main(["ffmpeg", "--receipt", str(receipt)])
        self.assertEqual(rc, 0)
        self.assertIn("Note: Fedora ships ffmpeg-free", stdout.getvalue())

    def test_value_flags_and_split_run_args_for_new_flags(self):
        """Confirm all new value flags are in ``_VALUE_FLAGS`` and skipped by ``_split_run_args``."""
        new_value_flags = (
            "--tools-dir",
            "--alpaca-backend",
            "--alpaca-source",
            "--alpaca-flavor",
            "--llama-backend",
            "--source",
            "--llama-source",
        )
        for flag in new_value_flags:
            with self.subTest(flag=flag):
                self.assertIn(flag, self.mod._VALUE_FLAGS)
                before, cmd = self.mod._split_run_args([flag, "--run", "--run", "--", "echo", "ok"])
                self.assertEqual(before, [flag, "--run"])
                self.assertEqual(cmd, ["echo", "ok"])

    def test_cli_flags_parse_and_run_accepts_tools_dir(self):
        """Confirm new flags and legacy aliases parse cleanly and ``--run`` accepts a valid ``--tools-dir``."""
        parser = self.mod._build_parser()
        parsed = parser.parse_args([
            "--update",
            "--prune",
            "--source",
            "github",
            "--tools-dir",
            "/tmp/glassbox-tools",
            "--alpaca-backend",
            "vulkan",
            "--alpaca-source",
            "prebuilt",
            "--alpaca-flavor",
            "bonsai",
            "alpacacpp",
        ])
        self.assertTrue(parsed.update)
        self.assertTrue(parsed.prune)
        self.assertEqual(parsed.source, "github")
        self.assertEqual(parsed.tools_dir, Path("/tmp/glassbox-tools"))
        self.assertEqual(parsed.alpaca_backend, "vulkan")
        self.assertEqual(parsed.alpaca_source, "prebuilt")
        self.assertEqual(parsed.alpaca_flavor, "bonsai")
        self.assertEqual(parsed.helpers, ["alpacacpp"])
        self.assertIsNone(parser.parse_args(["ffmpeg"]).alpaca_backend)
        self.assertIsNone(parser.parse_args(["ffmpeg"]).alpaca_flavor)

        alias_parsed = parser.parse_args(["--llama-backend", "cuda", "--llama-source", "build", "llamacpp"])
        self.assertEqual(alias_parsed.alpaca_backend, "cuda")
        self.assertEqual(alias_parsed.alpaca_source, "build")
        self.assertEqual(alias_parsed.helpers, ["llamacpp"])

        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "helpers.json"
            tools_dir = Path(tmp) / "tools"
            with mock.patch.object(self.mod, "run_with_helpers", return_value=0) as run_mock:
                rc = self.mod.main([
                    "--receipt",
                    str(receipt),
                    "--tools-dir",
                    str(tools_dir),
                    "--run",
                    "--",
                    "echo",
                    "hi",
                ])
            self.assertEqual(rc, 0)
            run_mock.assert_called_once_with(receipt, ["echo", "hi"], tools_dir=tools_dir)

    def test_run_rejects_install_flags_equals_form_and_abbreviations(self):
        """Confirm ``--run`` rejects install flags, ``--run=...`` combos, and abbreviations."""
        invalid_invocations = [
            ["--update", "--run", "--", "echo", "hi"],
            ["--prune", "--run", "--", "echo", "hi"],
            ["--source", "native", "--run", "--", "echo", "hi"],
            ["--alpaca-source", "build", "--run", "--", "echo", "hi"],
            ["--alpaca-backend", "cuda", "--run", "--", "echo", "hi"],
            ["--alpaca-flavor", "bonsai", "--run", "--", "echo", "hi"],
            ["--llama-source", "build", "--run", "--", "echo", "hi"],
            ["--llama-backend", "cuda", "--run", "--", "echo", "hi"],
            ["--llama-backend", "auto", "--run", "--", "echo", "hi"],
            ["--llama-backend=auto", "--run", "--", "echo", "hi"],
            ["libreoffice", "--run=echo"],
            ["--run="],
            ["--ru", "echo", "hi"],
            ["--rec", "--run", "echo", "hi"],
        ]
        for argv in invalid_invocations:
            with self.subTest(argv=argv):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    with self.assertRaises(SystemExit) as ctx:
                        self.mod.main(argv)
                self.assertEqual(ctx.exception.code, 2)

    def test_default_preview_resolves_llama_backend_auto(self):
        """Confirm omitted ``--alpaca-backend`` resolves to ``'auto'`` and flavor to ``'upstream'``."""
        captured: list[object] = []
        host = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get")

        def fake_plan_helper(_host, helper, options=None):
            captured.append(options)
            return self.mod.Step(helper.name, "Available at /usr/bin/ffmpeg", source="detected")

        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "helpers.json"
            with (
                mock.patch.object(self.mod, "resolve_host", return_value=host),
                mock.patch.object(self.mod, "plan_helper", side_effect=fake_plan_helper),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = self.mod.main(["ffmpeg", "--receipt", str(receipt)])
        self.assertEqual(rc, 0)
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0].alpaca_backend, "auto")
        self.assertEqual(captured[0].alpaca_flavor, "upstream")

    def test_rejects_symlinked_tools_dir_in_preview_and_run_modes(self):
        """Confirm symlinked ``--tools-dir`` raises ``ValueError`` in preview and ``--run``."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_tools = root / "real_tools"
            real_tools.mkdir()
            link_tools = root / "link_tools"
            link_tools.symlink_to(real_tools)
            receipt = root / "helpers.json"

            with self.assertRaises(ValueError):
                self.mod.main(["libreoffice", "--receipt", str(receipt), "--tools-dir", str(link_tools)])
            with mock.patch.object(self.mod, "run_with_helpers") as run_mock:
                with self.assertRaises(ValueError):
                    self.mod.main([
                        "--receipt", str(receipt),
                        "--tools-dir", str(link_tools),
                        "--run", "--", "echo", "hi",
                    ])
                run_mock.assert_not_called()


class DarwinSymlinkAliasTests(unittest.TestCase):
    """Verify macOS ``/var`` and ``/tmp`` system root alias handling in ``reject_symlinks``."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def test_darwin_root_var_alias_allowed_only_for_valid_ancestors(self):
        """Confirm root-owned ``/var -> private/var`` is allowed as ancestor, not user/bad links."""
        symlinks = {Path("/var"), Path("/var/folders/tmp/link")}
        with (
            mock.patch.object(self.mod.sys, "platform", "darwin"),
            mock.patch.object(Path, "is_symlink", autospec=True, side_effect=lambda p: p in symlinks),
            mock.patch.object(self.mod.os, "lstat", return_value=mock.Mock(st_uid=0)),
            mock.patch.object(self.mod.os, "readlink", return_value="private/var"),
        ):
            accepted = self.mod.reject_symlinks(Path("/var/folders/tmp/helpers.json"))
            self.assertEqual(accepted, Path("/var/folders/tmp/helpers.json"))
            with self.assertRaises(ValueError):
                self.mod.reject_symlinks(Path("/var/folders/tmp/link"))
            with self.assertRaises(ValueError):
                self.mod.reject_symlinks(Path("/var/folders/tmp/link/helpers.json"))
            with self.assertRaises(ValueError):
                self.mod.reject_symlinks(Path("/var"))

        with (
            mock.patch.object(self.mod.sys, "platform", "darwin"),
            mock.patch.object(Path, "is_symlink", autospec=True, side_effect=lambda p: p == Path("/var")),
            mock.patch.object(self.mod.os, "lstat", return_value=mock.Mock(st_uid=501)),
            mock.patch.object(self.mod.os, "readlink", return_value="private/var"),
        ):
            with self.assertRaises(ValueError):
                self.mod.reject_symlinks(Path("/var/folders/tmp/helpers.json"))

        with (
            mock.patch.object(self.mod.sys, "platform", "darwin"),
            mock.patch.object(Path, "is_symlink", autospec=True, side_effect=lambda p: p == Path("/var")),
            mock.patch.object(self.mod.os, "lstat", return_value=mock.Mock(st_uid=0)),
            mock.patch.object(self.mod.os, "readlink", return_value="/evil/var"),
        ):
            with self.assertRaises(ValueError):
                self.mod.reject_symlinks(Path("/var/folders/tmp/helpers.json"))


class FullCatalogEdgeCasesTests(unittest.TestCase):
    """Verify V-HI-06 full 14-helper matrix, OS probes, caveats, and apply receipt recording."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def test_plan_matrix_all_14_helpers_across_5_managers(self):
        """Confirm all 70 helper × manager combinations resolve to expected source and packages."""
        hosts = {
            "apt-get": self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "debian"),
            "dnf": self.mod.Host("Linux", "x86_64", "fedora", "dnf", True, "/usr/bin/dnf", "fedora"),
            "pacman": self.mod.Host("Linux", "x86_64", "arch", "pacman", True, "/usr/bin/pacman", "arch"),
            "brew": self.mod.Host("Darwin", "arm64", None, "brew", False, "/opt/homebrew/bin/brew"),
            "winget": self.mod.Host("Windows", "AMD64", None, "winget", False, "winget"),
        }
        with (
            mock.patch.object(self.mod, "detect", return_value=None),
            mock.patch.object(self.mod.shutil, "which", return_value="/usr/bin/which"),
        ):
            for name, helper in self.mod.CATALOG.items():
                for mgr, host in hosts.items():
                    with self.subTest(helper=name, manager=mgr):
                        step = self.mod.plan_helper(host, helper, self.mod.PlanOptions())
                        expected_src = _EXPECTED_DEFAULT_SOURCES[name][mgr]
                        self.assertEqual(step.source, expected_src)
                        if expected_src == "native":
                            pkgs, is_cask = _EXPECTED_NATIVE_PACKAGES[name][mgr]
                            self.assertTrue(step.commands)
                            self.assertEqual(step.commands[-1][-1], pkgs[-1])
                            self.assertEqual("--cask" in step.commands[-1], is_cask)
                        else:
                            self.assertEqual(step.commands, ())

    def test_chromium_detection_os_paths_and_debian_vs_ubuntu_planning(self):
        """Confirm macOS/Windows Chrome detection and Debian native vs Ubuntu manual snap guidance."""
        helper = self.mod.CATALOG["chromium"]
        mac_host = self.mod.Host("Darwin", "arm64", None, "brew", False, "/opt/homebrew/bin/brew")
        win_host = self.mod.Host("Windows", "AMD64", None, "winget", False, "winget")
        mac_chromium = "/Applications/Chromium.app/Contents/MacOS/Chromium"

        def fake_mac_run(argv, **_kwargs):
            if argv[0] == mac_chromium:
                return mock.Mock(returncode=0, stdout="Chromium 158.0\n", stderr="")
            raise FileNotFoundError(argv[0])

        with (
            mock.patch.object(self.mod.shutil, "which", return_value=None),
            mock.patch.object(self.mod.subprocess, "run", side_effect=fake_mac_run),
        ):
            self.assertEqual(self.mod.detect(mac_host, helper).path, mac_chromium)

        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "Google" / "Chrome" / "Application"
            (app_dir / "131.0.6778.86").mkdir(parents=True)
            win_chrome = app_dir / "chrome.exe"
            win_chrome.write_bytes(b"MZ")
            with (
                mock.patch.object(self.mod.shutil, "which", return_value=None),
                mock.patch.object(self.mod.subprocess, "run") as run_mock,
                mock.patch.dict(os.environ, {"ProgramFiles": tmp}, clear=True),
            ):
                found = self.mod.detect(win_host, helper)
            run_mock.assert_not_called()
            self.assertEqual(found, self.mod.Detected(path=os.path.abspath(str(win_chrome)), version="131.0.6778.86"))

        debian = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "debian")
        ubuntu = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "ubuntu")
        with mock.patch.object(self.mod, "detect", return_value=None):
            deb_step = self.mod.plan_helper(debian, helper, self.mod.PlanOptions())
            ubu_default = self.mod.plan_helper(ubuntu, helper, self.mod.PlanOptions())
            ubu_native = self.mod.plan_helper(ubuntu, helper, self.mod.PlanOptions(source="native"))
        self.assertEqual(deb_step.source, "native")
        self.assertEqual(deb_step.commands[-1], ("/usr/bin/apt-get", "install", "chromium"))
        for step in (ubu_default, ubu_native):
            self.assertEqual(step.source, "manual")
            self.assertEqual(step.commands, ())
            self.assertIn("snap", step.action.lower())

    def test_7zz_probes_7z_fallback_and_windows_path(self):
        """Confirm ``7zz`` falls back to ``7z`` on Unix and ``7-Zip/7z.exe`` on Windows."""
        helper = self.mod.CATALOG["7zz"]
        linux_host = self.mod.Host("Linux", "x86_64", "debian", "apt-get", False, "/usr/bin/apt-get")
        win_host = self.mod.Host("Windows", "AMD64", None, "winget", False, "winget")
        probed: list[str] = []

        def fake_which(name: str):
            probed.append(name)
            return "/usr/bin/7z" if name == "7z" else None

        with (
            mock.patch.object(self.mod.shutil, "which", side_effect=fake_which),
            mock.patch.object(
                self.mod.subprocess,
                "run",
                return_value=mock.Mock(returncode=0, stdout="7-Zip 25.01\n", stderr=""),
            ),
        ):
            found = self.mod.detect(linux_host, helper)
        self.assertEqual(probed, ["7zz", "7z"])
        self.assertEqual(found.path, "/usr/bin/7z")
        self.assertEqual(found.version, "7-Zip 25.01")

        win_7z = "/fake/ProgramFiles/7-Zip/7z.exe"
        with (
            mock.patch.object(self.mod.shutil, "which", return_value=None),
            mock.patch.dict(os.environ, {"ProgramFiles": "/fake/ProgramFiles"}, clear=True),
            mock.patch.object(
                self.mod.subprocess,
                "run",
                side_effect=lambda argv, **_: (
                    mock.Mock(returncode=0, stdout="7-Zip 26.06\n", stderr="")
                    if argv[0] == win_7z
                    else mock.Mock(returncode=1, stdout="", stderr="")
                ),
            ),
        ):
            self.assertEqual(self.mod.detect(win_host, helper).path, win_7z)

    def test_detect_winget_links_and_arch_exiftool_vendor_perl(self):
        """Confirm Windows WinGet Links probing and Linux ``/usr/bin/vendor_perl/exiftool`` fallback."""
        win_host = self.mod.Host("Windows", "AMD64", None, "winget", False, "winget")
        winget_qpdf = str(Path("/fake/LocalAppData") / "Microsoft" / "WinGet" / "Links" / "qpdf.exe")
        with (
            mock.patch.object(self.mod.shutil, "which", return_value=None),
            mock.patch.dict(os.environ, {"LOCALAPPDATA": "/fake/LocalAppData"}, clear=True),
            mock.patch.object(
                self.mod.subprocess,
                "run",
                side_effect=lambda argv, **_: (
                    mock.Mock(returncode=0, stdout="qpdf version 12.4.2\n", stderr="")
                    if argv[0] == winget_qpdf
                    else mock.Mock(returncode=1, stdout="", stderr="")
                ),
            ),
        ):
            found_qpdf = self.mod.detect(win_host, self.mod.CATALOG["qpdf"])
        self.assertIsNotNone(found_qpdf)
        self.assertEqual(found_qpdf.path, winget_qpdf)

        arch_host = self.mod.Host("Linux", "x86_64", "arch", "pacman", False, "/usr/bin/pacman", "arch")
        vendor_exiftool = "/usr/bin/vendor_perl/exiftool"
        with (
            mock.patch.object(self.mod.shutil, "which", return_value=None),
            mock.patch.object(
                self.mod.subprocess,
                "run",
                side_effect=lambda argv, **_: (
                    mock.Mock(returncode=0, stdout="13.55\n", stderr="")
                    if argv[0] == vendor_exiftool
                    else mock.Mock(returncode=1, stdout="", stderr="")
                ),
            ),
        ):
            found_exif = self.mod.detect(arch_host, self.mod.CATALOG["exiftool"])
        self.assertIsNotNone(found_exif)
        self.assertEqual(found_exif.path, vendor_exiftool)
        self.assertEqual(found_exif.version, "13.55")

    def test_windows_poppler_manual_by_default_and_native_override_with_note(self):
        """Confirm Windows ``poppler`` defaults to manual and uses community build only with ``--source native``."""
        win_host = self.mod.Host("Windows", "AMD64", None, "winget", False, "winget")
        helper = self.mod.CATALOG["poppler"]
        with mock.patch.object(self.mod, "detect", return_value=None):
            default_step = self.mod.plan_helper(win_host, helper, self.mod.PlanOptions())
            native_step = self.mod.plan_helper(win_host, helper, self.mod.PlanOptions(source="native"))
        self.assertEqual(default_step.source, "manual")
        self.assertEqual(default_step.commands, ())
        self.assertIn("oschwartz10612.Poppler", default_step.action)
        self.assertIn("--source native", default_step.action)
        self.assertEqual(native_step.source, "native")
        self.assertEqual(
            native_step.commands,
            (("winget", "install", "--source", "winget", "--exact", "--id", "oschwartz10612.Poppler"),),
        )
        self.assertTrue(any("oschwartz10612.Poppler" in note for note in native_step.notes))

        with tempfile.TemporaryDirectory() as tmp:
            stdout = io.StringIO()
            with (
                mock.patch.object(self.mod, "resolve_host", return_value=win_host),
                mock.patch.object(self.mod, "detect", return_value=None),
                contextlib.redirect_stdout(stdout),
            ):
                rc = self.mod.main(["poppler", "--source", "native", "--receipt", str(Path(tmp) / "h.json")])
        self.assertEqual(rc, 0)
        self.assertIn("Note: Community WinGet build (oschwartz10612.Poppler)", stdout.getvalue())

    def test_tree_sitter_detection_and_apt_source_native_install_and_upgrade(self):
        """Confirm ``tree-sitter`` probes ``--version`` and honors APT ``--source native`` install/upgrade."""
        helper = self.mod.CATALOG["tree-sitter"]
        apt_host = self.mod.Host("Linux", "x86_64", "debian", "apt-get", False, "/usr/bin/apt-get", "debian")
        probed_argv: list[list[str]] = []

        def fake_run(argv, **_kwargs):
            probed_argv.append(list(argv))
            return mock.Mock(returncode=0, stdout="tree-sitter 0.27.2\n", stderr="")

        with (
            mock.patch.object(
                self.mod.shutil,
                "which",
                side_effect=lambda name: "/usr/local/bin/tree-sitter" if name == "tree-sitter" else None,
            ),
            mock.patch.object(self.mod.subprocess, "run", side_effect=fake_run),
        ):
            found = self.mod.detect(apt_host, helper)
            detected_step = self.mod.plan_helper(apt_host, helper, self.mod.PlanOptions())
        self.assertEqual(found, self.mod.Detected(path="/usr/local/bin/tree-sitter", version="tree-sitter 0.27.2"))
        self.assertEqual(probed_argv[0], ["/usr/local/bin/tree-sitter", "--version"])
        self.assertEqual(detected_step.source, "detected")
        self.assertEqual(detected_step.action, "Available at /usr/local/bin/tree-sitter")

        with (
            mock.patch.object(self.mod, "detect", return_value=None),
            mock.patch.object(
                self.mod.shutil,
                "which",
                side_effect=lambda name: "/usr/bin/sudo" if name == "sudo" else None,
            ),
        ):
            native_install = self.mod.plan_helper(apt_host, helper, self.mod.PlanOptions(source="native"))
            native_receipt = {
                "schema": 2,
                "helpers": {"tree_sitter": {"path": "/usr/bin/tree-sitter", "source": "native"}},
            }
            native_upgrade = self.mod.plan_helper(
                apt_host, helper, self.mod.PlanOptions(update=True, receipt=native_receipt)
            )
        self.assertEqual(native_install.source, "native")
        self.assertEqual(
            native_install.commands,
            (("/usr/bin/sudo", "/usr/bin/apt-get", "update"), ("/usr/bin/sudo", "/usr/bin/apt-get", "install", "tree-sitter-cli")),
        )
        self.assertEqual(native_upgrade.source, "native")
        self.assertEqual(native_upgrade.status, "update")
        self.assertEqual(
            native_upgrade.commands,
            (
                ("/usr/bin/sudo", "/usr/bin/apt-get", "update"),
                ("/usr/bin/sudo", "/usr/bin/apt-get", "install", "--only-upgrade", "tree-sitter-cli"),
            ),
        )

    def test_llamacpp_detection_and_platform_sources(self):
        """Confirm ``alpacacpp`` reuses ``llama-cli`` and defaults to source build on all platforms."""
        helper = self.mod.CATALOG["alpacacpp"]
        linux = self.mod.Host("Linux", "x86_64", "debian", "apt-get", False, "/usr/bin/apt-get", "debian")
        mac = self.mod.Host("Darwin", "arm64", None, "brew", False, "/opt/homebrew/bin/brew")
        win = self.mod.Host("Windows", "AMD64", None, "winget", False, "winget")

        with (
            mock.patch.object(
                self.mod.shutil,
                "which",
                side_effect=lambda name: "/usr/local/bin/llama-cli" if name == "llama-cli" else None,
            ),
            mock.patch.object(
                self.mod.subprocess,
                "run",
                return_value=mock.Mock(returncode=0, stdout="version: 12774\n", stderr=""),
            ),
        ):
            detected_step = self.mod.plan_helper(linux, helper, self.mod.PlanOptions())
        self.assertEqual(detected_step.source, "detected")
        self.assertEqual(detected_step.action, "Available at /usr/local/bin/llama-cli")

        with mock.patch.object(self.mod, "detect", return_value=None):
            self.assertEqual(self.mod.plan_helper(linux, helper, self.mod.PlanOptions()).source, "build")
            self.assertEqual(self.mod.plan_helper(mac, helper, self.mod.PlanOptions()).source, "build")
            self.assertEqual(self.mod.plan_helper(win, helper, self.mod.PlanOptions()).source, "build")
            prebuilt = self.mod.plan_helper(linux, helper, self.mod.PlanOptions(alpaca_source="prebuilt"))
            win_build = self.mod.plan_helper(win, helper, self.mod.PlanOptions(alpaca_source="build"))
        self.assertEqual(prebuilt.source, "github")
        self.assertEqual(win_build.source, "build")

    def test_apply_records_detected_chromium_and_native_yt_dlp_in_v2_receipt(self):
        """Confirm ``--apply`` records reused ``detected`` and installed ``native`` helpers in v2 receipt."""
        arch = self.mod.Host("Linux", "x86_64", "arch", "pacman", True, "/usr/bin/pacman", "arch")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chrome_bin = root / "google-chrome"
            chrome_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            yt_bin = root / "yt-dlp"
            yt_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            receipt = root / "helpers.json"
            installed = {"yt-dlp": False}

            def fake_detect(_host, helper):
                if helper.name == "chromium":
                    return self.mod.Detected(path=str(chrome_bin), version="Google Chrome 158.0")
                if helper.name == "yt-dlp" and installed["yt-dlp"]:
                    return self.mod.Detected(path=str(yt_bin), version="2026.11.23")
                return None

            def fake_run(_cmd, check=False):
                installed["yt-dlp"] = True
                return mock.Mock(returncode=0)

            with (
                mock.patch.object(self.mod, "resolve_host", return_value=arch),
                mock.patch.object(self.mod, "detect", side_effect=fake_detect),
                mock.patch.object(self.mod.subprocess, "run", side_effect=fake_run),
                mock.patch.object(self.mod.sys.stdin, "isatty", return_value=True),
                mock.patch("builtins.input", return_value="yes"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = self.mod.main(["chromium", "yt-dlp", "--receipt", str(receipt), "--apply"])
            self.assertEqual(rc, 0)
            saved = json.loads(receipt.read_text(encoding="utf-8"))
        self.assertEqual(saved["schema"], 2)
        self.assertEqual(
            saved["helpers"]["chromium"],
            {"path": str(chrome_bin), "source": "detected", "version": "Google Chrome 158.0"},
        )
        self.assertEqual(
            saved["helpers"]["yt_dlp"],
            {"path": str(yt_bin), "source": "native", "version": "2026.11.23"},
        )

    def test_apply_unimplemented_github_and_build_fail_closed(self):
        """Confirm ``--apply`` fails closed on unimplemented build/github steps and keeps mixed work."""
        debian = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "debian")
        windows = self.mod.Host("Windows", "AMD64", None, "winget", False, "winget")
        stubs = {
            "Linux": self.mod.Step("alpacacpp", "Build from latest Alpaca.cpp release or main commit", source="build"),
            "Windows": self.mod.Step("alpacacpp", "Install from official GitHub release", source="github"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root, receipt = Path(tmp), Path(tmp) / "helpers.json"
            for host in (debian, windows):
                stdout, stderr = io.StringIO(), io.StringIO()
                with (
                    mock.patch.object(self.mod, "resolve_host", return_value=host),
                    mock.patch.object(self.mod, "plan_helper", return_value=stubs[host.system]),
                    contextlib.redirect_stdout(stdout),
                    contextlib.redirect_stderr(stderr),
                ):
                    rc = self.mod.main(["alpacacpp", "--receipt", str(receipt), "--apply"])
                self.assertEqual(rc, 1)
                self.assertNotIn("Save parse environment", stdout.getvalue())
                self.assertIn("alpacacpp", stderr.getvalue())
                self.assertFalse(receipt.exists())

            ffmpeg_bin = root / "ffmpeg"
            ffmpeg_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            mixed_err, real_plan = io.StringIO(), self.mod.plan_helper
            fake_plan = lambda h, hlp, o=None: stubs["Linux"] if hlp.name == "alpacacpp" else real_plan(h, hlp, o)
            fake_det = lambda _h, hlp: self.mod.Detected(str(ffmpeg_bin), "7.0") if hlp.name == "ffmpeg" else None
            with (
                mock.patch.object(self.mod, "resolve_host", return_value=debian),
                mock.patch.object(self.mod, "plan_helper", side_effect=fake_plan),
                mock.patch.object(self.mod, "detect", side_effect=fake_det),
                mock.patch.object(self.mod.sys.stdin, "isatty", return_value=True),
                mock.patch("builtins.input", return_value="yes"),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(mixed_err),
            ):
                mixed_rc = self.mod.main(["ffmpeg", "alpacacpp", "--receipt", str(receipt), "--apply"])
            self.assertEqual(mixed_rc, 1)
            self.assertIn("alpacacpp", mixed_err.getvalue())
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(saved["helpers"]["ffmpeg"]["path"], str(ffmpeg_bin))
            self.assertNotIn("alpacacpp", saved["helpers"])

    def test_windows_chromium_detection_non_spawning_version_selection(self):
        """Confirm Windows Chrome reads highest sibling version dir without calling ``subprocess.run``."""
        win_host = self.mod.Host("Windows", "AMD64", None, "winget", False, "winget")
        helper = self.mod.CATALOG["chromium"]
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "Google" / "Chrome" / "Application"
            for name in ("130.0.6723.117", "131.0.6778.9", "131.0.6778.86"):
                (app_dir / name).mkdir(parents=True)
            (app_dir / "999.0.0.1").write_text("file-not-dir", encoding="utf-8")
            chrome = app_dir / "chrome.exe"
            chrome.write_bytes(b"MZ")
            with (
                mock.patch.object(self.mod.shutil, "which", return_value=None),
                mock.patch.object(self.mod.subprocess, "run") as run_mock,
                mock.patch.dict(os.environ, {"ProgramFiles": tmp}, clear=True),
            ):
                found = self.mod.detect(win_host, helper)
            run_mock.assert_not_called()
            self.assertEqual(found, self.mod.Detected(path=os.path.abspath(str(chrome)), version="131.0.6778.86"))

        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "Google" / "Chrome" / "Application"
            app_dir.mkdir(parents=True)
            chrome = app_dir / "chrome.exe"
            chrome.write_bytes(b"MZ")
            with (
                mock.patch.object(self.mod.shutil, "which", return_value=None),
                mock.patch.object(self.mod.subprocess, "run") as run_mock,
                mock.patch.dict(os.environ, {"ProgramFiles": tmp}, clear=True),
            ):
                no_ver = self.mod.detect(win_host, helper)
            run_mock.assert_not_called()
            self.assertEqual(no_ver, self.mod.Detected(path=os.path.abspath(str(chrome)), version=None))
            chrome.unlink()
            chrome.mkdir()
            with (
                mock.patch.object(self.mod.shutil, "which", return_value=None),
                mock.patch.object(self.mod.subprocess, "run") as run_mock,
                mock.patch.dict(os.environ, {"ProgramFiles": tmp}, clear=True),
            ):
                self.assertIsNone(self.mod.detect(win_host, helper))
            run_mock.assert_not_called()

    def test_expand_os_paths_rejects_relative_traversal_and_double_expansion(self):
        """Confirm ``_expand_os_paths`` rejects relative/traversal env vars and expands in one pass."""
        win_host = self.mod.Host("Windows", "AMD64", None, "winget", False, "winget")
        chrome = self.mod.CATALOG["chromium"]
        bad_envs = [
            {"ProgramFiles": "relative/ProgramFiles", "LOCALAPPDATA": "relative/Local"},
            {"ProgramFiles": "/abs/../escape", "LOCALAPPDATA": r"C:\Users\me\..\other"},
            {"ProgramFiles": "C:drive-relative", "LOCALAPPDATA": ""},
        ]
        for env in bad_envs:
            with self.subTest(env=env), mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual(self.mod._expand_os_paths(win_host, chrome), [])

        tricky_env = {"ProgramFiles": "/fake/{LOCALAPPDATA}", "LOCALAPPDATA": "/real/local"}
        with mock.patch.dict(os.environ, tricky_env, clear=True):
            expanded = self.mod._expand_os_paths(win_host, chrome)
        self.assertIn(Path("/fake/{LOCALAPPDATA}/Google/Chrome/Application/chrome.exe"), expanded)
        self.assertNotIn(Path("/fake//real/local/Google/Chrome/Application/chrome.exe"), expanded)
        self.assertIn(Path("/real/local/Microsoft/WinGet/Links/google-chrome.exe"), expanded)

    def test_record_apply_receipt_isolates_validation_failure_and_preserves_siblings(self):
        """Confirm invalid helper fails apply while preserving valid sibling helper and tessdata."""
        arch = self.mod.Host("Linux", "x86_64", "arch", "pacman", True, "/usr/bin/pacman", "arch")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools_dir = root / "tools"
            tools_dir.mkdir()
            real_chrome = root / "real-chrome"
            real_chrome.write_text("#!/bin/sh\n", encoding="utf-8")
            bad_chrome = tools_dir / "chrome-link"
            bad_chrome.symlink_to(real_chrome)
            ffmpeg_bin = root / "ffmpeg"
            ffmpeg_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            tessdata = root / "tessdata"
            tessdata.mkdir()
            (tessdata / "eng.traineddata").write_bytes(b"data")
            receipt = root / "helpers.json"
            stderr = io.StringIO()

            def fake_detect(_host, helper):
                if helper.name == "chromium":
                    return self.mod.Detected(path=str(bad_chrome), version="131.0")
                if helper.name == "ffmpeg":
                    return self.mod.Detected(path=str(ffmpeg_bin), version="7.0")
                return None

            with (
                mock.patch.object(self.mod, "resolve_host", return_value=arch),
                mock.patch.object(self.mod, "detect", side_effect=fake_detect),
                mock.patch.object(self.mod.sys.stdin, "isatty", return_value=True),
                mock.patch("builtins.input", return_value="yes"),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(stderr),
            ):
                rc = self.mod.main([
                    "chromium", "ffmpeg", "--tess-lang", "eng", "--tessdata-dir", str(tessdata),
                    "--tools-dir", str(tools_dir), "--receipt", str(receipt), "--apply",
                ])
            self.assertEqual(rc, 1)
            self.assertIn("chromium:", stderr.getvalue())
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(saved["helpers"]["ffmpeg"]["path"], str(ffmpeg_bin))
            self.assertEqual(saved["tessdata"], str(tessdata))
            self.assertNotIn("chromium", saved["helpers"])

    def test_detect_normalizes_dotdot_in_path_candidates(self):
        """Confirm ``detect()`` collapses ``..`` segments via ``os.path.abspath``."""
        linux = self.mod.Host("Linux", "x86_64", "debian", "apt-get", False, "/usr/bin/apt-get")
        with (
            mock.patch.object(self.mod.shutil, "which", return_value="/fake/bin/../real/ffmpeg"),
            mock.patch.object(
                self.mod.subprocess,
                "run",
                return_value=mock.Mock(returncode=0, stdout="ffmpeg version 7.0\n", stderr=""),
            ),
        ):
            found = self.mod.detect(linux, self.mod.CATALOG["ffmpeg"])
        self.assertEqual(found, self.mod.Detected(path="/fake/real/ffmpeg", version="ffmpeg version 7.0"))

    def test_chromium_probe_orders_and_ubuntu_reuses_existing_chrome(self):
        """Confirm Linux PATH probe order, macOS Chrome-first order, and Ubuntu reuse as detected."""
        helper = self.mod.CATALOG["chromium"]
        ubuntu = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "ubuntu")
        probed: list[str] = []

        def fake_which(name: str):
            probed.append(name)
            return "/usr/bin/chromium-browser" if name == "chromium-browser" else None

        with (
            mock.patch.object(self.mod.shutil, "which", side_effect=fake_which),
            mock.patch.object(
                self.mod.subprocess,
                "run",
                return_value=mock.Mock(returncode=0, stdout="Chromium 131.0\n", stderr=""),
            ),
        ):
            found = self.mod.detect(ubuntu, helper)
        self.assertEqual(probed, ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser"])
        self.assertEqual(found.path, "/usr/bin/chromium-browser")

        mac_host = self.mod.Host("Darwin", "arm64", None, "brew", False, "/opt/homebrew/bin/brew")
        mac_calls: list[str] = []

        def fake_mac_run(argv, **_kwargs):
            mac_calls.append(argv[0])
            return mock.Mock(returncode=0, stdout="Google Chrome 131.0\n", stderr="")

        with (
            mock.patch.object(self.mod.shutil, "which", return_value=None),
            mock.patch.object(self.mod.subprocess, "run", side_effect=fake_mac_run),
        ):
            mac_found = self.mod.detect(mac_host, helper)
        self.assertEqual(mac_found.path, "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        self.assertEqual(mac_calls, ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"])

        with mock.patch.object(
            self.mod,
            "detect",
            return_value=self.mod.Detected(path="/usr/bin/google-chrome", version="Google Chrome 131.0"),
        ):
            ubu_step = self.mod.plan_helper(ubuntu, helper, self.mod.PlanOptions())
        self.assertEqual(ubu_step.source, "detected")
        self.assertEqual(ubu_step.action, "Available at /usr/bin/google-chrome")


class WindowsNoCwdResolutionTests(unittest.TestCase):
    """Verify Windows ``_which_no_cwd`` blocks implicit CWD executable hijacking."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def test_windows_detect_and_build_host_skip_cwd_decoy_for_explicit_path(self):
        """Confirm Windows ``detect`` and ``_build_host`` skip CWD decoys and use explicit ``PATH``."""
        win_host = self.mod.Host("Windows", "AMD64", None, "winget", False, "winget")
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cwd_dir, path_dir = root / "cwd", root / "bin"
            cwd_dir.mkdir()
            path_dir.mkdir()
            (cwd_dir / "ffmpeg.exe").write_bytes(b"DECOY")
            (cwd_dir / "winget.exe").write_bytes(b"DECOY")
            real_ffmpeg = path_dir / "ffmpeg.exe"
            real_winget = path_dir / "winget.exe"
            real_ffmpeg.write_bytes(b"REAL")
            real_winget.write_bytes(b"REAL")
            env = {"PATH": str(path_dir), "PATHEXT": ".COM;.EXE;.BAT;.CMD"}
            cwd_first = lambda name: str(cwd_dir / f"{name}.exe") if (cwd_dir / f"{name}.exe").is_file() else None
            os.chdir(cwd_dir)
            try:
                with (
                    mock.patch.dict(os.environ, env, clear=True),
                    mock.patch.object(self.mod.shutil, "which", side_effect=cwd_first),
                    mock.patch.object(
                        self.mod.subprocess,
                        "run",
                        return_value=mock.Mock(returncode=0, stdout="ffmpeg version 7.0\n", stderr=""),
                    ) as run_mock,
                ):
                    resolved_host = self.mod._build_host("Windows", "AMD64", Path("/nonexistent"))
                    found = self.mod.detect(win_host, self.mod.CATALOG["ffmpeg"])
                self.assertEqual(resolved_host.manager, "winget")
                self.assertEqual(resolved_host.manager_path, os.path.abspath(str(real_winget)))
                self.assertEqual(found, self.mod.Detected(path=os.path.abspath(str(real_ffmpeg)), version="ffmpeg version 7.0"))
                self.assertEqual(run_mock.call_args.args[0][0], os.path.abspath(str(real_ffmpeg)))

                real_ffmpeg.unlink()
                real_winget.unlink()
                with (
                    mock.patch.dict(os.environ, env, clear=True),
                    mock.patch.object(self.mod.shutil, "which", side_effect=cwd_first),
                    mock.patch.object(self.mod.subprocess, "run") as absent_run,
                ):
                    no_mgr_host = self.mod._build_host("Windows", "AMD64", Path("/nonexistent"))
                    missing = self.mod.detect(win_host, self.mod.CATALOG["ffmpeg"])
                self.assertIsNone(no_mgr_host.manager)
                self.assertIsNone(missing)
                absent_run.assert_not_called()
            finally:
                os.chdir(orig_cwd)

    def test_windows_which_no_cwd_allows_explicit_dot_or_cwd_in_path(self):
        """Confirm ``_which_no_cwd`` permits CWD hits only when ``.`` or CWD is explicitly in ``PATH``."""
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cwd_dir, other_dir = root / "cwd", root / "other"
            cwd_dir.mkdir()
            other_dir.mkdir()
            (cwd_dir / "ffmpeg.exe").write_bytes(b"EXE")
            os.chdir(cwd_dir)
            try:
                with mock.patch.object(self.mod.shutil, "which", return_value=r".\ffmpeg.exe"):
                    for blocked_path in ("", f"{other_dir}{os.pathsep}", f'""{os.pathsep}{other_dir}'):
                        with mock.patch.dict(os.environ, {"PATH": blocked_path}, clear=True):
                            self.assertIsNone(self.mod._which_no_cwd("ffmpeg", "Windows"))
                    for allowed_path in (".", f".{os.pathsep}{other_dir}", f'"{cwd_dir}"'):
                        with mock.patch.dict(os.environ, {"PATH": allowed_path}, clear=True):
                            self.assertEqual(self.mod._which_no_cwd("ffmpeg", "Windows"), r".\ffmpeg.exe")
            finally:
                os.chdir(orig_cwd)

    def test_windows_llama_probes_ignore_cwd_decoys(self):
        """Confirm Windows CUDA/nvcc/compiler/glslc/cmake/git probes discard implicit CWD decoys."""
        win_host = self.mod.Host("Windows", "AMD64", None, "winget", False, "winget")
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            cwd_dir = Path(tmp) / "cwd"
            cwd_dir.mkdir()
            os.chdir(cwd_dir)
            try:
                with (
                    mock.patch.dict(os.environ, {"PATH": str(Path(tmp) / "empty")}, clear=True),
                    mock.patch.object(self.mod.shutil, "which", side_effect=lambda name: rf".\{name}.exe"),
                    mock.patch.object(self.mod.subprocess, "run") as run_mock,
                ):
                    probe = self.mod.probe_llama_env(win_host)
                self.assertIsNone(probe.cuda_driver)
                self.assertIsNone(probe.nvcc_path)
                self.assertIsNone(probe.compiler_path)
                self.assertIsNone(probe.glslc_path)
                self.assertIsNone(probe.cmake_path)
                self.assertIsNone(probe.git_path)
                run_mock.assert_not_called()
            finally:
                os.chdir(orig_cwd)

    def test_darwin_private_var_cwd_matches_var_path_in_which_no_cwd(self):
        """Confirm macOS ``/private/var`` CWD matches ``/var`` paths in ``_is_in_cwd`` and ``_which_no_cwd``."""
        cwd = "/private/var/folders/x/tmp1"
        found = "/var/folders/x/tmp1/ffmpeg.exe"
        with mock.patch.object(self.mod.sys, "platform", "darwin"):
            self.assertTrue(self.mod._is_in_cwd(found, cwd))
            with (
                mock.patch.object(self.mod.os, "getcwd", return_value=cwd),
                mock.patch.object(self.mod.shutil, "which", return_value=found),
                mock.patch.dict(os.environ, {"PATH": "/var/folders/x/other"}, clear=True),
            ):
                self.assertIsNone(self.mod._which_no_cwd("ffmpeg", "Windows"))
            with (
                mock.patch.object(self.mod.os, "getcwd", return_value=cwd),
                mock.patch.object(self.mod.shutil, "which", return_value=r".\ffmpeg.exe"),
                mock.patch.dict(os.environ, {"PATH": "/var/folders/x/tmp1"}, clear=True),
            ):
                self.assertEqual(self.mod._which_no_cwd("ffmpeg", "Windows"), r".\ffmpeg.exe")


if __name__ == "__main__":
    unittest.main()
