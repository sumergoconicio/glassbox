"""Offline unit tests for receipt schema v2, validation, and --run PATH discipline (V-HI-03)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "install-helpers.py"


def load_install_helpers():
    """Load ``extensionalities/scripts/install-helpers.py`` as an isolated module."""
    spec = importlib.util.spec_from_file_location("install_helpers_receipt_under_test", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load module spec from {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_executable(path: Path) -> Path:
    """Create a dummy executable regular file at ``path`` and return it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    return path


class ReceiptKeyAndToolsDirTests(unittest.TestCase):
    """Verify receipt key normalization and per-OS default tools directory."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def test_receipt_key_normalizes_hyphens(self):
        """Confirm ``receipt_key`` replaces hyphens with underscores."""
        self.assertEqual(self.mod.receipt_key("yt-dlp"), "yt_dlp")
        self.assertEqual(self.mod.receipt_key("libreoffice"), "libreoffice")
        self.assertEqual(self.mod.receipt_key("llama-mtmd-cli"), "llama_mtmd_cli")

    def test_default_tools_dir_per_os(self):
        """Confirm Linux/macOS and Windows ``default_tools_dir`` locations."""
        home = Path("/fake/home")
        with mock.patch.object(Path, "home", return_value=home):
            self.assertEqual(self.mod.default_tools_dir("Linux"), home / ".local/share/glassbox/tools")
            self.assertEqual(self.mod.default_tools_dir("Darwin"), home / ".local/share/glassbox/tools")
            with mock.patch.dict(os.environ, {"LOCALAPPDATA": "/fake/LocalAppData"}, clear=True):
                self.assertEqual(
                    self.mod.default_tools_dir("Windows"),
                    Path("/fake/LocalAppData") / "glassbox" / "tools",
                )
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(
                    self.mod.default_tools_dir("Windows"),
                    home / "AppData" / "Local" / "glassbox" / "tools",
                )


class ReceiptV2ReadWriteTests(unittest.TestCase):
    """Verify v1 compatibility, v2 schema validation, and ``write_entry`` persistence."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def test_read_v1_receipt_defaults_helpers_and_preserves_unknown_keys(self):
        """Confirm v1 receipts read with ``helpers == {}`` and do not modify disk."""
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "helpers.json"
            original = {
                "libreoffice": "/usr/bin/soffice",
                "tessdata": "/opt/tessdata",
                "tessdata_revision": "rev123",
                "custom_meta": {"keep": True},
            }
            raw_text = json.dumps(original, indent=2) + "\n"
            receipt.write_text(raw_text, encoding="utf-8")

            loaded = self.mod.read_v2(receipt)
            self.assertEqual(loaded["helpers"], {})
            self.assertEqual(loaded["libreoffice"], "/usr/bin/soffice")
            self.assertEqual(loaded["custom_meta"], {"keep": True})
            self.assertEqual(receipt.read_text(encoding="utf-8"), raw_text)

    def test_read_v2_rejects_malformed_schema_and_helpers(self):
        """Confirm invalid ``schema``, ``helpers`` container, or helper fields raise ``ValueError``."""
        bad_payloads = [
            {"schema": "2"},
            {"schema": True},
            {"schema": 0},
            {"schema": None},
            {"helpers": []},
            {"helpers": None},
            {"helpers": {"": {"path": "/usr/bin/x", "source": "detected"}}},
            {"helpers": {"ffmpeg": "not-a-dict"}},
            {"helpers": {"ffmpeg": {"path": "/usr/bin/ffmpeg", "source": "pip"}}},
            {"helpers": {"ffmpeg": {"path": "", "source": "detected"}}},
            {"helpers": {"ffmpeg": {"path": 123, "source": "detected"}}},
            {"helpers": {"ffmpeg": {"path": "relative/ffmpeg", "source": "detected"}}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "helpers.json"
            for payload in bad_payloads:
                with self.subTest(payload=payload):
                    receipt.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        self.mod.read_v2(receipt)

    def test_write_entry_upgrades_v1_normalizes_keys_and_preserves_unknown(self):
        """Confirm ``write_entry`` writes v2, normalizes ``yt-dlp``, and preserves unknown fields."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt = root / "helpers.json"
            receipt.write_text(
                json.dumps({"tessdata": str(root / "tess"), "unknown_top": [1, 2]}) + "\n",
                encoding="utf-8",
            )
            yt_bin = _make_executable(root / "tools" / "yt-dlp" / "2026.11.23" / "yt-dlp")
            entry = {
                "path": str(yt_bin),
                "source": "github",
                "version": "2026.11.23",
                "assets": [{"name": "yt-dlp_linux", "sha256": "a" * 64}],
            }
            updated = self.mod.write_entry(receipt, "yt-dlp", entry)
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(updated, saved)
            self.assertEqual(saved["schema"], 2)
            self.assertEqual(saved["unknown_top"], [1, 2])
            self.assertEqual(saved["tessdata"], str(root / "tess"))
            self.assertEqual(saved["helpers"]["yt_dlp"], entry)
            self.assertNotIn("yt-dlp", saved["helpers"])

    def test_write_entry_keeps_top_level_libreoffice_in_sync(self):
        """Confirm writing ``libreoffice`` syncs top-level key and ``helpers.libreoffice.path``."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt = root / "helpers.json"
            lo_v1 = _make_executable(root / "lo1" / "soffice")
            lo_v2 = _make_executable(root / "lo2" / "soffice")
            ff_bin = _make_executable(root / "ff" / "ffmpeg")

            self.mod.write_entry(receipt, "ffmpeg", {"path": str(ff_bin), "source": "detected"})
            self.mod.write_entry(receipt, "libreoffice", {"path": str(lo_v1), "source": "native"})
            saved1 = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(saved1["libreoffice"], str(lo_v1))
            self.assertEqual(saved1["helpers"]["libreoffice"]["path"], str(lo_v1))
            self.assertEqual(saved1["helpers"]["ffmpeg"]["path"], str(ff_bin))

            self.mod.write_entry(receipt, "libreoffice", {"path": str(lo_v2), "source": "detected"})
            saved2 = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(saved2["libreoffice"], str(lo_v2))
            self.assertEqual(saved2["helpers"]["libreoffice"]["path"], str(lo_v2))
            self.assertEqual(saved2["helpers"]["ffmpeg"]["path"], str(ff_bin))

    def test_write_entry_validates_targets_symlinks_and_regular_files(self):
        """Confirm ``write_entry`` rejects invalid paths/symlinks and allows OS symlinks outside tools."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt = root / "helpers.json"
            real_bin = _make_executable(root / "real" / "tool")
            link_bin = root / "links" / "tool"
            link_bin.parent.mkdir()
            link_bin.symlink_to(real_bin)
            dir_target = root / "some_dir"
            dir_target.mkdir()

            with self.assertRaises(ValueError):
                self.mod.write_entry(receipt, "yt-dlp", {"path": str(link_bin), "source": "github"})
            with self.assertRaises(ValueError):
                self.mod.write_entry(receipt, "llamacpp", {"path": str(link_bin), "source": "build"})
            with self.assertRaises(ValueError):
                self.mod.write_entry(receipt, "ffmpeg", {"path": str(dir_target), "source": "detected"})
            with self.assertRaises(ValueError):
                self.mod.write_entry(receipt, "ffmpeg", {"path": "rel/ffmpeg", "source": "detected"})
            with self.assertRaises(FileNotFoundError):
                self.mod.write_entry(receipt, "ffmpeg", {"path": str(root / "missing"), "source": "native"})

            tools_dir = root / "managed_tools"
            in_tools_link = tools_dir / "tool"
            tools_dir.mkdir()
            in_tools_link.symlink_to(real_bin)
            with mock.patch.object(self.mod, "default_tools_dir", return_value=tools_dir):
                with self.assertRaises(ValueError):
                    self.mod.write_entry(receipt, "ffmpeg", {"path": str(in_tools_link), "source": "detected"})

            saved = self.mod.write_entry(receipt, "libreoffice", {"path": str(link_bin), "source": "native"})
            self.assertEqual(saved["libreoffice"], str(link_bin))

            link_receipt = root / "link-helpers.json"
            link_receipt.symlink_to(receipt)
            with self.assertRaises(ValueError):
                self.mod.write_entry(link_receipt, "ffmpeg", {"path": str(real_bin), "source": "detected"})

    def test_apply_plan_records_v2_libreoffice_and_preserves_unknown(self):
        """Confirm ``--apply`` for LibreOffice writes synced v2 receipt while keeping unknown keys."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt = root / "helpers.json"
            receipt.write_text(json.dumps({"existing": "keep"}) + "\n", encoding="utf-8")
            office = _make_executable(root / "office" / "soffice")
            host = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get")
            detected = self.mod.Detected(path=str(office), version="LibreOffice 24.8")

            with (
                mock.patch.object(self.mod, "resolve_host", return_value=host),
                mock.patch.object(self.mod, "detect", return_value=detected),
                mock.patch.object(self.mod.sys.stdin, "isatty", return_value=True),
                mock.patch("builtins.input", return_value="yes"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = self.mod.main(["libreoffice", "--receipt", str(receipt), "--apply"])

            self.assertEqual(rc, 0)
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(saved["existing"], "keep")
            self.assertEqual(saved["schema"], 2)
            self.assertEqual(saved["libreoffice"], str(office))
            self.assertEqual(
                saved["helpers"]["libreoffice"],
                {"path": str(office), "source": "detected", "version": "LibreOffice 24.8"},
            )


class RunWithHelpersPathDisciplineTests(unittest.TestCase):
    """Verify V-HI-03 ``--run`` PATH overlay rules, deduplication, and validation."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def _run_capture_env(self, receipt: Path, base_env: dict[str, str], tools_dir: Path | None = None):
        """Run ``run_with_helpers`` with mocked ``subprocess.run`` and return captured env."""
        captured: list[dict[str, str]] = []

        def fake_run(_command, env):
            captured.append(dict(env))
            return mock.Mock(returncode=0)

        with (
            mock.patch.object(self.mod.subprocess, "run", side_effect=fake_run),
            mock.patch.dict(os.environ, base_env, clear=True),
        ):
            rc = self.mod.run_with_helpers(receipt, ["env"], tools_dir=tools_dir)
        self.assertEqual(rc, 0)
        return captured[0]

    def test_v1_receipt_run_remains_byte_compatible(self):
        """Confirm v1 receipts still prepend LibreOffice and set ``TESSDATA_PREFIX``."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            office = _make_executable(root / "lo" / "soffice")
            tessdata = root / "tessdata"
            tessdata.mkdir()
            receipt = root / "helpers.json"
            receipt.write_text(
                json.dumps({"libreoffice": str(office), "tessdata": str(tessdata)}),
                encoding="utf-8",
            )
            env = self._run_capture_env(receipt, {"PATH": "/venv/bin:/usr/bin"})
            self.assertEqual(env["PATH"], f"{office.parent}{os.pathsep}/venv/bin:/usr/bin")
            self.assertEqual(env["TESSDATA_PREFIX"], str(tessdata))

    def test_v2_run_prepends_only_owned_and_libreoffice_in_catalog_order(self):
        """Confirm only ``github``, ``build``, and ``libreoffice`` dirs are prepended; never ``detected``/``native``."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lo_bin = _make_executable(root / "lo-dir" / "soffice")
            chrome_bin = _make_executable(root / "chrome-dir" / "google-chrome")
            ff_bin = _make_executable(root / "ff-dir" / "ffmpeg")
            im_bin = _make_executable(root / "im-dir" / "magick")
            yt_bin = _make_executable(root / "tools" / "yt-dlp" / "2026.11.23" / "yt-dlp")
            llama_bin = _make_executable(root / "tools" / "llamacpp" / "v1.1.0" / "bin" / "llama-cli")
            tessdata = root / "tessdata"
            tessdata.mkdir()
            receipt = root / "helpers.json"
            receipt.write_text(
                json.dumps({
                    "schema": 2,
                    "libreoffice": str(lo_bin),
                    "tessdata": str(tessdata),
                    "helpers": {
                        "yt_dlp": {"path": str(yt_bin), "source": "github"},
                        "chromium": {"path": str(chrome_bin), "source": "detected"},
                        "ffmpeg": {"path": str(ff_bin), "source": "native"},
                        "libreoffice": {"path": str(lo_bin), "source": "native"},
                        "imagemagick": {"path": str(im_bin), "source": "detected"},
                        "llamacpp": {"path": str(llama_bin), "source": "build"},
                    },
                }),
                encoding="utf-8",
            )
            env = self._run_capture_env(receipt, {"PATH": "/venv/bin:/usr/bin"}, tools_dir=root / "tools")
            expected = os.pathsep.join([
                str(lo_bin.parent),
                str(yt_bin.parent),
                str(llama_bin.parent),
                "/venv/bin:/usr/bin",
            ])
            self.assertEqual(env["PATH"], expected)
            self.assertEqual(env["TESSDATA_PREFIX"], str(tessdata))

    def test_v2_run_deduplicates_skips_existing_path_and_omits_trailing_sep(self):
        """Confirm duplicate dirs and dirs already on ``PATH`` are skipped, and empty/unset PATH is clean."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared_dir = root / "tools" / "shared"
            yt_bin = _make_executable(shared_dir / "yt-dlp")
            duck_bin = _make_executable(shared_dir / "duckdb")
            lo_bin = _make_executable(root / "already-on-path" / "soffice")
            llama_bin = _make_executable(root / "tools" / "llama" / "llama-cli")
            receipt = root / "helpers.json"
            receipt.write_text(
                json.dumps({
                    "schema": 2,
                    "libreoffice": str(lo_bin),
                    "helpers": {
                        "libreoffice": {"path": str(lo_bin), "source": "native"},
                        "yt_dlp": {"path": str(yt_bin), "source": "github"},
                        "duckdb": {"path": str(duck_bin), "source": "github"},
                        "llamacpp": {"path": str(llama_bin), "source": "build"},
                    },
                }),
                encoding="utf-8",
            )
            existing = f"/venv/bin{os.pathsep}{lo_bin.parent}/"
            env_nonempty = self._run_capture_env(receipt, {"PATH": existing}, tools_dir=root / "tools")
            self.assertEqual(
                env_nonempty["PATH"],
                os.pathsep.join([str(shared_dir), str(llama_bin.parent), existing]),
            )

            env_empty = self._run_capture_env(receipt, {"PATH": ""}, tools_dir=root / "tools")
            expected_bare = os.pathsep.join([str(lo_bin.parent), str(shared_dir), str(llama_bin.parent)])
            self.assertEqual(env_empty["PATH"], expected_bare)
            self.assertFalse(env_empty["PATH"].endswith(os.pathsep))

            env_unset = self._run_capture_env(receipt, {}, tools_dir=root / "tools")
            self.assertEqual(env_unset["PATH"], expected_bare)

    def test_v2_run_leaves_path_unchanged_when_only_detected_or_native(self):
        """Confirm receipts with only ``detected``/``native`` non-LibreOffice helpers leave ``PATH`` intact."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ff_bin = _make_executable(root / "sys-bin" / "ffmpeg")
            chrome_bin = _make_executable(root / "chrome-bin" / "chrome")
            receipt = root / "helpers.json"
            receipt.write_text(
                json.dumps({
                    "schema": 2,
                    "helpers": {
                        "ffmpeg": {"path": str(ff_bin), "source": "native"},
                        "chromium": {"path": str(chrome_bin), "source": "detected"},
                    },
                }),
                encoding="utf-8",
            )
            env_set = self._run_capture_env(receipt, {"PATH": "/venv/bin"})
            self.assertEqual(env_set["PATH"], "/venv/bin")
            env_unset = self._run_capture_env(receipt, {})
            self.assertNotIn("PATH", env_unset)

    def test_v2_run_rejects_symlinks_in_tools_dir_and_owned_entries(self):
        """Confirm owned symlinks and any symlink inside ``tools_dir`` fail closed, while OS links pass."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = root / "tools"
            tools.mkdir()
            real_bin = _make_executable(root / "outside" / "bin")
            owned_link = tools / "yt-dlp" / "1.0" / "yt-dlp"
            owned_link.parent.mkdir(parents=True)
            owned_link.symlink_to(real_bin)
            os_link = root / "usr-bin" / "soffice"
            os_link.parent.mkdir()
            os_link.symlink_to(real_bin)
            link_tools = root / "link-tools"
            link_tools.symlink_to(tools)
            receipt = root / "helpers.json"

            for entry in (
                {"path": str(owned_link), "source": "github"},
                {"path": str(owned_link), "source": "build"},
                {"path": str(owned_link), "source": "detected"},
            ):
                receipt.write_text(json.dumps({"schema": 2, "helpers": {"t": entry}}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.mod.run_with_helpers(receipt, ["env"], tools_dir=tools)

            receipt.write_text(
                json.dumps({"schema": 2, "helpers": {"libreoffice": {"path": str(os_link), "source": "native"}}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                self.mod.run_with_helpers(receipt, ["env"], tools_dir=link_tools)
            env = self._run_capture_env(receipt, {"PATH": "/usr/bin"}, tools_dir=tools)
            self.assertEqual(env["PATH"], f"{os_link.parent}{os.pathsep}/usr/bin")

    def test_v2_run_rejects_directories_and_missing_helper_files(self):
        """Confirm directory paths raise ``ValueError`` and missing helper binaries raise ``FileNotFoundError``."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a_dir = root / "not-a-file"
            a_dir.mkdir()
            receipt = root / "helpers.json"

            receipt.write_text(
                json.dumps({"schema": 2, "helpers": {"yt_dlp": {"path": str(a_dir), "source": "github"}}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                self.mod.run_with_helpers(receipt, ["env"])

            receipt.write_text(json.dumps({"libreoffice": str(a_dir)}), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.mod.run_with_helpers(receipt, ["env"])

            receipt.write_text(
                json.dumps({"schema": 2, "helpers": {"yt_dlp": {"path": str(root / "missing"), "source": "github"}}}),
                encoding="utf-8",
            )
            with self.assertRaises(FileNotFoundError):
                self.mod.run_with_helpers(receipt, ["env"])

    def test_v2_run_rejects_malformed_helper_entries(self):
        """Confirm ``run_with_helpers`` raises ``ValueError`` for invalid source/path/helpers payloads."""
        bad_payloads = [
            {"schema": 2, "helpers": "bad"},
            {"schema": 2, "helpers": {"yt_dlp": {"path": "/usr/bin/yt-dlp", "source": "curl"}}},
            {"schema": 2, "helpers": {"yt_dlp": {"path": "rel/yt-dlp", "source": "github"}}},
            {"schema": 2, "helpers": {"yt_dlp": {"path": 42, "source": "github"}}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "helpers.json"
            for payload in bad_payloads:
                with self.subTest(payload=payload):
                    receipt.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        self.mod.run_with_helpers(receipt, ["env"])

    def test_main_run_forwards_tools_dir_and_splits_all_new_value_flags(self):
        """Confirm CLI ``--run`` enforces ``--tools-dir`` symlink checks and splits new value flags."""
        for flag, val in (
            ("--tools-dir", "/tmp/tools"),
            ("--llama-backend", "cuda"),
            ("--source", "github"),
            ("--llama-source", "prebuilt"),
        ):
            with self.subTest(flag=flag):
                self.assertEqual(
                    self.mod._split_run_args([flag, val, "--run", "--", "echo", "ok"]),
                    ([flag, val], ["echo", "ok"]),
                )
                self.assertEqual(
                    self.mod._split_run_args([flag, "--run", "--run", "echo", "ok"]),
                    ([flag, "--run"], ["echo", "ok"]),
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = root / "custom-tools"
            tools.mkdir()
            real_bin = _make_executable(root / "real" / "tool")
            bad_link = tools / "sneaky"
            bad_link.symlink_to(real_bin)
            receipt = root / "helpers.json"
            receipt.write_text(
                json.dumps({"schema": 2, "helpers": {"x": {"path": str(bad_link), "source": "detected"}}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                self.mod.main(["--receipt", str(receipt), "--tools-dir", str(tools), "--run", "--", "env"])


class ReceiptSecurityRemediationTests(unittest.TestCase):
    """Verify Wave 2 security remediation invariants for symlinks, PATH, and receipts."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def test_dotdot_symlink_escape_rejected_everywhere(self):
        """Confirm ``..`` symlink escapes fail in reject_symlinks, validate, write_entry, and run."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "outside"
            outside.mkdir()
            yt_bin = _make_executable(root / "tools" / "yt-dlp")
            link_dir = root / "tools" / "link"
            link_dir.symlink_to(outside)
            escaped = link_dir / ".." / "yt-dlp"
            plain_dotdot = root / "tools" / "sub" / ".." / "yt-dlp"

            with self.assertRaises(ValueError):
                self.mod.reject_symlinks(escaped)
            self.assertEqual(self.mod.reject_symlinks(plain_dotdot), yt_bin)

            receipt = root / "helpers.json"
            for candidate in (escaped, plain_dotdot):
                entry = {"path": str(candidate), "source": "github"}
                with self.assertRaises(ValueError):
                    self.mod.validate_helper_entry(entry, tools_dir=root / "tools")
                with self.assertRaises(ValueError):
                    self.mod.write_entry(receipt, "yt-dlp", entry)
                receipt.write_text(json.dumps({"schema": 2, "helpers": {"yt_dlp": entry}}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.mod.run_with_helpers(receipt, ["env"], tools_dir=root / "tools")

            receipt.write_text(json.dumps({"libreoffice": str(plain_dotdot)}), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.mod.run_with_helpers(receipt, ["env"])
            receipt.write_text(json.dumps({"tessdata": str(root / "sub" / ".." / "tess")}), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.mod.run_with_helpers(receipt, ["env"])

    def test_pathsep_in_helper_parent_directory_rejected(self):
        """Confirm ``os.pathsep`` in helper parent dirs raises ``ValueError`` across all paths."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_dir = root / f"dir{os.pathsep}hijack"
            bad_bin = _make_executable(bad_dir / "yt-dlp")
            receipt = root / "helpers.json"
            entry = {"path": str(bad_bin), "source": "github"}

            with self.assertRaises(ValueError):
                self.mod.validate_helper_entry(entry)
            with self.assertRaises(ValueError):
                self.mod.write_entry(receipt, "yt-dlp", entry)
            receipt.write_text(json.dumps({"schema": 2, "helpers": {"yt_dlp": entry}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.mod.run_with_helpers(receipt, ["env"])
            receipt.write_text(json.dumps({"libreoffice": str(bad_bin)}), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.mod.run_with_helpers(receipt, ["env"])
            with self.assertRaises(ValueError):
                self.mod._prepend_path("/usr/bin", [str(bad_dir)])

    def test_divergent_top_level_and_helpers_libreoffice_rejected(self):
        """Confirm disagreeing top-level ``libreoffice`` and ``helpers.libreoffice.path`` fail closed."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lo_a = _make_executable(root / "lo-a" / "soffice")
            lo_b = _make_executable(root / "lo-b" / "soffice")
            receipt = root / "helpers.json"
            receipt.write_text(
                json.dumps({
                    "schema": 2,
                    "libreoffice": str(lo_a),
                    "helpers": {"libreoffice": {"path": str(lo_b), "source": "native"}},
                }),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "disagrees"):
                self.mod.run_with_helpers(receipt, ["env"])

            receipt.write_text(
                json.dumps({
                    "schema": 2,
                    "libreoffice": f"{lo_a.parent}//{lo_a.name}",
                    "helpers": {"libreoffice": {"path": str(lo_a), "source": "native"}},
                }),
                encoding="utf-8",
            )
            with mock.patch.object(self.mod.subprocess, "run", return_value=mock.Mock(returncode=0)):
                self.assertEqual(self.mod.run_with_helpers(receipt, ["env"]), 0)

    def test_symlinked_default_tools_dir_and_receipt_target_custom_tools_dir(self):
        """Confirm symlinked ``default_tools_dir()`` fails and ``ReceiptTarget`` enforces custom tools_dir."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_tools = root / "real_tools"
            real_tools.mkdir()
            link_tools = root / "link_tools"
            link_tools.symlink_to(real_tools)
            real_bin = _make_executable(root / "outside" / "tool")
            in_tools_link = real_tools / "tool"
            in_tools_link.symlink_to(real_bin)
            receipt = root / "helpers.json"
            receipt.write_text(json.dumps({"schema": 2, "helpers": {}}), encoding="utf-8")

            with mock.patch.object(self.mod, "default_tools_dir", return_value=link_tools):
                with self.assertRaises(ValueError):
                    self.mod.run_with_helpers(receipt, ["env"])
                with self.assertRaises(ValueError):
                    self.mod.validate_helper_entry({"path": str(real_bin), "source": "detected"})
                with self.assertRaises(ValueError):
                    self.mod.write_entry(receipt, "ffmpeg", {"path": str(real_bin), "source": "detected"})

            target = self.mod.ReceiptTarget(receipt, tools_dir=real_tools)
            with self.assertRaises(ValueError):
                self.mod.write_entry(target, "ffmpeg", {"path": str(in_tools_link), "source": "detected"})
            with self.assertRaises(ValueError):
                self.mod.write_entry(
                    self.mod.ReceiptTarget(receipt, tools_dir=link_tools),
                    "ffmpeg",
                    {"path": str(real_bin), "source": "detected"},
                )
            raw_with_dup_slash = f"{real_bin.parent}//{real_bin.name}"
            saved = self.mod.write_entry(target, "ffmpeg", {"path": raw_with_dup_slash, "source": "detected"})
            self.assertEqual(saved["helpers"]["ffmpeg"]["path"], str(real_bin))

    def test_record_apply_receipt_rejects_corrupt_receipt_and_validates_tools_dir(self):
        """Confirm ``_record_apply_receipt`` rejects corrupt receipts and validates with ``ctx.tools_dir``."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tessdata = root / "tessdata"
            tessdata.mkdir()
            host = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get")
            receipt = root / "helpers.json"

            for bad in ({"schema": 3, "helpers": {}}, {"schema": "2"}, {"helpers": []}):
                receipt.write_text(json.dumps(bad), encoding="utf-8")
                ctx = self.mod._ApplyContext(
                    host, (), (), (), receipt, tessdata, ("eng",), (), {}, True, tools_dir=root / "tools"
                )
                with self.assertRaises(ValueError):
                    self.mod._record_apply_receipt(ctx)

            receipt.write_text(json.dumps({"existing": "keep"}) + "\n", encoding="utf-8")
            v1_ctx = self.mod._ApplyContext(host, (), (), (), receipt, tessdata, ("eng",), (), {}, True)
            self.assertFalse(self.mod._record_apply_receipt(v1_ctx))
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(set(saved.keys()), {"existing", "tessdata", "tessdata_revision"})

            tools = root / "tools"
            tools.mkdir()
            real_office = _make_executable(root / "real" / "soffice")
            link_office = tools / "soffice"
            link_office.symlink_to(real_office)
            lo_ctx = self.mod._ApplyContext(
                host, ("libreoffice",), (), (), receipt, tessdata, (), (), {}, True, tools_dir=tools
            )
            detected = self.mod.Detected(path=str(link_office), version="24.8")
            with mock.patch.object(self.mod, "_detect_with_compat", return_value=detected):
                with self.assertRaises(ValueError):
                    self.mod._record_apply_receipt(lo_ctx)

    def test_darwin_private_prefix_and_casefold_containment_and_windows_path_dedupe(self):
        """Confirm Darwin ``/private/tmp``/``/private/var`` + casefold and Windows quote/case dedupe."""
        with mock.patch.object(self.mod.sys, "platform", "darwin"):
            self.assertTrue(self.mod._is_within_dir(Path("/private/tmp/Tools/yt-dlp"), Path("/tmp/tools")))
            self.assertTrue(self.mod._is_within_dir(Path("/private/var/Tools/yt-dlp"), Path("/var/tools")))
            self.assertTrue(self.mod._is_within_dir(Path("/Users/Alice/Tools/bin"), Path("/Users/alice/tools")))
            self.assertFalse(self.mod._is_within_dir(Path("/private/tmp2/yt-dlp"), Path("/tmp")))

        with (
            mock.patch.object(self.mod.os, "name", "nt"),
            mock.patch.object(self.mod.os, "pathsep", ";"),
            mock.patch.object(self.mod.os.path, "normcase", side_effect=str.lower),
        ):
            self.assertIsNone(self.mod._prepend_path('"/Tools/Bin";/Other', ["/tools/bin"]))
            self.assertEqual(
                self.mod._prepend_path('"/Tools/Bin"', ["/New/Dir", "/tools/bin"]),
                '/New/Dir;"/Tools/Bin"',
            )

    def test_strict_helper_keys_future_schema_and_windows_localappdata(self):
        """Confirm whitespace/blank helper keys, ``schema: 3``, and relative ``LOCALAPPDATA`` are handled."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt = root / "helpers.json"
            real_bin = _make_executable(root / "bin" / "tool")
            entry = {"path": str(real_bin), "source": "detected"}

            for bad_key in ("", "   ", " ffmpeg", "ffmpeg ", "yt dlp", "yt\tdlp"):
                with self.subTest(bad_key=bad_key):
                    receipt.write_text(json.dumps({"schema": 2, "helpers": {bad_key: entry}}), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        self.mod.read_v2(receipt)
                    with self.assertRaises(ValueError):
                        self.mod.write_entry(root / "fresh.json", bad_key, entry)

            receipt.write_text(json.dumps({"schema": 3, "helpers": {}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsupported receipt schema version"):
                self.mod.read_v2(receipt)
            with self.assertRaisesRegex(ValueError, "unsupported receipt schema version"):
                self.mod.write_entry(receipt, "ffmpeg", entry)

        home = Path("/fake/home")
        fallback = home / "AppData" / "Local" / "glassbox" / "tools"
        with mock.patch.object(Path, "home", return_value=home):
            for bad_val in ("", "   ", "relative/dir", r"C:relative"):
                with mock.patch.dict(os.environ, {"LOCALAPPDATA": bad_val}, clear=True):
                    self.assertEqual(self.mod.default_tools_dir("Windows"), fallback)
            with mock.patch.dict(os.environ, {"LOCALAPPDATA": r"  C:\Users\Dev\AppData\Local  "}, clear=True):
                self.assertEqual(
                    self.mod.default_tools_dir("Windows"),
                    Path(r"C:\Users\Dev\AppData\Local") / "glassbox" / "tools",
                )

    def test_tessdata_non_directory_file_raises_value_error_and_missing_raises_fnf(self):
        """Confirm regular file at ``tessdata`` raises ``ValueError`` and missing raises ``FileNotFoundError``."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            not_a_dir = root / "tessdata-file"
            not_a_dir.write_text("not a directory\n", encoding="utf-8")
            receipt = root / "helpers.json"

            receipt.write_text(json.dumps({"tessdata": str(not_a_dir)}), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.mod.run_with_helpers(receipt, ["env"])

            receipt.write_text(json.dumps({"tessdata": str(root / "missing-tessdata")}), encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                self.mod.run_with_helpers(receipt, ["env"])


if __name__ == "__main__":
    unittest.main()
