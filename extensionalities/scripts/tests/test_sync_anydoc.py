#!/usr/bin/env python3
"""Module: Offline unit tests for anydoc custody sync, synthetic fixtures, and verification driver.
File: test_sync_anydoc.py.
Responsibility: Exercise sync_anydoc.py (--check positive/negative integrity cases and --sync from
isolated local Git mirrors), build_fixtures.py determinism and binary structure, manifest.json
completeness, Frank storyline schema alignment, and verify-anydoc-office.py driver plumbing
completely offline inside isolated temporary directories.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import secrets
import shutil
import stat
import struct
import subprocess
import sys
import unittest
from unittest import mock
import zipfile

TESTS_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = TESTS_DIR.parent
EXT_DIR = SCRIPTS_DIR.parent
REPO_ROOT = EXT_DIR.parent
SANDBOX_DIR = EXT_DIR / "sandbox"

SYNC_SCRIPT = SCRIPTS_DIR / "sync_anydoc.py"
VERIFY_DRIVER = SCRIPTS_DIR / "verify-anydoc-office.py"
BUILDER_SCRIPT = EXT_DIR / "fixtures" / "anydoc-office" / "build_fixtures.py"
MANIFEST_FILE = EXT_DIR / "fixtures" / "anydoc-office" / "manifest.json"
STORYLINE_FILE = EXT_DIR / "fixtures" / "anydoc-office" / "storyline-frank.json"

PINNED_COMMIT = "6feb6c2aedd69b97fa8af112ffeb187dcf79986e"


def _load_module(name: str, path: Path):
    """Load a Python module from an explicit filesystem path without modifying sys.path.

    Parameters:
      name: Unique module name assigned in importlib.
      path: Absolute path to the Python source file.

    Returns:
      Loaded module object.

    Failure modes:
      Raises AssertionError if module spec or loader cannot be constructed.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, f"Cannot load {path}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = _load_module("verify_anydoc_office_driver", VERIFY_DRIVER)
builder = _load_module("anydoc_office_fixture_builder", BUILDER_SCRIPT)


def _sha256_bytes(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def _run_py(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run a Python script with `-B` in repo root and capture UTF-8 stdout/stderr."""
    return subprocess.run(
        [sys.executable, "-B", str(script), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


class IsolatedSandboxTestCase(unittest.TestCase):
    """Base test case supplying an isolated temporary workspace under `extensionalities/sandbox/`."""

    def setUp(self) -> None:
        """Create a fresh isolated temporary directory for the test case."""
        SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
        self.tmp = SANDBOX_DIR / f"aoe-unit-{os.getpid()}-{secrets.token_hex(4)}"
        self.tmp.mkdir(parents=True, exist_ok=False)

    def tearDown(self) -> None:
        """Remove the isolated temporary directory after test completion."""
        if self.tmp.exists():
            shutil.rmtree(self.tmp)


class SyncAnydocTests(IsolatedSandboxTestCase):
    """Verify `sync_anydoc.py` offline `--check` integrity guards and local mirror `--sync`."""

    def _create_valid_snapshot(self, root: Path, commit: str = PINNED_COMMIT) -> tuple[Path, Path]:
        """Materialize a minimal valid synthetic `firecrawl/anydoc/` tree and `UPSTREAM.json`."""
        target = root / "firecrawl" / "anydoc"
        (target / "src").mkdir(parents=True, exist_ok=True)
        files = {
            "Cargo.toml": b'[package]\nname = "anydoc"\nversion = "0.2.5"\n',
            "LICENSE": b"MIT License\n\nPermission is hereby granted, free of charge.\n",
            "README.md": b"# anydoc\n",
            "src/lib.rs": b"pub fn marker() -> &'static str { \"ok\" }\n",
        }
        digests: dict[str, str] = {}
        for rel, content in files.items():
            dest = target / rel
            dest.write_bytes(content)
            digests[f"firecrawl/anydoc/{rel}"] = _sha256_bytes(content)

        receipt = root / "extensionalities" / "UPSTREAM.json"
        receipt.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "upstream": {
                "name": "anydoc",
                "repository": "firecrawl/anydoc",
                "commit": commit,
                "license": "MIT",
                "license_file": "firecrawl/anydoc/LICENSE",
            },
            "target_root": "firecrawl/anydoc",
            "files": digests,
        }
        receipt.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return target, receipt

    def _init_temp_git_mirror(self, mirror: Path, *, include_symlink: bool = False) -> str:
        """Create a local isolated Git repository mimicking `firecrawl/anydoc` and return HEAD SHA."""
        mirror.mkdir(parents=True, exist_ok=True)
        (mirror / "src").mkdir(parents=True, exist_ok=True)
        (mirror / "tests").mkdir(parents=True, exist_ok=True)
        (mirror / "Cargo.toml").write_text('[package]\nname = "anydoc"\nversion = "0.2.5"\n', encoding="utf-8")
        (mirror / "LICENSE").write_text("MIT License\n\nCopyright Synthetic\n", encoding="utf-8")
        (mirror / "README.md").write_text("# Synthetic anydoc mirror\n", encoding="utf-8")
        (mirror / "src" / "lib.rs").write_text("pub fn ping() -> u32 { 7 }\n", encoding="utf-8")
        (mirror / "tests" / "ignored.txt").write_text("should not be imported\n", encoding="utf-8")
        if include_symlink:
            os.symlink("lib.rs", mirror / "src" / "link.rs")

        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "Test Bot",
            "GIT_AUTHOR_EMAIL": "test@example.invalid",
            "GIT_COMMITTER_NAME": "Test Bot",
            "GIT_COMMITTER_EMAIL": "test@example.invalid",
        }
        subprocess.run(["git", "-C", str(mirror), "init", "-q"], check=True, env=env)
        subprocess.run(["git", "-C", str(mirror), "add", "-A"], check=True, env=env)
        subprocess.run(["git", "-C", str(mirror), "commit", "-q", "-m", "initial"], check=True, env=env)
        sha = subprocess.check_output(["git", "-C", str(mirror), "rev-parse", "HEAD"], text=True).strip()
        return sha

    def test_check_passes_on_valid_isolated_snapshot(self) -> None:
        """Verify `--check` exits 0 on an exact matching isolated snapshot and receipt."""
        self.assertTrue(SYNC_SCRIPT.is_file(), f"sync_anydoc.py not found at {SYNC_SCRIPT}")
        root = self.tmp / "repo-ok"
        _, receipt = self._create_valid_snapshot(root)
        res = _run_py(SYNC_SCRIPT, "--check", "--root", str(root), "--receipt", str(receipt))
        self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr}\nstdout={res.stdout}")
        self.assertIn("OK: verified 4 files", res.stdout)

    def test_check_rejects_extra_missing_changed_symlink_and_metadata_drift(self) -> None:
        """Verify `--check` fails on extra file, missing file, changed byte, symlink, wrong commit, wrong license, and --mirror."""
        self.assertTrue(SYNC_SCRIPT.is_file(), f"sync_anydoc.py not found at {SYNC_SCRIPT}")

        # 1. Extra untracked file
        root_extra = self.tmp / "repo-extra"
        target_extra, receipt_extra = self._create_valid_snapshot(root_extra)
        (target_extra / "src" / "extra.rs").write_text("// rogue\n", encoding="utf-8")
        res = _run_py(SYNC_SCRIPT, "--check", "--root", str(root_extra), "--receipt", str(receipt_extra))
        self.assertNotEqual(res.returncode, 0)

        # 2. Missing file
        root_missing = self.tmp / "repo-missing"
        target_missing, receipt_missing = self._create_valid_snapshot(root_missing)
        (target_missing / "src" / "lib.rs").unlink()
        res = _run_py(SYNC_SCRIPT, "--check", "--root", str(root_missing), "--receipt", str(receipt_missing))
        self.assertNotEqual(res.returncode, 0)

        # 3. Single changed byte
        root_changed = self.tmp / "repo-changed"
        target_changed, receipt_changed = self._create_valid_snapshot(root_changed)
        (target_changed / "src" / "lib.rs").write_bytes(b"pub fn marker() -> &'static str { \"no\" }\n")
        res = _run_py(SYNC_SCRIPT, "--check", "--root", str(root_changed), "--receipt", str(receipt_changed))
        self.assertNotEqual(res.returncode, 0)

        # 4. Symlink entry
        root_symlink = self.tmp / "repo-symlink"
        target_symlink, receipt_symlink = self._create_valid_snapshot(root_symlink)
        (target_symlink / "src" / "lib.rs").unlink()
        os.symlink(target_symlink / "README.md", target_symlink / "src" / "lib.rs")
        res = _run_py(SYNC_SCRIPT, "--check", "--root", str(root_symlink), "--receipt", str(receipt_symlink))
        self.assertNotEqual(res.returncode, 0)

        # 5a. Wrong commit in receipt vs explicit --commit
        root_commit = self.tmp / "repo-commit"
        _, receipt_commit = self._create_valid_snapshot(root_commit, commit="0" * 40)
        res = _run_py(
            SYNC_SCRIPT,
            "--check",
            "--commit",
            PINNED_COMMIT,
            "--root",
            str(root_commit),
            "--receipt",
            str(receipt_commit),
        )
        self.assertNotEqual(res.returncode, 0)

        # 5b. Valid rotated commit in receipt passes default receipt-driven --check
        res_rotated = _run_py(
            SYNC_SCRIPT,
            "--check",
            "--root",
            str(root_commit),
            "--receipt",
            str(receipt_commit),
        )
        self.assertEqual(res_rotated.returncode, 0, msg=res_rotated.stderr)

        # 5c. Malformed commit SHA in receipt fails default --check
        root_bad_sha = self.tmp / "repo-bad-sha"
        _, receipt_bad_sha = self._create_valid_snapshot(root_bad_sha, commit="not-a-sha")
        res_bad_sha = _run_py(
            SYNC_SCRIPT,
            "--check",
            "--root",
            str(root_bad_sha),
            "--receipt",
            str(receipt_bad_sha),
        )
        self.assertNotEqual(res_bad_sha.returncode, 0)

        # 6. Wrong license (AGPL-3.0 instead of MIT)
        root_lic = self.tmp / "repo-license"
        _, receipt_lic = self._create_valid_snapshot(root_lic)
        data = json.loads(receipt_lic.read_text(encoding="utf-8"))
        data["upstream"]["license"] = "AGPL-3.0"
        receipt_lic.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        res = _run_py(SYNC_SCRIPT, "--check", "--root", str(root_lic), "--receipt", str(receipt_lic))
        self.assertNotEqual(res.returncode, 0)

        # 7. --mirror must be rejected in --check mode
        root_mirror_flag = self.tmp / "repo-mirror-flag"
        _, receipt_mirror_flag = self._create_valid_snapshot(root_mirror_flag)
        res = _run_py(
            SYNC_SCRIPT,
            "--check",
            "--mirror",
            str(self.tmp),
            "--root",
            str(root_mirror_flag),
            "--receipt",
            str(receipt_mirror_flag),
        )
        self.assertNotEqual(res.returncode, 0)

    def test_sync_from_local_git_mirror_and_reject_symlink_entry(self) -> None:
        """Verify `--sync` stages, installs allowlisted blobs + receipt, excludes non-core paths, and rejects symlinks."""
        self.assertTrue(SYNC_SCRIPT.is_file(), f"sync_anydoc.py not found at {SYNC_SCRIPT}")
        mirror = self.tmp / "mirror-ok"
        commit_sha = self._init_temp_git_mirror(mirror, include_symlink=False)

        dest_root = self.tmp / "synced-repo"
        receipt = dest_root / "extensionalities" / "UPSTREAM.json"
        res = _run_py(
            SYNC_SCRIPT,
            "--sync",
            "--mirror",
            str(mirror),
            "--commit",
            commit_sha,
            "--root",
            str(dest_root),
            "--receipt",
            str(receipt),
        )
        self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr}\nstdout={res.stdout}")
        self.assertTrue((dest_root / "firecrawl" / "anydoc" / "src" / "lib.rs").is_file())
        self.assertFalse((dest_root / "firecrawl" / "anydoc" / "tests").exists())

        receipt_data = json.loads(receipt.read_text(encoding="utf-8"))
        self.assertEqual(receipt_data["upstream"]["commit"], commit_sha)
        self.assertEqual(receipt_data["upstream"]["license"], "MIT")
        self.assertEqual(
            sorted(receipt_data["files"].keys()),
            [
                "firecrawl/anydoc/Cargo.toml",
                "firecrawl/anydoc/LICENSE",
                "firecrawl/anydoc/README.md",
                "firecrawl/anydoc/src/lib.rs",
            ],
        )

        # Offline --check must now succeed at the synced commit.
        chk = _run_py(
            SYNC_SCRIPT,
            "--check",
            "--commit",
            commit_sha,
            "--root",
            str(dest_root),
            "--receipt",
            str(receipt),
        )
        self.assertEqual(chk.returncode, 0, msg=chk.stderr)

        # Mirror containing a symlink inside src/ must be rejected before installing.
        bad_mirror = self.tmp / "mirror-symlink"
        bad_sha = self._init_temp_git_mirror(bad_mirror, include_symlink=True)
        bad_root = self.tmp / "bad-synced-repo"
        bad_receipt = bad_root / "extensionalities" / "UPSTREAM.json"
        bad_res = _run_py(
            SYNC_SCRIPT,
            "--sync",
            "--mirror",
            str(bad_mirror),
            "--commit",
            bad_sha,
            "--root",
            str(bad_root),
            "--receipt",
            str(bad_receipt),
        )
        self.assertNotEqual(bad_res.returncode, 0)
        self.assertFalse((bad_root / "firecrawl" / "anydoc").exists())


class FixtureCorpusAndDriverTests(IsolatedSandboxTestCase):
    """Verify fixture determinism, manifest completeness, binary structures, storyline, and driver plumbing."""

    def test_manifest_completeness_and_deterministic_generation(self) -> None:
        """Verify two independent runs emit byte-identical SHA-256 hashes matching manifest.json and all 27 suffixes."""
        manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
        self.assertEqual(manifest["provenance"], "synthetic-offline")
        self.assertEqual(manifest["license"], "Apache-2.0")

        covered = set(manifest["covered_suffixes"])
        expected_suffixes = set(driver.ALL_ADVERTISED_SUFFIXES)
        self.assertEqual(expected_suffixes - covered, set())

        out_a = self.tmp / "run-a"
        out_b = self.tmp / "run-b"
        recs_a = builder.build_corpus(out_a)
        recs_b = builder.build_corpus(out_b)

        self.assertEqual(recs_a, recs_b)
        self.assertEqual(builder.verify_against_manifest(recs_a, MANIFEST_FILE), [])

    def test_generated_binary_structures_match_format_signatures(self) -> None:
        """Verify OLE2 CFB headers, Word FIB flags, BIFF8 FILEPASS, XLSB records, ODF/EPUB mimetype, and PDF headers."""
        out = self.tmp / "bin-check"
        builder.build_corpus(out)

        ole_sig = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
        for name in (
            "legacy_word.doc",
            "encrypted_word.doc",
            "legacy_deck.ppt",
            "legacy_show.pps",
            "legacy_template.pot",
            "workbook_multi.xls",
            "workbook_single.xls",
            "encrypted_biff.xls",
            "encrypted_ooxml.docx",
        ):
            raw = (out / name).read_bytes()
            self.assertTrue(raw.startswith(ole_sig), f"{name} missing OLE2 CFB header")

        # Word FIB magic 0xA5EC and encrypted flag check
        doc_bytes = (out / "legacy_word.doc").read_bytes()
        self.assertIn(b"\xec\xa5\xc1\x00", doc_bytes)
        enc_doc_bytes = (out / "encrypted_word.doc").read_bytes()
        fib_pos = enc_doc_bytes.index(b"\xec\xa5\xc1\x00")
        flags = struct.unpack_from("<H", enc_doc_bytes, fib_pos + 0x0A)[0]
        self.assertTrue(flags & 0x0100, "encrypted_word.doc must set fEncrypted bit 0x0100")

        # BIFF8 FILEPASS record (0x002F) present in encrypted_biff.xls
        enc_xls = (out / "encrypted_biff.xls").read_bytes()
        self.assertIn(b"\x2f\x00", enc_xls)
        self.assertIn(builder.SENTINEL_XLS.encode("ascii"), enc_xls)

        # XLSB package contains xl/workbook.bin
        with zipfile.ZipFile(out / "workbook_multi.xlsb") as zf:
            self.assertIn("xl/workbook.bin", zf.namelist())
            self.assertIn("xl/worksheets/sheet1.bin", zf.namelist())

        # ODF and EPUB store uncompressed mimetype as first ZIP entry
        for name in ("word_odf.odt", "template_odf.ott", "deck_odf.odp", "template_odp.otp", "workbook_odf.ods", "book_multi.epub"):
            with zipfile.ZipFile(out / name) as zf:
                infos = zf.infolist()
                self.assertEqual(infos[0].filename, "mimetype", f"{name} first entry must be mimetype")
                self.assertEqual(infos[0].compress_type, zipfile.ZIP_STORED, f"{name} mimetype must be STORED")

        # Native rich PDF has %PDF-1.4, /PageLabels, /Outlines; mixed PDF has /Image XObject
        native_pdf = (out / "native_rich.pdf").read_bytes()
        self.assertTrue(native_pdf.startswith(b"%PDF-1.4"))
        self.assertIn(b"/PageLabels", native_pdf)
        self.assertIn(b"/Outlines", native_pdf)
        mixed_pdf = (out / "mixed_ocr.pdf").read_bytes()
        self.assertIn(b"/Subtype /Image", mixed_pdf)

        # PNG raster control and mismatch
        self.assertTrue((out / "control_raster.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertTrue((out / "mismatch_png_as_docx.docx").read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertTrue((out / "rich_memo.rtf").read_bytes().startswith(b"{\\rtf1"))

    def test_driver_path_resolution_run_id_validation_and_xml_markers(self) -> None:
        """Verify run-id guards, absolute binary resolution before PATH scrub, and XML 1.0 marker validation."""
        for bad_id in ("", "..", "../escape", "a/b", ".hidden"):
            with self.assertRaises(driver.DriverError):
                driver.validate_run_id(bad_id)
        self.assertEqual(driver.validate_run_id("w1-check_01"), "w1-check_01")

        # Relative binary resolves to absolute path BEFORE PATH="" scrubbing.
        resolved = driver.resolve_release_binary(Path("extensionalities/target/release/glassbox"))
        self.assertTrue(resolved.is_absolute())
        scrub = driver.scrubbed_env({"PATH": "/usr/bin:/bin", "TESSDATA_PREFIX": "/tess"})
        self.assertEqual(scrub["PATH"], "")
        self.assertEqual(scrub["TESSDATA_PREFIX"], "/tess")

        # XML 1.0 bodymatter marker validation
        good_md = (
            '<!-- bodymatter:v1 <page number="1" label="i" origin="native"/> -->\n'
            '<!-- bodymatter:v1 <sheet number="2" name="Metrics"/> -->\n'
            "Normal text with &lt;!-- bodymatter:v1 escaped --&gt;\n"
        )
        markers, errs = driver.parse_bodymatter_markers(good_md)
        self.assertEqual(errs, [])
        self.assertEqual(len(markers), 2)
        self.assertEqual(markers[0]["tag"], "page")
        self.assertEqual(markers[1]["attrib"]["name"], "Metrics")

        bad_md = '<!-- bodymatter:v1 <page number="1" -- bad/> -->\n'
        _, bad_errs = driver.parse_bodymatter_markers(bad_md)
        self.assertTrue(len(bad_errs) >= 1)

    def test_driver_fixtures_mode_and_record_check_mode(self) -> None:
        """Verify `fixtures` mode creates receipts/coverage map and `record-check` validates V-AOE-01..09."""
        ver_root = self.tmp / "ver-root"
        with contextlib.redirect_stdout(io.StringIO()):
            rc = driver.main(["fixtures", "--run-id", "unit-w1", "--verification-root", str(ver_root)])
        self.assertEqual(rc, 0)

        fixtures_receipt = json.loads(
            (ver_root / "unit-w1" / "fixtures" / "fixtures_receipt.json").read_text(encoding="utf-8")
        )
        self.assertEqual(fixtures_receipt["status"], "PASS")
        self.assertEqual(fixtures_receipt["mismatches"], [])
        self.assertEqual(fixtures_receipt["missing_suffixes"], [])

        cov_map = json.loads(
            (ver_root / "unit-w1" / "fixtures" / "coverage_map.json").read_text(encoding="utf-8")
        )
        self.assertEqual(cov_map["uncovered_verification_ids"], [])
        self.assertEqual(set(cov_map["verification_ids"].keys()), set(driver.ALL_VERIFICATION_IDS))

        # record-check must fail before verify & dogfood receipts exist
        with contextlib.redirect_stdout(io.StringIO()):
            fail_rc = driver.run_record_check_mode("unit-w1", ver_root)
        self.assertEqual(fail_rc, 1)

        # Populate synthetic PASS receipts for verify (01..08) and dogfood (09)
        verify_dir = ver_root / "unit-w1" / "verify"
        dogfood_dir = ver_root / "unit-w1" / "dogfood"
        driver.write_json(
            verify_dir / "verify_receipt.json",
            {
                "overall_status": "PASS",
                "verification_results": {f"V-AOE-0{i}": "PASS" for i in range(1, 9)},
            },
        )
        driver.write_json(
            dogfood_dir / "dogfood_receipt.json",
            {"overall_status": "PASS", "verification_results": {"V-AOE-09": "PASS"}},
        )
        with contextlib.redirect_stdout(io.StringIO()):
            pass_rc = driver.run_record_check_mode("unit-w1", ver_root)
        self.assertEqual(pass_rc, 0)

        # Flip V-AOE-08 to BLOCKED while all other 8 checks + docs/atlas pass -> exit 2 (BLOCKED)
        verify_blocked = {f"V-AOE-0{i}": "PASS" for i in range(1, 8)}
        verify_blocked["V-AOE-08"] = "BLOCKED"
        driver.write_json(
            verify_dir / "verify_receipt.json",
            {"overall_status": "BLOCKED", "verification_results": verify_blocked},
        )
        with contextlib.redirect_stdout(io.StringIO()):
            blocked_rc = driver.run_record_check_mode("unit-w1", ver_root)
        self.assertEqual(blocked_rc, 2)
        blocked_receipt = json.loads(
            (ver_root / "unit-w1" / "record" / "record_check_receipt.json").read_text(encoding="utf-8")
        )
        self.assertEqual(blocked_receipt["overall_status"], "BLOCKED")
        self.assertEqual(blocked_receipt["errors"], [])
        self.assertEqual(blocked_receipt["blocked"], ["V-AOE-08 is BLOCKED"])

        # Flip one ID to FAIL while V-AOE-08 is BLOCKED -> FAIL wins (exit 1)
        driver.write_json(
            dogfood_dir / "dogfood_receipt.json",
            {"overall_status": "FAIL", "verification_results": {"V-AOE-09": "FAIL"}},
        )
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(driver.run_record_check_mode("unit-w1", ver_root), 1)
        fail_receipt = json.loads(
            (ver_root / "unit-w1" / "record" / "record_check_receipt.json").read_text(encoding="utf-8")
        )
        self.assertEqual(fail_receipt["overall_status"], "FAIL")

    def test_storyline_references_manifest_fixtures_and_covers_all_gwts(self) -> None:
        """Verify Frank storyline JSON covers AOE-GWT-01..07 and only references known manifest fixture IDs."""
        manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
        valid_ids = {f["id"] for f in manifest["fixtures"]}
        storyline = json.loads(STORYLINE_FILE.read_text(encoding="utf-8"))

        self.assertEqual(storyline["schema"], "glassbox.e2e.storyline/v1")
        self.assertIn("V-AOE-09", storyline["verification_ids"])

        seen_gwts: set[str] = set()
        referenced_fixtures: set[str] = set()
        for scenario in storyline["scenarios"]:
            for link in scenario.get("gwt_links", []):
                if link.startswith("AOE-GWT-"):
                    seen_gwts.add(link)
            for step in scenario.get("steps", []):
                for arg in step.get("args", []):
                    if arg.startswith("{fixture:") and arg.endswith("}"):
                        fid = arg[len("{fixture:") : -1]
                        self.assertIn(fid, valid_ids, f"Unknown fixture ID {fid!r} in storyline")
                        referenced_fixtures.add(fid)

        expected_gwts = {f"AOE-GWT-0{i}" for i in range(1, 8)}
        self.assertEqual(expected_gwts - seen_gwts, set())
        self.assertGreaterEqual(len(referenced_fixtures), 25)

    def test_extract_baseline_stripped_bytes_schema_and_failures(self) -> None:
        """Verify baseline receipt parsing handles artifacts.stripped_bytes, fallback, and invalid/missing files."""
        # Primary Task 1.1.1 baseline_receipt.json schema: artifacts.stripped_bytes
        primary = self.tmp / "primary_baseline.json"
        primary.write_text(
            json.dumps({"schema_version": 1, "artifacts": {"stripped_bytes": 22226640}}),
            encoding="utf-8",
        )
        val, err = driver._extract_baseline_stripped_bytes(primary)
        self.assertEqual(val, 22226640)
        self.assertIsNone(err)

        # Fallback flat key: stripped_binary_bytes
        fallback = self.tmp / "fallback_baseline.json"
        fallback.write_text(json.dumps({"stripped_binary_bytes": 20000000}), encoding="utf-8")
        val_fb, err_fb = driver._extract_baseline_stripped_bytes(fallback)
        self.assertEqual(val_fb, 20000000)
        self.assertIsNone(err_fb)

        # Missing file
        val_miss, err_miss = driver._extract_baseline_stripped_bytes(self.tmp / "missing.json")
        self.assertIsNone(val_miss)
        self.assertIsNotNone(err_miss)

        # Malformed JSON
        bad_json = self.tmp / "bad.json"
        bad_json.write_text("{not-json", encoding="utf-8")
        val_bad, err_bad = driver._extract_baseline_stripped_bytes(bad_json)
        self.assertIsNone(val_bad)
        self.assertIsNotNone(err_bad)

        # Missing or boolean/zero stripped_bytes
        for idx, payload in enumerate(
            [
                {"artifacts": {}},
                {"artifacts": {"stripped_bytes": True}},
                {"artifacts": {"stripped_bytes": 0}},
                {"stripped_binary_bytes": "22226640"},
            ]
        ):
            p = self.tmp / f"invalid_{idx}.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            v, e = driver._extract_baseline_stripped_bytes(p)
            self.assertIsNone(v)
            self.assertIsNotNone(e)

    def test_verify_v_aoe_08_delta_and_exit_code_failure_handling(self) -> None:
        """Verify V-AOE-08 dual-platform matrix gating (BLOCKED vs PASS), delta computation, and failure handling.

        Parameters:
          None.

        Returns:
          None.

        Failure modes:
          Fails assertion if single-host ARM64 marks PASS without x86-64 evidence, if valid
          companion x86-64 evidence fails to converge to PASS, or if local failures do not FAIL.
        """
        ver_root = self.tmp / "v08-root"
        baseline_file = ver_root / "baseline" / "baseline_receipt.json"
        baseline_file.parent.mkdir(parents=True, exist_ok=True)
        baseline_file.write_text(
            json.dumps({"schema_version": 1, "artifacts": {"stripped_bytes": 22226640}}),
            encoding="utf-8",
        )

        fixtures = {
            fid: {"path": self.tmp / f"{fid}.bin"}
            for fid in (
                "word_rich_docx",
                "word_legacy_doc",
                "word_rich_rtf",
                "pres_modern_pptx",
                "sheet_single_xls",
                "sheet_multi_xlsx",
                "sheet_dense_xls",
            )
        }
        fake_bin = (self.tmp / "glassbox").resolve()

        def ok_cli(_binary: Path, _args: list[str], *, measure_rss: bool = False, **_kw: object) -> dict[str, object]:
            if measure_rss:
                return {"returncode": 2, "elapsed_ms": 12.0, "peak_rss_kib": 16384}
            return {"returncode": 0, "elapsed_ms": 8.5}

        # 1. Single-host ARM64 (no companion x86-64 receipt) -> BLOCKED with local_status=PASS
        with mock.patch.object(driver, "_detect_linux_platform", return_value="linux-arm64"), mock.patch.object(
            driver, "run_cli_scrubbed", side_effect=ok_cli
        ), mock.patch.object(driver, "_measure_stripped_bytes", return_value=22500000):
            res = driver._verify_v_aoe_08(fake_bin, fixtures, ver_root)
        self.assertEqual(res["status"], "BLOCKED")
        self.assertEqual(res["local_status"], "PASS")
        self.assertEqual(res["platform_matrix"]["current_host"], "linux-arm64")
        self.assertEqual(res["platform_matrix"]["present"], ["linux-arm64"])
        self.assertEqual(res["platform_matrix"]["missing"], ["linux-x86_64"])
        self.assertIn("linux-x86_64", str(res.get("blocked_reason", "")))
        self.assertEqual(res["failures"], [])
        self.assertEqual(res["budget_flags"], [])
        self.assertEqual(res["stripped_binary_bytes"]["baseline"], 22226640)
        self.assertEqual(res["stripped_binary_bytes"]["candidate"], 22500000)
        self.assertEqual(res["stripped_binary_bytes"]["delta_bytes"], 22500000 - 22226640)

        # 2. Target miss (>1.5 MiB delta) on single-host ARM64 flags budget_flags while remaining BLOCKED (local_status=PASS)
        with mock.patch.object(driver, "_detect_linux_platform", return_value="linux-arm64"), mock.patch.object(
            driver, "run_cli_scrubbed", side_effect=ok_cli
        ), mock.patch.object(driver, "_measure_stripped_bytes", return_value=22226640 + 2_000_000):
            res_flag = driver._verify_v_aoe_08(fake_bin, fixtures, ver_root)
        self.assertEqual(res_flag["status"], "BLOCKED")
        self.assertEqual(res_flag["local_status"], "PASS")
        self.assertEqual(res_flag["platform_matrix"]["missing"], ["linux-x86_64"])
        self.assertEqual(res_flag["failures"], [])
        self.assertTrue(any("exceeds" in msg for msg in res_flag["budget_flags"]))

        # 3. Failing/malformed companion receipt is ignored (remains BLOCKED)
        matrix_dir = ver_root / "matrix"
        matrix_dir.mkdir(parents=True, exist_ok=True)
        x86_receipt = matrix_dir / "linux-x86_64.json"
        for bad_content in (
            "{not-json",
            json.dumps({"status": "FAIL", "local_status": "FAIL", "failures": ["boom"]}),
            json.dumps({"status": "BLOCKED", "local_status": "PASS", "failures": ["stale"]}),
        ):
            x86_receipt.write_text(bad_content, encoding="utf-8")
            with mock.patch.object(driver, "_detect_linux_platform", return_value="linux-arm64"), mock.patch.object(
                driver, "run_cli_scrubbed", side_effect=ok_cli
            ), mock.patch.object(driver, "_measure_stripped_bytes", return_value=22500000):
                res_bad_peer = driver._verify_v_aoe_08(fake_bin, fixtures, ver_root)
            self.assertEqual(res_bad_peer["status"], "BLOCKED")
            self.assertEqual(res_bad_peer["platform_matrix"]["missing"], ["linux-x86_64"])

        # 4. Dual-platform convergence: valid x86-64 companion receipt (status=PASS or local_status=PASS + failures=[]) -> PASS
        for good_payload in (
            {"status": "PASS"},
            {"status": "BLOCKED", "local_status": "PASS", "failures": []},
        ):
            x86_receipt.write_text(json.dumps(good_payload), encoding="utf-8")
            with mock.patch.object(driver, "_detect_linux_platform", return_value="linux-arm64"), mock.patch.object(
                driver, "run_cli_scrubbed", side_effect=ok_cli
            ), mock.patch.object(driver, "_measure_stripped_bytes", return_value=22500000):
                res_dual = driver._verify_v_aoe_08(fake_bin, fixtures, ver_root)
            self.assertEqual(res_dual["status"], "PASS")
            self.assertEqual(res_dual["local_status"], "PASS")
            self.assertEqual(res_dual["platform_matrix"]["missing"], [])
            self.assertEqual(res_dual["platform_matrix"]["present"], ["linux-arm64", "linux-x86_64"])
            self.assertNotIn("blocked_reason", res_dual)
            self.assertEqual(res_dual["failures"], [])

        # 5. Missing baseline receipt fails V-AOE-08 (status=FAIL, local_status=FAIL, delta_bytes is None)
        missing_root = self.tmp / "v08-no-baseline"
        with mock.patch.object(driver, "_detect_linux_platform", return_value="linux-arm64"), mock.patch.object(
            driver, "run_cli_scrubbed", side_effect=ok_cli
        ), mock.patch.object(driver, "_measure_stripped_bytes", return_value=22500000):
            res_no_base = driver._verify_v_aoe_08(fake_bin, fixtures, missing_root)
        self.assertEqual(res_no_base["status"], "FAIL")
        self.assertEqual(res_no_base["local_status"], "FAIL")
        self.assertIsNone(res_no_base["stripped_binary_bytes"]["delta_bytes"])
        self.assertTrue(len(res_no_base["failures"]) >= 1)

        # 6. Non-zero exit on timed extraction fails V-AOE-08 (even when companion x86-64 receipt exists)
        def failing_timed_cli(_binary: Path, args: list[str], *, measure_rss: bool = False, **_kw: object) -> dict[str, object]:
            if measure_rss:
                return {"returncode": 0, "elapsed_ms": 10.0, "peak_rss_kib": 12000}
            rc = 1 if "word_rich_docx.bin" in args[1] else 0
            return {"returncode": rc, "elapsed_ms": 5.0}

        with mock.patch.object(driver, "_detect_linux_platform", return_value="linux-arm64"), mock.patch.object(
            driver, "run_cli_scrubbed", side_effect=failing_timed_cli
        ), mock.patch.object(driver, "_measure_stripped_bytes", return_value=22500000):
            res_bad_timed = driver._verify_v_aoe_08(fake_bin, fixtures, ver_root)
        self.assertEqual(res_bad_timed["status"], "FAIL")
        self.assertEqual(res_bad_timed["local_status"], "FAIL")
        self.assertGreater(res_bad_timed["timings"]["docx"]["failed_runs"], 0)
        self.assertTrue(any("docx" in f for f in res_bad_timed["failures"]))

        # 7. Unexpected exit code (1) on RSS measurement fails V-AOE-08
        def failing_rss_cli(_binary: Path, _args: list[str], *, measure_rss: bool = False, **_kw: object) -> dict[str, object]:
            if measure_rss:
                return {"returncode": 1, "elapsed_ms": 10.0, "peak_rss_kib": 12000}
            return {"returncode": 0, "elapsed_ms": 5.0}

        with mock.patch.object(driver, "_detect_linux_platform", return_value="linux-arm64"), mock.patch.object(
            driver, "run_cli_scrubbed", side_effect=failing_rss_cli
        ), mock.patch.object(driver, "_measure_stripped_bytes", return_value=22500000):
            res_bad_rss = driver._verify_v_aoe_08(fake_bin, fixtures, ver_root)
        self.assertEqual(res_bad_rss["status"], "FAIL")
        self.assertEqual(res_bad_rss["local_status"], "FAIL")
        self.assertTrue(any("RSS run exited 1" in f for f in res_bad_rss["failures"]))

    def test_detect_linux_platform_and_verify_mode_blocked_exit_code(self) -> None:
        """Verify `_detect_linux_platform` normalization and `run_verify_mode` exit codes (0 PASS, 1 FAIL, 2 BLOCKED).

        Parameters:
          None.

        Returns:
          None.

        Failure modes:
          Fails assertion if architecture normalization or `run_verify_mode` exit codes diverge.
        """
        for sys_name, mach, expected in (
            ("Linux", "aarch64", "linux-arm64"),
            ("Linux", "arm64", "linux-arm64"),
            ("Linux", "x86_64", "linux-x86_64"),
            ("Linux", "amd64", "linux-x86_64"),
            ("Darwin", "arm64", "darwin-arm64"),
        ):
            with mock.patch.object(driver.platform, "system", return_value=sys_name), mock.patch.object(
                driver.platform, "machine", return_value=mach
            ):
                self.assertEqual(driver._detect_linux_platform(), expected)

        ver_root = self.tmp / "verify-mode-root"
        fake_bin = (self.tmp / "fake_glassbox").resolve()
        fake_bin.write_bytes(b"#!/bin/sh\nexit 0\n")
        fake_corpus = self.tmp / "corpus"
        fake_corpus.mkdir()

        def run_with_v08_status(v08_status: str, v02_status: str = "PASS") -> tuple[int, dict[str, object]]:
            run_id = f"rc-{v08_status.lower()}-{v02_status.lower()}"
            with mock.patch.object(driver, "_ensure_corpus_map", return_value=(fake_corpus, {})), mock.patch.object(
                driver, "_verify_v_aoe_01", return_value={"id": "V-AOE-01", "status": "PASS"}
            ), mock.patch.object(
                driver, "_verify_v_aoe_02", return_value={"id": "V-AOE-02", "status": v02_status}
            ), mock.patch.object(
                driver, "_verify_v_aoe_03", return_value={"id": "V-AOE-03", "status": "PASS"}
            ), mock.patch.object(
                driver, "_verify_v_aoe_04", return_value={"id": "V-AOE-04", "status": "PASS"}
            ), mock.patch.object(
                driver, "_verify_v_aoe_05", return_value={"id": "V-AOE-05", "status": "PASS"}
            ), mock.patch.object(
                driver, "_verify_v_aoe_06", return_value={"id": "V-AOE-06", "status": "PASS"}
            ), mock.patch.object(
                driver, "_verify_v_aoe_07", return_value={"id": "V-AOE-07", "status": "PASS"}
            ), mock.patch.object(
                driver, "_verify_v_aoe_08", return_value={"id": "V-AOE-08", "status": v08_status}
            ), contextlib.redirect_stdout(io.StringIO()):
                rc = driver.run_verify_mode(run_id, fake_bin, fake_corpus, ver_root)
            receipt = json.loads(
                (ver_root / run_id / "verify" / "verify_receipt.json").read_text(encoding="utf-8")
            )
            return rc, receipt

        rc_blocked, rec_blocked = run_with_v08_status("BLOCKED")
        self.assertEqual(rc_blocked, 2)
        self.assertEqual(rec_blocked["overall_status"], "BLOCKED")

        rc_pass, rec_pass = run_with_v08_status("PASS")
        self.assertEqual(rc_pass, 0)
        self.assertEqual(rec_pass["overall_status"], "PASS")

        rc_fail, rec_fail = run_with_v08_status("BLOCKED", v02_status="FAIL")
        self.assertEqual(rc_fail, 1)
        self.assertEqual(rec_fail["overall_status"], "FAIL")

    def test_ensure_private_dir_enforces_0o700_under_permissive_umask(self) -> None:
        """Verify `_ensure_private_dir` and `_resolve_storyline_args` always enforce `0o700` under umask `0o002`."""
        old_umask = os.umask(0o002)
        try:
            fresh = self.tmp / "nested" / "private_out"
            returned = driver._ensure_private_dir(fresh)
            self.assertEqual(returned, fresh)
            self.assertEqual(stat.S_IMODE(fresh.stat().st_mode), 0o700)

            existing = self.tmp / "preexisting_open"
            existing.mkdir(mode=0o775)
            os.chmod(existing, 0o775)
            driver._ensure_private_dir(existing)
            self.assertEqual(stat.S_IMODE(existing.stat().st_mode), 0o700)

            story_out = self.tmp / "storyline_out"
            resolved = driver._resolve_storyline_args(["--output-dir", "{output_dir}"], {}, story_out)
            self.assertEqual(resolved, ["--output-dir", str(story_out)])
            self.assertEqual(stat.S_IMODE(story_out.stat().st_mode), 0o700)
        finally:
            os.umask(old_umask)

    def test_measure_peak_rss_kib_isolated_and_fallback(self) -> None:
        """Verify `_measure_peak_rss_kib` returns a positive integer cleanly via GNU time and wait4 fallback."""
        probe_bin = Path(shutil.which("true") or sys.executable).resolve()
        probe_argv = [str(probe_bin)] if probe_bin.name == "true" else [str(probe_bin), "-c", "pass"]
        env = driver.scrubbed_env()

        rss_primary = driver._measure_peak_rss_kib(probe_argv, env=env, temp_dir=self.tmp)
        self.assertIsInstance(rss_primary, int)
        self.assertGreater(rss_primary, 0)

        # Verify non-zero child exit code (e.g., exit 2) still yields clean positive integer RSS.
        sh_path = shutil.which("sh")
        if sh_path is not None:
            rss_nonzero = driver._measure_peak_rss_kib(
                [str(Path(sh_path).resolve()), "-c", "exit 2"],
                env=env,
                temp_dir=self.tmp,
            )
            self.assertIsInstance(rss_nonzero, int)
            self.assertGreater(rss_nonzero, 0)

        # Verify wait4 fallback when /usr/bin/time is unavailable.
        rss_fallback = driver._measure_peak_rss_kib(
            probe_argv,
            env=env,
            time_bin=self.tmp / "nonexistent-time",
            temp_dir=self.tmp,
        )
        self.assertIsInstance(rss_fallback, int)
        self.assertGreater(rss_fallback, 0)

    def test_verify_v_aoe_01_fails_when_baseline_receipt_absent_or_mismatched_and_passes_when_matching(
        self,
    ) -> None:
        """Verify AOE-22: `_verify_v_aoe_01` fails without `baseline_receipt.json` and passes only on exact hash match.

        Parameters:
          None.

        Returns:
          None.

        Failure modes:
          Fails assertion if missing, malformed, empty, or mismatched baseline hashes pass `V-AOE-01`.
        """
        def fake_subprocess_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
            if any("sync_anydoc.py" in str(a) for a in argv):
                return subprocess.CompletedProcess(argv, 0, b"OK: verified\n", b"")
            return subprocess.CompletedProcess(
                argv, 0, b"anydoc v0.2.5\n|-- pdf-inspector-stub v0.1.0\n", b""
            )

        def hash_check(res: dict[str, object]) -> dict[str, object]:
            checks = res["checks"]
            assert isinstance(checks, list)
            for item in checks:
                if item["name"] == "root_cargo_hashes_unchanged":
                    return item
            raise AssertionError("missing root_cargo_hashes_unchanged check")

        # 1. Fresh verification_root lacking baseline/baseline_receipt.json MUST FAIL.
        fresh_root = self.tmp / "fresh-v01-root"
        fresh_root.mkdir(parents=True, exist_ok=True)
        with mock.patch.object(driver.subprocess, "run", side_effect=fake_subprocess_run):
            res_missing = driver._verify_v_aoe_01(fresh_root)
        chk_missing = hash_check(res_missing)
        self.assertFalse(chk_missing["pass"])
        self.assertFalse(chk_missing["baseline_present"])
        self.assertEqual(res_missing["status"], "FAIL")

        # 2. Present baseline_receipt.json with matching Cargo.toml & Cargo.lock hashes MUST PASS.
        ok_root = self.tmp / "matching-v01-root"
        baseline_file = ok_root / "baseline" / "baseline_receipt.json"
        baseline_file.parent.mkdir(parents=True, exist_ok=True)
        exact_hashes = {
            "Cargo.toml": driver.sha256_file(REPO_ROOT / "Cargo.toml"),
            "Cargo.lock": driver.sha256_file(REPO_ROOT / "Cargo.lock"),
        }
        baseline_file.write_text(
            json.dumps({"schema_version": 1, "root_cargo_hashes": exact_hashes}),
            encoding="utf-8",
        )
        with mock.patch.object(driver.subprocess, "run", side_effect=fake_subprocess_run):
            res_match = driver._verify_v_aoe_01(ok_root)
        chk_match = hash_check(res_match)
        self.assertTrue(chk_match["pass"])
        self.assertTrue(chk_match["baseline_present"])
        self.assertEqual(res_match["status"], "PASS")

        # 3. Empty string, missing key, or mismatched hash MUST FAIL even when file exists.
        for idx, bad_payload in enumerate(
            [
                {"root_cargo_hashes": {"Cargo.toml": "", "Cargo.lock": exact_hashes["Cargo.lock"]}},
                {"root_cargo_hashes": {"Cargo.toml": exact_hashes["Cargo.toml"]}},
                {"root_cargo_hashes": {"Cargo.toml": "0" * 64, "Cargo.lock": exact_hashes["Cargo.lock"]}},
                {"root_cargo_hashes": "not-a-dict"},
            ]
        ):
            bad_root = self.tmp / f"bad-v01-root-{idx}"
            bad_file = bad_root / "baseline" / "baseline_receipt.json"
            bad_file.parent.mkdir(parents=True, exist_ok=True)
            bad_file.write_text(json.dumps(bad_payload), encoding="utf-8")
            with mock.patch.object(driver.subprocess, "run", side_effect=fake_subprocess_run):
                res_bad = driver._verify_v_aoe_01(bad_root)
            chk_bad = hash_check(res_bad)
            self.assertFalse(chk_bad["pass"], msg=f"case {idx} should fail: {bad_payload}")
            self.assertTrue(chk_bad["baseline_present"])
            self.assertEqual(res_bad["status"], "FAIL")

    def test_parse_commonmark_html_helper_nests_lists_properly(self) -> None:
        """Verify `_parse_commonmark_html` renders CommonMark nested lists without code blocks when installed."""
        html = driver._parse_commonmark_html("1. Parent\n   1. Child\n")
        if html is not None:
            self.assertIn("<ol><li>Parent<ol><li>Child</li></ol></li></ol>", html.replace("\n", ""))
            self.assertNotIn("<pre", html)
            self.assertNotIn("<code", html)

    def test_parse_bodymatter_markers_enforces_exact_ascii_space_contract(self) -> None:
        """Verify `parse_bodymatter_markers` enforces `^ *<!-- bodymatter:v1 (<.*/>) -->$` without stripping tabs or trailing text.

        Parameters:
          None.

        Returns:
          None.

        Failure modes:
          Fails assertion if column-0 or ASCII-space-indented `<page-break/>` markers fail or
          if tab-indented, trailing-whitespace, or trailing-text markers are accepted.
        """
        valid_md = (
            '  <!-- bodymatter:v1 <page-break number="1"/> -->\n'
            '<!-- bodymatter:v1 <page-break number="2"/> -->\n'
            'Normal prose with &lt;!-- bodymatter:v1 <page number="99"/> --&gt;\n'
        )
        markers, errs = driver.parse_bodymatter_markers(valid_md)
        self.assertEqual(errs, [])
        self.assertEqual(len(markers), 2)
        self.assertEqual(markers[0]["tag"], "page-break")
        self.assertEqual(markers[0]["attrib"], {"number": "1"})
        self.assertEqual(markers[1]["tag"], "page-break")
        self.assertEqual(markers[1]["attrib"], {"number": "2"})

        for bad_label, bad_line in (
            ("tab_indented", '\t<!-- bodymatter:v1 <page-break number="1"/> -->\n'),
            ("trailing_space", '<!-- bodymatter:v1 <page-break number="1"/> --> \n'),
            ("trailing_text", '<!-- bodymatter:v1 <page-break number="1"/> --> extra\n'),
            ("leading_text", 'prefix <!-- bodymatter:v1 <page-break number="1"/> -->\n'),
        ):
            bad_markers, bad_errs = driver.parse_bodymatter_markers(bad_line)
            self.assertEqual(bad_markers, [], msg=f"{bad_label} must not parse as valid marker")
            self.assertEqual(len(bad_errs), 1, msg=f"{bad_label} must produce exactly one syntax error")


if __name__ == "__main__":
    unittest.main()
