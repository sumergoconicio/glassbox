#!/usr/bin/env python3
"""Module: Glassbox offline Office & rich PDF Markdown verification driver.
File: verify-anydoc-office.py.
Responsibility: Provide reproducible fixtures, verification (V-AOE-01..08), Frank dogfood
storyline execution (V-AOE-09), and record-check modes for feature 20261211_anydoc-office-extract.

Modes:
  fixtures     Generate and SHA-256-verify the deterministic synthetic corpus, emit coverage map
               and missing runtime prerequisites under <run-dir>/fixtures/.
  verify       Run independent boundary checks, XML 1.0 marker validation, warm latency benchmarks,
               stripped binary size delta, peak RSS, and regressions (V-AOE-01..08).
  dogfood      Execute Frank's registered E2E storyline end-to-end with scrubbed PATH, including
               --output-dir persistence and reopening saved files (V-AOE-09).
  record-check Validate W6 verify & dogfood receipts cover all V-AOE-01..09 with PASS and verify
               public guide links and docs atlas integrity.

Exit codes:
  0 = PASS
  1 = FAIL
  2 = BLOCKED or invalid invocation
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from urllib.parse import unquote
import xml.etree.ElementTree as ET
import zipfile

SCRIPT_PATH = Path(__file__).resolve()
SCRIPTS_DIR = SCRIPT_PATH.parent
EXT_DIR = SCRIPT_PATH.parents[1]
REPO_ROOT = SCRIPT_PATH.parents[2]
FEATURE_SLUG = "20261211_anydoc-office-extract"
DEFAULT_VERIFICATION_ROOT = EXT_DIR / "target" / "verification" / FEATURE_SLUG
FIXTURES_DIR = EXT_DIR / "fixtures" / "anydoc-office"
BUILDER_PATH = FIXTURES_DIR / "build_fixtures.py"
MANIFEST_PATH = FIXTURES_DIR / "manifest.json"
STORYLINE_PATH = (
    EXT_DIR / "sandbox" / "tests" / "e2e" / "storylines" / "frank" / "anydoc-office-extract.json"
)
SYNC_SCRIPT_PATH = SCRIPTS_DIR / "sync_anydoc.py"
UPSTREAM_RECEIPT_PATH = EXT_DIR / "UPSTREAM.json"

ALL_VERIFICATION_IDS: tuple[str, ...] = (
    "V-AOE-01",
    "V-AOE-02",
    "V-AOE-03",
    "V-AOE-04",
    "V-AOE-05",
    "V-AOE-06",
    "V-AOE-07",
    "V-AOE-08",
    "V-AOE-09",
)

ALL_ADVERTISED_SUFFIXES: tuple[str, ...] = (
    ".docx",
    ".docm",
    ".dotx",
    ".dotm",
    ".odt",
    ".ott",
    ".doc",
    ".rtf",
    ".pptx",
    ".pptm",
    ".ppsx",
    ".ppsm",
    ".potx",
    ".potm",
    ".odp",
    ".otp",
    ".ppt",
    ".pps",
    ".pot",
    ".xlsx",
    ".xlsm",
    ".ods",
    ".xls",
    ".xlsb",
    ".epub",
    ".pdf",
    ".png",
)

PUBLIC_GUIDE_PATHS: tuple[Path, ...] = (
    EXT_DIR / "README.md",
    EXT_DIR / "docs" / "extract.md",
    EXT_DIR / "docs" / "inspect.md",
    EXT_DIR / "docs" / "formats.md",
    EXT_DIR / "docs" / "reports.md",
    EXT_DIR / "docs" / "cli.md",
)
DOCS_ATLAS_PATH = EXT_DIR / "docs" / "atlas.json"

RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
MARKER_LINE_RE = re.compile(r"^ *<!-- bodymatter:v1 (<.*/>) -->$")
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")

WARMUP_RUNS = 5
TIMED_RUNS = 21
WARM_MEDIAN_BUDGET_MS = 25.0
STRIPPED_DELTA_BUDGET_BYTES = int(1.5 * 1024 * 1024)
GNU_TIME_PATH = Path("/usr/bin/time")


class DriverError(RuntimeError):
    """Operational, validation, or precondition error raised by the verification driver."""

    def __init__(self, message: str, exit_code: int = 2) -> None:
        super().__init__(message)
        self.exit_code = exit_code


def utc_now() -> str:
    """Return the current UTC timestamp in ISO-8601 format (`YYYY-MM-DDTHH:MM:SSZ`).

    Parameters:
      None.

    Returns:
      ISO-8601 UTC timestamp string.

    Failure modes:
      None.
    """
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a file on disk.

    Parameters:
      path: Regular file path to read.

    Returns:
      64-character lowercase SHA-256 hex string.

    Failure modes:
      Raises OSError if `path` cannot be opened or read.
    """
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_fixture_builder():
    """Dynamically load `extensionalities/fixtures/anydoc-office/build_fixtures.py`.

    Parameters:
      None.

    Returns:
      Loaded Python module object exposing `build_corpus` and `verify_against_manifest`.

    Failure modes:
      Raises DriverError if `build_fixtures.py` is missing or fails to load.
    """
    if not BUILDER_PATH.is_file():
        raise DriverError(f"Fixture builder not found: {BUILDER_PATH}", exit_code=2)
    spec = importlib.util.spec_from_file_location("anydoc_office_build_fixtures", BUILDER_PATH)
    if spec is None or spec.loader is None:
        raise DriverError(f"Could not create module spec for {BUILDER_PATH}", exit_code=2)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_run_id(run_id: str) -> str:
    """Validate that `--run-id` is a safe single path component with no traversal.

    Parameters:
      run_id: Candidate run identifier string.

    Returns:
      The validated `run_id` string.

    Failure modes:
      Raises DriverError (exit_code=2) on empty, traversal, or illegal characters.
    """
    if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id) or run_id in (".", ".."):
        raise DriverError(
            f"Invalid --run-id {run_id!r}: must match {RUN_ID_RE.pattern}", exit_code=2
        )
    return run_id


def resolve_run_dir(run_id: str, verification_root: Path | None = None) -> Path:
    """Resolve and validate the isolated per-run directory under the verification root.

    Parameters:
      run_id: Validated run identifier string.
      verification_root: Optional override root directory (defaults to
        `extensionalities/target/verification/20261211_anydoc-office-extract`).

    Returns:
      Absolute Path to `<verification_root>/<run_id>`.

    Failure modes:
      Raises DriverError if `run_id` is invalid or escapes `verification_root` via symlinks.
    """
    validate_run_id(run_id)
    root = (verification_root or DEFAULT_VERIFICATION_ROOT).resolve()
    candidate = root / run_id
    if candidate.is_symlink():
        raise DriverError(f"Refusing symlink run directory: {candidate}", exit_code=2)
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as err:
        raise DriverError(f"Run directory escapes verification root: {resolved}", exit_code=2) from err
    return resolved


def resolve_release_binary(binary_arg: Path | None = None) -> Path:
    """Resolve the absolute path of the release `glassbox` executable before `PATH` scrubbing.

    Parameters:
      binary_arg: Optional explicit path passed via `--binary`. When None, uses
        `<CARGO_TARGET_DIR or extensionalities/target>/release/glassbox`.

    Returns:
      Absolute resolved `Path` to the `glassbox` binary (whether or not it already exists).

    Failure modes:
      None; caller checks `.is_file()` when execution is required.
    """
    if binary_arg is not None:
        raw = binary_arg if binary_arg.is_absolute() else (REPO_ROOT / binary_arg)
        return raw.resolve()
    target_env = os.environ.get("CARGO_TARGET_DIR")
    if target_env:
        target = Path(target_env)
        if not target.is_absolute():
            target = REPO_ROOT / target
    else:
        target = EXT_DIR / "target"
    return (target.resolve() / "release" / "glassbox").resolve()


def scrubbed_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a subprocess environment with `PATH=""` so external helpers like LibreOffice cannot be found.

    Parameters:
      base_env: Optional base environment mapping (defaults to `os.environ`).

    Returns:
      Copy of environment dict with `PATH` set to empty string `""`.

    Failure modes:
      None.
    """
    env = dict(os.environ if base_env is None else base_env)
    env["PATH"] = ""
    return env


def git_revision() -> dict[str, object]:
    """Inspect current Git HEAD commit and dirty status for provenance receipts.

    Parameters:
      None.

    Returns:
      Dict with `head` (str or `"unknown"`) and `dirty_count` (int).

    Failure modes:
      Returns fallback `"unknown"` values if Git is unavailable.
    """
    try:
        head = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).decode("ascii").strip()
        status = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).decode("utf-8", errors="replace")
        dirty = [line for line in status.splitlines() if line.strip()]
        return {"head": head, "dirty_count": len(dirty)}
    except (OSError, subprocess.SubprocessError):
        return {"head": "unknown", "dirty_count": -1}


def parse_bodymatter_markers(markdown: str) -> tuple[list[dict[str, object]], list[str]]:
    """Extract and validate every `bodymatter:v1` marker line in Markdown as strict XML 1.0.

    Parameters:
      markdown: Extracted Markdown text to scan line-by-line.

    Returns:
      Tuple `(parsed_markers, errors)` where `parsed_markers` lists dicts with `line`, `tag`,
      and `attrib`, and `errors` lists any malformed or non-XML-1.0 marker lines.

    Failure modes:
      None; validation errors are returned in `errors`.
    """
    markers: list[dict[str, object]] = []
    errors: list[str] = []
    for line_no, raw_line in enumerate(markdown.splitlines(), start=1):
        if "<!-- bodymatter:v1" not in raw_line:
            continue
        match = MARKER_LINE_RE.match(raw_line)
        if not match:
            errors.append(f"line {line_no}: malformed bodymatter comment syntax: {raw_line!r}")
            continue
        inner = match.group(1)
        if "--" in inner:
            errors.append(f"line {line_no}: forbidden '--' inside XML comment marker: {raw_line!r}")
            continue
        try:
            elem = ET.fromstring(inner)
        except ET.ParseError as exc:
            errors.append(f"line {line_no}: invalid XML 1.0 marker {inner!r}: {exc}")
            continue
        markers.append({"line": line_no, "tag": elem.tag, "attrib": dict(elem.attrib)})
    return markers, errors


def _ensure_private_dir(path: Path) -> Path:
    """Create a directory with mode `0o700` and enforce `0o700` permissions regardless of umask.

    Parameters:
      path: Target directory path to create or tighten.

    Returns:
      The ensured `Path` with permissions set to `0o700`.

    Failure modes:
      Raises OSError if directory creation or `os.chmod` fails.
    """
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def _measure_peak_rss_kib(
    argv: list[str],
    *,
    env: dict[str, str],
    cwd: Path = REPO_ROOT,
    timeout: int = 60,
    time_bin: Path = GNU_TIME_PATH,
    temp_dir: Path | None = None,
) -> int:
    """Measure an isolated child process's peak resident set size in KiB.

    Prefers `/usr/bin/time -o <file> -f %M` so peak RSS reflects only the child binary
    instead of inheriting the parent Python process's RSS high-water mark after `fork()`.
    Falls back to `subprocess.Popen` + `os.wait4` when `/usr/bin/time` is unavailable or
    does not emit a parseable integer KiB reading.

    Parameters:
      argv: Absolute executable path and CLI arguments to execute.
      env: Subprocess environment mapping (such as `scrubbed_env()` with `PATH=""`).
      cwd: Working directory for the child process (defaults to `REPO_ROOT`).
      timeout: Maximum execution duration in seconds.
      time_bin: Path to GNU `time` executable (defaults to `/usr/bin/time`).
      temp_dir: Optional parent directory for the temporary RSS output file.

    Returns:
      Non-negative integer peak RSS in KiB (`%M` / Linux `ru_maxrss`).

    Failure modes:
      Raises DriverError (exit_code=2) if the child exceeds `timeout` or cannot be spawned.
    """
    if time_bin.is_file() and os.access(time_bin, os.X_OK):
        with tempfile.TemporaryDirectory(
            prefix="glassbox-rss-",
            dir=str(temp_dir) if temp_dir is not None else None,
        ) as td:
            rss_file = Path(td) / "peak_rss_kib.txt"
            try:
                subprocess.run(
                    [str(time_bin), "-o", str(rss_file), "-f", "%M", *argv],
                    cwd=cwd,
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired as err:
                raise DriverError(f"RSS measurement timed out after {timeout}s: {argv}", exit_code=2) from err
            except OSError:
                pass
            else:
                if rss_file.is_file():
                    for line in reversed(rss_file.read_text(encoding="utf-8", errors="replace").splitlines()):
                        stripped = line.strip()
                        if stripped.isdigit():
                            return int(stripped)

    try:
        p2 = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError as err:
        raise DriverError(f"Failed to spawn command for RSS measurement: {argv}: {err}", exit_code=2) from err

    deadline = time.monotonic() + timeout
    while True:
        pid, status, rusage = os.wait4(p2.pid, os.WNOHANG)
        if pid != 0:
            p2.returncode = os.waitstatus_to_exitcode(status)
            return int(rusage.ru_maxrss)
        if time.monotonic() >= deadline:
            p2.kill()
            _, kill_status, _ = os.wait4(p2.pid, 0)
            p2.returncode = os.waitstatus_to_exitcode(kill_status)
            raise DriverError(f"RSS measurement timed out after {timeout}s: {argv}", exit_code=2)
        time.sleep(0.01)


def run_cli_scrubbed(
    binary: Path,
    args: list[str],
    *,
    timeout: int = 60,
    measure_rss: bool = False,
) -> dict[str, object]:
    """Execute the resolved absolute `glassbox` binary with `PATH=""` and capture stdout/stderr/timing.

    Parameters:
      binary: Absolute path to the release `glassbox` executable.
      args: CLI arguments passed after the binary path.
      timeout: Maximum execution duration in seconds.
      measure_rss: When True, measures isolated child peak RSS (KiB) via `_measure_peak_rss_kib`.

    Returns:
      Dict with `argv`, `returncode`, `stdout`, `stderr`, `elapsed_ms`, and optional `peak_rss_kib`.

    Failure modes:
      Raises DriverError if `binary` is not absolute, times out, or cannot be executed.
    """
    if not binary.is_absolute():
        raise DriverError(f"Release binary path must be absolute before PATH scrub: {binary}", exit_code=2)
    argv = [str(binary), *args]
    env = scrubbed_env()
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            argv,
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as err:
        raise DriverError(f"Command timed out after {timeout}s: {argv}", exit_code=2) from err
    except OSError as err:
        raise DriverError(f"Failed to execute command: {argv}: {err}", exit_code=2) from err
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result: dict[str, object] = {
        "argv": argv,
        "returncode": proc.returncode,
        "stdout": proc.stdout.decode("utf-8", errors="replace"),
        "stderr": proc.stderr.decode("utf-8", errors="replace"),
        "elapsed_ms": round(elapsed_ms, 3),
    }
    if measure_rss:
        result["peak_rss_kib"] = _measure_peak_rss_kib(
            argv,
            env=env,
            cwd=REPO_ROOT,
            timeout=timeout,
        )
    return result


def detect_tessdata_prefix() -> str | None:
    """Locate an offline `eng.traineddata` directory from environment or standard host paths.

    Parameters:
      None.

    Returns:
      Directory path string containing `eng.traineddata`, or None if unavailable.

    Failure modes:
      None.
    """
    candidates: list[Path] = []
    if os.environ.get("TESSDATA_PREFIX"):
        candidates.append(Path(os.environ["TESSDATA_PREFIX"]))
    candidates.extend(
        [
            Path("/usr/share/tesseract-ocr/5/tessdata"),
            Path("/usr/share/tesseract-ocr/4.00/tessdata"),
            Path("/usr/share/tessdata"),
            Path("/home/linuxbrew/.linuxbrew/share/tessdata"),
        ]
    )
    for cand in candidates:
        if (cand / "eng.traineddata").is_file():
            return str(cand)
    return None


def probe_prerequisites(binary: Path, verification_root: Path) -> dict[str, object]:
    """Probe runtime prerequisites without mutating state and report any missing components.

    Parameters:
      binary: Resolved absolute path to the release `glassbox` binary.
      verification_root: Feature verification directory containing `baseline/baseline_receipt.json`.

    Returns:
      Dict with `present` facts and `missing_prerequisites` list of human-readable strings.

    Failure modes:
      None.
    """
    missing: list[str] = []
    binary_exists = binary.is_file()
    if not binary_exists:
        missing.append(f"release binary missing: {binary}")
    sync_exists = SYNC_SCRIPT_PATH.is_file()
    if not sync_exists:
        missing.append(f"sync script missing: {SYNC_SCRIPT_PATH}")
    upstream_exists = UPSTREAM_RECEIPT_PATH.is_file()
    if not upstream_exists:
        missing.append(f"UPSTREAM.json missing: {UPSTREAM_RECEIPT_PATH}")
    tessdata = detect_tessdata_prefix()
    if tessdata is None:
        missing.append("TESSDATA_PREFIX / eng.traineddata not detected (needed for OCR checks)")
    baseline_receipt = verification_root / "baseline" / "baseline_receipt.json"
    baseline_exists = baseline_receipt.is_file()
    if not baseline_exists:
        missing.append(f"baseline receipt missing: {baseline_receipt}")
    return {
        "binary_path": str(binary),
        "binary_exists": binary_exists,
        "binary_sha256": sha256_file(binary) if binary_exists else None,
        "sync_anydoc_exists": sync_exists,
        "upstream_receipt_exists": upstream_exists,
        "tessdata_prefix": tessdata,
        "baseline_receipt_exists": baseline_exists,
        "missing_prerequisites": missing,
    }


def write_json(path: Path, payload: object) -> None:
    """Write formatted JSON with a trailing newline, creating parent directories as needed.

    Parameters:
      path: Destination JSON file path.
      payload: JSON-serializable Python object.

    Returns:
      None.

    Failure modes:
      Raises OSError if the file cannot be written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Mode 1: fixtures
# ---------------------------------------------------------------------------


def run_fixtures_mode(
    run_id: str,
    binary: Path,
    corpus_dir: Path | None,
    verification_root: Path,
) -> int:
    """Generate the synthetic corpus, verify manifest SHA-256 digests, and write coverage receipts.

    Parameters:
      run_id: Validated run identifier string.
      binary: Resolved absolute path to the release `glassbox` binary.
      corpus_dir: Optional custom directory for generated fixtures (defaults to `<run-dir>/fixtures`).
      verification_root: Root directory for per-run verification artifacts.

    Returns:
      Exit code (`0` on exact manifest & coverage verification, `1` on mismatch).

    Failure modes:
      Raises DriverError if `manifest.json` or `build_fixtures.py` is missing.
    """
    run_dir = resolve_run_dir(run_id, verification_root)
    out_dir = (corpus_dir.resolve() if corpus_dir is not None else (run_dir / "fixtures"))
    receipts_dir = run_dir / "fixtures"
    receipts_dir.mkdir(parents=True, exist_ok=True)

    if not MANIFEST_PATH.is_file():
        raise DriverError(f"Manifest not found: {MANIFEST_PATH}", exit_code=2)

    builder = load_fixture_builder()
    records = builder.build_corpus(out_dir)
    mismatches = builder.verify_against_manifest(records, MANIFEST_PATH)

    covered_suffixes = sorted({r["suffix"] for r in records})
    missing_suffixes = sorted(set(ALL_ADVERTISED_SUFFIXES) - set(covered_suffixes))

    vid_map: dict[str, list[str]] = {vid: [] for vid in ALL_VERIFICATION_IDS}
    vid_map["V-AOE-01"].append("extensionalities/scripts/sync_anydoc.py")
    for rec in records:
        for vid in rec["verification_ids"]:
            if vid in vid_map:
                vid_map[vid].append(rec["id"])

    uncovered_vids = [vid for vid, items in vid_map.items() if not items]
    prereqs = probe_prerequisites(binary, verification_root)
    passed = not mismatches and not missing_suffixes and not uncovered_vids

    coverage_map = {
        "schema": "glassbox.coverage-map/v1",
        "feature": FEATURE_SLUG,
        "run_id": run_id,
        "generated_at": utc_now(),
        "verification_ids": vid_map,
        "covered_suffixes": covered_suffixes,
        "missing_suffixes": missing_suffixes,
        "uncovered_verification_ids": uncovered_vids,
    }
    write_json(receipts_dir / "coverage_map.json", coverage_map)

    receipt = {
        "schema": "glassbox.fixtures-receipt/v1",
        "feature": FEATURE_SLUG,
        "run_id": run_id,
        "generated_at": utc_now(),
        "host": platform.node(),
        "git": git_revision(),
        "manifest_path": str(MANIFEST_PATH.relative_to(REPO_ROOT)),
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "corpus_dir": str(out_dir),
        "fixture_count": len(records),
        "mismatches": mismatches,
        "missing_suffixes": missing_suffixes,
        "uncovered_verification_ids": uncovered_vids,
        "prerequisites": prereqs,
        "status": "PASS" if passed else "FAIL",
        "fixtures": {r["id"]: {"filename": r["filename"], "sha256": r["sha256"], "size_bytes": r["size_bytes"]} for r in records},
    }
    write_json(receipts_dir / "fixtures_receipt.json", receipt)
    print(
        json.dumps(
            {
                "mode": "fixtures",
                "run_id": run_id,
                "status": receipt["status"],
                "fixture_count": len(records),
                "covered_suffix_count": len(covered_suffixes),
                "missing_prerequisites": prereqs["missing_prerequisites"],
                "receipt": str(receipts_dir / "fixtures_receipt.json"),
            },
            indent=2,
        )
    )
    return 0 if passed else 1


# ---------------------------------------------------------------------------
# Mode 2: verify (V-AOE-01 .. V-AOE-08)
# ---------------------------------------------------------------------------


def _ensure_corpus_map(run_dir: Path, corpus_dir: Path | None) -> tuple[Path, dict[str, dict]]:
    """Ensure the synthetic corpus exists and matches `manifest.json`, returning `(dir, id->record)`.

    Parameters:
      run_dir: Isolated per-run verification directory.
      corpus_dir: Optional pre-built corpus directory override.

    Returns:
      Tuple `(corpus_dir, by_id)` where each fixture record merges `manifest.json`
      contract expectations (`expected_exit_code`, `expected_status`, `expected_readiness`,
      `expected_units`) with the verified generated file `path`.

    Failure modes:
      Raises DriverError (exit_code=1) if generated corpus digests mismatch `manifest.json`.
    """
    target = corpus_dir.resolve() if corpus_dir is not None else (run_dir / "fixtures")
    builder = load_fixture_builder()
    records = builder.build_corpus(target)
    mismatches = builder.verify_against_manifest(records, MANIFEST_PATH)
    if mismatches:
        raise DriverError(f"Corpus verification failed: {'; '.join(mismatches)}", exit_code=1)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest_by_id = {entry["id"]: entry for entry in manifest.get("fixtures", [])}
    by_id = {
        r["id"]: {**r, **manifest_by_id.get(r["id"], {}), "path": target / r["filename"]}
        for r in records
    }
    return target, by_id


def _json_get_path(obj: object, dotted: str) -> tuple[bool, object]:
    """Resolve a dotted key path inside nested JSON dicts, returning `(found, value)`."""
    cur = obj
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False, None
    return True, cur


def _build_in_list_break_docx_bytes() -> bytes:
    """Build a synthetic DOCX with an in-list `<w:br w:type="page"/>` and a top-level second break.

    Parameters:
      None.

    Returns:
      Valid deterministic DOCX ZIP bytes containing a checked top-level list item split by
      an explicit page break (`Continuation of checked item`), followed by an indented ordered
      child item (`Nested ordered child item`), followed by a second top-level explicit page break
      and `Post-list paragraph`.

    Failure modes:
      Raises OSError or zipfile.BadZipFile only on unexpected in-memory ZIP serialization error.
    """
    ct = (
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>'
        "</Types>"
    )
    root_rels = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )
    doc_rels = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rIdNum" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/>'
        "</Relationships>"
    )
    numbering = (
        '<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:abstractNum w:abstractNumId="1">'
        '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="-"/></w:lvl>'
        '<w:lvl w:ilvl="1"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%2."/></w:lvl>'
        '</w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num></w:numbering>'
    )
    doc_xml = (
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
        "<w:p><w:r><w:t>Title paragraph</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>Intro paragraph</w:t></w:r></w:p>"
        '<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr>'
        '<w:r><w:t>[x] Checked top-level item</w:t><w:br w:type="page"/><w:t>Continuation of checked item</w:t></w:r></w:p>'
        '<w:p><w:pPr><w:numPr><w:ilvl w:val="1"/><w:numId w:val="1"/></w:numPr></w:pPr>'
        "<w:r><w:t>Nested ordered child item</w:t></w:r></w:p>"
        '<w:p><w:r><w:t>Post-list paragraph</w:t><w:br w:type="page"/><w:t>After second break</w:t></w:r></w:p>'
        "</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", ct)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("word/_rels/document.xml.rels", doc_rels)
        zf.writestr("word/numbering.xml", numbering)
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


def _build_list_parent_footnote_docx_bytes() -> bytes:
    """Build a synthetic DOCX with a footnote reference on a checked list parent above a nested ordered child.

    Parameters:
      None.

    Returns:
      Valid deterministic DOCX ZIP bytes for Audit-4 Finding 2 CommonMark list-footnote checks.

    Failure modes:
      Raises OSError or zipfile.BadZipFile only on unexpected in-memory ZIP serialization error.
    """
    ct = (
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>'
        '<Override PartName="/word/footnotes.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml"/>'
        "</Types>"
    )
    root_rels = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )
    doc_rels = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rIdNum" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/>'
        '<Relationship Id="rIdFn" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footnotes" Target="footnotes.xml"/>'
        "</Relationships>"
    )
    numbering = (
        '<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:abstractNum w:abstractNumId="1">'
        '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="-"/></w:lvl>'
        '<w:lvl w:ilvl="1"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%2."/></w:lvl>'
        '</w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num></w:numbering>'
    )
    footnotes = (
        '<w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:footnote w:id="1"><w:p><w:r><w:t>Footnote on checked parent.</w:t></w:r></w:p></w:footnote>'
        "</w:footnotes>"
    )
    doc_xml = (
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
        '<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr>'
        '<w:r><w:t>[x] Checked top-level item</w:t><w:footnoteReference w:id="1"/></w:r></w:p>'
        '<w:p><w:pPr><w:numPr><w:ilvl w:val="1"/><w:numId w:val="1"/></w:numPr></w:pPr>'
        "<w:r><w:t>Nested ordered child item</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>Trailing paragraph.</w:t></w:r></w:p>"
        "</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", ct)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("word/_rels/document.xml.rels", doc_rels)
        zf.writestr("word/numbering.xml", numbering)
        zf.writestr("word/footnotes.xml", footnotes)
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


def _biff_rec(rec_type: int, body: bytes) -> bytes:
    """Pack one BIFF8 record `(type, len, body)`.

    Parameters:
      rec_type: 16-bit BIFF record identifier.
      body: Raw record payload bytes.

    Returns:
      Encoded BIFF8 record bytes.

    Failure modes:
      Raises struct.error if `rec_type` or `len(body)` exceeds unsigned 16-bit bounds.
    """
    return struct.pack("<HH", rec_type, len(body)) + body


def _wrap_biff_worksheet(body_records: list[bytes]) -> bytes:
    """Wrap BIFF8 worksheet records with a worksheet `BOF` and closing `EOF`.

    Parameters:
      body_records: Ordered list of encoded BIFF8 records.

    Returns:
      Complete BIFF8 worksheet substream bytes.

    Failure modes:
      None.
    """
    bof = struct.pack("<HH", 0x0600, 0x0010) + b"\x00" * 12
    return _biff_rec(0x0809, bof) + b"".join(body_records) + _biff_rec(0x000A, b"")


def _build_minimal_ole_workbook(stream: bytes) -> bytes:
    """Wrap one `Workbook` stream into a valid MS-CFB v3 OLE2 compound file (up to 109 FAT sectors).

    Parameters:
      stream: Raw BIFF8 `Workbook` stream bytes.

    Returns:
      Deterministic OLE2 container bytes readable by `glassbox`.

    Failure modes:
      Raises ValueError if `stream` requires more than 109 header-DIFAT FAT sectors (~7 MiB).
    """
    sector = 512
    endofchain = 0xFFFFFFFE
    freesect = 0xFFFFFFFF
    fatsect = 0xFFFFFFFD

    logical_len = max(len(stream), 4096)
    stream_sectors = (logical_len + sector - 1) // sector
    num_fat_sectors = (stream_sectors + 1 + 126) // 127
    if num_fat_sectors > 109:
        raise ValueError(f"OLE workbook stream too large for header DIFAT: {num_fat_sectors} FAT sectors")
    dir_sector = num_fat_sectors
    data_start = num_fat_sectors + 1

    header = bytearray(sector)
    header[0:8] = bytes([0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1])
    struct.pack_into("<HHHHH", header, 24, 0x003E, 0x0003, 0xFFFE, 0x0009, 0x0006)
    struct.pack_into("<II", header, 44, num_fat_sectors, dir_sector)
    struct.pack_into("<IIIII", header, 56, 4096, endofchain, 0, endofchain, 0)
    for slot in range(109):
        val = slot if slot < num_fat_sectors else freesect
        struct.pack_into("<I", header, 76 + slot * 4, val)

    fat_entries = [freesect] * (num_fat_sectors * 128)
    for idx in range(num_fat_sectors):
        fat_entries[idx] = fatsect
    fat_entries[dir_sector] = endofchain
    for idx in range(stream_sectors):
        sec = data_start + idx
        fat_entries[sec] = (sec + 1) if (idx + 1 < stream_sectors) else endofchain
    fat = struct.pack(f"<{len(fat_entries)}I", *fat_entries)

    directory = bytearray(sector)

    def write_dir_entry(slot: int, name: str, obj_type: int, child: int, start: int, size: int) -> None:
        base = slot * 128
        raw_name = (name + "\x00").encode("utf-16le")
        directory[base : base + len(raw_name)] = raw_name
        struct.pack_into("<HBB", directory, base + 64, len(raw_name), obj_type, 1)
        struct.pack_into("<III", directory, base + 68, freesect, freesect, child)
        struct.pack_into("<II", directory, base + 116, start, size)

    write_dir_entry(0, "Root Entry", 5, 1, endofchain, 0)
    write_dir_entry(1, "Workbook", 2, freesect, data_start, logical_len)

    data = bytearray(stream_sectors * sector)
    data[: len(stream)] = stream
    return bytes(header) + fat + bytes(directory) + bytes(data)


def _build_xls_from_raw_sheets(sheets: list[tuple[str, int, bytes]], sst: list[str]) -> bytes:
    """Build a synthetic BIFF8 `.xls` OLE2 container from raw worksheet substreams and shared strings.

    Parameters:
      sheets: Ordered `(sheet_name, visibility_state, substream_bytes)` tuples.
      sst: Ordered ASCII shared strings referenced by `LABELSST` records.

    Returns:
      Deterministic `.xls` OLE2 bytes.

    Failure modes:
      Raises ValueError if the resulting stream exceeds minimal OLE builder capacity.
    """
    sst_body = bytearray(struct.pack("<II", len(sst), len(sst)))
    for text in sst:
        raw = text.encode("latin-1")
        sst_body.extend(struct.pack("<HB", len(raw), 0))
        sst_body.extend(raw)
    sst_rec = _biff_rec(0x00FC, bytes(sst_body))

    wb_bof = struct.pack("<HH", 0x0600, 0x0005) + b"\x00" * 12
    prefix = _biff_rec(0x0809, wb_bof) + _biff_rec(0x0042, struct.pack("<H", 1252))

    def pack_bs(offset: int, name: str, state: int) -> bytes:
        raw = name.encode("latin-1")
        return _biff_rec(0x0085, struct.pack("<IBBBB", offset, state & 0x03, 0x00, len(raw), 0) + raw)

    bs_len = sum(len(pack_bs(0, name, state)) for name, state, _ in sheets)
    eof_rec = _biff_rec(0x000A, b"")
    globals_len = len(prefix) + bs_len + len(sst_rec) + len(eof_rec)

    stream = bytearray(prefix)
    cursor = globals_len
    for name, state, blob in sheets:
        stream.extend(pack_bs(cursor, name, state))
        cursor += len(blob)
    stream.extend(sst_rec)
    stream.extend(eof_rec)
    for _, _, blob in sheets:
        stream.extend(blob)
    return _build_minimal_ole_workbook(bytes(stream))


def _xlsb_rec(rec_id: int, payload: bytes) -> bytes:
    """Pack one MS-XLSB binary record (`rec_id`, VLQ payload length, payload bytes).

    Parameters:
      rec_id: XLSB BIFF12 record identifier.
      payload: Raw payload bytes.

    Returns:
      Encoded XLSB record bytes.

    Failure modes:
      None.
    """
    out = bytearray()
    if rec_id < 0x80:
        out.append(rec_id)
    else:
        out.append((rec_id & 0x7F) | 0x80)
        out.append(rec_id >> 7)
    size = len(payload)
    while True:
        low = size & 0x7F
        size >>= 7
        if size == 0:
            out.append(low)
            break
        out.append(low | 0x80)
    out.extend(payload)
    return bytes(out)


def _xlsb_wstr(value: str) -> bytes:
    """Encode one MS-XLSB `XLWideString` (`u32` UTF-16 code-unit count + UTF-16LE bytes).

    Parameters:
      value: Unicode string value.

    Returns:
      Encoded `XLWideString` bytes.

    Failure modes:
      None.
    """
    raw = value.encode("utf-16le")
    return struct.pack("<I", len(raw) // 2) + raw


def _build_xlsb_from_raw_sheets(sheets: list[tuple[str, int, bytes]]) -> bytes:
    """Build a synthetic `.xlsb` OPC ZIP workbook from raw BIFF12 worksheet streams.

    Parameters:
      sheets: Ordered `(sheet_name, visibility_state, sheet_bytes)` tuples.

    Returns:
      Valid deterministic `.xlsb` ZIP bytes.

    Failure modes:
      None.
    """
    ns_ct = "http://schemas.openxmlformats.org/package/2006/content-types"
    ns_pkg = "http://schemas.openxmlformats.org/package/2006/relationships"
    ns_r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

    wb_recs = bytearray(_xlsb_rec(153, struct.pack("<II", 0, 0) + _xlsb_wstr("")))
    rels: list[str] = []
    overrides = [
        '<Override PartName="/xl/workbook.bin" ContentType="application/vnd.ms-excel.sheet.binary.macroEnabled.main"/>'
    ]
    sheet_parts: list[tuple[str, bytes]] = []
    for idx, (name, state, body) in enumerate(sheets, start=1):
        rid = f"rId{idx}"
        decl = struct.pack("<II", state, idx) + _xlsb_wstr(rid) + _xlsb_wstr(name)
        wb_recs.extend(_xlsb_rec(156, decl))
        rels.append(f'<Relationship Id="{rid}" Type="{ns_r}/worksheet" Target="worksheets/sheet{idx}.bin"/>')
        overrides.append(
            f'<Override PartName="/xl/worksheets/sheet{idx}.bin" ContentType="application/vnd.ms-excel.worksheet"/>'
        )
        sheet_parts.append((f"xl/worksheets/sheet{idx}.bin", body))

    ct_xml = (
        f'<Types xmlns="{ns_ct}">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Default Extension="bin" ContentType="application/octet-stream"/>'
        + "".join(overrides)
        + "</Types>"
    )
    root_rels = (
        f'<Relationships xmlns="{ns_pkg}">'
        f'<Relationship Id="rId1" Type="{ns_r}/officeDocument" Target="xl/workbook.bin"/>'
        "</Relationships>"
    )
    wb_rels = f'<Relationships xmlns="{ns_pkg}">{"".join(rels)}</Relationships>'

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", ct_xml)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/_rels/workbook.bin.rels", wb_rels)
        zf.writestr("xl/workbook.bin", bytes(wb_recs))
        for part_name, payload in sheet_parts:
            zf.writestr(part_name, payload)
    return buf.getvalue()


def _build_hidden_col_7_legacy_workbooks() -> tuple[bytes, bytes]:
    """Build synthetic XLS and XLSB workbooks with 7 leading hidden-column rows before visible `"Inventory"`.

    Parameters:
      None.

    Returns:
      Tuple `(xls_bytes, xlsb_bytes)` for `AOE-04R` verification.

    Failure modes:
      None.
    """
    # XLS: col 0 hidden via COLINFO; rows 0..6 have hidden-col-only values; row 7 has visible "Inventory" in col 1.
    colinfo = _biff_rec(0x007D, struct.pack("<HHHHHH", 0, 0, 0, 0, 0x0001, 0))
    xls_recs = [colinfo]
    for r in range(7):
        xls_recs.append(_biff_rec(0x00FD, struct.pack("<HHHI", r, 0, 0, 0)))
    xls_recs.append(_biff_rec(0x00FD, struct.pack("<HHHI", 7, 0, 0, 0)))
    xls_recs.append(_biff_rec(0x00FD, struct.pack("<HHHI", 7, 1, 0, 1)))
    xls_bytes = _build_xls_from_raw_sheets(
        [("Inventory", 0, _wrap_biff_worksheet(xls_recs))],
        ["HiddenId", "Inventory"],
    )

    # XLSB: col 0 hidden via BrtColInfo; rows 0..6 have hidden-col-only values; row 7 has visible "Inventory" in col 1.
    xlsb_recs = bytearray(_xlsb_rec(60, struct.pack("<II8sH", 0, 0, b"\x00" * 8, 1)))
    for r in range(7):
        xlsb_recs.extend(_xlsb_rec(0, struct.pack("<I", r) + b"\x00" * 13))
        xlsb_recs.extend(_xlsb_rec(6, struct.pack("<II", 0, 0) + _xlsb_wstr("HiddenId")))
    xlsb_recs.extend(_xlsb_rec(0, struct.pack("<I", 7) + b"\x00" * 13))
    xlsb_recs.extend(_xlsb_rec(6, struct.pack("<II", 0, 0) + _xlsb_wstr("HiddenId")))
    xlsb_recs.extend(_xlsb_rec(6, struct.pack("<II", 1, 0) + _xlsb_wstr("Inventory")))
    xlsb_bytes = _build_xlsb_from_raw_sheets([("Inventory", 0, bytes(xlsb_recs))])
    return xls_bytes, xlsb_bytes


def _build_later_sheet_cap_legacy_workbooks() -> tuple[bytes, bytes]:
    """Build 2-sheet synthetic XLS and XLSB workbooks where Sheet 1 succeeds and Sheet 2 exceeds 262,144 cells.

    Parameters:
      None.

    Returns:
      Tuple `(xls_bytes, xlsb_bytes)` for `AOE-07R` verification.

    Failure modes:
      None.
    """
    # XLS: Sheet 1 "Summary" valid; Sheet 2 "Archive Grid" has 1,350 hidden rows x 200 MULRK cells = 270,000 cells.
    xls_summary = _wrap_biff_worksheet([_biff_rec(0x00FD, struct.pack("<HHHI", 0, 0, 0, 0))])
    rk_one = (1 << 2) | 0x02
    mulrk_cells = struct.pack("<HI", 0, rk_one) * 200 + struct.pack("<H", 199)
    xls_bomb_recs: list[bytes] = []
    for r in range(1350):
        row_body = bytearray(16)
        struct.pack_into("<H", row_body, 0, r)
        row_body[12] = 0x20  # hidden row
        xls_bomb_recs.append(_biff_rec(0x0208, bytes(row_body)))
        xls_bomb_recs.append(_biff_rec(0x00BD, struct.pack("<HH", r, 0) + mulrk_cells))
    xls_bytes = _build_xls_from_raw_sheets(
        [("Summary", 0, xls_summary), ("Archive Grid", 0, _wrap_biff_worksheet(xls_bomb_recs))],
        ["Verified summary"],
    )

    # XLSB: Sheet 1 "Summary" valid; Sheet 2 "Archive Grid" has 27 hidden rows x 10,000 RK cells = 270,000 cells.
    xlsb_summary = _xlsb_rec(0, struct.pack("<I", 0) + b"\x00" * 13) + _xlsb_rec(
        6, struct.pack("<II", 0, 0) + _xlsb_wstr("Verified summary")
    )
    row_cells = b"".join(_xlsb_rec(2, struct.pack("<III", c, 0, rk_one)) for c in range(10000))
    xlsb_bomb = bytearray()
    for r in range(27):
        xlsb_bomb.extend(_xlsb_rec(0, struct.pack("<I7sB5s", r, b"\x00" * 7, 0x10, b"\x00" * 5)))
        xlsb_bomb.extend(row_cells)
    xlsb_bytes = _build_xlsb_from_raw_sheets(
        [("Summary", 0, xlsb_summary), ("Archive Grid", 0, bytes(xlsb_bomb))]
    )
    return xls_bytes, xlsb_bytes


def _parse_commonmark_html(md: str) -> str | None:
    """Render Markdown to CommonMark HTML via `markdown_it` when installed.

    Parameters:
      md: Raw Markdown document string to parse under the CommonMark specification.

    Returns:
      Rendered HTML string when `markdown_it` is available, or `None` if not installed.

    Failure modes:
      Returns `None` gracefully on `ImportError`; propagates unexpected parser failures.
    """
    try:
        import markdown_it  # type: ignore[import-not-found]
    except ImportError:
        return None
    return markdown_it.MarkdownIt("commonmark").render(md)


def _build_ordered_parent_docx_bytes() -> bytes:
    """Build a synthetic DOCX with an ordered parent (`1. `) and nested ordered child (`1. `).

    Parameters:
      None.

    Returns:
      Valid deterministic DOCX ZIP bytes for `AOE-16` CommonMark 3-space indentation verification.

    Failure modes:
      Raises OSError or zipfile.BadZipFile only on unexpected in-memory ZIP serialization error.
    """
    ct = (
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>'
        "</Types>"
    )
    root_rels = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )
    doc_rels = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rIdNum" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/>'
        "</Relationships>"
    )
    numbering = (
        '<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:abstractNum w:abstractNumId="1">'
        '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/></w:lvl>'
        '<w:lvl w:ilvl="1"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%2."/></w:lvl>'
        '</w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num></w:numbering>'
    )
    doc_xml = (
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
        '<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr>'
        "<w:r><w:t>Ordered parent item</w:t></w:r></w:p>"
        '<w:p><w:pPr><w:numPr><w:ilvl w:val="1"/><w:numId w:val="1"/></w:numPr></w:pPr>'
        "<w:r><w:t>Nested ordered child item</w:t></w:r></w:p>"
        "</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", ct)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("word/_rels/document.xml.rels", doc_rels)
        zf.writestr("word/numbering.xml", numbering)
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


def _build_nested_ordered_start_above_1_docx_bytes() -> bytes:
    """Build a synthetic DOCX with nested ordered lists starting at `2` and `7` (CommonMark §5.2).

    Parameters:
      None.

    Returns:
      Valid deterministic DOCX ZIP bytes containing an unordered parent (with an in-list explicit
      page break and continuation) above a nested ordered list starting at `2` (plus sibling `3`,
      grandchild bullet, and returning sibling `4`), followed by an ordered `1.` parent above a
      `<w:lvlOverride>` / `<w:startOverride w:val="7"/>` nested ordered list (`7.`, `8.`).

    Failure modes:
      Raises OSError or zipfile.BadZipFile only on unexpected in-memory ZIP serialization error.
    """
    ct = (
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>'
        "</Types>"
    )
    root_rels = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )
    doc_rels = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rIdNum" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/>'
        "</Relationships>"
    )
    numbering = (
        '<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:abstractNum w:abstractNumId="1">'
        '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="-"/></w:lvl>'
        '<w:lvl w:ilvl="1"><w:start w:val="2"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%2."/></w:lvl>'
        '<w:lvl w:ilvl="2"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="-"/></w:lvl>'
        "</w:abstractNum>"
        '<w:abstractNum w:abstractNumId="2">'
        '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/></w:lvl>'
        '<w:lvl w:ilvl="1"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%2."/></w:lvl>'
        "</w:abstractNum>"
        '<w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num>'
        '<w:num w:numId="2"><w:abstractNumId w:val="2"/>'
        '<w:lvlOverride w:ilvl="1"><w:startOverride w:val="7"/></w:lvlOverride></w:num>'
        "</w:numbering>"
    )
    doc_xml = (
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
        '<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr>'
        '<w:r><w:t>[x] Bullet parent</w:t><w:br w:type="page"/><w:t>Bullet continuation</w:t></w:r></w:p>'
        '<w:p><w:pPr><w:numPr><w:ilvl w:val="1"/><w:numId w:val="1"/></w:numPr></w:pPr>'
        "<w:r><w:t>Child two</w:t></w:r></w:p>"
        '<w:p><w:pPr><w:numPr><w:ilvl w:val="1"/><w:numId w:val="1"/></w:numPr></w:pPr>'
        "<w:r><w:t>Child three</w:t></w:r></w:p>"
        '<w:p><w:pPr><w:numPr><w:ilvl w:val="2"/><w:numId w:val="1"/></w:numPr></w:pPr>'
        "<w:r><w:t>Grandchild bullet</w:t></w:r></w:p>"
        '<w:p><w:pPr><w:numPr><w:ilvl w:val="1"/><w:numId w:val="1"/></w:numPr></w:pPr>'
        "<w:r><w:t>Child four</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>Divider paragraph</w:t></w:r></w:p>"
        '<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="2"/></w:numPr></w:pPr>'
        "<w:r><w:t>Ordered parent</w:t></w:r></w:p>"
        '<w:p><w:pPr><w:numPr><w:ilvl w:val="1"/><w:numId w:val="2"/></w:numPr></w:pPr>'
        "<w:r><w:t>Child seven</w:t></w:r></w:p>"
        '<w:p><w:pPr><w:numPr><w:ilvl w:val="1"/><w:numId w:val="2"/></w:numPr></w:pPr>'
        "<w:r><w:t>Child eight</w:t></w:r></w:p>"
        "</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", ct)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("word/_rels/document.xml.rels", doc_rels)
        zf.writestr("word/numbering.xml", numbering)
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


def _build_sparse_directory_xlsb_bytes() -> bytes:
    """Build a sparse-directory XLSB where slot 1 is corrupt, slot 2 is `Second`, slot 3 is `Third`.

    Parameters:
      None.

    Returns:
      Valid deterministic `.xlsb` ZIP bytes for `AOE-17` Markdown sheet marker verification.

    Failure modes:
      None.
    """
    ns_ct = "http://schemas.openxmlformats.org/package/2006/content-types"
    ns_pkg = "http://schemas.openxmlformats.org/package/2006/relationships"
    ns_r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

    wb_recs = bytearray(_xlsb_rec(153, struct.pack("<II", 0, 0) + _xlsb_wstr("")))
    wb_recs.extend(_xlsb_rec(156, b"\x00\x00\x00\x00"))  # corrupt BrtBundleSh slot 1
    for num, rid, name in ((2, "rId2", "Second"), (3, "rId3", "Third")):
        decl = struct.pack("<II", 0, num) + _xlsb_wstr(rid) + _xlsb_wstr(name)
        wb_recs.extend(_xlsb_rec(156, decl))

    sh2 = _xlsb_rec(0, struct.pack("<I", 0) + b"\x00" * 13) + _xlsb_rec(
        6, struct.pack("<II", 0, 0) + _xlsb_wstr("Second value")
    )
    sh3 = _xlsb_rec(0, struct.pack("<I", 0) + b"\x00" * 13) + _xlsb_rec(
        6, struct.pack("<II", 0, 0) + _xlsb_wstr("Third value")
    )

    ct_xml = (
        f'<Types xmlns="{ns_ct}">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="bin" ContentType="application/octet-stream"/>'
        '<Override PartName="/xl/workbook.bin" ContentType="application/vnd.ms-excel.sheet.binary.macroEnabled.main"/>'
        "</Types>"
    )
    root_rels = (
        f'<Relationships xmlns="{ns_pkg}">'
        f'<Relationship Id="rId1" Type="{ns_r}/officeDocument" Target="xl/workbook.bin"/>'
        "</Relationships>"
    )
    wb_rels = (
        f'<Relationships xmlns="{ns_pkg}">'
        f'<Relationship Id="rId2" Type="{ns_r}/worksheet" Target="worksheets/sheet2.bin"/>'
        f'<Relationship Id="rId3" Type="{ns_r}/worksheet" Target="worksheets/sheet3.bin"/>'
        "</Relationships>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", ct_xml)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/_rels/workbook.bin.rels", wb_rels)
        zf.writestr("xl/workbook.bin", bytes(wb_recs))
        zf.writestr("xl/worksheets/sheet2.bin", sh2)
        zf.writestr("xl/worksheets/sheet3.bin", sh3)
    return buf.getvalue()


def _build_hidden_origin_merge_legacy_workbooks() -> tuple[bytes, bytes]:
    """Build synthetic XLS and XLSB workbooks with hidden column A merged across `A1:C1` (`Quarterly total`).

    Parameters:
      None.

    Returns:
      Tuple `(xls_bytes, xlsb_bytes)` for `AOE-18` verification.

    Failure modes:
      None.
    """
    colinfo = _biff_rec(0x007D, struct.pack("<HHHHHH", 0, 0, 0, 0, 0x0001, 0))
    merged = _biff_rec(0x00E5, struct.pack("<HHHHH", 1, 0, 0, 0, 2))
    xls_recs = [
        colinfo,
        _biff_rec(0x00FD, struct.pack("<HHHI", 0, 0, 0, 0)),
        _biff_rec(0x00FD, struct.pack("<HHHI", 1, 1, 0, 1)),
        _biff_rec(0x00FD, struct.pack("<HHHI", 1, 2, 0, 2)),
        merged,
    ]
    xls_bytes = _build_xls_from_raw_sheets(
        [("Totals", 0, _wrap_biff_worksheet(xls_recs))],
        ["Quarterly total", "Q1", "Q2"],
    )

    xlsb_recs = bytearray(_xlsb_rec(60, struct.pack("<II8sH", 0, 0, b"\x00" * 8, 1)))
    xlsb_recs.extend(_xlsb_rec(0, struct.pack("<I", 0) + b"\x00" * 13))
    xlsb_recs.extend(_xlsb_rec(6, struct.pack("<II", 0, 0) + _xlsb_wstr("Quarterly total")))
    xlsb_recs.extend(_xlsb_rec(0, struct.pack("<I", 1) + b"\x00" * 13))
    xlsb_recs.extend(_xlsb_rec(6, struct.pack("<II", 1, 0) + _xlsb_wstr("Q1")))
    xlsb_recs.extend(_xlsb_rec(6, struct.pack("<II", 2, 0) + _xlsb_wstr("Q2")))
    xlsb_recs.extend(_xlsb_rec(176, struct.pack("<IIII", 0, 0, 0, 2)))
    xlsb_bytes = _build_xlsb_from_raw_sheets([("Totals", 0, bytes(xlsb_recs))])
    return xls_bytes, xlsb_bytes


def _build_vml_checkbox_xlsb_pair() -> tuple[bytes, bytes]:
    """Build paired synthetic XLSB workbooks with VML checkbox `Approved` on visible vs hidden row 0.

    Parameters:
      None.

    Returns:
      Tuple `(visible_xlsb_bytes, hidden_xlsb_bytes)` for `AOE-19` verification.

    Failure modes:
      None.
    """
    ns_ct = "http://schemas.openxmlformats.org/package/2006/content-types"
    ns_pkg = "http://schemas.openxmlformats.org/package/2006/relationships"
    ns_r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    vml_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/vmlDrawing"

    vml_xml = (
        '<xml xmlns:v="urn:schemas-microsoft-com:vml" xmlns:x="urn:schemas-microsoft-com:office:excel">'
        '<v:shape id="_x0000_s1025" type="#_x0000_t201" style="position:absolute">'
        "<v:textbox><div><font>Approved</font></div></v:textbox>"
        '<x:ClientData ObjectType="Checkbox"><x:Anchor>0, 0, 0, 0, 1, 0, 1, 0</x:Anchor>'
        "<x:Checked>1</x:Checked></x:ClientData></v:shape></xml>"
    )
    sh_rels = (
        f'<?xml version="1.0"?><Relationships xmlns="{ns_pkg}">'
        f'<Relationship Id="rId1" Type="{vml_rel}" Target="../drawings/vmlDrawing1.vml"/></Relationships>'
    )

    def pack_one(sheet_bytes: bytes) -> bytes:
        wb_recs = _xlsb_rec(153, struct.pack("<II", 0, 0) + _xlsb_wstr("")) + _xlsb_rec(
            156, struct.pack("<II", 0, 1) + _xlsb_wstr("rId1") + _xlsb_wstr("Approval")
        )
        ct_xml = (
            f'<Types xmlns="{ns_ct}">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="bin" ContentType="application/octet-stream"/>'
            '<Default Extension="vml" ContentType="application/vnd.openxmlformats-officedocument.vmlDrawing"/>'
            '<Override PartName="/xl/workbook.bin" ContentType="application/vnd.ms-excel.sheet.binary.macroEnabled.main"/>'
            '<Override PartName="/xl/worksheets/sheet1.bin" ContentType="application/vnd.ms-excel.worksheet"/>'
            "</Types>"
        )
        root_rels = (
            f'<Relationships xmlns="{ns_pkg}">'
            f'<Relationship Id="rId1" Type="{ns_r}/officeDocument" Target="xl/workbook.bin"/></Relationships>'
        )
        wb_rels = (
            f'<Relationships xmlns="{ns_pkg}">'
            f'<Relationship Id="rId1" Type="{ns_r}/worksheet" Target="worksheets/sheet1.bin"/></Relationships>'
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", ct_xml)
            zf.writestr("_rels/.rels", root_rels)
            zf.writestr("xl/_rels/workbook.bin.rels", wb_rels)
            zf.writestr("xl/workbook.bin", wb_recs)
            zf.writestr("xl/worksheets/sheet1.bin", sheet_bytes)
            zf.writestr("xl/worksheets/_rels/sheet1.bin.rels", sh_rels)
            zf.writestr("xl/drawings/vmlDrawing1.vml", vml_xml)
        return buf.getvalue()

    visible_sheet = _xlsb_rec(0, struct.pack("<I", 0) + b"\x00" * 13)
    hidden_sheet = (
        _xlsb_rec(0, struct.pack("<I7sB5s", 0, b"\x00" * 7, 0x10, b"\x00" * 5))
        + _xlsb_rec(0, struct.pack("<I", 1) + b"\x00" * 13)
        + _xlsb_rec(6, struct.pack("<II", 0, 0) + _xlsb_wstr("Item"))
    )
    return pack_one(visible_sheet), pack_one(hidden_sheet)


def _build_blank_formula_rows_xls() -> bytes:
    """Build a synthetic BIFF8 XLS with 7 leading blank-string `FORMULA` rows before numeric `123.5`.

    Parameters:
      None.

    Returns:
      Valid deterministic `.xls` OLE2 bytes for `AOE-23` verification.

    Failure modes:
      None.
    """
    recs: list[bytes] = []
    for r in range(7):
        body = bytearray(22)
        struct.pack_into("<HH", body, 0, r, 0)
        body[6] = 0x00
        body[12] = 0xFF
        body[13] = 0xFF
        recs.append(_biff_rec(0x0006, bytes(body)))
        recs.append(_biff_rec(0x0207, struct.pack("<HB", 1, 0) + b" "))
    recs.append(_biff_rec(0x0203, struct.pack("<HHHd", 7, 0, 0, 123.5)))
    return _build_xls_from_raw_sheets([("Ledger", 0, _wrap_biff_worksheet(recs))], [])


def _build_per_unit_cap_multi_sheet_xlsb() -> bytes:
    """Build a 2-sheet XLSB whose Sheet 1 hits `MAX_UNIT_CHARS` with 2 tokens and Sheet 2 holds `Verified summary`.

    Parameters:
      None.

    Returns:
      Valid deterministic `.xlsb` ZIP bytes for `AOE-20` verification.

    Failure modes:
      None.
    """
    sh1 = (
        _xlsb_rec(0, struct.pack("<I", 0) + b"\x00" * 13)
        + _xlsb_rec(6, struct.pack("<II", 0, 0) + _xlsb_wstr("A" * 32768))
        + _xlsb_rec(6, struct.pack("<II", 1, 0) + _xlsb_wstr("B" * 32770))
    )
    sh2 = _xlsb_rec(0, struct.pack("<I", 0) + b"\x00" * 13) + _xlsb_rec(
        6, struct.pack("<II", 0, 0) + _xlsb_wstr("Verified summary")
    )
    return _build_xlsb_from_raw_sheets([("Giant", 0, sh1), ("Summary", 0, sh2)])


def _build_wide_merge_xlsb_pair() -> tuple[bytes, bytes]:
    """Build paired synthetic XLSB workbooks with `A1:D1` (`Quarterly total`) + `B2 = 42` for visible vs hidden col A.

    Parameters:
      None.

    Returns:
      Tuple `(visible_origin_xlsb_bytes, hidden_origin_xlsb_bytes)` for Audit-4 Finding 3 checks.

    Failure modes:
      None.
    """
    rk_42 = (42 << 2) | 0x02

    vis_sheet = (
        _xlsb_rec(0, struct.pack("<I", 0) + b"\x00" * 13)
        + _xlsb_rec(6, struct.pack("<II", 0, 0) + _xlsb_wstr("Quarterly total"))
        + _xlsb_rec(0, struct.pack("<I", 1) + b"\x00" * 13)
        + _xlsb_rec(2, struct.pack("<III", 1, 0, rk_42))
        + _xlsb_rec(176, struct.pack("<IIII", 0, 0, 0, 3))
    )
    hid_sheet = (
        _xlsb_rec(60, struct.pack("<II8sH", 0, 0, b"\x00" * 8, 1))
        + _xlsb_rec(0, struct.pack("<I", 0) + b"\x00" * 13)
        + _xlsb_rec(6, struct.pack("<II", 0, 0) + _xlsb_wstr("Quarterly total"))
        + _xlsb_rec(0, struct.pack("<I", 1) + b"\x00" * 13)
        + _xlsb_rec(2, struct.pack("<III", 1, 0, rk_42))
        + _xlsb_rec(176, struct.pack("<IIII", 0, 0, 0, 3))
    )
    return (
        _build_xlsb_from_raw_sheets([("Totals", 0, vis_sheet)]),
        _build_xlsb_from_raw_sheets([("Totals", 0, hid_sheet)]),
    )


def _build_vml_quota_xlsb_pair() -> tuple[bytes, bytes]:
    """Build paired XLSB workbooks with 16 VML drawing parts (complete) vs 17 VML parts (typed ResourceCap).

    Parameters:
      None.

    Returns:
      Tuple `(xlsb_16_parts, xlsb_17_parts)` where `xlsb_16_parts` holds 16 visible checkboxes in a
      4x4 grid on Sheet 1 and `xlsb_17_parts` places 17 VML parts on Sheet 2 after verified Sheet 1.

    Failure modes:
      None.
    """
    ns_ct = "http://schemas.openxmlformats.org/package/2006/content-types"
    ns_pkg = "http://schemas.openxmlformats.org/package/2006/relationships"
    ns_r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    vml_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/vmlDrawing"

    def pack_with_vml(
        sheets: list[tuple[str, bytes]], vml_sheet_num: int, vml_count: int
    ) -> bytes:
        wb_recs = bytearray(_xlsb_rec(153, struct.pack("<II", 0, 0) + _xlsb_wstr("")))
        wb_rels_items: list[str] = []
        overrides = [
            '<Override PartName="/xl/workbook.bin" ContentType="application/vnd.ms-excel.sheet.binary.macroEnabled.main"/>'
        ]
        for idx, (name, _) in enumerate(sheets, start=1):
            rid = f"rId{idx}"
            wb_recs.extend(
                _xlsb_rec(156, struct.pack("<II", 0, idx) + _xlsb_wstr(rid) + _xlsb_wstr(name))
            )
            wb_rels_items.append(
                f'<Relationship Id="{rid}" Type="{ns_r}/worksheet" Target="worksheets/sheet{idx}.bin"/>'
            )
            overrides.append(
                f'<Override PartName="/xl/worksheets/sheet{idx}.bin" ContentType="application/vnd.ms-excel.worksheet"/>'
            )
        ct_xml = (
            f'<Types xmlns="{ns_ct}">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="bin" ContentType="application/octet-stream"/>'
            '<Default Extension="vml" ContentType="application/vnd.openxmlformats-officedocument.vmlDrawing"/>'
            + "".join(overrides)
            + "</Types>"
        )
        root_rels = (
            f'<Relationships xmlns="{ns_pkg}">'
            f'<Relationship Id="rId1" Type="{ns_r}/officeDocument" Target="xl/workbook.bin"/></Relationships>'
        )
        wb_rels = f'<Relationships xmlns="{ns_pkg}">{"".join(wb_rels_items)}</Relationships>'
        sh_rels_items: list[str] = []
        vml_entries: list[tuple[str, str]] = []
        for idx in range(vml_count):
            num = idx + 1
            row = idx // 4
            col = idx % 4
            sh_rels_items.append(
                f'<Relationship Id="rId{num}" Type="{vml_rel}" Target="../drawings/vmlDrawing{vml_sheet_num}_{num}.vml"/>'
            )
            vml_xml = (
                '<xml xmlns:v="urn:schemas-microsoft-com:vml" xmlns:x="urn:schemas-microsoft-com:office:excel">'
                f'<v:shape id="_x0000_s{num}" type="#_x0000_t201" style="position:absolute">'
                f"<v:textbox><div><font>Cap{num:02d}</font></div></v:textbox>"
                f'<x:ClientData ObjectType="Checkbox"><x:Anchor>{col}, 0, {row}, 0, {col}, 0, {row}, 0</x:Anchor>'
                "<x:Checked>1</x:Checked></x:ClientData></v:shape></xml>"
            )
            vml_entries.append((f"xl/drawings/vmlDrawing{vml_sheet_num}_{num}.vml", vml_xml))
        sh_rels = f'<?xml version="1.0"?><Relationships xmlns="{ns_pkg}">{"".join(sh_rels_items)}</Relationships>'

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", ct_xml)
            zf.writestr("_rels/.rels", root_rels)
            zf.writestr("xl/_rels/workbook.bin.rels", wb_rels)
            zf.writestr("xl/workbook.bin", bytes(wb_recs))
            for idx, (_, body) in enumerate(sheets, start=1):
                zf.writestr(f"xl/worksheets/sheet{idx}.bin", body)
            zf.writestr(f"xl/worksheets/_rels/sheet{vml_sheet_num}.bin.rels", sh_rels)
            for part_name, payload in vml_entries:
                zf.writestr(part_name, payload)
        return buf.getvalue()

    empty_row0 = _xlsb_rec(0, struct.pack("<I", 0) + b"\x00" * 13)
    summary_sheet = _xlsb_rec(0, struct.pack("<I", 0) + b"\x00" * 13) + _xlsb_rec(
        6, struct.pack("<II", 0, 0) + _xlsb_wstr("Verified summary")
    )
    xlsb_16 = pack_with_vml([("Controls16", empty_row0)], 1, 16)
    xlsb_17 = pack_with_vml([("Summary", summary_sheet), ("Controls17", empty_row0)], 2, 17)
    return xlsb_16, xlsb_17


def _verify_v_aoe_01(verification_root: Path) -> dict[str, object]:
    """Execute V-AOE-01 custody, license, root Cargo hash, and cargo tree stub checks."""
    checks: list[dict[str, object]] = []
    ok = True

    # 1. sync_anydoc.py --check
    p_sync = subprocess.run(
        [sys.executable, "-B", str(SYNC_SCRIPT_PATH), "--check"],
        cwd=REPO_ROOT,
        capture_output=True,
        timeout=60,
        check=False,
    )
    sync_ok = p_sync.returncode == 0
    ok &= sync_ok
    checks.append(
        {
            "name": "sync_anydoc_check",
            "pass": sync_ok,
            "returncode": p_sync.returncode,
            "stdout": p_sync.stdout.decode("utf-8", errors="replace").strip(),
            "stderr": p_sync.stderr.decode("utf-8", errors="replace").strip(),
        }
    )

    # 2. UPSTREAM.json MIT license check
    if UPSTREAM_RECEIPT_PATH.is_file():
        receipt = json.loads(UPSTREAM_RECEIPT_PATH.read_text(encoding="utf-8"))
        lic_ok = receipt.get("upstream", {}).get("license") == "MIT"
    else:
        lic_ok = False
    ok &= lic_ok
    checks.append({"name": "upstream_mit_license", "pass": lic_ok})

    # 3. Root Cargo.toml / Cargo.lock hash parity vs baseline receipt (must exist and match)
    root_hashes = {
        "Cargo.toml": sha256_file(REPO_ROOT / "Cargo.toml"),
        "Cargo.lock": sha256_file(REPO_ROOT / "Cargo.lock"),
    }
    baseline_path = verification_root / "baseline" / "baseline_receipt.json"
    baseline_present = baseline_path.is_file()
    baseline_match = False
    if baseline_present:
        try:
            baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            baseline = None
        b_hashes = baseline.get("root_cargo_hashes") if isinstance(baseline, dict) else None
        if isinstance(b_hashes, dict):
            cargo_toml = b_hashes.get("Cargo.toml")
            cargo_lock = b_hashes.get("Cargo.lock")
            if (
                isinstance(cargo_toml, str)
                and bool(cargo_toml)
                and isinstance(cargo_lock, str)
                and bool(cargo_lock)
                and cargo_toml == root_hashes["Cargo.toml"]
                and cargo_lock == root_hashes["Cargo.lock"]
            ):
                baseline_match = True
    ok &= baseline_match
    checks.append(
        {
            "name": "root_cargo_hashes_unchanged",
            "pass": baseline_match,
            "baseline_present": baseline_present,
            "hashes": root_hashes,
        }
    )

    # 4. cargo tree -p anydoc verifies local pdf-inspector-stub
    p_tree = subprocess.run(
        ["cargo", "tree", "--locked", "--manifest-path", "extensionalities/Cargo.toml", "-p", "anydoc"],
        cwd=REPO_ROOT,
        capture_output=True,
        timeout=120,
        check=False,
    )
    tree_out = p_tree.stdout.decode("utf-8", errors="replace")
    tree_ok = p_tree.returncode == 0 and "pdf-inspector-stub" in tree_out and "lopdf" not in tree_out
    ok &= tree_ok
    checks.append(
        {
            "name": "cargo_tree_anydoc_stub",
            "pass": tree_ok,
            "returncode": p_tree.returncode,
            "output_excerpt": tree_out[:2000],
        }
    )

    return {"id": "V-AOE-01", "status": "PASS" if ok else "FAIL", "checks": checks}


def _verify_v_aoe_02(binary: Path, fixtures: dict[str, dict]) -> dict[str, object]:
    """Execute V-AOE-02 scrubbed-PATH inspect/extract across every advertised suffix and parse control."""
    checks: list[dict[str, object]] = []
    ok = True
    seen_suffixes: set[str] = set()

    for fid, info in fixtures.items():
        if info["expected_readiness"].get("encrypted") == "locked":
            continue
        if info["expected_readiness"].get("admission_rejected"):
            continue
        if fid in ("fallback_missing_slide_pptx", "sheet_dense_xls", "sheet_wide_xlsb"):
            continue
        insp = run_cli_scrubbed(binary, ["inspect", str(info["path"])])
        insp_ok = insp["returncode"] == 0
        try:
            insp_json = json.loads(insp["stdout"])
            if info["expected_readiness"].get("extension_mismatch"):
                insp_ok = insp_ok and bool(insp_json.get("format", {}).get("extension_mismatch"))
            else:
                insp_ok = insp_ok and insp_json.get("format", {}).get("type") == info["format_family"]
                seen_suffixes.add(info["suffix"])
        except json.JSONDecodeError:
            insp_ok = False

        ext_ok = True
        ext_rc = None
        if not info["expected_readiness"].get("extension_mismatch"):
            ext = run_cli_scrubbed(binary, ["extract", str(info["path"]), "--format", "markdown"])
            ext_rc = ext["returncode"]
            ext_ok = ext_rc == info["expected_exit_code"]
            if info["suffix"] not in (".png",):
                ext_ok = ext_ok and len(ext["stdout"].strip()) > 0
        case_ok = insp_ok and ext_ok
        ok &= case_ok
        checks.append(
            {
                "fixture_id": fid,
                "suffix": info["suffix"],
                "inspect_rc": insp["returncode"],
                "extract_rc": ext_rc,
                "expected_extract_rc": info["expected_exit_code"],
                "pass": case_ok,
            }
        )

    # Parse inventory control on existing native.pdf fixture
    native_pdf = EXT_DIR / "fixtures" / "native.pdf"
    if native_pdf.is_file():
        p_parse = run_cli_scrubbed(binary, ["parse", str(native_pdf)])
        parse_ok = p_parse["returncode"] == 0 and "Native PDF evidence" in p_parse["stdout"]
        ok &= parse_ok
        checks.append({"name": "parse_inventory_control", "returncode": p_parse["returncode"], "pass": parse_ok})

    missing_suffixes = sorted(set(ALL_ADVERTISED_SUFFIXES) - seen_suffixes)
    if missing_suffixes:
        ok = False
    return {
        "id": "V-AOE-02",
        "status": "PASS" if ok else "FAIL",
        "missing_suffixes": missing_suffixes,
        "checks": checks,
    }


def _verify_v_aoe_03(binary: Path, fixtures: dict[str, dict]) -> dict[str, object]:
    """Execute V-AOE-03 --pages slicing, XML 1.0 markers, ordinals, deck ranges, and --no-markers.

    Parameters:
      binary: Resolved absolute path to the release `glassbox` executable.
      fixtures: Mapping of fixture IDs to verified corpus metadata dicts including `path`.

    Returns:
      Structured V-AOE-03 verification dict with `id`, `status` (`PASS` or `FAIL`), and `checks`.

    Failure modes:
      Records non-matching exit codes, XML 1.0 marker errors, invalid JSON, or missing/leaked
      substrings in `checks` and marks `status` as `FAIL`.
    """
    checks: list[dict[str, object]] = []
    ok = True

    def check_case(name: str, args: list[str], expected_rcs: list[int], must_contain: list[str], must_not: list[str], validate_xml: bool = True) -> None:
        nonlocal ok
        res = run_cli_scrubbed(binary, args)
        markers, xml_errs = parse_bodymatter_markers(res["stdout"]) if validate_xml else ([], [])
        case_ok = (
            res["returncode"] in expected_rcs
            and not xml_errs
            and all(tok in res["stdout"] for tok in must_contain)
            and all(tok not in res["stdout"] for tok in must_not)
        )
        ok &= case_ok
        checks.append(
            {
                "name": name,
                "returncode": res["returncode"],
                "marker_count": len(markers),
                "xml_errors": xml_errs,
                "pass": case_ok,
            }
        )

    check_case(
        "pptx_later_slides",
        ["extract", str(fixtures["pres_modern_pptx"]["path"]), "--pages", "2-3", "--format", "markdown"],
        [0],
        ['<slide number="2"/>', '<slide number="3"/>', "Speaker note owned by slide three."],
        ['<slide number="1"/>'],
    )
    check_case(
        "epub_full_omits_empty_spine",
        ["extract", str(fixtures["book_multi_epub"]["path"]), "--format", "markdown"],
        [2],
        [
            '<chapter number="1" href="OEBPS/chapters/ch1.xhtml"/>',
            '<chapter number="3" href="OEBPS/chapters/ch3.xhtml"/>',
            '<chapter number="4" href="OEBPS/chapters/ch4.xhtml"/>',
        ],
        ['<chapter number="2"'],
    )
    epub_full_json = run_cli_scrubbed(
        binary, ["extract", str(fixtures["book_multi_epub"]["path"]), "--format", "json"]
    )
    epub_status = None
    epub_returned: object = None
    epub_json_ok = False
    try:
        epub_payload = json.loads(epub_full_json["stdout"])
        epub_status = epub_payload.get("status")
        epub_returned = epub_payload.get("selection", {}).get("returned_indices")
        epub_json_ok = (
            epub_full_json["returncode"] == 2
            and epub_status == "partial"
            and epub_returned == [1, 3, 4]
        )
    except json.JSONDecodeError:
        epub_json_ok = False
    ok &= epub_json_ok
    checks.append(
        {
            "name": "epub_full_partial_status_and_omission",
            "returncode": epub_full_json["returncode"],
            "status": epub_status,
            "returned_indices": epub_returned,
            "pass": epub_json_ok,
        }
    )
    check_case(
        "epub_after_empty_spine",
        ["extract", str(fixtures["book_multi_epub"]["path"]), "--pages", "3-4", "--format", "markdown"],
        [0],
        [
            '<chapter number="3" href="OEBPS/chapters/ch3.xhtml"/>',
            '<chapter number="4" href="OEBPS/chapters/ch4.xhtml"/>',
            "Chapter Three Citations",
            "Chapter Four Appendix",
        ],
        ['<chapter number="1"', '<chapter number="2"'],
    )
    check_case(
        "docx_explicit_vs_soft_break",
        ["extract", str(fixtures["word_rich_docx"]["path"]), "--format", "markdown"],
        [0],
        [
            '<page-break number="1"/>',
            '<table number="1"/>',
            '<table number="2"/>',
            "- [x] Checked top-level item\n  1. Nested ordered child item",
        ],
        ['<page-break number="2"/>', "\n1. Nested ordered child item"],
    )
    docx_unit4_res = run_cli_scrubbed(
        binary,
        ["extract", str(fixtures["word_rich_docx"]["path"]), "--pages", "4-4", "--format", "json"],
    )
    docx_unit4_ok = False
    docx_unit4_available: object = None
    docx_unit4_text: object = None
    try:
        u4_payload = json.loads(docx_unit4_res["stdout"])
        docx_unit4_available = u4_payload.get("selection", {}).get("available", {}).get("value")
        u4_units = u4_payload.get("content", {}).get("units", [])
        if len(u4_units) == 1:
            docx_unit4_text = u4_units[0].get("text")
        docx_unit4_ok = (
            docx_unit4_res["returncode"] == 0
            and docx_unit4_available == 14
            and u4_payload.get("selection", {}).get("returned_indices") == [4]
            and len(u4_units) == 1
            and u4_units[0].get("unit_index") == 4
            and docx_unit4_text == "Nested ordered child item"
            and docx_unit4_text != "Quoted compliance statement."
        )
    except json.JSONDecodeError:
        docx_unit4_ok = False
    ok &= docx_unit4_ok
    checks.append(
        {
            "name": "docx_list_unit_4_ordinal",
            "returncode": docx_unit4_res["returncode"],
            "available": docx_unit4_available,
            "unit_text": docx_unit4_text,
            "pass": docx_unit4_ok,
        }
    )
    with tempfile.TemporaryDirectory(prefix="gb-aoe03r-") as td:
        td_path = Path(td)
        in_list_path = td_path / "in_list_break.docx"
        in_list_path.write_bytes(_build_in_list_break_docx_bytes())

        res_in_list = run_cli_scrubbed(binary, ["extract", str(in_list_path), "--format", "markdown"])
        res_in_list_nomark = run_cli_scrubbed(
            binary, ["extract", str(in_list_path), "--format", "markdown", "--no-markers"]
        )
        in_list_markers, in_list_xml_errs = parse_bodymatter_markers(res_in_list["stdout"])
        in_list_marker_lines = [
            ln for ln in res_in_list["stdout"].splitlines() if "<!-- bodymatter:v1" in ln
        ]
        in_list_regex_ok = (
            len(in_list_marker_lines) == 2
            and all(MARKER_LINE_RE.match(ln) is not None for ln in in_list_marker_lines)
            and [m["attrib"].get("number") for m in in_list_markers] == ["1", "2"]
        )
        cm_with = _parse_commonmark_html(res_in_list["stdout"])
        cm_without = _parse_commonmark_html(res_in_list_nomark["stdout"])
        cm_with_ok = True
        cm_without_ok = True
        if cm_with is not None:
            compact_with = re.sub(r"\s*\n\s*", "", cm_with)
            cm_with_ok = (
                '<ul><li><p>[x] Checked top-level item</p><!-- bodymatter:v1 <page-break number="1"/> -->'
                "<p>Continuation of checked item</p><ol><li>Nested ordered child item</li></ol></li></ul>"
                in compact_with
                and "<p>Post-list paragraph</p>" in compact_with
                and "<pre" not in cm_with
                and "<code" not in cm_with
            )
        if cm_without is not None:
            compact_without = re.sub(r"\s*\n\s*", "", cm_without)
            cm_without_ok = (
                "<ul><li><p>[x] Checked top-level item</p><p>Continuation of checked item</p>"
                "<ol><li>Nested ordered child item</li></ol></li></ul>"
                in compact_without
                and "<p>Post-list paragraph</p>" in compact_without
                and "<pre" not in cm_without
                and "<code" not in cm_without
            )
        in_list_ok = (
            res_in_list["returncode"] == 0
            and res_in_list_nomark["returncode"] == 0
            and not in_list_xml_errs
            and in_list_regex_ok
            and "- [x] Checked top-level item" in res_in_list["stdout"]
            and '  <!-- bodymatter:v1 <page-break number="1"/> -->' in res_in_list["stdout"]
            and '\n<!-- bodymatter:v1 <page-break number="1"/> -->' not in res_in_list["stdout"]
            and '\n<!-- bodymatter:v1 <page-break number="2"/> -->' in res_in_list["stdout"]
            and "  Continuation of checked item" in res_in_list["stdout"]
            and "  1. Nested ordered child item" in res_in_list["stdout"]
            and "- Continuation" not in res_in_list["stdout"]
            and "\n1. Nested ordered child item" not in res_in_list["stdout"]
            and "<!-- bodymatter:v1 " not in res_in_list_nomark["stdout"]
            and "  Continuation of checked item" in res_in_list_nomark["stdout"]
            and "  1. Nested ordered child item" in res_in_list_nomark["stdout"]
            and "- Continuation" not in res_in_list_nomark["stdout"]
            and "\n1. Nested ordered child item" not in res_in_list_nomark["stdout"]
            and cm_with_ok
            and cm_without_ok
        )
        ok &= in_list_ok
        checks.append(
            {
                "name": "docx_in_list_explicit_page_break",
                "returncode": res_in_list["returncode"],
                "no_markers_rc": res_in_list_nomark["returncode"],
                "marker_count": len(in_list_markers),
                "marker_regex_ok": in_list_regex_ok,
                "xml_errors": in_list_xml_errs,
                "commonmark_checked": cm_with is not None,
                "commonmark_with_ok": cm_with_ok,
                "commonmark_without_ok": cm_without_ok,
                "pass": in_list_ok,
            }
        )

        # Audit-4 Finding 2: Footnote on checked list parent preserves nested ordered child at depth 2
        # and emits `[^fn1]:` after the list closes in CommonMark HTML.
        fn_list_path = td_path / "list_parent_footnote.docx"
        fn_list_path.write_bytes(_build_list_parent_footnote_docx_bytes())
        res_fn_list = run_cli_scrubbed(binary, ["extract", str(fn_list_path), "--format", "markdown"])
        res_fn_list_nomark = run_cli_scrubbed(
            binary, ["extract", str(fn_list_path), "--format", "markdown", "--no-markers"]
        )
        _, fn_xml_errs = parse_bodymatter_markers(res_fn_list["stdout"])
        fn_md = res_fn_list["stdout"]
        cm_fn = _parse_commonmark_html(fn_md)
        cm_fn_ok = True
        if cm_fn is not None:
            compact_fn = re.sub(r"\s*\n\s*", "", cm_fn)
            ul_end = compact_fn.find("</ul>")
            fn_def_pos = compact_fn.find("[^fn1]: Footnote on checked parent.")
            cm_fn_ok = (
                "<ul><li>[x] Checked top-level item[^fn1]<ol><li>Nested ordered child item</li></ol></li></ul>"
                in compact_fn
                and ul_end != -1
                and fn_def_pos > ul_end
                and "<pre" not in cm_fn
                and "<code" not in cm_fn
            )
        idx_child = fn_md.find("  1. Nested ordered child item")
        idx_fn_def = fn_md.find("[^fn1]: Footnote on checked parent.")
        idx_trailing = fn_md.find("Trailing paragraph.")
        fn_list_ok = (
            res_fn_list["returncode"] == 0
            and res_fn_list_nomark["returncode"] == 0
            and not fn_xml_errs
            and "- [x] Checked top-level item[^fn1]" in fn_md
            and idx_child != -1
            and idx_fn_def > idx_child
            and idx_trailing > idx_fn_def
            and "\n1. Nested ordered child item" not in fn_md
            and cm_fn_ok
        )
        ok &= fn_list_ok
        checks.append(
            {
                "name": "docx_list_parent_footnote_commonmark",
                "returncode": res_fn_list["returncode"],
                "no_markers_rc": res_fn_list_nomark["returncode"],
                "xml_errors": fn_xml_errs,
                "commonmark_checked": cm_fn is not None,
                "commonmark_ok": cm_fn_ok,
                "pass": fn_list_ok,
            }
        )

        # Wave 3 AOE-16: Ordered parent (`1. `) + nested ordered child (`   1. `) CommonMark DOM check
        ordered_path = td_path / "ordered_parent.docx"
        ordered_path.write_bytes(_build_ordered_parent_docx_bytes())
        res_ord = run_cli_scrubbed(binary, ["extract", str(ordered_path), "--format", "markdown"])
        res_ord_nomark = run_cli_scrubbed(
            binary, ["extract", str(ordered_path), "--format", "markdown", "--no-markers"]
        )
        cm_ord = _parse_commonmark_html(res_ord["stdout"])
        cm_ord_nomark = _parse_commonmark_html(res_ord_nomark["stdout"])
        cm_ord_ok = True
        if cm_ord is not None:
            cm_ord_ok = (
                "<ol><li>Ordered parent item<ol><li>Nested ordered child item</li></ol></li></ol>"
                in re.sub(r"\s*\n\s*", "", cm_ord)
                and "<pre" not in cm_ord
                and "<code" not in cm_ord
            )
        if cm_ord_nomark is not None:
            cm_ord_ok = cm_ord_ok and (
                "<ol><li>Ordered parent item<ol><li>Nested ordered child item</li></ol></li></ol>"
                in re.sub(r"\s*\n\s*", "", cm_ord_nomark)
                and "<pre" not in cm_ord_nomark
                and "<code" not in cm_ord_nomark
            )
        ordered_ok = (
            res_ord["returncode"] == 0
            and res_ord_nomark["returncode"] == 0
            and "1. Ordered parent item\n   1. Nested ordered child item" in res_ord["stdout"]
            and "1. Ordered parent item\n   1. Nested ordered child item" in res_ord_nomark["stdout"]
            and "\n  1. Nested ordered child item" not in res_ord["stdout"]
            and "\n  1. Nested ordered child item" not in res_ord_nomark["stdout"]
            and cm_ord_ok
        )
        ok &= ordered_ok
        checks.append(
            {
                "name": "docx_ordered_parent_3space_commonmark",
                "returncode": res_ord["returncode"],
                "no_markers_rc": res_ord_nomark["returncode"],
                "commonmark_checked": cm_ord is not None,
                "commonmark_ok": cm_ord_ok,
                "pass": ordered_ok,
            }
        )

        # CommonMark §5.2: Nested ordered lists starting above 1 (`start="2"` and `start="7"`)
        # render nested `<ol start="2">` and `<ol start="7">` under parent `<li>` for both
        # default markers and `--no-markers`.
        start_gt1_path = td_path / "nested_ordered_start_gt1.docx"
        start_gt1_path.write_bytes(_build_nested_ordered_start_above_1_docx_bytes())
        res_gt1 = run_cli_scrubbed(binary, ["extract", str(start_gt1_path), "--format", "markdown"])
        res_gt1_nomark = run_cli_scrubbed(
            binary, ["extract", str(start_gt1_path), "--format", "markdown", "--no-markers"]
        )
        gt1_markers, gt1_xml_errs = parse_bodymatter_markers(res_gt1["stdout"])
        cm_gt1 = _parse_commonmark_html(res_gt1["stdout"])
        cm_gt1_nomark = _parse_commonmark_html(res_gt1_nomark["stdout"])
        cm_gt1_ok = True
        if cm_gt1 is not None:
            compact_gt1 = re.sub(r"\s*\n\s*", "", cm_gt1)
            cm_gt1_ok = (
                '<ul><li><p>[x] Bullet parent</p><!-- bodymatter:v1 <page-break number="1"/> -->'
                '<p>Bullet continuation</p><ol start="2"><li>Child two</li>'
                "<li>Child three<ul><li>Grandchild bullet</li></ul></li>"
                "<li>Child four</li></ol></li></ul>"
                in compact_gt1
                and '<ol><li><p>Ordered parent</p><ol start="7"><li>Child seven</li>'
                "<li>Child eight</li></ol></li></ol>"
                in compact_gt1
                and "<pre" not in cm_gt1
                and "<code" not in cm_gt1
            )
        if cm_gt1_nomark is not None:
            compact_gt1_nomark = re.sub(r"\s*\n\s*", "", cm_gt1_nomark)
            cm_gt1_ok = cm_gt1_ok and (
                '<ul><li><p>[x] Bullet parent</p><p>Bullet continuation</p>'
                '<ol start="2"><li>Child two</li>'
                "<li>Child three<ul><li>Grandchild bullet</li></ul></li>"
                "<li>Child four</li></ol></li></ul>"
                in compact_gt1_nomark
                and '<ol><li><p>Ordered parent</p><ol start="7"><li>Child seven</li>'
                "<li>Child eight</li></ol></li></ol>"
                in compact_gt1_nomark
                and "<pre" not in cm_gt1_nomark
                and "<code" not in cm_gt1_nomark
            )
        gt1_ok = (
            res_gt1["returncode"] == 0
            and res_gt1_nomark["returncode"] == 0
            and not gt1_xml_errs
            and [m["attrib"].get("number") for m in gt1_markers] == ["1"]
            and "  Bullet continuation\n\n  2. Child two\n  3. Child three\n     - Grandchild bullet\n  4. Child four"
            in res_gt1["stdout"]
            and "1. Ordered parent\n\n   7. Child seven\n   8. Child eight" in res_gt1["stdout"]
            and "  Bullet continuation\n\n  2. Child two\n  3. Child three\n     - Grandchild bullet\n  4. Child four"
            in res_gt1_nomark["stdout"]
            and "1. Ordered parent\n\n   7. Child seven\n   8. Child eight" in res_gt1_nomark["stdout"]
            and "<!-- bodymatter:v1 " not in res_gt1_nomark["stdout"]
            and cm_gt1_ok
        )
        ok &= gt1_ok
        checks.append(
            {
                "name": "docx_nested_ordered_start_above_1_commonmark",
                "returncode": res_gt1["returncode"],
                "no_markers_rc": res_gt1_nomark["returncode"],
                "marker_count": len(gt1_markers),
                "xml_errors": gt1_xml_errs,
                "commonmark_checked": cm_gt1 is not None,
                "commonmark_ok": cm_gt1_ok,
                "pass": gt1_ok,
            }
        )

        # Wave 3 AOE-17: Sparse-directory XLSB `--pages 2-2` uses authoritative unit.label ("Second", not "Third")
        sparse_xlsb_path = td_path / "sparse_directory.xlsb"
        sparse_xlsb_path.write_bytes(_build_sparse_directory_xlsb_bytes())
        sp_json_res = run_cli_scrubbed(
            binary, ["extract", str(sparse_xlsb_path), "--pages", "2-2", "--format", "json"]
        )
        sp_md_res = run_cli_scrubbed(
            binary, ["extract", str(sparse_xlsb_path), "--pages", "2-2", "--format", "markdown"]
        )
        sp_markers, sp_xml_errs = parse_bodymatter_markers(sp_md_res["stdout"])
        sparse_ok = False
        try:
            sp_rep = json.loads(sp_json_res["stdout"])
            sp_units = sp_rep.get("content", {}).get("units", [])
            sp_meta_names = sp_rep.get("metadata", {}).get("structure", {}).get("names", {}).get("sheets", [])
            sparse_ok = (
                sp_json_res["returncode"] in (0, 2)
                and sp_md_res["returncode"] in (0, 2)
                and not sp_xml_errs
                and sp_meta_names == ["Second", "Third"]
                and len(sp_units) == 1
                and sp_units[0].get("unit_index") == 2
                and sp_units[0].get("label") == "Second"
                and '<!-- bodymatter:v1 <sheet number="2" name="Second"/> -->' in sp_md_res["stdout"]
                and 'name="Third"' not in sp_md_res["stdout"]
            )
        except (json.JSONDecodeError, IndexError, TypeError):
            sparse_ok = False
        ok &= sparse_ok
        checks.append(
            {
                "name": "xlsb_sparse_directory_markdown_marker_name",
                "json_rc": sp_json_res["returncode"],
                "md_rc": sp_md_res["returncode"],
                "marker_count": len(sp_markers),
                "xml_errors": sp_xml_errs,
                "pass": sparse_ok,
            }
        )
    check_case(
        "docx_no_markers",
        ["extract", str(fixtures["word_rich_docx"]["path"]), "--format", "markdown", "--no-markers"],
        [0],
        ["Rich Office Extraction Title"],
        ["<!-- bodymatter:v1 "],
        validate_xml=False,
    )
    check_case(
        "ppt_first_n_saturates",
        ["extract", str(fixtures["pres_legacy_ppt"]["path"]), "--pages", "3", "--format", "markdown"],
        [0],
        ["Legacy Deck Slide One"],
        ["<slide number="],
    )
    check_case(
        "ppt_explicit_range_beyond_one_rejected",
        ["extract", str(fixtures["pres_legacy_ppt"]["path"]), "--pages", "2-3", "--format", "json"],
        [1, 2],
        [],
        [],
        validate_xml=False,
    )
    return {"id": "V-AOE-03", "status": "PASS" if ok else "FAIL", "checks": checks}


def _verify_v_aoe_04(binary: Path, fixtures: dict[str, dict], work_dir: Path) -> dict[str, object]:
    """Execute V-AOE-04 JSON/text/Markdown parity, anti-forgery escaping, and --output-dir byte parity.

    Parameters:
      binary: Resolved absolute path to the release `glassbox` executable.
      fixtures: Mapping of fixture IDs to verified corpus metadata dicts including `path`.
      work_dir: Writable verification directory for temporary `--output-dir` artifacts.

    Returns:
      Structured V-AOE-04 verification dict with `id`, `status` (`PASS` or `FAIL`), and `checks`.

    Failure modes:
      Records unexpected exit codes, JSON schema mismatches, unescaped hostile literals,
      XML marker errors, or saved-file parity failures and marks `status` as `FAIL`.
    """
    checks: list[dict[str, object]] = []
    ok = True

    rich_path = str(fixtures["word_rich_docx"]["path"])
    r_json = run_cli_scrubbed(binary, ["extract", rich_path, "--format", "json"])
    r_text = run_cli_scrubbed(binary, ["extract", rich_path, "--format", "text"])
    r_md = run_cli_scrubbed(binary, ["extract", rich_path, "--format", "markdown"])

    save_dir = work_dir / "v_aoe_04_saved"
    if save_dir.exists():
        shutil.rmtree(save_dir)
    _ensure_private_dir(save_dir)
    r_save = run_cli_scrubbed(
        binary, ["extract", rich_path, "--format", "markdown", "--output-dir", str(save_dir)]
    )
    saved_mds = sorted(save_dir.glob("*.md"))
    saved_text = saved_mds[0].read_text(encoding="utf-8") if saved_mds else ""

    markers, xml_errs = parse_bodymatter_markers(r_md["stdout"])
    json_ok = False
    try:
        parsed = json.loads(r_json["stdout"])
        json_ok = parsed.get("schema_version") == 3 and parsed.get("kind") == "extract"
    except json.JSONDecodeError:
        json_ok = False

    antiforgery_ok = (
        "&lt;!-- bodymatter:v1" in r_md["stdout"]
        and "<script>" not in r_md["stdout"]
        and "&lt;script" in r_md["stdout"]
        and '<!-- bodymatter:v1 <page number="99" origin="native"/> -->' not in r_md["stdout"]
        and not xml_errs
    )
    nested_list_ok = (
        "- [x] Checked top-level item\n  1. Nested ordered child item" in r_md["stdout"]
        and "\n1. Nested ordered child item" not in r_md["stdout"]
    )
    parity_ok = r_save["returncode"] == 0 and bool(saved_mds) and (r_md["stdout"] in saved_text or saved_text.endswith(r_md["stdout"]))
    rich_docx_ok = (
        r_json["returncode"] == 0
        and r_text["returncode"] == 0
        and r_md["returncode"] == 0
        and json_ok
        and antiforgery_ok
        and nested_list_ok
        and parity_ok
    )
    ok &= rich_docx_ok
    checks.append(
        {
            "name": "rich_docx_json_text_md_saved_parity",
            "json_ok": json_ok,
            "antiforgery_ok": antiforgery_ok,
            "nested_list_ok": nested_list_ok,
            "saved_md_count": len(saved_mds),
            "parity_ok": parity_ok,
            "marker_count": len(markers),
            "xml_errors": xml_errs,
            "pass": rich_docx_ok,
        }
    )

    # Wave 2 AOE-04R & AOE-07R legacy workbook regressions in private temp scratch:
    with tempfile.TemporaryDirectory(prefix="gb-v-aoe-04-legacy-", dir=str(work_dir)) as td:
        td_path = Path(td)
        hid_xls_bytes, hid_xlsb_bytes = _build_hidden_col_7_legacy_workbooks()
        for label, fname, payload_bytes in (
            ("xls_hidden_col_7_inventory", "hidden_col_7.xls", hid_xls_bytes),
            ("xlsb_hidden_col_7_inventory", "hidden_col_7.xlsb", hid_xlsb_bytes),
        ):
            fpath = td_path / fname
            fpath.write_bytes(payload_bytes)
            res = run_cli_scrubbed(binary, ["extract", str(fpath), "--format", "json"])
            case_ok = False
            try:
                rep = json.loads(res["stdout"])
                units = rep.get("content", {}).get("units", [])
                case_ok = (
                    res["returncode"] == 0
                    and rep.get("status") == "complete"
                    and rep.get("completeness") == "exact"
                    and len(units) == 1
                    and units[0].get("label") == "Inventory"
                    and units[0].get("rows", [{}])[0].get("values") == ["Inventory"]
                )
            except (json.JSONDecodeError, IndexError, TypeError):
                case_ok = False
            ok &= case_ok
            checks.append({"name": label, "returncode": res["returncode"], "pass": case_ok})

        cap_xls_bytes, cap_xlsb_bytes = _build_later_sheet_cap_legacy_workbooks()
        for label, fname, payload_bytes in (
            ("xls_later_sheet_cap_preserves_summary", "later_cap.xls", cap_xls_bytes),
            ("xlsb_later_sheet_cap_preserves_summary", "later_cap.xlsb", cap_xlsb_bytes),
        ):
            fpath = td_path / fname
            fpath.write_bytes(payload_bytes)
            res_p1 = run_cli_scrubbed(binary, ["extract", str(fpath), "--pages", "1-1", "--format", "json"])
            res_all_json = run_cli_scrubbed(binary, ["extract", str(fpath), "--format", "json"])
            res_all_text = run_cli_scrubbed(binary, ["extract", str(fpath), "--format", "text"])
            res_all_md = run_cli_scrubbed(binary, ["extract", str(fpath), "--format", "markdown"])
            case_ok = False
            try:
                p1 = json.loads(res_p1["stdout"])
                all_j = json.loads(res_all_json["stdout"])
                all_units = all_j.get("content", {}).get("units", [])
                all_diags = all_j.get("diagnostics", [])
                has_cap_diag = any(d.get("code") == "legacy_workbook_cell_cap" for d in all_diags)
                case_ok = (
                    res_p1["returncode"] == 0
                    and p1.get("status") == "complete"
                    and p1.get("content", {}).get("units", [{}])[0].get("label") == "Summary"
                    and res_all_json["returncode"] == 2
                    and all_j.get("status") == "partial"
                    and all_j.get("selection", {}).get("omitted") == "safety_limit"
                    and len(all_units) == 1
                    and all_units[0].get("label") == "Summary"
                    and all_units[0].get("rows", [{}])[0].get("values") == ["Verified summary"]
                    and has_cap_diag
                    and res_all_text["returncode"] == 2
                    and "Verified summary" in res_all_text["stdout"]
                    and res_all_md["returncode"] == 2
                    and '<!-- bodymatter:v1 <sheet number="1" name="Summary"/> -->' in res_all_md["stdout"]
                    and "Verified summary" in res_all_md["stdout"]
                )
            except (json.JSONDecodeError, IndexError, TypeError):
                case_ok = False
            ok &= case_ok
            checks.append(
                {
                    "name": label,
                    "page1_rc": res_p1["returncode"],
                    "all_json_rc": res_all_json["returncode"],
                    "all_text_rc": res_all_text["returncode"],
                    "all_md_rc": res_all_md["returncode"],
                    "pass": case_ok,
                }
            )

        # Wave 3 AOE-18: Hidden-origin merged heading ("Quarterly total") preserved in XLS and XLSB
        merge_xls_bytes, merge_xlsb_bytes = _build_hidden_origin_merge_legacy_workbooks()
        for label, fname, payload_bytes in (
            ("xls_hidden_origin_merge_heading", "hidden_origin_merge.xls", merge_xls_bytes),
            ("xlsb_hidden_origin_merge_heading", "hidden_origin_merge.xlsb", merge_xlsb_bytes),
        ):
            fpath = td_path / fname
            fpath.write_bytes(payload_bytes)
            r_j = run_cli_scrubbed(binary, ["extract", str(fpath), "--format", "json"])
            r_m = run_cli_scrubbed(binary, ["extract", str(fpath), "--format", "markdown"])
            r_t = run_cli_scrubbed(binary, ["extract", str(fpath), "--format", "text"])
            case_ok = (
                r_j["returncode"] == 0
                and r_m["returncode"] == 0
                and r_t["returncode"] == 0
                and "Quarterly total" in r_j["stdout"]
                and "Quarterly total" in r_m["stdout"]
                and "Quarterly total" in r_t["stdout"]
            )
            ok &= case_ok
            checks.append(
                {
                    "name": label,
                    "json_rc": r_j["returncode"],
                    "md_rc": r_m["returncode"],
                    "text_rc": r_t["returncode"],
                    "pass": case_ok,
                }
            )

        # Wave 3 AOE-19: XLSB VML checkbox visibility (visible retains Approved, hidden omits Approved)
        vis_box_bytes, hid_box_bytes = _build_vml_checkbox_xlsb_pair()
        vis_box_path = td_path / "visible_checkbox.xlsb"
        hid_box_path = td_path / "hidden_checkbox.xlsb"
        vis_box_path.write_bytes(vis_box_bytes)
        hid_box_path.write_bytes(hid_box_bytes)
        v_j = run_cli_scrubbed(binary, ["extract", str(vis_box_path), "--format", "json"])
        v_m = run_cli_scrubbed(binary, ["extract", str(vis_box_path), "--format", "markdown"])
        h_j = run_cli_scrubbed(binary, ["extract", str(hid_box_path), "--format", "json"])
        h_m = run_cli_scrubbed(binary, ["extract", str(hid_box_path), "--format", "markdown"])
        h_t = run_cli_scrubbed(binary, ["extract", str(hid_box_path), "--format", "text"])
        box_ok = (
            v_j["returncode"] == 0
            and v_m["returncode"] == 0
            and "Approved" in v_j["stdout"]
            and "Approved" in v_m["stdout"]
            and h_j["returncode"] == 0
            and h_m["returncode"] == 0
            and h_t["returncode"] == 0
            and "Item" in h_j["stdout"]
            and "Approved" not in h_j["stdout"]
            and "Approved" not in h_m["stdout"]
            and "Approved" not in h_t["stdout"]
        )
        ok &= box_ok
        checks.append(
            {
                "name": "xlsb_hidden_row_vml_checkbox_visibility",
                "visible_rc": v_j["returncode"],
                "hidden_rc": h_j["returncode"],
                "pass": box_ok,
            }
        )

        # Wave 3 AOE-23: 7 leading blank-formula rows in XLS still retain row 8 numeric 123.5
        blank_f_path = td_path / "blank_formulas.xls"
        blank_f_path.write_bytes(_build_blank_formula_rows_xls())
        bf_res = run_cli_scrubbed(binary, ["extract", str(blank_f_path), "--format", "json"])
        bf_ok = False
        try:
            bf_rep = json.loads(bf_res["stdout"])
            bf_units = bf_rep.get("content", {}).get("units", [])
            bf_ok = (
                bf_res["returncode"] == 0
                and bf_rep.get("status") == "complete"
                and len(bf_units) == 1
                and bf_units[0].get("rows", [{}])[0].get("values") == ["123.5"]
            )
        except (json.JSONDecodeError, IndexError, TypeError):
            bf_ok = False
        ok &= bf_ok
        checks.append(
            {
                "name": "xls_blank_cached_formula_rows_retain_123_5",
                "returncode": bf_res["returncode"],
                "pass": bf_ok,
            }
        )

        # Wave 3 AOE-20: 2-sheet XLSB per-unit char cap on Sheet 1 preserves Sheet 2 under --max-tokens 100
        per_unit_path = td_path / "per_unit_cap_multi_sheet.xlsb"
        per_unit_path.write_bytes(_build_per_unit_cap_multi_sheet_xlsb())
        pu_res = run_cli_scrubbed(
            binary, ["extract", str(per_unit_path), "--max-tokens", "100", "--format", "json"]
        )
        pu_ok = False
        try:
            pu_rep = json.loads(pu_res["stdout"])
            pu_units = pu_rep.get("content", {}).get("units", [])
            pu_diags = pu_rep.get("diagnostics", [])
            pu_ok = (
                pu_res["returncode"] == 2
                and len(pu_units) == 2
                and pu_units[0].get("label") == "Giant"
                and pu_units[1].get("label") == "Summary"
                and pu_units[1].get("rows", [{}])[0].get("values") == ["Verified summary"]
                and not any(d.get("code") == "sheet_budget_exhausted_omitted" for d in pu_diags)
            )
        except (json.JSONDecodeError, IndexError, TypeError):
            pu_ok = False
        ok &= pu_ok
        checks.append(
            {
                "name": "xlsb_per_unit_char_cap_preserves_summary_sheet",
                "returncode": pu_res["returncode"],
                "pass": pu_ok,
            }
        )

        # Audit-4 Finding 3: XLSB wide merge extent (A1:D1 "Quarterly total" + B2=42 -> 4 cols visible, 3 cols hidden A)
        wm_vis_bytes, wm_hid_bytes = _build_wide_merge_xlsb_pair()
        wm_vis_path = td_path / "wide_merge_visible.xlsb"
        wm_hid_path = td_path / "wide_merge_hidden.xlsb"
        wm_vis_path.write_bytes(wm_vis_bytes)
        wm_hid_path.write_bytes(wm_hid_bytes)
        wm_vis_res = run_cli_scrubbed(binary, ["extract", str(wm_vis_path), "--format", "json"])
        wm_hid_res = run_cli_scrubbed(binary, ["extract", str(wm_hid_path), "--format", "json"])
        wm_ok = False
        try:
            wm_vis_rep = json.loads(wm_vis_res["stdout"])
            wm_hid_rep = json.loads(wm_hid_res["stdout"])
            vis_rows = [
                r.get("values") for r in wm_vis_rep.get("content", {}).get("units", [{}])[0].get("rows", [])
            ]
            hid_rows = [
                r.get("values") for r in wm_hid_rep.get("content", {}).get("units", [{}])[0].get("rows", [])
            ]
            wm_ok = (
                wm_vis_res["returncode"] == 0
                and wm_hid_res["returncode"] == 0
                and wm_vis_rep.get("status") == "complete"
                and wm_hid_rep.get("status") == "complete"
                and vis_rows == [["Quarterly total", "", "", ""], ["", "42", "", ""]]
                and hid_rows == [["Quarterly total", "", ""], ["42", "", ""]]
            )
        except (json.JSONDecodeError, IndexError, TypeError):
            wm_ok = False
        ok &= wm_ok
        checks.append(
            {
                "name": "xlsb_wide_merge_extent_visible_and_hidden_origin",
                "visible_rc": wm_vis_res["returncode"],
                "hidden_rc": wm_hid_res["returncode"],
                "pass": wm_ok,
            }
        )

        # Audit-4 Finding 4: XLSB 16-part VML quota succeeds (exit 0, 16 captions); 17 parts -> exit 2 + legacy_workbook_vml_cap
        vml16_bytes, vml17_bytes = _build_vml_quota_xlsb_pair()
        vml16_path = td_path / "vml_quota_16.xlsb"
        vml17_path = td_path / "vml_quota_17.xlsb"
        vml16_path.write_bytes(vml16_bytes)
        vml17_path.write_bytes(vml17_bytes)
        vml16_res = run_cli_scrubbed(binary, ["extract", str(vml16_path), "--format", "json"])
        vml17_res = run_cli_scrubbed(binary, ["extract", str(vml17_path), "--format", "json"])
        vml_quota_ok = False
        try:
            vml16_rep = json.loads(vml16_res["stdout"])
            vml17_rep = json.loads(vml17_res["stdout"])
            vml16_text = json.dumps(vml16_rep)
            all_16_caps = all(f"Cap{num:02d}" in vml16_text for num in range(1, 17))
            vml17_units = vml17_rep.get("content", {}).get("units", [])
            vml17_diags = vml17_rep.get("diagnostics", [])
            has_vml_cap = any(d.get("code") == "legacy_workbook_vml_cap" for d in vml17_diags)
            vml_quota_ok = (
                vml16_res["returncode"] == 0
                and vml16_rep.get("status") == "complete"
                and all_16_caps
                and vml17_res["returncode"] == 2
                and vml17_rep.get("status") == "partial"
                and len(vml17_units) == 1
                and vml17_units[0].get("label") == "Summary"
                and vml17_units[0].get("rows", [{}])[0].get("values") == ["Verified summary"]
                and has_vml_cap
            )
        except (json.JSONDecodeError, IndexError, TypeError):
            vml_quota_ok = False
        ok &= vml_quota_ok
        checks.append(
            {
                "name": "xlsb_vml_part_quota_16_complete_17_partial_cap",
                "vml16_rc": vml16_res["returncode"],
                "vml17_rc": vml17_res["returncode"],
                "pass": vml_quota_ok,
            }
        )
    return {"id": "V-AOE-04", "status": "PASS" if ok else "FAIL", "checks": checks}


def _verify_v_aoe_05(binary: Path, fixtures: dict[str, dict]) -> dict[str, object]:
    """Execute V-AOE-05 native and mixed OCR PDF rich Markdown + spatial text checks."""
    checks: list[dict[str, object]] = []
    ok = True

    r_native_md = run_cli_scrubbed(binary, ["extract", str(fixtures["pdf_native_rich"]["path"]), "--format", "markdown"])
    r_native_txt = run_cli_scrubbed(binary, ["extract", str(fixtures["pdf_native_rich"]["path"]), "--format", "text"])
    r_mixed_md = run_cli_scrubbed(binary, ["extract", str(fixtures["pdf_mixed_ocr"]["path"]), "--format", "markdown"])

    _, errs_native = parse_bodymatter_markers(r_native_md["stdout"])
    _, errs_mixed = parse_bodymatter_markers(r_mixed_md["stdout"])

    native_ok = (
        r_native_md["returncode"] == 0
        and r_native_txt["returncode"] == 0
        and not errs_native
        and 'label="i"' in r_native_md["stdout"]
        and 'label="1"' in r_native_md["stdout"]
        and "&lt;!-- bodymatter:v1" in r_native_md["stdout"]
        and "Annual Research Summary" in r_native_txt["stdout"]
    )
    mixed_ok = (
        r_mixed_md["returncode"] == 0
        and not errs_mixed
        and "Mixed Document Native Page" in r_mixed_md["stdout"]
        and '<page number="2"' in r_mixed_md["stdout"]
    )
    ok = native_ok and mixed_ok
    checks.append({"name": "native_rich_pdf", "pass": native_ok, "xml_errors": errs_native})
    checks.append({"name": "mixed_ocr_pdf", "pass": mixed_ok, "xml_errors": errs_mixed})
    return {"id": "V-AOE-05", "status": "PASS" if ok else "FAIL", "checks": checks}


def _verify_v_aoe_06(binary: Path, fixtures: dict[str, dict]) -> dict[str, object]:
    """Execute V-AOE-06 five-format workbook preview, ordinal, 6-row, and 256-column boundary checks.

    Parameters:
      binary: Resolved absolute path to the release `glassbox` executable.
      fixtures: Mapping of fixture IDs to verified corpus metadata dicts including `path`.

    Returns:
      Structured V-AOE-06 verification dict with `id`, `status` (`PASS` or `FAIL`), and `checks`.

    Failure modes:
      Records exit-code, status, JSON decoding, or row/column ceiling violations in `checks`
      and marks `status` as `FAIL`.
    """
    checks: list[dict[str, object]] = []
    ok = True
    targets = [
        ("sheet_multi_xlsx", 2),
        ("sheet_macro_xlsm", 0),
        ("sheet_odf_ods", 2),
        ("sheet_multi_xls", 2),
        ("sheet_single_xls", 0),
        ("sheet_multi_xlsb", 2),
        ("sheet_single_xlsb", 0),
        ("sheet_wide_xlsb", 2),
    ]
    for fid, expected_rc in targets:
        res = run_cli_scrubbed(binary, ["extract", str(fixtures[fid]["path"]), "--format", "json"])
        case_ok = res["returncode"] == expected_rc
        max_rows_seen = 0
        max_cols_seen = 0
        expected_status = "partial" if expected_rc == 2 else "complete"
        actual_status = None
        try:
            payload = json.loads(res["stdout"])
            actual_status = payload.get("status")
            units = payload.get("content", {}).get("units", [])
            for unit in units:
                rows = unit.get("rows") or []
                max_rows_seen = max(max_rows_seen, len(rows))
                for row in rows:
                    if isinstance(row, dict):
                        values = row.get("values")
                        if values is None:
                            values = row.get("cells")
                    else:
                        values = row
                    if isinstance(values, list):
                        max_cols_seen = max(max_cols_seen, len(values))
            case_ok = (
                case_ok
                and actual_status == expected_status
                and bool(units)
                and 0 < max_rows_seen <= 6
                and 0 < max_cols_seen <= 256
            )
        except json.JSONDecodeError:
            case_ok = False
        ok &= case_ok
        checks.append(
            {
                "fixture_id": fid,
                "returncode": res["returncode"],
                "expected_rc": expected_rc,
                "status": actual_status,
                "expected_status": expected_status,
                "max_rows_seen": max_rows_seen,
                "max_cols_seen": max_cols_seen,
                "pass": case_ok,
            }
        )

    # Wave 2 AOE-06R regression: --max-chars 27 plain-text non-duplication on modern and legacy workbooks.
    for fid in ("sheet_multi_xlsx", "sheet_odf_ods", "sheet_single_xls", "sheet_single_xlsb"):
        fpath = str(fixtures[fid]["path"])
        j_res = run_cli_scrubbed(
            binary, ["extract", fpath, "--pages", "1-1", "--max-chars", "27", "--format", "json"]
        )
        t_res = run_cli_scrubbed(
            binary, ["extract", fpath, "--pages", "1-1", "--max-chars", "27", "--format", "text"]
        )
        cap_ok = False
        tsv_occurrences = 0
        try:
            j_payload = json.loads(j_res["stdout"])
            unit = j_payload.get("content", {}).get("units", [{}])[0]
            rows = unit.get("rows") or []
            expected_tsv = "\n".join("\t".join(r.get("values", [])) for r in rows)
            cell_chars = sum(len(v) for r in rows for v in r.get("values", []))
            unit_text = unit.get("text")
            text_ok = unit_text is None or len(unit_text) <= 27
            tsv_occurrences = t_res["stdout"].count(expected_tsv) if expected_tsv else 0
            cap_ok = (
                j_res["returncode"] == 2
                and t_res["returncode"] == 2
                and j_payload.get("status") == "partial"
                and bool(rows)
                and cell_chars <= 27
                and text_ok
                and tsv_occurrences == 1
            )
        except (json.JSONDecodeError, IndexError, TypeError):
            cap_ok = False
        ok &= cap_ok
        checks.append(
            {
                "name": f"{fid}_max_chars_27_text_non_duplication",
                "json_rc": j_res["returncode"],
                "text_rc": t_res["returncode"],
                "tsv_occurrences": tsv_occurrences,
                "pass": cap_ok,
            }
        )
    return {"id": "V-AOE-06", "status": "PASS" if ok else "FAIL", "checks": checks}


def _verify_v_aoe_07(binary: Path, fixtures: dict[str, dict]) -> dict[str, object]:
    """Execute V-AOE-07 encryption lock honesty, sentinel leak scan, duplicate ZIP rejection, and omission recovery.

    Parameters:
      binary: Resolved absolute path to the release `glassbox` executable.
      fixtures: Mapping of fixture IDs to verified corpus metadata dicts including `path`.

    Returns:
      Structured V-AOE-07 verification dict with `id`, `status` (`PASS` or `FAIL`), and `checks`.

    Failure modes:
      Records unlocked/leaked encryption checks, unexpected admission-rejection exit/status/units,
      or missing-slide recovery failures in `checks` and marks `status` as `FAIL`.
    """
    checks: list[dict[str, object]] = []
    ok = True

    for fid, sentinel in (
        ("encrypted_ooxml_ole", "SECRET_OOXML_SENTINEL_4401"),
        ("encrypted_biff_xls", "SECRET_XLS_SENTINEL_7733"),
        ("encrypted_word_doc", "SECRET_WORD_SENTINEL_9911"),
    ):
        insp = run_cli_scrubbed(binary, ["inspect", str(fixtures[fid]["path"])])
        leaked = sentinel in insp["stdout"] or sentinel in insp["stderr"]
        locked = False
        try:
            data = json.loads(insp["stdout"])
            locked = data.get("readiness", {}).get("encrypted") == "locked"
        except json.JSONDecodeError:
            locked = False
        case_ok = locked and not leaked
        ok &= case_ok
        checks.append({"fixture_id": fid, "locked": locked, "sentinel_leaked": leaked, "pass": case_ok})

    dup = run_cli_scrubbed(binary, ["extract", str(fixtures["rejected_duplicate_zip_docx"]["path"]), "--format", "json"])
    dup_status = None
    dup_unit_count = None
    dup_ok = False
    try:
        dup_payload = json.loads(dup["stdout"])
        dup_status = dup_payload.get("status")
        dup_units = dup_payload.get("content", {}).get("units")
        if isinstance(dup_units, list):
            dup_unit_count = len(dup_units)
        dup_ok = dup["returncode"] == 1 and dup_status == "failed" and dup_unit_count == 0
    except json.JSONDecodeError:
        dup_ok = False
    ok &= dup_ok
    checks.append(
        {
            "fixture_id": "rejected_duplicate_zip_docx",
            "returncode": dup["returncode"],
            "status": dup_status,
            "unit_count": dup_unit_count,
            "pass": dup_ok,
        }
    )

    fb = run_cli_scrubbed(binary, ["extract", str(fixtures["fallback_missing_slide_pptx"]["path"]), "--format", "markdown"])
    fb_ok = fb["returncode"] in (0, 2) and '<slide number="2"/>' in fb["stdout"]
    ok &= fb_ok
    checks.append({"fixture_id": "fallback_missing_slide_pptx", "returncode": fb["returncode"], "pass": fb_ok})

    return {"id": "V-AOE-07", "status": "PASS" if ok else "FAIL", "checks": checks}


def _measure_stripped_bytes(binary: Path) -> int | None:
    """Copy `binary` to a temporary path, strip it if `strip` exists, and return stripped byte size."""
    strip_bin = shutil.which("strip")
    if strip_bin is None:
        return None
    with tempfile.TemporaryDirectory(prefix="gb-strip-") as tmp:
        copy_path = Path(tmp) / binary.name
        shutil.copy2(binary, copy_path)
        proc = subprocess.run([strip_bin, str(copy_path)], capture_output=True, check=False, timeout=30)
        if proc.returncode != 0:
            return None
        return copy_path.stat().st_size


def _extract_baseline_stripped_bytes(baseline_path: Path) -> tuple[int | None, str | None]:
    """Read the baseline stripped binary byte count from `baseline_receipt.json`.

    Parameters:
      baseline_path: Path to `baseline/baseline_receipt.json`.

    Returns:
      Tuple `(stripped_bytes, error_message)` where `stripped_bytes` is a positive integer
      parsed from `artifacts.stripped_bytes` (with fallback to `stripped_binary_bytes`),
      or `(None, reason)` if the file is missing, invalid JSON, or omits a valid integer size.

    Failure modes:
      Never raises; I/O, JSON, and schema errors are returned as `error_message`.
    """
    if not baseline_path.is_file():
        return None, f"baseline receipt missing: {baseline_path}"
    try:
        bdata = json.loads(baseline_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"baseline receipt unreadable or invalid JSON ({baseline_path}): {exc}"
    if not isinstance(bdata, dict):
        return None, f"baseline receipt root must be a JSON object: {baseline_path}"
    artifacts = bdata.get("artifacts")
    raw_val = artifacts.get("stripped_bytes") if isinstance(artifacts, dict) else None
    if raw_val is None:
        raw_val = bdata.get("stripped_binary_bytes")
    if isinstance(raw_val, bool) or not isinstance(raw_val, int) or raw_val <= 0:
        return (
            None,
            "baseline receipt missing valid positive integer artifacts.stripped_bytes (or stripped_binary_bytes)",
        )
    return raw_val, None


def _detect_linux_platform() -> str:
    """Normalize the current host OS and CPU architecture into a matrix platform key.

    Parameters:
      None.

    Returns:
      `"linux-arm64"` on Linux ARM64 (`aarch64`/`arm64`), `"linux-x86_64"` on Linux
      x86-64 (`x86_64`/`amd64`), or `f"{system}-{machine}"` otherwise.

    Failure modes:
      None.
    """
    sys_name = platform.system().lower()
    mach = platform.machine().lower()
    if sys_name == "linux":
        if mach in ("aarch64", "arm64"):
            return "linux-arm64"
        if mach in ("x86_64", "amd64"):
            return "linux-x86_64"
    return f"{sys_name}-{mach}"


def _collect_platform_matrix_status(
    verification_root: Path,
    current_platform: str,
    local_ok: bool,
) -> dict[str, object]:
    """Evaluate dual-platform (`linux-arm64` + `linux-x86_64`) receipt coverage for `V-AOE-08`.

    Parameters:
      verification_root: Feature verification directory containing optional `matrix/<platform>.json`.
      current_platform: Normalized platform key for the currently executing host.
      local_ok: True when all local `V-AOE-08` measurements succeeded with zero failures.

    Returns:
      Dict with `required`, `current_host`, `present`, `missing`, and `matrix_dir`. A companion
      platform receipt under `verification_root / "matrix" / f"{plat}.json"` counts as present
      only when it exists, parses as a JSON object, and reports either `status == "PASS"` (with
      no non-empty `failures`) or `local_status == "PASS"` with empty `failures`.

    Failure modes:
      Never raises; unreadable, invalid, or failing companion receipts are treated as missing.
    """
    required = ["linux-arm64", "linux-x86_64"]
    matrix_dir = verification_root / "matrix"
    present: list[str] = []

    for plat in required:
        if plat == current_platform:
            if local_ok:
                present.append(plat)
            continue
        receipt_path = matrix_dir / f"{plat}.json"
        if not receipt_path.is_file():
            continue
        try:
            data = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        failures_val = data.get("failures")
        has_no_failures = failures_val is None or (isinstance(failures_val, list) and len(failures_val) == 0)
        status_pass = data.get("status") == "PASS" and has_no_failures
        local_pass = (
            data.get("local_status") == "PASS"
            and isinstance(failures_val, list)
            and len(failures_val) == 0
        )
        if status_pass or local_pass:
            present.append(plat)

    missing = [plat for plat in required if plat not in present]
    return {
        "required": required,
        "current_host": current_platform,
        "present": present,
        "missing": missing,
        "matrix_dir": str(matrix_dir),
    }


def _verify_v_aoe_08(binary: Path, fixtures: dict[str, dict], verification_root: Path) -> dict[str, object]:
    """Execute V-AOE-08 warm latency (5 warm-ups + 21 timed runs), stripped binary delta, RSS, and dual-platform gating.

    Parameters:
      binary: Resolved absolute path to the candidate release `glassbox` binary.
      fixtures: Mapping of fixture IDs to corpus metadata dicts including `path`.
      verification_root: Feature verification directory containing `baseline/baseline_receipt.json`
        and optional `matrix/<platform>.json` companion receipts.

    Returns:
      Structured V-AOE-08 evidence dict with `status` (`FAIL` when local failures exist, `BLOCKED`
      when local checks pass but required dual-platform matrix receipts are missing, and `PASS`
      only when local checks pass AND both `linux-arm64` and `linux-x86_64` evidence are present),
      `local_status`, `platform_matrix`, optional `blocked_reason`, `timings`, `peak_rss_kib`,
      `stripped_binary_bytes`, `budget_flags`, and `failures`.

    Failure modes:
      Captures unexpected subprocess exit codes and missing/malformed baseline receipts in
      `failures` and marks `local_status` and `status` as `FAIL`.
    """
    bench_targets = [
        ("docx", "word_rich_docx"),
        ("doc", "word_legacy_doc"),
        ("rtf", "word_rich_rtf"),
        ("pptx", "pres_modern_pptx"),
        ("xls", "sheet_single_xls"),
    ]
    timings: dict[str, dict[str, object]] = {}
    budget_flags: list[str] = []
    failures: list[str] = []

    for label, fid in bench_targets:
        fpath = str(fixtures[fid]["path"])
        failed_runs = 0
        for idx in range(WARMUP_RUNS):
            warm = run_cli_scrubbed(binary, ["extract", fpath, "--format", "markdown"])
            if warm["returncode"] != 0:
                failed_runs += 1
                failures.append(
                    f"{label} warmup run {idx + 1} exited {warm['returncode']} (expected 0)"
                )
        samples: list[float] = []
        for idx in range(TIMED_RUNS):
            res = run_cli_scrubbed(binary, ["extract", fpath, "--format", "markdown"])
            if res["returncode"] != 0:
                failed_runs += 1
                failures.append(
                    f"{label} timed run {idx + 1} exited {res['returncode']} (expected 0)"
                )
            samples.append(float(res["elapsed_ms"]))
        med = round(statistics.median(samples), 3)
        p95 = round(sorted(samples)[int(0.95 * (len(samples) - 1))], 3)
        miss = med > WARM_MEDIAN_BUDGET_MS
        if miss:
            budget_flags.append(f"{label} warm median {med} ms exceeds {WARM_MEDIAN_BUDGET_MS} ms target")
        timings[label] = {
            "fixture_id": fid,
            "warmup_runs": WARMUP_RUNS,
            "timed_runs": TIMED_RUNS,
            "failed_runs": failed_runs,
            "median_ms": med,
            "p95_ms": p95,
            "target_ms": WARM_MEDIAN_BUDGET_MS,
            "target_missed": miss,
            "samples_ms": samples,
        }

    # Separate peak RSS measurement for modern xlsx vs dense legacy xls
    modern_rss = run_cli_scrubbed(
        binary, ["extract", str(fixtures["sheet_multi_xlsx"]["path"]), "--format", "markdown"], measure_rss=True
    )
    if modern_rss["returncode"] not in (0, 2):
        failures.append(
            f"modern_xlsx RSS run exited {modern_rss['returncode']} (expected 0 or 2)"
        )
    legacy_rss = run_cli_scrubbed(
        binary, ["extract", str(fixtures["sheet_dense_xls"]["path"]), "--format", "markdown"], measure_rss=True
    )
    if legacy_rss["returncode"] not in (0, 2):
        failures.append(
            f"dense_legacy_xls RSS run exited {legacy_rss['returncode']} (expected 0 or 2)"
        )

    # Stripped binary size vs baseline receipt
    cand_stripped = _measure_stripped_bytes(binary)
    if cand_stripped is None:
        failures.append(f"failed to measure candidate stripped binary bytes for {binary}")

    baseline_path = verification_root / "baseline" / "baseline_receipt.json"
    baseline_stripped, baseline_err = _extract_baseline_stripped_bytes(baseline_path)
    if baseline_err is not None:
        failures.append(baseline_err)

    delta_bytes: int | None = None
    if isinstance(baseline_stripped, int) and isinstance(cand_stripped, int):
        delta_bytes = cand_stripped - baseline_stripped
        if delta_bytes > STRIPPED_DELTA_BUDGET_BYTES:
            budget_flags.append(
                f"stripped binary delta {delta_bytes} bytes exceeds {STRIPPED_DELTA_BUDGET_BYTES} bytes target"
            )
    else:
        failures.append("stripped binary delta_bytes could not be computed")

    local_status = "PASS" if not failures else "FAIL"
    platform_matrix = _collect_platform_matrix_status(
        verification_root,
        _detect_linux_platform(),
        local_status == "PASS",
    )
    missing_platforms = platform_matrix["missing"]
    assert isinstance(missing_platforms, list)
    if failures:
        status = "FAIL"
    elif missing_platforms:
        status = "BLOCKED"
    else:
        status = "PASS"

    result: dict[str, object] = {
        "id": "V-AOE-08",
        "status": status,
        "local_status": local_status,
        "platform_matrix": platform_matrix,
        "timings": timings,
        "peak_rss_kib": {
            "modern_xlsx": modern_rss.get("peak_rss_kib"),
            "dense_legacy_xls": legacy_rss.get("peak_rss_kib"),
        },
        "rss_returncodes": {
            "modern_xlsx": modern_rss["returncode"],
            "dense_legacy_xls": legacy_rss["returncode"],
        },
        "stripped_binary_bytes": {
            "baseline": baseline_stripped,
            "candidate": cand_stripped,
            "delta_bytes": delta_bytes,
            "budget_bytes": STRIPPED_DELTA_BUDGET_BYTES,
        },
        "budget_flags": budget_flags,
        "failures": failures,
    }
    if status == "BLOCKED":
        result["blocked_reason"] = (
            f"missing required platform matrix receipt(s): {', '.join(missing_platforms)}"
        )
    return result


def run_verify_mode(
    run_id: str,
    binary: Path,
    corpus_dir: Path | None,
    verification_root: Path,
) -> int:
    """Execute independent verification groups V-AOE-01..08 and persist structured receipts.

    Parameters:
      run_id: Validated run identifier string.
      binary: Resolved absolute path to the release `glassbox` executable.
      corpus_dir: Optional pre-built corpus directory (defaults to `<run-dir>/fixtures`).
      verification_root: Root directory for verification artifacts.

    Returns:
      Exit code (`0` if all 8 groups PASS, `1` if any FAIL, `2` if BLOCKED).

    Failure modes:
      Raises DriverError (exit_code=2) when the release binary is absent.
    """
    if not binary.is_file():
        raise DriverError(f"Release binary not found (BLOCKED): {binary}", exit_code=2)

    run_dir = resolve_run_dir(run_id, verification_root)
    verify_dir = run_dir / "verify"
    verify_dir.mkdir(parents=True, exist_ok=True)
    used_corpus_dir, fixtures = _ensure_corpus_map(run_dir, corpus_dir)

    results = [
        _verify_v_aoe_01(verification_root),
        _verify_v_aoe_02(binary, fixtures),
        _verify_v_aoe_03(binary, fixtures),
        _verify_v_aoe_04(binary, fixtures, verify_dir),
        _verify_v_aoe_05(binary, fixtures),
        _verify_v_aoe_06(binary, fixtures),
        _verify_v_aoe_07(binary, fixtures),
        _verify_v_aoe_08(binary, fixtures, verification_root),
    ]
    for item in results:
        write_json(verify_dir / f"{item['id']}.json", item)

    statuses = [str(item["status"]) for item in results]
    if any(st == "FAIL" for st in statuses):
        overall = "FAIL"
        rc = 1
    elif any(st == "BLOCKED" for st in statuses):
        overall = "BLOCKED"
        rc = 2
    elif all(st == "PASS" for st in statuses):
        overall = "PASS"
        rc = 0
    else:
        overall = "FAIL"
        rc = 1
    receipt = {
        "schema": "glassbox.verify-receipt/v1",
        "feature": FEATURE_SLUG,
        "run_id": run_id,
        "executed_at": utc_now(),
        "host": platform.node(),
        "git": git_revision(),
        "binary": str(binary),
        "binary_sha256": sha256_file(binary),
        "corpus_dir": str(used_corpus_dir),
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "overall_status": overall,
        "verification_results": {item["id"]: item["status"] for item in results},
        "evidence_files": {item["id"]: str(verify_dir / f"{item['id']}.json") for item in results},
    }
    write_json(verify_dir / "verify_receipt.json", receipt)
    print(json.dumps(receipt, indent=2))
    return rc


# ---------------------------------------------------------------------------
# Mode 3: dogfood (V-AOE-09)
# ---------------------------------------------------------------------------


def _resolve_storyline_args(
    args: list[str],
    fixtures: dict[str, dict],
    output_dir: Path,
) -> list[str]:
    """Expand `{fixture:<id>}` and `{output_dir}` placeholders in storyline step arguments.

    Parameters:
      args: Raw storyline step CLI arguments containing optional placeholders.
      fixtures: Mapping of fixture IDs to verified corpus metadata dicts with `path`.
      output_dir: Private (`0o700`) output directory materialized when `{output_dir}` appears.

    Returns:
      List of resolved CLI argument strings.

    Failure modes:
      Raises DriverError (exit_code=2) if a `{fixture:<id>}` placeholder references an unknown ID.
    """
    out: list[str] = []
    for token in args:
        if token.startswith("{fixture:") and token.endswith("}"):
            fid = token[len("{fixture:") : -1]
            if fid not in fixtures:
                raise DriverError(f"Storyline references unknown fixture ID: {fid}", exit_code=2)
            out.append(str(fixtures[fid]["path"]))
        elif token == "{output_dir}":
            _ensure_private_dir(output_dir)
            out.append(str(output_dir))
        else:
            out.append(token)
    return out


def run_dogfood_mode(
    run_id: str,
    binary: Path,
    corpus_dir: Path | None,
    verification_root: Path,
) -> int:
    """Execute every scenario in Frank's registered storyline with scrubbed `PATH` and save receipts.

    Parameters:
      run_id: Validated run identifier string.
      binary: Resolved absolute path to the release `glassbox` executable.
      corpus_dir: Optional corpus directory (defaults to `<run-dir>/fixtures`).
      verification_root: Root directory for verification artifacts.

    Returns:
      Exit code (`0` if all scenarios PASS, `1` if any FAIL, `2` if BLOCKED).

    Failure modes:
      Raises DriverError if the release binary or storyline JSON is missing.
    """
    if not binary.is_file():
        raise DriverError(f"Release binary not found (BLOCKED): {binary}", exit_code=2)
    if not STORYLINE_PATH.is_file():
        raise DriverError(f"Storyline JSON not found: {STORYLINE_PATH}", exit_code=2)

    run_dir = resolve_run_dir(run_id, verification_root)
    dogfood_dir = run_dir / "dogfood"
    dogfood_dir.mkdir(parents=True, exist_ok=True)
    used_corpus_dir, fixtures = _ensure_corpus_map(run_dir, corpus_dir)
    storyline = json.loads(STORYLINE_PATH.read_text(encoding="utf-8"))

    scenario_reports: list[dict[str, object]] = []
    for scenario in storyline.get("scenarios", []):
        sid = scenario["id"]
        step_reports: list[dict[str, object]] = []
        scenario_ok = True
        for step in scenario.get("steps", []):
            step_out_dir = dogfood_dir / "saved" / sid / step["label"]
            if step_out_dir.exists():
                shutil.rmtree(step_out_dir)
            resolved_args = _resolve_storyline_args(step["args"], fixtures, step_out_dir)
            if step["command_kind"] == "glassbox":
                res = run_cli_scrubbed(binary, resolved_args)
            elif step["command_kind"] == "sync_anydoc":
                proc = subprocess.run(
                    [sys.executable, "-B", str(SYNC_SCRIPT_PATH), *resolved_args],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    timeout=60,
                    check=False,
                )
                res = {
                    "argv": [sys.executable, "-B", str(SYNC_SCRIPT_PATH), *resolved_args],
                    "returncode": proc.returncode,
                    "stdout": proc.stdout.decode("utf-8", errors="replace"),
                    "stderr": proc.stderr.decode("utf-8", errors="replace"),
                }
            else:
                raise DriverError(f"Unsupported storyline command_kind: {step['command_kind']}", exit_code=2)

            assertions = step.get("assertions", {})
            failures: list[str] = []
            if res["returncode"] not in step.get("expected_exit_codes", [0]):
                failures.append(
                    f"exit code {res['returncode']} not in expected {step.get('expected_exit_codes', [0])}"
                )
            if assertions.get("json_equals"):
                try:
                    parsed = json.loads(res["stdout"])
                except json.JSONDecodeError as exc:
                    failures.append(f"invalid JSON output: {exc}")
                    parsed = None
                if parsed is not None:
                    for key_path, expected_val in assertions["json_equals"].items():
                        found, actual_val = _json_get_path(parsed, key_path)
                        if not found or actual_val != expected_val:
                            failures.append(
                                f"json[{key_path}] expected {expected_val!r}, got {actual_val!r}"
                            )
            for needle in assertions.get("stdout_contains", []):
                if needle not in res["stdout"]:
                    failures.append(f"stdout missing expected substring: {needle!r}")
            for needle in assertions.get("stdout_contains_once", []):
                count = res["stdout"].count(needle)
                if count != 1:
                    failures.append(f"stdout expected substring {needle!r} exactly once, found {count} times")
            for forbidden in assertions.get("stdout_not_contains", []):
                if forbidden in res["stdout"] or forbidden in res["stderr"]:
                    failures.append(f"output leaked forbidden substring: {forbidden!r}")
            if assertions.get("xml_markers_valid"):
                _, xml_errs = parse_bodymatter_markers(res["stdout"])
                failures.extend(xml_errs)
            reopened_files: list[dict[str, object]] = []
            if assertions.get("reopen_saved_markdown"):
                saved_mds = sorted(step_out_dir.glob("*.md"))
                if not saved_mds:
                    failures.append(f"no saved .md file found in {step_out_dir}")
                else:
                    reopened = saved_mds[0].read_text(encoding="utf-8")
                    _, saved_xml_errs = parse_bodymatter_markers(reopened)
                    failures.extend(saved_xml_errs)
                    reopened_files.append(
                        {
                            "path": str(saved_mds[0]),
                            "size_bytes": len(reopened.encode("utf-8")),
                            "sha256": sha256_file(saved_mds[0]),
                        }
                    )
                    if res["stdout"].strip() and res["stdout"].strip() not in reopened:
                        failures.append("reopened saved markdown did not contain stdout markdown body")

            step_ok = not failures
            scenario_ok &= step_ok
            step_reports.append(
                {
                    "label": step["label"],
                    "argv": res["argv"],
                    "returncode": res["returncode"],
                    "status": "PASS" if step_ok else "FAIL",
                    "failures": failures,
                    "reopened_files": reopened_files,
                    "stdout_excerpt": res["stdout"][:600],
                    "stderr_excerpt": res["stderr"][:400],
                }
            )
        scenario_reports.append(
            {
                "id": sid,
                "title": scenario["title"],
                "gwt_links": scenario.get("gwt_links", []),
                "status": "PASS" if scenario_ok else "FAIL",
                "steps": step_reports,
            }
        )

    passed_count = sum(1 for s in scenario_reports if s["status"] == "PASS")
    overall = "PASS" if passed_count == len(scenario_reports) else "FAIL"
    receipt = {
        "schema": "glassbox.dogfood-receipt/v1",
        "feature": FEATURE_SLUG,
        "run_id": run_id,
        "executed_at": utc_now(),
        "host": platform.node(),
        "git": git_revision(),
        "storyline_path": str(STORYLINE_PATH.relative_to(REPO_ROOT)),
        "binary": str(binary),
        "binary_sha256": sha256_file(binary),
        "corpus_dir": str(used_corpus_dir),
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "overall_status": overall,
        "verification_results": {"V-AOE-09": overall},
        "summary": {
            "total_scenarios": len(scenario_reports),
            "passed": passed_count,
            "failed": len(scenario_reports) - passed_count,
        },
        "scenarios": scenario_reports,
    }
    write_json(dogfood_dir / "dogfood_receipt.json", receipt)
    print(json.dumps({"mode": "dogfood", "run_id": run_id, "overall_status": overall, "summary": receipt["summary"]}, indent=2))
    return 0 if overall == "PASS" else 1


# ---------------------------------------------------------------------------
# Mode 4: record-check
# ---------------------------------------------------------------------------


def _check_markdown_links(guide_paths: tuple[Path, ...]) -> list[str]:
    """Validate that every relative Markdown link across `guide_paths` resolves to an existing file."""
    broken: list[str] = []
    for path in guide_paths:
        if not path.is_file():
            broken.append(f"missing guide file: {path}")
            continue
        text = path.read_text(encoding="utf-8")
        for match in MD_LINK_RE.finditer(text):
            raw_target = match.group(1).strip().split()[0]
            if not raw_target or raw_target.startswith(("#", "http://", "https://", "mailto:")):
                continue
            clean = unquote(raw_target.split("#", 1)[0])
            if not clean:
                continue
            resolved = (path.parent / clean).resolve()
            if not resolved.exists():
                broken.append(f"{path.relative_to(REPO_ROOT)}: broken link {raw_target!r}")
    return broken


def run_record_check_mode(
    run_id: str,
    verification_root: Path,
    guide_paths: tuple[Path, ...] = PUBLIC_GUIDE_PATHS,
    atlas_path: Path = DOCS_ATLAS_PATH,
) -> int:
    """Verify W6 verify & dogfood receipts cover V-AOE-01..09 and check public docs links/atlas.

    Parameters:
      run_id: Validated run identifier string matching the W6 receipts.
      verification_root: Root directory containing `<run_id>/{verify,dogfood}/`.
      guide_paths: Tuple of public Markdown guide paths to link-check.
      atlas_path: Path to `extensionalities/docs/atlas.json`.

    Returns:
      Exit code (`0` on full PASS across all 9 checks + valid atlas/links, `1` if any check
      FAILs/is missing or any doc/atlas check fails, `2` if zero failures exist and at least
      one check is BLOCKED).

    Failure modes:
      Raises DriverError if `run_id` is invalid.
    """
    run_dir = resolve_run_dir(run_id, verification_root)
    record_dir = run_dir / "record"
    record_dir.mkdir(parents=True, exist_ok=True)

    verify_receipt_path = run_dir / "verify" / "verify_receipt.json"
    dogfood_receipt_path = run_dir / "dogfood" / "dogfood_receipt.json"
    errors: list[str] = []
    blocked: list[str] = []
    vid_statuses: dict[str, str] = {vid: "MISSING" for vid in ALL_VERIFICATION_IDS}

    if not verify_receipt_path.is_file():
        errors.append(f"missing verify receipt: {verify_receipt_path}")
    else:
        try:
            vdata = json.loads(verify_receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"invalid verify receipt ({verify_receipt_path}): {exc}")
            vdata = {}
        if isinstance(vdata, dict):
            for vid, status in vdata.get("verification_results", {}).items():
                if vid in vid_statuses:
                    vid_statuses[vid] = str(status)

    if not dogfood_receipt_path.is_file():
        errors.append(f"missing dogfood receipt: {dogfood_receipt_path}")
    else:
        try:
            ddata = json.loads(dogfood_receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"invalid dogfood receipt ({dogfood_receipt_path}): {exc}")
            ddata = {}
        if isinstance(ddata, dict):
            for vid, status in ddata.get("verification_results", {}).items():
                if vid in vid_statuses:
                    vid_statuses[vid] = str(status)

    for vid in ALL_VERIFICATION_IDS:
        st = vid_statuses[vid]
        if st == "PASS":
            continue
        if st == "BLOCKED":
            blocked.append(f"{vid} is BLOCKED")
        else:
            errors.append(f"{vid} is {st} (expected PASS)")

    broken_links = _check_markdown_links(guide_paths)
    errors.extend(broken_links)

    atlas_ok = False
    if not atlas_path.is_file():
        errors.append(f"missing docs atlas: {atlas_path}")
    else:
        try:
            atlas_data = json.loads(atlas_path.read_text(encoding="utf-8"))
            atlas_ok = isinstance(atlas_data, dict) and bool(atlas_data)
            if not atlas_ok:
                errors.append(f"docs atlas is empty or non-object: {atlas_path}")
        except json.JSONDecodeError as exc:
            errors.append(f"docs atlas invalid JSON: {exc}")

    if errors or broken_links or not atlas_ok or any(st == "FAIL" for st in vid_statuses.values()):
        overall = "FAIL"
        rc = 1
    elif blocked or any(st == "BLOCKED" for st in vid_statuses.values()):
        overall = "BLOCKED"
        rc = 2
    else:
        overall = "PASS"
        rc = 0

    receipt = {
        "schema": "glassbox.record-check-receipt/v1",
        "feature": FEATURE_SLUG,
        "run_id": run_id,
        "checked_at": utc_now(),
        "host": platform.node(),
        "git": git_revision(),
        "verification_statuses": vid_statuses,
        "broken_links": broken_links,
        "atlas_valid": atlas_ok,
        "errors": errors,
        "blocked": blocked,
        "overall_status": overall,
    }
    write_json(record_dir / "record_check_receipt.json", receipt)
    print(json.dumps(receipt, indent=2))
    return rc


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for `verify-anydoc-office.py`.

    Parameters:
      None.

    Returns:
      Configured `argparse.ArgumentParser` supporting `fixtures`, `verify`, `dogfood`, and `record-check`.

    Failure modes:
      None.
    """
    parser = argparse.ArgumentParser(
        description="Offline synthetic fixture, verification, dogfood, and record-check driver for 20261211_anydoc-office-extract."
    )
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode_name in ("fixtures", "verify", "dogfood", "record-check"):
        p = sub.add_parser(mode_name, help=f"Run {mode_name} mode.")
        p.add_argument("--run-id", required=True, help="Safe per-run identifier under verification root.")
        p.add_argument(
            "--binary",
            type=Path,
            default=None,
            help="Optional release glassbox executable path (resolved to absolute before PATH scrub).",
        )
        p.add_argument(
            "--corpus-dir",
            type=Path,
            default=None,
            help="Optional synthetic corpus directory (default: <run-dir>/fixtures).",
        )
        p.add_argument(
            "--verification-root",
            type=Path,
            default=DEFAULT_VERIFICATION_ROOT,
            help=f"Verification output root (default: {DEFAULT_VERIFICATION_ROOT}).",
        )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the verification driver CLI and return a POSIX exit code.

    Parameters:
      argv: Optional argument list overriding `sys.argv[1:]`.

    Returns:
      Exit code (`0` PASS, `1` FAIL, `2` BLOCKED / invalid invocation).

    Failure modes:
      Catches `DriverError` and prints diagnostic messages to stderr.
    """
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        binary = resolve_release_binary(args.binary)
        verification_root = args.verification_root.resolve()
        if args.mode == "fixtures":
            return run_fixtures_mode(args.run_id, binary, args.corpus_dir, verification_root)
        if args.mode == "verify":
            return run_verify_mode(args.run_id, binary, args.corpus_dir, verification_root)
        if args.mode == "dogfood":
            return run_dogfood_mode(args.run_id, binary, args.corpus_dir, verification_root)
        if args.mode == "record-check":
            return run_record_check_mode(args.run_id, verification_root)
        raise DriverError(f"Unknown mode: {args.mode}", exit_code=2)
    except DriverError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return err.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
