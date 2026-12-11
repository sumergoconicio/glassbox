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
import json
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from urllib.parse import unquote
import xml.etree.ElementTree as ET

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
MARKER_LINE_RE = re.compile(r"^<!-- bodymatter:v1 (<.*/>) -->$")
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")

WARMUP_RUNS = 5
TIMED_RUNS = 21
WARM_MEDIAN_BUDGET_MS = 25.0
STRIPPED_DELTA_BUDGET_BYTES = int(1.5 * 1024 * 1024)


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
        line = raw_line.strip()
        if "<!-- bodymatter:v1" not in line:
            continue
        match = MARKER_LINE_RE.match(line)
        if not match:
            errors.append(f"line {line_no}: malformed bodymatter comment syntax: {line!r}")
            continue
        inner = match.group(1)
        if "--" in inner:
            errors.append(f"line {line_no}: forbidden '--' inside XML comment marker: {line!r}")
            continue
        try:
            elem = ET.fromstring(inner)
        except ET.ParseError as exc:
            errors.append(f"line {line_no}: invalid XML 1.0 marker {inner!r}: {exc}")
            continue
        markers.append({"line": line_no, "tag": elem.tag, "attrib": dict(elem.attrib)})
    return markers, errors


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
      measure_rss: When True, measures child peak RSS (`ru_maxrss` KiB) via `os.wait4`.

    Returns:
      Dict with `argv`, `returncode`, `stdout`, `stderr`, `elapsed_ms`, and optional `peak_rss_kib`.

    Failure modes:
      Raises DriverError if `binary` is not absolute or cannot be executed.
    """
    if not binary.is_absolute():
        raise DriverError(f"Release binary path must be absolute before PATH scrub: {binary}", exit_code=2)
    argv = [str(binary), *args]
    env = scrubbed_env()
    t0 = time.perf_counter()
    if measure_rss:
        proc = subprocess.Popen(
            argv,
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        stdout_b, stderr_b = b"", b""
        peak_rss_kib = None
        try:
            # Read pipes while process runs, then wait4 for rusage.
            stdout_b, stderr_b = proc.communicate(timeout=timeout)
            # Note: communicate() reaps the child; measure peak RSS via /usr/bin/time if available
            # or a dedicated Popen+wait4 pass below.
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise DriverError(f"Command timed out after {timeout}s: {argv}", exit_code=2)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Dedicated isolated fork+wait4 measurement for exact child ru_maxrss (Linux KiB).
        p2 = subprocess.Popen(
            argv,
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _, _status, rusage = os.wait4(p2.pid, 0)
        peak_rss_kib = int(rusage.ru_maxrss)
        return {
            "argv": argv,
            "returncode": proc.returncode,
            "stdout": stdout_b.decode("utf-8", errors="replace"),
            "stderr": stderr_b.decode("utf-8", errors="replace"),
            "elapsed_ms": round(elapsed_ms, 3),
            "peak_rss_kib": peak_rss_kib,
        }

    proc = subprocess.run(
        argv,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "argv": argv,
        "returncode": proc.returncode,
        "stdout": proc.stdout.decode("utf-8", errors="replace"),
        "stderr": proc.stderr.decode("utf-8", errors="replace"),
        "elapsed_ms": round(elapsed_ms, 3),
    }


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

    # 3. Root Cargo.toml / Cargo.lock hash parity vs baseline receipt (if present)
    root_hashes = {
        "Cargo.toml": sha256_file(REPO_ROOT / "Cargo.toml"),
        "Cargo.lock": sha256_file(REPO_ROOT / "Cargo.lock"),
    }
    baseline_path = verification_root / "baseline" / "baseline_receipt.json"
    baseline_match = True
    if baseline_path.is_file():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        b_hashes = baseline.get("root_cargo_hashes", {})
        for k in ("Cargo.toml", "Cargo.lock"):
            if k in b_hashes and b_hashes[k] != root_hashes[k]:
                baseline_match = False
    ok &= baseline_match
    checks.append({"name": "root_cargo_hashes_unchanged", "pass": baseline_match, "hashes": root_hashes})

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
        ['<page-break number="1"/>', '<table number="1"/>', '<table number="2"/>'],
        ['<page-break number="2"/>'],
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
    save_dir.mkdir(parents=True, exist_ok=True)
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
    parity_ok = r_save["returncode"] == 0 and bool(saved_mds) and (r_md["stdout"] in saved_text or saved_text.endswith(r_md["stdout"]))
    ok = (
        r_json["returncode"] == 0
        and r_text["returncode"] == 0
        and r_md["returncode"] == 0
        and json_ok
        and antiforgery_ok
        and parity_ok
    )
    checks.append(
        {
            "name": "rich_docx_json_text_md_saved_parity",
            "json_ok": json_ok,
            "antiforgery_ok": antiforgery_ok,
            "saved_md_count": len(saved_mds),
            "parity_ok": parity_ok,
            "marker_count": len(markers),
            "xml_errors": xml_errs,
            "pass": ok,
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


def _verify_v_aoe_08(binary: Path, fixtures: dict[str, dict], verification_root: Path) -> dict[str, object]:
    """Execute V-AOE-08 warm latency (5 warm-ups + 21 timed runs), stripped binary delta, and RSS measurements.

    Parameters:
      binary: Resolved absolute path to the candidate release `glassbox` binary.
      fixtures: Mapping of fixture IDs to corpus metadata dicts including `path`.
      verification_root: Feature verification directory containing `baseline/baseline_receipt.json`.

    Returns:
      Structured V-AOE-08 evidence dict with `status` (`PASS` only when all extraction/RSS
      exit codes succeed and stripped binary delta is computed), `timings`, `peak_rss_kib`,
      `stripped_binary_bytes`, `budget_flags`, and `failures`.

    Failure modes:
      Captures unexpected subprocess exit codes and missing/malformed baseline receipts in
      `failures` and marks `status` as `FAIL`.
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

    return {
        "id": "V-AOE-08",
        "status": "PASS" if not failures else "FAIL",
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

    overall = "PASS" if all(item["status"] == "PASS" for item in results) else "FAIL"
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
    return 0 if overall == "PASS" else 1


# ---------------------------------------------------------------------------
# Mode 3: dogfood (V-AOE-09)
# ---------------------------------------------------------------------------


def _resolve_storyline_args(
    args: list[str],
    fixtures: dict[str, dict],
    output_dir: Path,
) -> list[str]:
    """Expand `{fixture:<id>}` and `{output_dir}` placeholders in storyline step arguments."""
    out: list[str] = []
    for token in args:
        if token.startswith("{fixture:") and token.endswith("}"):
            fid = token[len("{fixture:") : -1]
            if fid not in fixtures:
                raise DriverError(f"Storyline references unknown fixture ID: {fid}", exit_code=2)
            out.append(str(fixtures[fid]["path"]))
        elif token == "{output_dir}":
            output_dir.mkdir(parents=True, exist_ok=True)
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
    """Verify W6 verify & dogfood receipts pass all V-AOE-01..09 and check public docs links/atlas.

    Parameters:
      run_id: Validated run identifier string matching the W6 receipts.
      verification_root: Root directory containing `<run_id>/{verify,dogfood}/`.
      guide_paths: Tuple of public Markdown guide paths to link-check.
      atlas_path: Path to `extensionalities/docs/atlas.json`.

    Returns:
      Exit code (`0` on full PASS, `1` if any verification ID or doc check fails).

    Failure modes:
      Raises DriverError if `run_id` is invalid.
    """
    run_dir = resolve_run_dir(run_id, verification_root)
    record_dir = run_dir / "record"
    record_dir.mkdir(parents=True, exist_ok=True)

    verify_receipt_path = run_dir / "verify" / "verify_receipt.json"
    dogfood_receipt_path = run_dir / "dogfood" / "dogfood_receipt.json"
    errors: list[str] = []
    vid_statuses: dict[str, str] = {vid: "MISSING" for vid in ALL_VERIFICATION_IDS}

    if not verify_receipt_path.is_file():
        errors.append(f"missing verify receipt: {verify_receipt_path}")
    else:
        vdata = json.loads(verify_receipt_path.read_text(encoding="utf-8"))
        for vid, status in vdata.get("verification_results", {}).items():
            if vid in vid_statuses:
                vid_statuses[vid] = str(status)

    if not dogfood_receipt_path.is_file():
        errors.append(f"missing dogfood receipt: {dogfood_receipt_path}")
    else:
        ddata = json.loads(dogfood_receipt_path.read_text(encoding="utf-8"))
        for vid, status in ddata.get("verification_results", {}).items():
            if vid in vid_statuses:
                vid_statuses[vid] = str(status)

    for vid in ALL_VERIFICATION_IDS:
        if vid_statuses[vid] != "PASS":
            errors.append(f"{vid} is {vid_statuses[vid]} (expected PASS)")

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

    overall = "PASS" if not errors else "FAIL"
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
        "overall_status": overall,
    }
    write_json(record_dir / "record_check_receipt.json", receipt)
    print(json.dumps(receipt, indent=2))
    return 0 if overall == "PASS" else 1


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
