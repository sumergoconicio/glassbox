#!/usr/bin/env python3
"""Module: Glassbox pure-WASM headless Chromium Web Worker smoke and R4 resource verifier.
File: extensionalities/scripts/wasm/worker_smoke.py.
Responsibility: Serve only the minimal harness, `worker.mjs`, built WASM/ESM assets, and
staged synthetic fixtures over an ephemeral `127.0.0.1` loopback HTTP server; launch headless
Chromium via Playwright with strict external-network blocking and console/page/worker error
capture; execute core/package PDF and boundary checks in a real Web Worker; capture native
release RSS and browser linear-memory telemetry against the ratified 256 MiB R4 threshold;
and write a comprehensive JSON receipt.

Run from the repository root:
    ~/.venv/bin/python -B extensionalities/scripts/wasm/worker_smoke.py --mode core --run-id wave-5
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse

WORK_ID = "20261213_pure-wasm-anydoc-extract"
RECEIPT_SCHEMA = "glassbox.wasm-worker-receipt/v1"
R4_MEMORY_THRESHOLD_BYTES = 256 * 1024 * 1024  # 256 MiB ratified Wave 5 threshold
DEFAULT_BROWSER_MAX_INPUT_BYTES = 64 * 1024 * 1024  # 64 MiB ADR-004 default
MAX_BROWSER_INPUT_BYTES = 256 * 1024 * 1024  # 256 MiB ADR-004 hard ceiling
MAX_JS_SAFE_INTEGER = 9_007_199_254_740_991  # 2^53 - 1 exact IEEE-754 integer bound
READER_RANGE_LIMIT_BYTES = 16 * 1024 * 1024  # 16 MiB shared bounded reader range limit
SYNTHETIC_BOUNDARY_SPECS: tuple[tuple[str, int, str, str], ...] = (
    ("boundary_json_16mib", READER_RANGE_LIMIT_BYTES, "json", "boundary_json_16mib.json"),
    (
        "boundary_json_16mib_plus_1",
        READER_RANGE_LIMIT_BYTES + 1,
        "json",
        "boundary_json_16mib_plus_1.json",
    ),
    ("boundary_text_16mib", READER_RANGE_LIMIT_BYTES, "text", "boundary_text_16mib.txt"),
    (
        "boundary_text_16mib_plus_1",
        READER_RANGE_LIMIT_BYTES + 1,
        "text",
        "boundary_text_16mib_plus_1.txt",
    ),
)
EXPECTED_SYNTHETIC_404_PATHS = frozenset({"/dist/__expected_missing__.wasm"})

SCRIPT_DIR = Path(__file__).resolve().parent
EXT_DIR = SCRIPT_DIR.parent.parent
REPO_ROOT = EXT_DIR.parent
VERIFICATION_ROOT = EXT_DIR / "target" / "verification" / WORK_ID
FIXTURES_SCRIPT = SCRIPT_DIR / "fixtures.py"
BASELINE_SCRIPT = SCRIPT_DIR / "baseline.py"
WORKER_JS_PATH = SCRIPT_DIR / "worker.mjs"
DEFAULT_NATIVE_BINARY = EXT_DIR / "target" / "release" / "glassbox"
WAVE1_BASELINE_INPUTS_DIR = VERIFICATION_ROOT / "wave-1" / "baseline" / "inputs"
WAVE1_BASELINE_REPORT_PATH = VERIFICATION_ROOT / "wave-1" / "baseline" / "baseline_report.json"

WAVE1_EXPECTED_HASHES: dict[str, str] = {
    "small_digital.pdf": "c5fe4af66a11b3b0a7cab2d3884f915794f7eabc57375cb60de4a8ed7228e5ff",
    "long_50p_digital.pdf": "1a2e619f54454286187ff1cad455a18675707b2208d169c2b0b1adbbb73c3cb8",
    "compressed_objstm.pdf": "c60cf0584d03e544164cd018295fbba06bdd247af244d81c8db8aa7ed07d017f",
    "compressed_high_ratio.pdf": "1dc337d61aaa46198cf519c0d694bb9f3eafb35d79908f0f431e842ee6acc50b",
}

WAVE1_RESOURCE_PHASES: tuple[tuple[str, str, str, str | None], ...] = (
    ("wave1_small_digital_inspect", "small_digital.pdf", "inspect", None),
    ("wave1_small_digital_extract_full", "small_digital.pdf", "extract_full", None),
    ("wave1_long_50p_inspect", "long_50p_digital.pdf", "inspect", None),
    ("wave1_long_50p_extract_slice_25", "long_50p_digital.pdf", "extract_slice", "25-25"),
    ("wave1_long_50p_extract_full", "long_50p_digital.pdf", "extract_full", None),
    ("wave1_compressed_objstm_inspect", "compressed_objstm.pdf", "inspect", None),
    ("wave1_compressed_objstm_extract_full", "compressed_objstm.pdf", "extract_full", None),
    ("wave1_compressed_high_ratio_inspect", "compressed_high_ratio.pdf", "inspect", None),
    ("wave1_compressed_high_ratio_extract_slice_1", "compressed_high_ratio.pdf", "extract_slice", "1-1"),
    ("wave1_compressed_high_ratio_extract_full", "compressed_high_ratio.pdf", "extract_full", None),
)

V_PWA_06_REFERENCE_POINTS: dict[str, object] = {
    "native_warm_p50_ms": 50.0,
    "browser_warm_p50_ms": 250.0,
    "wasm_raw_bytes": 6 * 1024 * 1024,
    "wasm_gzip_bytes": int(2.5 * 1024 * 1024),
}

HARNESS_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Glassbox WASM Worker Harness</title>
</head>
<body>
  <script type="module">
    const workerErrors = [];
    const workers = new Map();
    let nextWorkerId = 0;

    function createManagedWorker() {
      const workerId = nextWorkerId++;
      const pending = new Map();
      let nextMsgId = 1;
      let readyResolve;
      const readyPromise = new Promise((resolve) => {
        readyResolve = resolve;
      });

      const worker = new Worker("/worker.mjs", { type: "module" });
      worker.onerror = (event) => {
        workerErrors.push({
          workerId,
          kind: "error",
          message: event.message || "worker error",
          filename: event.filename || null,
          lineno: event.lineno || null,
          colno: event.colno || null,
        });
      };
      worker.onmessageerror = (event) => {
        workerErrors.push({
          workerId,
          kind: "messageerror",
          message: String(event),
        });
      };
      worker.onmessage = (event) => {
        const msg = event.data || {};
        if (msg.type === "ready") {
          readyResolve(true);
          return;
        }
        const entry = pending.get(msg.id);
        if (entry) {
          pending.delete(msg.id);
          entry.resolve(msg);
        }
      };

      const record = {
        workerId,
        worker,
        readyPromise,
        call: async (payload) => {
          await readyPromise;
          const id = nextMsgId++;
          return await new Promise((resolve) => {
            pending.set(id, { resolve });
            worker.postMessage({ ...payload, id });
          });
        },
        terminate: () => {
          worker.terminate();
          workers.delete(workerId);
        },
      };
      workers.set(workerId, record);
      return record;
    }

    const defaultWorker = createManagedWorker();

    window.__glassboxReady = () => defaultWorker.readyPromise;
    window.__glassboxCall = (payload) => defaultWorker.call(payload);
    window.__glassboxSpawnWorker = async () => {
      const rec = createManagedWorker();
      await rec.readyPromise;
      return rec.workerId;
    };
    window.__glassboxCallOn = async (workerId, payload) => {
      const rec = workers.get(workerId);
      if (!rec) {
        throw new Error(`unknown workerId ${workerId}`);
      }
      return await rec.call(payload);
    };
    window.__glassboxTerminateWorker = (workerId) => {
      const rec = workers.get(workerId);
      if (rec) {
        rec.terminate();
      }
    };
    window.__glassboxWorkerErrors = () => workerErrors.slice();
  </script>
</body>
</html>
"""


def validate_run_id(run_id: str) -> str:
    """Validate `--run-id` to prevent empty values or path traversal."""
    if not run_id or not re.fullmatch(r"[A-Za-z0-9._-]+", run_id) or run_id in {".", ".."}:
        raise ValueError(
            f"invalid --run-id {run_id!r}: expected non-empty [A-Za-z0-9._-]+ without separators"
        )
    return run_id


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest of `data`."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Return lowercase hex SHA-256 digest of file at `path`."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_worktree_manifest() -> tuple[str, int, list[str]]:
    """Compute a deterministic SHA-256 manifest hash over all dirty/untracked worktree files."""
    raw = subprocess.run(
        ["git", "status", "--porcelain", "-uall", "-z"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        timeout=60.0,
        check=False,
    )
    if raw.returncode != 0:
        return "unknown", 0, []
    tokens = [tok for tok in raw.stdout.split(b"\x00") if tok]
    records: list[tuple[str, str]] = []
    dirty_paths: list[str] = []
    idx = 0
    while idx < len(tokens):
        entry = tokens[idx].decode("utf-8", errors="surrogateescape")
        idx += 1
        if len(entry) < 4:
            continue
        code = entry[:2]
        rel = entry[3:]
        if code[0] in ("R", "C") or code[1] in ("R", "C"):
            if idx < len(tokens):
                idx += 1
        dirty_paths.append(f"{code} {rel}")
        records.append((rel, code))
    records.sort(key=lambda item: item[0])
    manifest_lines: list[str] = []
    for rel, code in records:
        abs_path = REPO_ROOT / rel
        if abs_path.is_symlink():
            target = os.readlink(abs_path)
            digest = f"SYMLINK:{sha256_bytes(target.encode('utf-8'))}"
        elif abs_path.is_file():
            digest = sha256_file(abs_path)
        else:
            digest = "DELETED"
        manifest_lines.append(f"{code} {rel} {digest}\n")
    manifest_hash = sha256_bytes("".join(manifest_lines).encode("utf-8"))
    return manifest_hash, len(records), sorted(dirty_paths)


def rel_path(path: Path) -> str:
    """Return POSIX path relative to repository root when inside it, else absolute."""
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def run_capture(
    cmd: list[str],
    *,
    cwd: Path = REPO_ROOT,
    timeout: float = 300.0,
) -> subprocess.CompletedProcess[str]:
    """Run a command capturing UTF-8 text stdout and stderr."""
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def collect_git_info() -> dict[str, object]:
    """Collect current Git revision, branch, dirty state, and deterministic worktree manifest hash."""
    rev = run_capture(["git", "rev-parse", "HEAD"])
    branch = run_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    worktree_manifest_sha256, entry_count, dirty_paths = compute_worktree_manifest()
    return {
        "revision": rev.stdout.strip() if rev.returncode == 0 else "unknown",
        "branch": branch.stdout.strip() if branch.returncode == 0 else "unknown",
        "dirty": bool(dirty_paths),
        "dirty_paths": dirty_paths,
        "worktree_manifest_entry_count": entry_count,
        "worktree_manifest_sha256": worktree_manifest_sha256,
    }


def resolve_wave1_baseline_inputs(run_root: Path) -> tuple[Path, dict[str, dict[str, object]]]:
    """Resolve the four matched Wave 1 baseline PDF inputs, preferring exact on-disk Wave 1 files.

    When `wave-1/baseline/inputs/` exists on disk with all four PDFs, loads those exact bytes so
    SHA-256 hashes match Wave 1 byte-for-byte regardless of Python zlib implementation differences.
    Otherwise falls back to invoking pure-stdlib `baseline.py#stage_inputs` into `<run-root>/wave1_inputs`
    without failing when `wave-1/baseline/baseline_report.json` is absent (such as fresh CI runners).
    """
    have_wave1_report = WAVE1_BASELINE_REPORT_PATH.is_file()
    expected_hashes = dict(WAVE1_EXPECTED_HASHES)
    if have_wave1_report:
        try:
            report_data = json.loads(WAVE1_BASELINE_REPORT_PATH.read_text(encoding="utf-8"))
            for item in report_data.get("inputs", []):
                if isinstance(item, dict) and item.get("name") in expected_hashes and item.get("sha256"):
                    expected_hashes[str(item["name"])] = str(item["sha256"])
        except Exception:
            pass

    have_all_wave1 = WAVE1_BASELINE_INPUTS_DIR.is_dir() and all(
        (WAVE1_BASELINE_INPUTS_DIR / name).is_file() for name in expected_hashes
    )
    if have_all_wave1:
        source_dir = WAVE1_BASELINE_INPUTS_DIR
        source_label = "wave-1/baseline/inputs"
    else:
        source_dir = run_root / "wave1_inputs"
        source_dir.mkdir(parents=True, exist_ok=True)
        spec = importlib.util.spec_from_file_location("glassbox_wave1_baseline", BASELINE_SCRIPT)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"failed to load baseline generator module: {BASELINE_SCRIPT}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.stage_inputs(source_dir)
        source_label = "baseline.py_generated"

    records: dict[str, dict[str, object]] = {}
    for filename, expected_sha in expected_hashes.items():
        path = source_dir / filename
        actual_sha = sha256_file(path)
        matched = actual_sha == expected_sha
        if have_wave1_report:
            comparison = "matched_wave1_baseline_report" if matched else "mismatched_wave1_baseline_report"
        else:
            comparison = "matched_pinned_wave1_hashes_ci" if matched else "unavailable_in_ci"
        records[filename] = {
            "filename": filename,
            "path": rel_path(path),
            "size_bytes": path.stat().st_size,
            "sha256": actual_sha,
            "expected_wave1_sha256": expected_sha,
            "sha256_matched_wave1": matched,
            "wave1_baseline_report_present": have_wave1_report,
            "wave1_baseline_comparison": comparison,
            "source": source_label,
        }
    return source_dir, records


def run_browser_wave1_r4_phases(
    call_fn: object,
    wave1_inputs: dict[str, dict[str, object]],
    *,
    case_prefix: str,
    require_wave1_hash_match: bool,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Execute all 10 matched Wave 1 per-phase PDF checks in the active browser worker.

    Covers `inspect` and selected/full `extract` across `small_digital.pdf`, `long_50p_digital.pdf`
    (including slice `25-25`), `compressed_objstm.pdf`, and `compressed_high_ratio.pdf` (including
    slice `1-1`), recording per-phase input SHA-256, elapsed ms, WASM linear memory, and pass/fail
    against the ratified 256 MiB R4 threshold.
    """
    browser_wave1_phases: list[dict[str, object]] = []
    phase_cases: list[dict[str, object]] = []
    browser_wave1_peak_bytes = 0
    verification_ids = ["V-PWA-01", "V-PWA-03"] if case_prefix == "core" else ["V-PWA-03", "V-PWA-05"]

    for phase_id, filename, phase, pages_spec in WAVE1_RESOURCE_PHASES:
        w1_meta = wave1_inputs[filename]
        if phase == "inspect":
            req_payload: dict[str, object] = {
                "type": "inspect",
                "fixtureUrl": f"/wave1/{filename}",
                "filename": filename,
                "options": {"fullHash": True},
            }
        else:
            w1_opts: dict[str, object] = {"format": "markdown"}
            if pages_spec is not None:
                w1_opts["pages"] = pages_spec
            req_payload = {
                "type": "extract",
                "fixtureUrl": f"/wave1/{filename}",
                "filename": filename,
                "options": w1_opts,
            }

        w1_resp = call_fn(req_payload)  # type: ignore[operator]
        a_w1: list[dict[str, object]] = []
        w1_res = w1_resp.get("result", {})
        w1_val = w1_res.get("value", {}) if isinstance(w1_res, dict) else {}
        mem_after = int(w1_resp.get("memoryAfterBytes", 0))
        browser_wave1_peak_bytes = max(browser_wave1_peak_bytes, mem_after)
        within_r4 = mem_after > 0 and mem_after <= R4_MEMORY_THRESHOLD_BYTES

        check_assertion(a_w1, "transport_ok", w1_resp.get("ok") is True)
        check_assertion(a_w1, "envelope_ok", w1_res.get("ok") is True)
        hash_ok = bool(w1_meta.get("sha256_matched_wave1")) or (
            not require_wave1_hash_match and not bool(w1_meta.get("wave1_baseline_report_present"))
        )
        check_assertion(
            a_w1,
            "wave1_input_sha256_matched",
            hash_ok,
            f"comparison={w1_meta.get('wave1_baseline_comparison')} actual={w1_meta.get('sha256')} expected={w1_meta.get('expected_wave1_sha256')}",
        )
        check_assertion(
            a_w1,
            "wasm_memory_within_256mib",
            within_r4,
            f"memory_after={mem_after}",
        )
        if phase == "inspect":
            check_assertion(a_w1, "inspect_status_complete", w1_val.get("status") == "complete")
            check_assertion(
                a_w1,
                "inspect_sha256_matches_wave1",
                w1_val.get("file", {}).get("sha256") == w1_meta["sha256"],
            )
        else:
            w1_rep = w1_val.get("report", {}) if isinstance(w1_val, dict) else {}
            w1_out = str(w1_val.get("output", ""))
            check_assertion(a_w1, "extract_status_complete", w1_rep.get("status") == "complete")
            if filename == "long_50p_digital.pdf" and pages_spec == "25-25":
                check_assertion(
                    a_w1,
                    "slice_25_returned_only_25",
                    w1_rep.get("selection", {}).get("returned_indices") == [25],
                )
                check_assertion(
                    a_w1,
                    "slice_25_sentinel",
                    "PAGE_SENTINEL_025" in w1_out.replace("\\_", "_")
                    and '<!-- bodymatter:v1 <page number="25" label="21" origin="native"/> -->'
                    in w1_out,
                )
            elif filename == "compressed_high_ratio.pdf" and pages_spec == "1-1":
                check_assertion(
                    a_w1,
                    "slice_1_returned_only_1",
                    w1_rep.get("selection", {}).get("returned_indices") == [1],
                )
                check_assertion(
                    a_w1,
                    "slice_1_sentinel",
                    "HIGH_RATIO_PAGE_01" in w1_out.replace("\\_", "_")
                    and '<!-- bodymatter:v1 <page number="1" origin="native"/> -->' in w1_out,
                )

        phase_passed = all(item["passed"] for item in a_w1)
        browser_wave1_phases.append(
            {
                "id": phase_id,
                "filename": filename,
                "input_sha256": w1_meta["sha256"],
                "expected_wave1_sha256": w1_meta["expected_wave1_sha256"],
                "sha256_matched_wave1": w1_meta["sha256_matched_wave1"],
                "wave1_baseline_comparison": w1_meta["wave1_baseline_comparison"],
                "phase": phase,
                "pages": pages_spec,
                "elapsed_ms": round(float(w1_resp.get("elapsedMs", 0.0)), 2),
                "bytes_copied": w1_resp.get("bytesCopied"),
                "wasm_received_delta": w1_resp.get("wasmReceivedDelta"),
                "memory_before_bytes": w1_resp.get("memoryBeforeBytes"),
                "memory_after_bytes": mem_after,
                "memory_after_mib": round(mem_after / (1024 * 1024), 4),
                "within_r4_threshold": within_r4,
                "passed": phase_passed,
            }
        )
        phase_cases.append(
            {
                "id": f"{case_prefix}_{phase_id}",
                "fixture": filename,
                "input_sha256": w1_meta["sha256"],
                "verification_ids": verification_ids,
                "elapsed_ms": round(float(w1_resp.get("elapsedMs", 0.0)), 2),
                "memory_before_bytes": w1_resp.get("memoryBeforeBytes"),
                "memory_after_bytes": mem_after,
                "passed": phase_passed,
                "assertions": a_w1,
            }
        )

    comparisons = {str(v["wave1_baseline_comparison"]) for v in wave1_inputs.values()}
    overall_comparison = next(iter(comparisons)) if len(comparisons) == 1 else "mixed"
    browser_r4_probe = {
        "wave1_baseline_comparison": overall_comparison,
        "r4_threshold_bytes": R4_MEMORY_THRESHOLD_BYTES,
        "r4_threshold_mib": round(R4_MEMORY_THRESHOLD_BYTES / (1024 * 1024), 2),
        "peak_wasm_memory_bytes": browser_wave1_peak_bytes,
        "peak_wasm_memory_mib": round(browser_wave1_peak_bytes / (1024 * 1024), 4),
        "within_r4_threshold": browser_wave1_peak_bytes <= R4_MEMORY_THRESHOLD_BYTES,
        "passed": all(bool(p["passed"]) for p in browser_wave1_phases)
        and browser_wave1_peak_bytes <= R4_MEMORY_THRESHOLD_BYTES,
        "cases": browser_wave1_phases,
    }
    return browser_r4_probe, phase_cases


def ensure_fixtures_staged(run_id: str, fixtures_dir: Path) -> dict[str, object]:
    """Load staged `manifest.json` or invoke `fixtures.py --run-id <run-id>` if absent."""
    manifest_path = fixtures_dir / "manifest.json"
    if not manifest_path.is_file():
        proc = run_capture(
            [sys.executable, "-B", str(FIXTURES_SCRIPT), "--run-id", run_id],
            cwd=REPO_ROOT,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"failed to stage synthetic fixtures (exit {proc.returncode}):\n"
                f"{proc.stdout}\n{proc.stderr}"
            )
    if not manifest_path.is_file():
        raise FileNotFoundError(f"fixture manifest missing after staging: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def guess_mime_type(path: Path) -> str:
    """Return strict MIME type for served loopback assets."""
    suffix = path.suffix.lower()
    if suffix in {".js", ".mjs"}:
        return "application/javascript; charset=utf-8"
    if suffix == ".wasm":
        return "application/wasm"
    if suffix == ".json":
        return "application/json; charset=utf-8"
    if suffix in {".ts", ".txt", ".md"}:
        return "text/plain; charset=utf-8"
    return "application/octet-stream"


def start_loopback_server(
    dist_dir: Path,
    fixtures_dir: Path,
    allowed_fixture_names: set[str],
    wave1_dir: Path | None = None,
    allowed_wave1_names: set[str] | None = None,
    boundary_dir: Path | None = None,
    allowed_boundary_names: set[str] | None = None,
) -> tuple[ThreadingHTTPServer, threading.Thread, list[dict[str, object]]]:
    """Start a `127.0.0.1`-only ephemeral-port HTTP server serving only harness, dist, fixtures, Wave 1 PDFs, and staged boundary inputs."""
    request_log: list[dict[str, object]] = []
    log_lock = threading.Lock()
    dist_resolved = dist_dir.resolve()
    fixtures_resolved = fixtures_dir.resolve()
    wave1_resolved = wave1_dir.resolve() if wave1_dir is not None else None
    wave1_allow = allowed_wave1_names or set()
    boundary_resolved = boundary_dir.resolve() if boundary_dir is not None else None
    boundary_allow = allowed_boundary_names or set()

    class HarnessHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            # Silence default stderr spam; structured requests are captured in request_log.
            return

        def _record(self, path: str, status: int) -> None:
            with log_lock:
                request_log.append({"method": self.command, "path": path, "status": status})

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self._record(self.path, status)
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_not_found(self) -> None:
            self._send_bytes(HTTPStatus.NOT_FOUND, "text/plain; charset=utf-8", b"Not Found\n")

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            raw_path = urllib.parse.unquote(parsed.path)

            if "\\" in raw_path or ".." in raw_path.split("/"):
                self._send_not_found()
                return

            if raw_path in {"/", "/index.html"}:
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/html; charset=utf-8",
                    HARNESS_HTML.encode("utf-8"),
                )
                return

            if raw_path == "/worker.mjs":
                self._send_bytes(
                    HTTPStatus.OK,
                    "application/javascript; charset=utf-8",
                    WORKER_JS_PATH.read_bytes(),
                )
                return

            if raw_path.startswith("/dist/"):
                rel_name = raw_path[len("/dist/") :]
                if not rel_name or rel_name.startswith("/") or "\\" in rel_name:
                    self._send_not_found()
                    return
                rel_parts = Path(rel_name).parts
                if any(part in {"", ".", ".."} for part in rel_parts):
                    self._send_not_found()
                    return
                candidate = (dist_resolved / rel_name).resolve()
                if not candidate.is_relative_to(dist_resolved) or not candidate.is_file():
                    self._send_not_found()
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    guess_mime_type(candidate),
                    candidate.read_bytes(),
                )
                return

            if raw_path.startswith("/fixtures/"):
                rel_name = raw_path[len("/fixtures/") :]
                if not rel_name or "/" in rel_name or rel_name not in allowed_fixture_names:
                    self._send_not_found()
                    return
                candidate = (fixtures_resolved / rel_name).resolve()
                if candidate.parent != fixtures_resolved or not candidate.is_file():
                    self._send_not_found()
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    "application/octet-stream",
                    candidate.read_bytes(),
                )
                return

            if raw_path.startswith("/wave1/"):
                if wave1_resolved is None:
                    self._send_not_found()
                    return
                rel_name = raw_path[len("/wave1/") :]
                if not rel_name or "/" in rel_name or rel_name not in wave1_allow:
                    self._send_not_found()
                    return
                candidate = (wave1_resolved / rel_name).resolve()
                if candidate.parent != wave1_resolved or not candidate.is_file():
                    self._send_not_found()
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    "application/octet-stream",
                    candidate.read_bytes(),
                )
                return

            if raw_path.startswith("/boundary/"):
                if boundary_resolved is None:
                    self._send_not_found()
                    return
                rel_name = raw_path[len("/boundary/") :]
                if not rel_name or "/" in rel_name or rel_name not in boundary_allow:
                    self._send_not_found()
                    return
                candidate = (boundary_resolved / rel_name).resolve()
                if candidate.parent != boundary_resolved or not candidate.is_file():
                    self._send_not_found()
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    "application/octet-stream",
                    candidate.read_bytes(),
                )
                return

            self._send_not_found()

    server = ThreadingHTTPServer(("127.0.0.1", 0), HarnessHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, request_log


def discover_cached_chromium() -> Path | None:
    """Discover a cached Playwright Chromium binary when the default revision is absent."""
    roots: list[Path] = []
    env_browsers = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    if env_browsers:
        roots.append(Path(env_browsers))
    roots.append(Path.home() / ".cache" / "ms-playwright")

    patterns = (
        "chromium_headless_shell-*/chrome-headless-shell-linux*/chrome-headless-shell",
        "chromium-*/chrome-linux*/chrome",
    )

    def rev_sort_key(path: Path) -> int:
        match = re.search(r"-(\d+)", str(path))
        return int(match.group(1)) if match else 0

    for root in roots:
        if not root.is_dir():
            continue
        for pattern in patterns:
            candidates = sorted(
                (p for p in root.glob(pattern) if p.is_file() and os.access(p, os.X_OK)),
                key=rev_sort_key,
                reverse=True,
            )
            if candidates:
                return candidates[0]
    return None


def launch_headless_chromium(playwright: object) -> tuple[object, dict[str, object]]:
    """Launch headless Chromium using env override, default Playwright path, or cached fallback."""
    explicit_env = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")
    if explicit_env:
        exe_path = Path(explicit_env)
        if not exe_path.is_file():
            raise FileNotFoundError(
                f"PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH does not exist: {explicit_env}"
            )
        browser = playwright.chromium.launch(headless=True, executable_path=str(exe_path))
        return browser, {
            "launch_mode": "env_override",
            "executable_path": str(exe_path),
            "version": browser.version,
        }

    try:
        browser = playwright.chromium.launch(headless=True)
        default_exe = getattr(playwright.chromium, "executable_path", None)
        return browser, {
            "launch_mode": "playwright_default",
            "executable_path": str(default_exe) if default_exe else "playwright_default",
            "version": browser.version,
        }
    except Exception as default_err:
        fallback = discover_cached_chromium()
        if fallback is None:
            raise RuntimeError(
                f"Playwright default Chromium launch failed ({default_err}) and no cached "
                "Chromium executable was found under ~/.cache/ms-playwright"
            ) from default_err
        browser = playwright.chromium.launch(headless=True, executable_path=str(fallback))
        return browser, {
            "launch_mode": "cached_fallback",
            "executable_path": str(fallback),
            "default_launch_error": str(default_err).splitlines()[0],
            "version": browser.version,
        }


def measure_native_r4_probe(
    native_binary: Path,
    wave1_dir: Path,
    wave1_inputs: dict[str, dict[str, object]],
    *,
    require_rss: bool = False,
) -> dict[str, object]:
    """Run native release binary with `/usr/bin/time -v` across matched Wave 1 PDF phases."""
    if not native_binary.is_file() or not os.access(native_binary, os.X_OK):
        return {
            "available": False,
            "binary": rel_path(native_binary),
            "binary_sha256": None,
            "rss_method": "unavailable",
            "r4_threshold_bytes": R4_MEMORY_THRESHOLD_BYTES,
            "r4_threshold_mib": round(R4_MEMORY_THRESHOLD_BYTES / (1024 * 1024), 2),
            "peak_rss_bytes": 0,
            "peak_rss_mib": 0.0,
            "within_r4_threshold": False,
            "passed": False,
            "error": f"native release binary not found or not executable at {rel_path(native_binary)}",
            "cases": [],
        }

    gnu_time = shutil.which("/usr/bin/time") or shutil.which("time")
    has_gnu_time = False
    if gnu_time and Path(gnu_time).exists():
        probe = run_capture([gnu_time, "-v", "--", "/bin/true"])
        has_gnu_time = "Maximum resident set size" in (probe.stderr or "")

    results: list[dict[str, object]] = []
    peak_rss_bytes = 0
    all_passed = True

    for phase_id, filename, phase, pages_spec in WAVE1_RESOURCE_PHASES:
        input_path = wave1_dir / filename
        input_meta = wave1_inputs[filename]
        if phase == "inspect":
            cmd = [str(native_binary), "inspect", str(input_path), "--format", "json"]
        else:
            cmd = [str(native_binary), "extract", str(input_path), "--format", "markdown"]
            if pages_spec is not None:
                cmd.extend(["--pages", pages_spec])

        t0 = time.perf_counter()
        if has_gnu_time and gnu_time:
            proc = run_capture([gnu_time, "-v", "--", *cmd])
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rss_match = re.search(
                r"Maximum resident set size \(kbytes\):\s*(\d+)", proc.stderr or ""
            )
            rss_kib = int(rss_match.group(1)) if rss_match else None
            rss_bytes = rss_kib * 1024 if rss_kib is not None else None
        else:
            proc = run_capture(cmd)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rss_kib = None
            rss_bytes = None

        if has_gnu_time:
            within_threshold = (
                rss_bytes is not None
                and rss_bytes > 0
                and rss_bytes <= R4_MEMORY_THRESHOLD_BYTES
            )
        else:
            within_threshold = not require_rss
        passed = proc.returncode == 0 and within_threshold
        if not passed:
            all_passed = False
        if rss_bytes is not None:
            peak_rss_bytes = max(peak_rss_bytes, rss_bytes)

        results.append(
            {
                "id": phase_id,
                "name": phase_id,
                "filename": filename,
                "phase": phase,
                "pages": pages_spec,
                "input_sha256": input_meta["sha256"],
                "input_source": input_meta["source"],
                "sha256_matched_wave1": input_meta["sha256_matched_wave1"],
                "command": cmd,
                "exit_code": proc.returncode,
                "elapsed_ms": elapsed_ms,
                "max_rss_kib": rss_kib,
                "max_rss_bytes": rss_bytes,
                "max_rss_mib": round(rss_bytes / (1024 * 1024), 4) if rss_bytes is not None else None,
                "within_r4_threshold": within_threshold,
                "passed": passed,
            }
        )

    if require_rss and (not has_gnu_time or peak_rss_bytes <= 0):
        all_passed = False

    within_overall = (
        (peak_rss_bytes > 0 and peak_rss_bytes <= R4_MEMORY_THRESHOLD_BYTES)
        if (has_gnu_time or require_rss)
        else True
    )
    return {
        "available": True,
        "binary": rel_path(native_binary),
        "binary_sha256": sha256_file(native_binary),
        "rss_method": "gnu_time_v" if has_gnu_time else "unavailable",
        "rss_required": require_rss,
        "r4_threshold_bytes": R4_MEMORY_THRESHOLD_BYTES,
        "r4_threshold_mib": round(R4_MEMORY_THRESHOLD_BYTES / (1024 * 1024), 2),
        "peak_rss_bytes": peak_rss_bytes,
        "peak_rss_mib": round(peak_rss_bytes / (1024 * 1024), 4),
        "within_r4_threshold": within_overall,
        "passed": all_passed and within_overall,
        "cases": results,
    }


def collect_dist_assets(dist_dir: Path) -> dict[str, object]:
    """Hash served WASM/ESM assets and compute exact raw & gzip WASM sizes."""
    assets: list[dict[str, object]] = []
    wasm_raw_bytes = 0
    wasm_gzip_bytes = 0
    wasm_sha256 = None

    for item in sorted(p for p in dist_dir.rglob("*") if p.is_file()):
        data = item.read_bytes()
        digest = sha256_bytes(data)
        entry: dict[str, object] = {
            "name": item.relative_to(dist_dir).as_posix(),
            "path": rel_path(item),
            "size_bytes": len(data),
            "sha256": digest,
        }
        if item.suffix == ".wasm":
            gz = gzip.compress(data, compresslevel=9, mtime=0)
            entry["gzip_size_bytes"] = len(gz)
            entry["gzip_sha256"] = sha256_bytes(gz)
            wasm_raw_bytes = len(data)
            wasm_gzip_bytes = len(gz)
            wasm_sha256 = digest
        assets.append(entry)

    return {
        "dir": rel_path(dist_dir),
        "wasm_raw_bytes": wasm_raw_bytes,
        "wasm_raw_mib": round(wasm_raw_bytes / (1024 * 1024), 4),
        "wasm_gzip_bytes": wasm_gzip_bytes,
        "wasm_gzip_mib": round(wasm_gzip_bytes / (1024 * 1024), 4),
        "wasm_sha256": wasm_sha256,
        "artifact_hashes": {str(a["name"]): str(a["sha256"]) for a in assets},
        "assets": assets,
    }


def check_assertion(assertions: list[dict[str, object]], name: str, ok: bool, detail: str = "") -> bool:
    """Record one named assertion into `assertions` and return `ok`."""
    assertions.append({"name": name, "passed": bool(ok), "detail": detail})
    return bool(ok)


def run_core_cases(
    page: object,
    mode: str,
    fixture_index: dict[str, dict[str, object]],
    wave1_inputs: dict[str, dict[str, object]],
) -> tuple[dict[str, object], list[dict[str, object]], dict[str, str]]:
    """Execute the Wave 5 core verification cases inside the real browser Web Worker."""
    cases: list[dict[str, object]] = []
    used_fixture_hashes: dict[str, str] = {}
    peak_memory_bytes = 0

    def call_worker(payload: dict[str, object]) -> dict[str, object]:
        nonlocal peak_memory_bytes
        resp = page.evaluate("(payload) => window.__glassboxCall(payload)", payload)
        assert isinstance(resp, dict)
        for key in ("memoryBytes", "memoryBeforeBytes", "memoryAfterBytes"):
            val = resp.get(key)
            if isinstance(val, (int, float)):
                peak_memory_bytes = max(peak_memory_bytes, int(val))
        return resp

    def record_fixture_hash(fixture_id: str) -> dict[str, object]:
        meta = fixture_index[fixture_id]
        used_fixture_hashes[fixture_id] = str(meta["sha256"])
        return meta

    # 1. Worker startup & WASM module initialization readiness
    init_assertions: list[dict[str, object]] = []
    init_resp = call_worker(
        {
            "type": "init",
            "mode": mode,
            "initKind": "url",
            "moduleUrl": "/dist/glassbox_wasm.js",
            "wasmUrl": "/dist/glassbox_wasm_bg.wasm",
        }
    )
    check_assertion(
        init_assertions,
        "worker_init_ok",
        init_resp.get("ok") is True,
        f"error={init_resp.get('error')}",
    )
    cold_init_ms = round(float(init_resp.get("elapsedMs", 0.0)), 2)
    initial_memory_bytes = int(init_resp.get("memoryBytes", 0))
    check_assertion(
        init_assertions,
        "wasm_linear_memory_positive",
        initial_memory_bytes > 0,
        f"memoryBytes={initial_memory_bytes}",
    )
    cases.append(
        {
            "id": "worker_init_core",
            "verification_ids": ["V-PWA-01"],
            "elapsed_ms": cold_init_ms,
            "memory_after_bytes": initial_memory_bytes,
            "passed": all(a["passed"] for a in init_assertions),
            "assertions": init_assertions,
        }
    )

    if not init_resp.get("ok"):
        return (
            {
                "cold_init_ms": cold_init_ms,
                "initial_wasm_memory_bytes": initial_memory_bytes,
                "peak_wasm_memory_bytes": peak_memory_bytes,
            },
            cases,
            used_fixture_hashes,
        )

    # 2. pdf_digital_small: inspect + extract (Markdown with bodymatter:v1 markers)
    f_small = record_fixture_hash("pdf_digital_small")
    small_inspect_resp = call_worker(
        {
            "type": "inspect",
            "fixtureUrl": f"/fixtures/{f_small['filename']}",
            "filename": f_small["filename"],
            "options": {"fullHash": True},
        }
    )
    a_si: list[dict[str, object]] = []
    res_si = small_inspect_resp.get("result", {})
    val_si = res_si.get("value", {}) if isinstance(res_si, dict) else {}
    si_serialized = json.dumps(val_si)
    check_assertion(a_si, "transport_ok", small_inspect_resp.get("ok") is True)
    check_assertion(a_si, "envelope_ok", res_si.get("ok") is True)
    check_assertion(a_si, "schema_v3", val_si.get("schema_version") == 3)
    check_assertion(a_si, "kind_inspect", val_si.get("kind") == "inspect")
    check_assertion(a_si, "status_complete", val_si.get("status") == "complete")
    check_assertion(a_si, "format_pdf", val_si.get("format", {}).get("type") == "pdf")
    check_assertion(
        a_si,
        "pdf_version_1_4",
        val_si.get("structure", {}).get("pdf", {}).get("version") == "1.4",
        f"version={val_si.get('structure', {}).get('pdf', {}).get('version')!r}",
    )
    check_assertion(
        a_si,
        "page_count_3",
        val_si.get("structure", {}).get("counts", {}).get("pages") == 3,
        f"pages={val_si.get('structure', {}).get('counts', {}).get('pages')}",
    )
    check_assertion(
        a_si,
        "title_matches",
        val_si.get("description", {}).get("title") == "Synthetic Policy Handbook",
        f"title={val_si.get('description', {}).get('title')!r}",
    )
    check_assertion(
        a_si,
        "sha256_matches_fixture",
        val_si.get("file", {}).get("sha256") == f_small["sha256"],
        f"got={val_si.get('file', {}).get('sha256')}",
    )
    forbidden_small = [
        "Synthetic Policy Overview",
        "Regional Resilience Budget",
        "Closing Verification Clause",
    ]
    leaked_small = [s for s in forbidden_small if s in si_serialized]
    check_assertion(
        a_si,
        "zero_body_prose_leaked",
        len(leaked_small) == 0,
        f"leaked={leaked_small}",
    )
    cases.append(
        {
            "id": "pdf_digital_small_inspect",
            "fixture": f_small["filename"],
            "verification_ids": ["V-PWA-01", "V-PWA-03"],
            "elapsed_ms": round(float(small_inspect_resp.get("elapsedMs", 0.0)), 2),
            "memory_before_bytes": small_inspect_resp.get("memoryBeforeBytes"),
            "memory_after_bytes": small_inspect_resp.get("memoryAfterBytes"),
            "passed": all(a["passed"] for a in a_si),
            "assertions": a_si,
        }
    )

    small_extract_resp = call_worker(
        {
            "type": "extract",
            "fixtureUrl": f"/fixtures/{f_small['filename']}",
            "filename": f_small["filename"],
            "options": {"format": "markdown", "includeMarkers": True},
        }
    )
    a_se: list[dict[str, object]] = []
    res_se = small_extract_resp.get("result", {})
    val_se = res_se.get("value", {}) if isinstance(res_se, dict) else {}
    rep_se = val_se.get("report", {}) if isinstance(val_se, dict) else {}
    out_se = str(val_se.get("output", ""))
    check_assertion(a_se, "transport_ok", small_extract_resp.get("ok") is True)
    check_assertion(a_se, "envelope_ok", res_se.get("ok") is True)
    check_assertion(a_se, "format_markdown", val_se.get("format") == "markdown")
    check_assertion(a_se, "status_complete", rep_se.get("status") == "complete")
    check_assertion(a_se, "page_count_3", rep_se.get("page_count") == 3)
    check_assertion(a_se, "pages_needing_ocr_empty", rep_se.get("pages_needing_ocr") == [])
    for marker in (
        '<!-- bodymatter:v1 <page number="1" origin="native"/> -->',
        '<!-- bodymatter:v1 <page number="2" origin="native"/> -->',
        '<!-- bodymatter:v1 <page number="3" origin="native"/> -->',
    ):
        check_assertion(a_se, f"contains_marker_{marker[25:38]}", marker in out_se, marker)
    for phrase in forbidden_small:
        check_assertion(a_se, f"contains_text_{phrase[:16]}", phrase in out_se, phrase)
    cases.append(
        {
            "id": "pdf_digital_small_extract",
            "fixture": f_small["filename"],
            "verification_ids": ["V-PWA-01"],
            "elapsed_ms": round(float(small_extract_resp.get("elapsedMs", 0.0)), 2),
            "memory_before_bytes": small_extract_resp.get("memoryBeforeBytes"),
            "memory_after_bytes": small_extract_resp.get("memoryAfterBytes"),
            "passed": all(a["passed"] for a in a_se),
            "assertions": a_se,
        }
    )

    # 3. pdf_mixed_scan_p4_of_5: inspect + full extract + clean slice 1-3
    f_mixed = record_fixture_hash("pdf_mixed_scan_p4_of_5")
    mixed_inspect_resp = call_worker(
        {
            "type": "inspect",
            "fixtureUrl": f"/fixtures/{f_mixed['filename']}",
            "filename": f_mixed["filename"],
            "options": {},
        }
    )
    a_mi: list[dict[str, object]] = []
    res_mi = mixed_inspect_resp.get("result", {})
    val_mi = res_mi.get("value", {}) if isinstance(res_mi, dict) else {}
    mi_serialized = json.dumps(val_mi)
    check_assertion(a_mi, "envelope_ok", res_mi.get("ok") is True)
    check_assertion(a_mi, "page_count_5", val_mi.get("structure", {}).get("counts", {}).get("pages") == 5)
    leaked_mixed = [
        s
        for s in ("Appendix Introduction", "Methodology Summary", "Closing Digital Page")
        if s in mi_serialized
    ]
    check_assertion(a_mi, "zero_body_prose_leaked", len(leaked_mixed) == 0, f"leaked={leaked_mixed}")
    cases.append(
        {
            "id": "pdf_mixed_scan_p4_of_5_inspect",
            "fixture": f_mixed["filename"],
            "verification_ids": ["V-PWA-01", "V-PWA-03"],
            "elapsed_ms": round(float(mixed_inspect_resp.get("elapsedMs", 0.0)), 2),
            "memory_before_bytes": mixed_inspect_resp.get("memoryBeforeBytes"),
            "memory_after_bytes": mixed_inspect_resp.get("memoryAfterBytes"),
            "passed": all(a["passed"] for a in a_mi),
            "assertions": a_mi,
        }
    )

    mixed_full_resp = call_worker(
        {
            "type": "extract",
            "fixtureUrl": f"/fixtures/{f_mixed['filename']}",
            "filename": f_mixed["filename"],
            "options": {"format": "markdown", "includeMarkers": True},
        }
    )
    a_mf: list[dict[str, object]] = []
    res_mf = mixed_full_resp.get("result", {})
    val_mf = res_mf.get("value", {}) if isinstance(res_mf, dict) else {}
    rep_mf = val_mf.get("report", {}) if isinstance(val_mf, dict) else {}
    out_mf = str(val_mf.get("output", ""))
    units_mf = rep_mf.get("content", {}).get("units", [])
    unit_4 = next((u for u in units_mf if u.get("unit_index") == 4), None)
    expected_ocr_marker = (
        '<!-- bodymatter:v1 <page number="4" label="iv" origin="native" '
        'completeness="partial" status="ocr_needed" placeholder="OCR needed."/> -->'
    )
    page_5_marker = '<!-- bodymatter:v1 <page number="5" label="1" origin="native"/> -->'
    check_assertion(a_mf, "envelope_ok", res_mf.get("ok") is True)
    check_assertion(a_mf, "status_partial", rep_mf.get("status") == "partial", f"status={rep_mf.get('status')}")
    check_assertion(a_mf, "page_count_5", rep_mf.get("page_count") == 5)
    check_assertion(a_mf, "pages_needing_ocr_is_4", rep_mf.get("pages_needing_ocr") == [4], f"got={rep_mf.get('pages_needing_ocr')}")
    check_assertion(
        a_mf,
        "returned_indices_1_to_5",
        rep_mf.get("selection", {}).get("returned_indices") == [1, 2, 3, 4, 5],
    )
    check_assertion(a_mf, "unit_4_present", unit_4 is not None)
    if unit_4 is not None:
        check_assertion(a_mf, "unit_4_status_ocr_needed", unit_4.get("status") == "ocr_needed")
        check_assertion(a_mf, "unit_4_text_null", unit_4.get("text") is None, f"text={unit_4.get('text')!r}")
        check_assertion(a_mf, "unit_4_label_iv", unit_4.get("label") == "iv", f"label={unit_4.get('label')!r}")
        check_assertion(a_mf, "unit_4_completeness_partial", unit_4.get("completeness") == "partial")
        check_assertion(a_mf, "unit_4_rows_empty", unit_4.get("rows", []) == [])
        check_assertion(a_mf, "unit_4_provenance_empty", unit_4.get("provenance", []) == [])
    has_ocr_diag = any(
        d.get("stage") == "ocr" and d.get("code") == "needs_ocr" and d.get("unit_index") == 4
        for d in rep_mf.get("diagnostics", [])
    )
    check_assertion(a_mf, "needs_ocr_diagnostic_for_unit_4", has_ocr_diag)
    lines_mf = out_mf.splitlines()
    marker_idx = lines_mf.index(expected_ocr_marker) if expected_ocr_marker in lines_mf else -1
    check_assertion(a_mf, "exact_col0_adr002_marker", marker_idx >= 0, f"marker_idx={marker_idx}")
    if marker_idx >= 0:
        # Verify the OCR-needed page body is empty before the next page marker.
        after_lines = lines_mf[marker_idx + 1 :]
        next_non_empty = next((ln for ln in after_lines if ln.strip() != ""), None)
        check_assertion(
            a_mf,
            "ocr_slot_body_empty_before_page_5",
            next_non_empty == page_5_marker,
            f"next_non_empty={next_non_empty!r}",
        )
    cases.append(
        {
            "id": "pdf_mixed_scan_p4_of_5_extract_full",
            "fixture": f_mixed["filename"],
            "verification_ids": ["V-PWA-01"],
            "elapsed_ms": round(float(mixed_full_resp.get("elapsedMs", 0.0)), 2),
            "memory_before_bytes": mixed_full_resp.get("memoryBeforeBytes"),
            "memory_after_bytes": mixed_full_resp.get("memoryAfterBytes"),
            "passed": all(a["passed"] for a in a_mf),
            "assertions": a_mf,
        }
    )

    mixed_slice_resp = call_worker(
        {
            "type": "extract",
            "fixtureUrl": f"/fixtures/{f_mixed['filename']}",
            "filename": f_mixed["filename"],
            "options": {"pages": "1-3", "format": "markdown", "includeMarkers": True},
        }
    )
    a_ms: list[dict[str, object]] = []
    res_ms = mixed_slice_resp.get("result", {})
    rep_ms = res_ms.get("value", {}).get("report", {}) if isinstance(res_ms, dict) else {}
    check_assertion(a_ms, "envelope_ok", res_ms.get("ok") is True)
    check_assertion(a_ms, "status_complete", rep_ms.get("status") == "complete")
    check_assertion(a_ms, "page_count_5", rep_ms.get("page_count") == 5)
    check_assertion(a_ms, "pages_needing_ocr_empty", rep_ms.get("pages_needing_ocr") == [])
    check_assertion(
        a_ms,
        "returned_indices_1_to_3",
        rep_ms.get("selection", {}).get("returned_indices") == [1, 2, 3],
    )
    cases.append(
        {
            "id": "pdf_mixed_scan_p4_of_5_slice_1_3",
            "fixture": f_mixed["filename"],
            "verification_ids": ["V-PWA-01"],
            "elapsed_ms": round(float(mixed_slice_resp.get("elapsedMs", 0.0)), 2),
            "memory_before_bytes": mixed_slice_resp.get("memoryBeforeBytes"),
            "memory_after_bytes": mixed_slice_resp.get("memoryAfterBytes"),
            "passed": all(a["passed"] for a in a_ms),
            "assertions": a_ms,
        }
    )

    # 4. pdf_verified_blank & pdf_suspect_annotated_blank
    f_blank = record_fixture_hash("pdf_verified_blank")
    blank_resp = call_worker(
        {
            "type": "extract",
            "fixtureUrl": f"/fixtures/{f_blank['filename']}",
            "filename": f_blank["filename"],
            "options": {"format": "markdown", "includeMarkers": True},
        }
    )
    a_bl: list[dict[str, object]] = []
    res_bl = blank_resp.get("result", {})
    val_bl = res_bl.get("value", {}) if isinstance(res_bl, dict) else {}
    rep_bl = val_bl.get("report", {}) if isinstance(val_bl, dict) else {}
    unit_b2 = next(
        (u for u in rep_bl.get("content", {}).get("units", []) if u.get("unit_index") == 2),
        None,
    )
    check_assertion(a_bl, "envelope_ok", res_bl.get("ok") is True)
    check_assertion(a_bl, "status_complete", rep_bl.get("status") == "complete")
    check_assertion(a_bl, "page_count_3", rep_bl.get("page_count") == 3)
    check_assertion(a_bl, "pages_needing_ocr_empty", rep_bl.get("pages_needing_ocr") == [])
    check_assertion(a_bl, "unit_2_blank", unit_b2 is not None and unit_b2.get("status") == "blank")
    check_assertion(a_bl, "unit_2_text_empty_str", unit_b2 is not None and unit_b2.get("text") == "")
    check_assertion(a_bl, "unit_2_exact", unit_b2 is not None and unit_b2.get("completeness") == "exact")
    check_assertion(
        a_bl,
        "ordinary_native_marker_page_2",
        '<!-- bodymatter:v1 <page number="2" origin="native"/> -->' in str(val_bl.get("output", "")),
    )
    cases.append(
        {
            "id": "pdf_verified_blank_extract",
            "fixture": f_blank["filename"],
            "verification_ids": ["V-PWA-01"],
            "elapsed_ms": round(float(blank_resp.get("elapsedMs", 0.0)), 2),
            "memory_before_bytes": blank_resp.get("memoryBeforeBytes"),
            "memory_after_bytes": blank_resp.get("memoryAfterBytes"),
            "passed": all(a["passed"] for a in a_bl),
            "assertions": a_bl,
        }
    )

    f_suspect = record_fixture_hash("pdf_suspect_annotated_blank")
    suspect_resp = call_worker(
        {
            "type": "extract",
            "fixtureUrl": f"/fixtures/{f_suspect['filename']}",
            "filename": f_suspect["filename"],
            "options": {"format": "markdown", "includeMarkers": True},
        }
    )
    a_su: list[dict[str, object]] = []
    res_su = suspect_resp.get("result", {})
    rep_su = res_su.get("value", {}).get("report", {}) if isinstance(res_su, dict) else {}
    unit_s2 = next(
        (u for u in rep_su.get("content", {}).get("units", []) if u.get("unit_index") == 2),
        None,
    )
    check_assertion(a_su, "envelope_ok", res_su.get("ok") is True)
    check_assertion(a_su, "status_partial", rep_su.get("status") == "partial")
    check_assertion(a_su, "page_count_2", rep_su.get("page_count") == 2)
    check_assertion(a_su, "pages_needing_ocr_is_2", rep_su.get("pages_needing_ocr") == [2])
    check_assertion(a_su, "unit_2_ocr_needed", unit_s2 is not None and unit_s2.get("status") == "ocr_needed")
    check_assertion(a_su, "unit_2_text_null", unit_s2 is not None and unit_s2.get("text") is None)
    cases.append(
        {
            "id": "pdf_suspect_annotated_blank_extract",
            "fixture": f_suspect["filename"],
            "verification_ids": ["V-PWA-01", "V-PWA-03"],
            "elapsed_ms": round(float(suspect_resp.get("elapsedMs", 0.0)), 2),
            "memory_before_bytes": suspect_resp.get("memoryBeforeBytes"),
            "memory_after_bytes": suspect_resp.get("memoryAfterBytes"),
            "passed": all(a["passed"] for a in a_su),
            "assertions": a_su,
        }
    )

    # 5. pdf_compressed_objstm & pdf_compressed_stress (R4 resource probe in browser worker)
    f_objstm = record_fixture_hash("pdf_compressed_objstm")
    objstm_resp = call_worker(
        {
            "type": "extract",
            "fixtureUrl": f"/fixtures/{f_objstm['filename']}",
            "filename": f_objstm["filename"],
            "options": {"format": "markdown", "includeMarkers": True},
        }
    )
    a_ob: list[dict[str, object]] = []
    res_ob = objstm_resp.get("result", {})
    val_ob = res_ob.get("value", {}) if isinstance(res_ob, dict) else {}
    rep_ob = val_ob.get("report", {}) if isinstance(val_ob, dict) else {}
    out_ob = str(val_ob.get("output", ""))
    mem_ob_after = int(objstm_resp.get("memoryAfterBytes", 0))
    check_assertion(a_ob, "envelope_ok", res_ob.get("ok") is True)
    check_assertion(a_ob, "status_complete", rep_ob.get("status") == "complete")
    check_assertion(a_ob, "page_count_5", rep_ob.get("page_count") == 5)
    check_assertion(a_ob, "pages_needing_ocr_empty", rep_ob.get("pages_needing_ocr") == [])
    check_assertion(a_ob, "contains_page_1", "Compressed Object Stream Page One" in out_ob)
    check_assertion(a_ob, "contains_page_5", "Compressed Object Stream Page Five" in out_ob)
    check_assertion(
        a_ob,
        "wasm_memory_within_256mib",
        mem_ob_after <= R4_MEMORY_THRESHOLD_BYTES,
        f"memory_after={mem_ob_after}",
    )
    cases.append(
        {
            "id": "pdf_compressed_objstm_extract",
            "fixture": f_objstm["filename"],
            "verification_ids": ["V-PWA-03"],
            "elapsed_ms": round(float(objstm_resp.get("elapsedMs", 0.0)), 2),
            "memory_before_bytes": objstm_resp.get("memoryBeforeBytes"),
            "memory_after_bytes": mem_ob_after,
            "passed": all(a["passed"] for a in a_ob),
            "assertions": a_ob,
        }
    )

    f_stress = record_fixture_hash("pdf_compressed_stress")
    stress_resp = call_worker(
        {
            "type": "extract",
            "fixtureUrl": f"/fixtures/{f_stress['filename']}",
            "filename": f_stress["filename"],
            "options": {"format": "markdown", "includeMarkers": True},
        }
    )
    a_st: list[dict[str, object]] = []
    res_st = stress_resp.get("result", {})
    rep_st = res_st.get("value", {}).get("report", {}) if isinstance(res_st, dict) else {}
    mem_st_after = int(stress_resp.get("memoryAfterBytes", 0))
    check_assertion(a_st, "envelope_ok", res_st.get("ok") is True)
    check_assertion(a_st, "status_complete", rep_st.get("status") == "complete")
    check_assertion(a_st, "page_count_24", rep_st.get("page_count") == 24)
    check_assertion(a_st, "pages_needing_ocr_empty", rep_st.get("pages_needing_ocr") == [])
    check_assertion(
        a_st,
        "wasm_memory_within_256mib",
        mem_st_after <= R4_MEMORY_THRESHOLD_BYTES,
        f"memory_after={mem_st_after}",
    )
    cases.append(
        {
            "id": "pdf_compressed_stress_extract_full",
            "fixture": f_stress["filename"],
            "verification_ids": ["V-PWA-03"],
            "elapsed_ms": round(float(stress_resp.get("elapsedMs", 0.0)), 2),
            "memory_before_bytes": stress_resp.get("memoryBeforeBytes"),
            "memory_after_bytes": mem_st_after,
            "passed": all(a["passed"] for a in a_st),
            "assertions": a_st,
        }
    )

    # 6. pdf_long_50p single-page slice pages="25-25"
    f_long = record_fixture_hash("pdf_long_50p")
    long_resp = call_worker(
        {
            "type": "extract",
            "fixtureUrl": f"/fixtures/{f_long['filename']}",
            "filename": f_long["filename"],
            "options": {"pages": "25-25", "format": "markdown", "includeMarkers": True},
        }
    )
    a_lo: list[dict[str, object]] = []
    res_lo = long_resp.get("result", {})
    val_lo = res_lo.get("value", {}) if isinstance(res_lo, dict) else {}
    rep_lo = val_lo.get("report", {}) if isinstance(val_lo, dict) else {}
    out_lo = str(val_lo.get("output", ""))
    mem_lo_after = int(long_resp.get("memoryAfterBytes", 0))
    check_assertion(a_lo, "envelope_ok", res_lo.get("ok") is True)
    check_assertion(a_lo, "status_complete", rep_lo.get("status") == "complete")
    check_assertion(a_lo, "page_count_50", rep_lo.get("page_count") == 50)
    check_assertion(a_lo, "pages_needing_ocr_empty", rep_lo.get("pages_needing_ocr") == [])
    check_assertion(
        a_lo,
        "returned_indices_25_only",
        rep_lo.get("selection", {}).get("returned_indices") == [25],
    )
    check_assertion(a_lo, "contains_page_25_marker", "Section 25 Benchmark Marker" in out_lo)
    check_assertion(
        a_lo,
        "wasm_memory_within_256mib",
        mem_lo_after <= R4_MEMORY_THRESHOLD_BYTES,
        f"memory_after={mem_lo_after}",
    )
    cases.append(
        {
            "id": "pdf_long_50p_slice_25",
            "fixture": f_long["filename"],
            "verification_ids": ["V-PWA-03"],
            "elapsed_ms": round(float(long_resp.get("elapsedMs", 0.0)), 2),
            "memory_before_bytes": long_resp.get("memoryBeforeBytes"),
            "memory_after_bytes": mem_lo_after,
            "passed": all(a["passed"] for a in a_lo),
            "assertions": a_lo,
        }
    )

    # 7. Boundary rejections: maxInputBytes, invalid logical filename, invalid page range
    size_resp = call_worker(
        {
            "type": "extract",
            "bytes": list(b"0123456789"),
            "filename": "tiny.txt",
            "options": {"maxInputBytes": 4},
        }
    )
    a_sz: list[dict[str, object]] = []
    res_sz = size_resp.get("result", {})
    check_assertion(a_sz, "transport_ok", size_resp.get("ok") is True)
    check_assertion(a_sz, "envelope_ok_false", res_sz.get("ok") is False)
    check_assertion(
        a_sz,
        "error_code_input_too_large",
        res_sz.get("error", {}).get("code") == "input_too_large",
        f"error={res_sz.get('error')}",
    )
    check_assertion(
        a_sz,
        "error_field_bytes",
        res_sz.get("error", {}).get("field") == "bytes",
    )
    cases.append(
        {
            "id": "boundary_max_input_bytes_rejected",
            "verification_ids": ["V-PWA-01", "V-PWA-03"],
            "elapsed_ms": round(float(size_resp.get("elapsedMs", 0.0)), 2),
            "memory_before_bytes": size_resp.get("memoryBeforeBytes"),
            "memory_after_bytes": size_resp.get("memoryAfterBytes"),
            "passed": all(a["passed"] for a in a_sz),
            "assertions": a_sz,
        }
    )

    bad_name_resp = call_worker(
        {
            "type": "inspect",
            "bytes": list(b"hello world"),
            "filename": "../bad.pdf",
            "options": {},
        }
    )
    a_bn: list[dict[str, object]] = []
    res_bn = bad_name_resp.get("result", {})
    check_assertion(a_bn, "transport_ok", bad_name_resp.get("ok") is True)
    check_assertion(a_bn, "envelope_ok_false", res_bn.get("ok") is False)
    check_assertion(
        a_bn,
        "error_code_invalid_input",
        res_bn.get("error", {}).get("code") == "invalid_input",
        f"error={res_bn.get('error')}",
    )
    check_assertion(
        a_bn,
        "error_field_filename",
        res_bn.get("error", {}).get("field") == "filename",
    )
    cases.append(
        {
            "id": "boundary_invalid_filename_rejected",
            "verification_ids": ["V-PWA-01"],
            "elapsed_ms": round(float(bad_name_resp.get("elapsedMs", 0.0)), 2),
            "memory_before_bytes": bad_name_resp.get("memoryBeforeBytes"),
            "memory_after_bytes": bad_name_resp.get("memoryAfterBytes"),
            "passed": all(a["passed"] for a in a_bn),
            "assertions": a_bn,
        }
    )

    bad_pages_resp = call_worker(
        {
            "type": "extract",
            "bytes": list(b"hello world"),
            "filename": "note.txt",
            "options": {"pages": "5-2"},
        }
    )
    a_bp: list[dict[str, object]] = []
    res_bp = bad_pages_resp.get("result", {})
    check_assertion(a_bp, "transport_ok", bad_pages_resp.get("ok") is True)
    check_assertion(a_bp, "envelope_ok_false", res_bp.get("ok") is False)
    check_assertion(
        a_bp,
        "error_code_invalid_options",
        res_bp.get("error", {}).get("code") == "invalid_options",
        f"error={res_bp.get('error')}",
    )
    check_assertion(
        a_bp,
        "error_field_pages",
        res_bp.get("error", {}).get("field") == "pages",
    )
    cases.append(
        {
            "id": "boundary_invalid_pages_rejected",
            "verification_ids": ["V-PWA-01"],
            "elapsed_ms": round(float(bad_pages_resp.get("elapsedMs", 0.0)), 2),
            "memory_before_bytes": bad_pages_resp.get("memoryBeforeBytes"),
            "memory_after_bytes": bad_pages_resp.get("memoryAfterBytes"),
            "passed": all(a["passed"] for a in a_bp),
            "assertions": a_bp,
        }
    )

    # 8. Matched Wave 1 browser WASM linear-memory R4 per-phase controls (10 phases through core facade)
    browser_r4_probe, wave1_core_cases = run_browser_wave1_r4_phases(
        call_worker,
        wave1_inputs,
        case_prefix="core",
        require_wave1_hash_match=False,
    )
    cases.extend(wave1_core_cases)

    final_mem = call_worker({"type": "memory"})
    final_memory_bytes = int(final_mem.get("memoryBytes", peak_memory_bytes))

    return (
        {
            "cold_init_ms": cold_init_ms,
            "initial_wasm_memory_bytes": initial_memory_bytes,
            "final_wasm_memory_bytes": final_memory_bytes,
            "peak_wasm_memory_bytes": peak_memory_bytes,
            "browser_r4_probe": browser_r4_probe,
        },
        cases,
        used_fixture_hashes,
    )


def _canonical_inspect_projection(report: dict[str, object]) -> dict[str, object]:
    """Project transport-neutral canonical v3 inspect facts for native-vs-browser parity."""
    file_block = report.get("file", {}) if isinstance(report.get("file"), dict) else {}
    return {
        "schema_version": report.get("schema_version"),
        "kind": report.get("kind"),
        "status": report.get("status"),
        "file_name": file_block.get("name"),
        "file_bytes": file_block.get("bytes"),
        "file_sha256": file_block.get("sha256"),
        "format": report.get("format"),
        "description": report.get("description"),
        "structure": report.get("structure"),
        "readiness": report.get("readiness"),
    }


def _canonical_extract_projection(report: dict[str, object]) -> dict[str, object]:
    """Project transport-neutral canonical v3 extract facts for native-vs-browser parity."""
    content = report.get("content", {}) if isinstance(report.get("content"), dict) else {}
    units = content.get("units", []) if isinstance(content.get("units"), list) else []
    selection = report.get("selection", {}) if isinstance(report.get("selection"), dict) else {}
    return {
        "schema_version": report.get("schema_version"),
        "kind": report.get("kind"),
        "status": report.get("status"),
        "completeness": report.get("completeness"),
        "page_count": report.get("page_count"),
        "pages_needing_ocr": report.get("pages_needing_ocr"),
        "returned_indices": selection.get("returned_indices"),
        "headers": content.get("headers"),
        "units": [
            {
                "unit_index": u.get("unit_index"),
                "unit": u.get("unit"),
                "source_part": u.get("source_part"),
                "label": u.get("label"),
                "status": u.get("status"),
                "text": u.get("text"),
                "rows": u.get("rows"),
                "completeness": u.get("completeness"),
            }
            for u in units
            if isinstance(u, dict)
        ],
    }


def _run_native_json(
    native_binary: Path,
    command: str,
    fixture_path: Path,
    extra_args: list[str] | None = None,
) -> tuple[int, dict[str, object] | None, str]:
    """Run native `glassbox inspect|extract --format json` and return `(exit_code, parsed_json, stderr)`."""
    cmd = [str(native_binary), command, str(fixture_path), "--format", "json"]
    if extra_args:
        cmd.extend(extra_args)
    proc = run_capture(cmd, cwd=REPO_ROOT, timeout=60.0)
    parsed = None
    try:
        parsed = json.loads(proc.stdout)
    except Exception:
        parsed = None
    return proc.returncode, parsed, proc.stderr


def _run_native_markdown(
    native_binary: Path,
    fixture_path: Path,
    extra_args: list[str] | None = None,
) -> tuple[int, str, str]:
    """Run native `glassbox extract --format markdown` and return `(exit_code, stdout, stderr)`."""
    cmd = [str(native_binary), "extract", str(fixture_path), "--format", "markdown"]
    if extra_args:
        cmd.extend(extra_args)
    proc = run_capture(cmd, cwd=REPO_ROOT, timeout=60.0)
    return proc.returncode, proc.stdout, proc.stderr


def _canonical_diagnostics(report: dict[str, object]) -> list[dict[str, object]]:
    """Project transport-neutral schema v3 diagnostic records for native-vs-browser parity."""
    raw = report.get("diagnostics")
    if not isinstance(raw, list):
        return []
    return [
        {
            "stage": d.get("stage"),
            "severity": d.get("severity"),
            "code": d.get("code"),
            "message": d.get("message"),
            "unit_index": d.get("unit_index"),
        }
        for d in raw
        if isinstance(d, dict)
    ]


def _stage_synthetic_boundary_file(boundary_dir: Path, filename: str, total_len: int, kind: str) -> Path:
    """Write a deterministic exact-length legal JSON or UTF-8 text boundary input for native parity."""
    boundary_dir.mkdir(parents=True, exist_ok=True)
    target = boundary_dir / filename
    if target.is_file() and target.stat().st_size == total_len:
        return target
    if kind == "json":
        buf = bytearray(b" " * total_len)
        prefix = b'{"k":"v"'
        buf[0 : len(prefix)] = prefix
        buf[-1] = ord("}")
        target.write_bytes(bytes(buf))
    elif kind == "text":
        line = b"glassbox-line-0123456789abcdef\n"
        full_count, rem = divmod(total_len, len(line))
        buf = bytearray(line * full_count)
        if rem > 0:
            buf.extend(b"x" * (rem - 1))
            buf.append(ord("\n"))
        target.write_bytes(bytes(buf))
    else:
        raise ValueError(f"unsupported synthetic boundary kind: {kind}")
    return target


def stage_synthetic_boundary_inputs(boundary_dir: Path) -> dict[str, dict[str, object]]:
    """Stage the exact-limit (16 MiB) and above-limit (16 MiB + 1) JSON and UTF-8 text controls."""
    records: dict[str, dict[str, object]] = {}
    for spec_id, total_len, kind, filename in SYNTHETIC_BOUNDARY_SPECS:
        path = _stage_synthetic_boundary_file(boundary_dir, filename, total_len, kind)
        records[spec_id] = {
            "id": spec_id,
            "filename": filename,
            "kind": kind,
            "path": rel_path(path),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    return records


def run_package_cases(
    page: object,
    suite: str,
    fixture_index: dict[str, dict[str, object]],
    fixtures_dir: Path,
    native_binary: Path,
    wave1_inputs: dict[str, dict[str, object]],
    boundary_dir: Path | None = None,
    boundary_inputs: dict[str, dict[str, object]] | None = None,
) -> tuple[dict[str, object], list[dict[str, object]], dict[str, str]]:
    """Execute packaged `glassbox-wasm` ESM verification for `smoke`, `acceptance`, or `dogfood`."""
    cases: list[dict[str, object]] = []
    used_fixture_hashes: dict[str, str] = {}
    peak_memory_bytes = 0
    benchmarks: list[dict[str, object]] = []
    browser_r4_probe: dict[str, object] | None = None
    quality_comparison: dict[str, object] | None = None

    def track_memory(resp: dict[str, object]) -> None:
        nonlocal peak_memory_bytes
        for key in ("memoryBytes", "memoryBeforeBytes", "memoryAfterBytes", "peakMemoryBytes"):
            val = resp.get(key)
            if isinstance(val, (int, float)):
                peak_memory_bytes = max(peak_memory_bytes, int(val))

    def call_default(payload: dict[str, object]) -> dict[str, object]:
        resp = page.evaluate("(payload) => window.__glassboxCall(payload)", payload)
        assert isinstance(resp, dict)
        track_memory(resp)
        return resp

    def spawn_worker() -> int:
        wid = page.evaluate("() => window.__glassboxSpawnWorker()")
        return int(wid)

    def call_on(worker_id: int, payload: dict[str, object]) -> dict[str, object]:
        resp = page.evaluate(
            "([wid, payload]) => window.__glassboxCallOn(wid, payload)",
            [worker_id, payload],
        )
        assert isinstance(resp, dict)
        track_memory(resp)
        return resp

    def terminate_worker(worker_id: int) -> None:
        page.evaluate("(wid) => window.__glassboxTerminateWorker(wid)", worker_id)

    def record_fixture_hash(fixture_id: str) -> dict[str, object]:
        meta = fixture_index[fixture_id]
        used_fixture_hashes[fixture_id] = str(meta["sha256"])
        return meta

    def assert_precopy_rejection(
        *,
        case_id: str,
        resp: dict[str, object],
        expected_code: str,
        expected_field: str | None = None,
        verification_ids: list[str] | None = None,
    ) -> None:
        a: list[dict[str, object]] = []
        res = resp.get("result", {})
        err = res.get("error", {}) if isinstance(res, dict) else {}
        check_assertion(a, "transport_ok", resp.get("ok") is True, f"resp_err={resp.get('error')}")
        check_assertion(a, "envelope_ok_false", isinstance(res, dict) and res.get("ok") is False)
        check_assertion(
            a,
            f"error_code_{expected_code}",
            err.get("code") == expected_code,
            f"error={err}",
        )
        if expected_field is not None:
            check_assertion(
                a,
                f"error_field_{expected_field}",
                err.get("field") == expected_field,
                f"error={err}",
            )
        check_assertion(
            a,
            "precopy_bytes_copied_zero",
            resp.get("bytesCopied") == 0,
            f"bytesCopied={resp.get('bytesCopied')}",
        )
        check_assertion(
            a,
            "precopy_wasm_received_delta_zero",
            resp.get("wasmReceivedDelta") == 0,
            f"wasmReceivedDelta={resp.get('wasmReceivedDelta')}",
        )
        check_assertion(
            a,
            "precopy_memory_delta_zero",
            resp.get("memoryDeltaBytes") == 0,
            f"memoryDeltaBytes={resp.get('memoryDeltaBytes')}",
        )
        cases.append(
            {
                "id": case_id,
                "verification_ids": verification_ids or ["V-PWA-05"],
                "elapsed_ms": round(float(resp.get("elapsedMs", 0.0)), 2),
                "bytes_copied": resp.get("bytesCopied"),
                "wasm_received_delta": resp.get("wasmReceivedDelta"),
                "memory_before_bytes": resp.get("memoryBeforeBytes"),
                "memory_after_bytes": resp.get("memoryAfterBytes"),
                "passed": all(item["passed"] for item in a),
                "assertions": a,
            }
        )

    f_small = record_fixture_hash("pdf_digital_small")

    # 1. Pre-init call rejection, invalid init promise rejection, and recovery into default init.
    if suite in {"smoke", "acceptance"}:
        w_probe = spawn_worker()
        try:
            pre_resp = call_on(
                w_probe,
                {"type": "pre_init_probe", "moduleUrl": "/dist/index.mjs"},
            )
            a_pre: list[dict[str, object]] = []
            check_assertion(a_pre, "transport_ok", pre_resp.get("ok") is True)
            check_assertion(a_pre, "not_initialized_before", pre_resp.get("initializedBefore") is False)
            ins_pre = pre_resp.get("inspectResult", {})
            ext_pre = pre_resp.get("extractResult", {})
            check_assertion(
                a_pre,
                "pre_init_inspect_internal_error",
                isinstance(ins_pre, dict)
                and ins_pre.get("ok") is False
                and ins_pre.get("error", {}).get("code") == "internal_error",
                f"inspect={ins_pre}",
            )
            check_assertion(
                a_pre,
                "pre_init_extract_internal_error",
                isinstance(ext_pre, dict)
                and ext_pre.get("ok") is False
                and ext_pre.get("error", {}).get("code") == "internal_error",
                f"extract={ext_pre}",
            )
            check_assertion(a_pre, "pre_init_zero_copied", pre_resp.get("inspectCopied") == 0 and pre_resp.get("extractCopied") == 0)
            cases.append(
                {
                    "id": "pkg_pre_init_rejection",
                    "verification_ids": ["V-PWA-05"],
                    "passed": all(item["passed"] for item in a_pre),
                    "assertions": a_pre,
                }
            )

            a_inv: list[dict[str, object]] = []
            for bad_kind in ("null", "number", "empty_string", "empty_bytes", "corrupt_bytes", "missing_url"):
                inv_resp = call_on(
                    w_probe,
                    {
                        "type": "init_invalid_probe",
                        "moduleUrl": "/dist/index.mjs",
                        "invalidKind": bad_kind,
                        "missingUrl": "/dist/__expected_missing__.wasm",
                    },
                )
                check_assertion(
                    a_inv,
                    f"invalid_init_{bad_kind}_rejected",
                    inv_resp.get("ok") is True and inv_resp.get("rejected") is True,
                    f"resp={inv_resp}",
                )
                check_assertion(
                    a_inv,
                    f"invalid_init_{bad_kind}_not_half_initialized",
                    inv_resp.get("isInitializedAfter") is False,
                    f"isInitializedAfter={inv_resp.get('isInitializedAfter')}",
                )
            cases.append(
                {
                    "id": "pkg_invalid_init_rejections",
                    "verification_ids": ["V-PWA-05"],
                    "passed": all(item["passed"] for item in a_inv),
                    "assertions": a_inv,
                }
            )

            # Confirm default sibling-URL init succeeds cleanly after failed init probes.
            def_init = call_on(
                w_probe,
                {
                    "type": "init",
                    "mode": "package",
                    "initKind": "default",
                    "moduleUrl": "/dist/index.mjs",
                },
            )
            def_call = call_on(
                w_probe,
                {
                    "type": "inspect",
                    "fixtureUrl": f"/fixtures/{f_small['filename']}",
                    "filename": f_small["filename"],
                    "useHandle": True,
                },
            )
            a_def: list[dict[str, object]] = []
            check_assertion(a_def, "init_default_ok", def_init.get("ok") is True, f"err={def_init.get('error')}")
            check_assertion(a_def, "is_initialized_true", def_init.get("isInitialized") is True)
            check_assertion(
                a_def,
                "handle_inspect_ok",
                def_call.get("ok") is True and def_call.get("result", {}).get("ok") is True,
            )
            check_assertion(
                a_def,
                "handle_inspect_pages_3",
                def_call.get("result", {}).get("value", {}).get("structure", {}).get("counts", {}).get("pages") == 3,
            )
            cases.append(
                {
                    "id": "pkg_init_default_sibling_url",
                    "verification_ids": ["V-PWA-05"],
                    "elapsed_ms": round(float(def_init.get("elapsedMs", 0.0)), 2),
                    "memory_after_bytes": def_init.get("memoryBytes"),
                    "passed": all(item["passed"] for item in a_def),
                    "assertions": a_def,
                }
            )
        finally:
            terminate_worker(w_probe)

        # 2. Explicit URL, raw bytes (Uint8Array), and ArrayBuffer initialization in fresh workers.
        for init_kind in ("url", "bytes", "arraybuffer"):
            wid = spawn_worker()
            try:
                ir = call_on(
                    wid,
                    {
                        "type": "init",
                        "mode": "package",
                        "initKind": init_kind,
                        "moduleUrl": "/dist/index.mjs",
                        "wasmUrl": "/dist/glassbox_wasm_bg.wasm",
                    },
                )
                cr = call_on(
                    wid,
                    {
                        "type": "inspect",
                        "fixtureUrl": f"/fixtures/{f_small['filename']}",
                        "filename": f_small["filename"],
                    },
                )
                a_ik: list[dict[str, object]] = []
                check_assertion(a_ik, f"init_{init_kind}_ok", ir.get("ok") is True, f"err={ir.get('error')}")
                check_assertion(a_ik, f"init_{init_kind}_memory_positive", int(ir.get("memoryBytes", 0)) > 0)
                check_assertion(
                    a_ik,
                    f"init_{init_kind}_inspect_ok",
                    cr.get("ok") is True and cr.get("result", {}).get("ok") is True,
                )
                cases.append(
                    {
                        "id": f"pkg_init_{init_kind}",
                        "verification_ids": ["V-PWA-05"],
                        "elapsed_ms": round(float(ir.get("elapsedMs", 0.0)), 2),
                        "memory_after_bytes": ir.get("memoryBytes"),
                        "passed": all(item["passed"] for item in a_ik),
                        "assertions": a_ik,
                    }
                )
            finally:
                terminate_worker(wid)

    # 3. Initialize main default worker via pre-compiled WebAssembly.Module (or default in dogfood).
    main_init_kind = "module"
    main_init = call_default(
        {
            "type": "init",
            "mode": "package",
            "initKind": main_init_kind,
            "moduleUrl": "/dist/index.mjs",
            "wasmUrl": "/dist/glassbox_wasm_bg.wasm",
        }
    )
    cold_init_ms = round(float(main_init.get("elapsedMs", 0.0)), 2)
    initial_memory_bytes = int(main_init.get("memoryBytes", 0))
    a_mod: list[dict[str, object]] = []
    check_assertion(a_mod, "init_module_ok", main_init.get("ok") is True, f"err={main_init.get('error')}")
    check_assertion(a_mod, "wasm_linear_memory_positive", initial_memory_bytes > 0)
    check_assertion(a_mod, "is_initialized_true", main_init.get("isInitialized") is True)
    cases.append(
        {
            "id": "pkg_init_compiled_module",
            "verification_ids": ["V-PWA-01", "V-PWA-05"],
            "elapsed_ms": cold_init_ms,
            "memory_after_bytes": initial_memory_bytes,
            "passed": all(item["passed"] for item in a_mod),
            "assertions": a_mod,
        }
    )

    if not main_init.get("ok"):
        return (
            {
                "cold_init_ms": cold_init_ms,
                "initial_wasm_memory_bytes": initial_memory_bytes,
                "peak_wasm_memory_bytes": peak_memory_bytes,
            },
            cases,
            used_fixture_hashes,
        )

    # 4. Dogfood journey path (Maya & Frank approved local browser journeys)
    if suite == "dogfood":
        # Default sibling URL check on a fresh worker as well
        w_maya = spawn_worker()
        try:
            d_init = call_on(
                w_maya,
                {"type": "init", "mode": "package", "initKind": "default", "moduleUrl": "/dist/index.mjs"},
            )
            a_di: list[dict[str, object]] = []
            check_assertion(a_di, "maya_default_init_ok", d_init.get("ok") is True)
            cases.append(
                {
                    "id": "dogfood_maya_default_init",
                    "verification_ids": ["V-PWA-05"],
                    "elapsed_ms": round(float(d_init.get("elapsedMs", 0.0)), 2),
                    "passed": all(item["passed"] for item in a_di),
                    "assertions": a_di,
                }
            )
        finally:
            terminate_worker(w_maya)

        # Metadata-only inspect on digital & locked PDFs (zero prose leakage)
        for fid, expected_enc, sentinels in (
            (
                "pdf_digital_small",
                "none",
                ["Synthetic Policy Overview", "Regional Resilience Budget", "Closing Verification Clause"],
            ),
            (
                "pdf_encrypted_locked",
                "locked",
                ["SECRET_PDF_LOCKED_SENTINEL_9021"],
            ),
        ):
            meta = record_fixture_hash(fid)
            resp = call_default(
                {
                    "type": "inspect",
                    "fixtureUrl": f"/fixtures/{meta['filename']}",
                    "filename": meta["filename"],
                    "options": {"fullHash": True},
                }
            )
            a: list[dict[str, object]] = []
            val = resp.get("result", {}).get("value", {})
            raw_json = json.dumps(val)
            check_assertion(a, "envelope_ok", resp.get("result", {}).get("ok") is True)
            check_assertion(a, "format_pdf", val.get("format", {}).get("type") == "pdf")
            check_assertion(a, f"encrypted_{expected_enc}", val.get("readiness", {}).get("encrypted") == expected_enc)
            check_assertion(a, "zero_prose_leaked", all(s not in raw_json for s in sentinels))
            cases.append(
                {
                    "id": f"dogfood_inspect_{fid}",
                    "fixture": meta["filename"],
                    "verification_ids": ["V-PWA-03", "V-PWA-05"],
                    "elapsed_ms": round(float(resp.get("elapsedMs", 0.0)), 2),
                    "passed": all(item["passed"] for item in a),
                    "assertions": a,
                }
            )

        # Mixed p4-of-5 PDF extraction + clean slice 1-3 recovery
        f_mixed = record_fixture_hash("pdf_mixed_scan_p4_of_5")
        mixed_full = call_default(
            {
                "type": "extract",
                "fixtureUrl": f"/fixtures/{f_mixed['filename']}",
                "filename": f_mixed["filename"],
                "options": {"format": "markdown", "includeMarkers": True},
            }
        )
        mixed_slice = call_default(
            {
                "type": "extract",
                "fixtureUrl": f"/fixtures/{f_mixed['filename']}",
                "filename": f_mixed["filename"],
                "options": {"pages": "1-3", "format": "markdown", "includeMarkers": True},
            }
        )
        a_dm: list[dict[str, object]] = []
        mf_val = mixed_full.get("result", {}).get("value", {})
        mf_rep = mf_val.get("report", {})
        ms_rep = mixed_slice.get("result", {}).get("value", {}).get("report", {})
        expected_ocr_marker = (
            '<!-- bodymatter:v1 <page number="4" label="iv" origin="native" '
            'completeness="partial" status="ocr_needed" placeholder="OCR needed."/> -->'
        )
        check_assertion(a_dm, "full_status_partial", mf_rep.get("status") == "partial")
        check_assertion(a_dm, "full_pages_needing_ocr_4", mf_rep.get("pages_needing_ocr") == [4])
        check_assertion(a_dm, "full_has_adr002_marker", expected_ocr_marker in str(mf_val.get("output", "")))
        check_assertion(a_dm, "slice_1_3_complete", ms_rep.get("status") == "complete")
        check_assertion(a_dm, "slice_1_3_no_ocr", ms_rep.get("pages_needing_ocr") == [])
        cases.append(
            {
                "id": "dogfood_mixed_pdf_ocr_and_slice_recovery",
                "fixture": f_mixed["filename"],
                "verification_ids": ["V-PWA-02", "V-PWA-05"],
                "passed": all(item["passed"] for item in a_dm),
                "assertions": a_dm,
            }
        )

        # Office DOCX/XLSX/PPTX + iWork PDF preview
        for fid, expected_status, needle in (
            ("parity_docx", "complete", "Rich Office Extraction Title"),
            ("parity_xlsx", "partial", ""),
            ("parity_pptx", "complete", "Slide Two Findings"),
            ("iwork_pdf_only", "partial", "Pages Embedded PDF Preview Text"),
        ):
            meta = record_fixture_hash(fid)
            resp = call_default(
                {
                    "type": "extract",
                    "fixtureUrl": f"/fixtures/{meta['filename']}",
                    "filename": meta["filename"],
                    "options": {"format": "markdown"},
                }
            )
            a_of: list[dict[str, object]] = []
            val = resp.get("result", {}).get("value", {})
            rep = val.get("report", {})
            check_assertion(a_of, "envelope_ok", resp.get("result", {}).get("ok") is True)
            check_assertion(a_of, f"status_{expected_status}", rep.get("status") == expected_status)
            if needle:
                check_assertion(a_of, "contains_expected_text", needle in str(val.get("output", "")))
            cases.append(
                {
                    "id": f"dogfood_office_{fid}",
                    "fixture": meta["filename"],
                    "verification_ids": ["V-PWA-04", "V-PWA-05"],
                    "passed": all(item["passed"] for item in a_of),
                    "assertions": a_of,
                }
            )

        # Markdown / no-markers / text / report-only JSON modes
        for fmt_label, opts in (
            ("markdown_markers", {"format": "markdown", "includeMarkers": True}),
            ("markdown_no_markers", {"format": "markdown", "includeMarkers": False}),
            ("text", {"format": "text"}),
            ("json_report_only", {"format": "json"}),
        ):
            resp = call_default(
                {
                    "type": "extract",
                    "fixtureUrl": f"/fixtures/{f_small['filename']}",
                    "filename": f_small["filename"],
                    "options": opts,
                }
            )
            a_fm: list[dict[str, object]] = []
            val = resp.get("result", {}).get("value", {})
            check_assertion(a_fm, "envelope_ok", resp.get("result", {}).get("ok") is True)
            if fmt_label == "json_report_only":
                check_assertion(a_fm, "format_json", val.get("format") == "json")
                check_assertion(a_fm, "no_duplicated_output_field", "output" not in val)
                check_assertion(a_fm, "report_schema_v3", val.get("report", {}).get("schema_version") == 3)
            elif fmt_label == "markdown_no_markers":
                check_assertion(a_fm, "no_bodymatter_markers", "bodymatter:v1" not in str(val.get("output", "")))
                check_assertion(a_fm, "has_body_text", "Synthetic Policy Overview" in str(val.get("output", "")))
            else:
                check_assertion(a_fm, "has_output_string", isinstance(val.get("output"), str) and len(val.get("output", "")) > 0)
            cases.append(
                {
                    "id": f"dogfood_format_{fmt_label}",
                    "fixture": f_small["filename"],
                    "verification_ids": ["V-PWA-05"],
                    "passed": all(item["passed"] for item in a_fm),
                    "assertions": a_fm,
                }
            )

        # Oversize pre-copy admission proof (64 MiB + 1)
        oversize_resp = call_default(
            {
                "type": "extract",
                "oversizeLength": DEFAULT_BROWSER_MAX_INPUT_BYTES + 1,
                "filename": "oversize_64mib_plus_1.pdf",
            }
        )
        assert_precopy_rejection(
            case_id="dogfood_oversize_precopy_rejected",
            resp=oversize_resp,
            expected_code="input_too_large",
            expected_field="bytes",
            verification_ids=["V-PWA-05"],
        )

        final_mem = call_default({"type": "memory"})
        return (
            {
                "cold_init_ms": cold_init_ms,
                "initial_wasm_memory_bytes": initial_memory_bytes,
                "final_wasm_memory_bytes": int(final_mem.get("memoryBytes", peak_memory_bytes)),
                "peak_wasm_memory_bytes": peak_memory_bytes,
                "total_copied_bytes": final_mem.get("totalCopiedBytes"),
                "wasm_received_bytes": final_mem.get("wasmReceivedBytes"),
            },
            cases,
            used_fixture_hashes,
        )

    # 5. Wave 5 PDF core cases replayed through the packaged ESM facade (`smoke` & `acceptance`)
    # 5a. pdf_digital_small: inspect + extract (markdown, no-markers, text, report-only json)
    small_inspect = call_default(
        {
            "type": "inspect",
            "fixtureUrl": f"/fixtures/{f_small['filename']}",
            "filename": f_small["filename"],
            "options": {"fullHash": True, "verbose": True},
        }
    )
    a_si: list[dict[str, object]] = []
    res_si = small_inspect.get("result", {})
    val_si = res_si.get("value", {}) if isinstance(res_si, dict) else {}
    si_serialized = json.dumps(val_si)
    forbidden_small = [
        "Synthetic Policy Overview",
        "Regional Resilience Budget",
        "Closing Verification Clause",
    ]
    check_assertion(a_si, "envelope_ok", res_si.get("ok") is True)
    check_assertion(a_si, "schema_v3", val_si.get("schema_version") == 3)
    check_assertion(a_si, "kind_inspect", val_si.get("kind") == "inspect")
    check_assertion(a_si, "status_complete", val_si.get("status") == "complete")
    check_assertion(a_si, "format_pdf", val_si.get("format", {}).get("type") == "pdf")
    check_assertion(
        a_si,
        "pdf_version_1_4",
        val_si.get("structure", {}).get("pdf", {}).get("version") == "1.4",
        f"version={val_si.get('structure', {}).get('pdf', {}).get('version')!r}",
    )
    check_assertion(a_si, "page_count_3", val_si.get("structure", {}).get("counts", {}).get("pages") == 3)
    check_assertion(a_si, "sha256_matches", val_si.get("file", {}).get("sha256") == f_small["sha256"])
    check_assertion(a_si, "verbose_provenance_present", isinstance(val_si.get("provenance"), list))
    check_assertion(a_si, "zero_body_prose_leaked", all(s not in si_serialized for s in forbidden_small))
    check_assertion(
        a_si,
        "bytes_copied_matches_input",
        small_inspect.get("bytesCopied") == small_inspect.get("byteLength")
        and small_inspect.get("wasmReceivedDelta") == small_inspect.get("byteLength"),
    )
    cases.append(
        {
            "id": "pkg_pdf_digital_small_inspect",
            "fixture": f_small["filename"],
            "verification_ids": ["V-PWA-01", "V-PWA-03", "V-PWA-05"],
            "elapsed_ms": round(float(small_inspect.get("elapsedMs", 0.0)), 2),
            "memory_before_bytes": small_inspect.get("memoryBeforeBytes"),
            "memory_after_bytes": small_inspect.get("memoryAfterBytes"),
            "passed": all(item["passed"] for item in a_si),
            "assertions": a_si,
        }
    )

    for fmt_id, opts in (
        ("markdown_default", None),
        ("markdown_no_markers", {"format": "markdown", "includeMarkers": False}),
        ("text", {"format": "text"}),
        ("json_report_only", {"format": "json"}),
    ):
        payload: dict[str, object] = {
            "type": "extract",
            "fixtureUrl": f"/fixtures/{f_small['filename']}",
            "filename": f_small["filename"],
        }
        if opts is not None:
            payload["options"] = opts
        resp = call_default(payload)
        a_f: list[dict[str, object]] = []
        res_f = resp.get("result", {})
        val_f = res_f.get("value", {}) if isinstance(res_f, dict) else {}
        rep_f = val_f.get("report", {}) if isinstance(val_f, dict) else {}
        check_assertion(a_f, "envelope_ok", res_f.get("ok") is True)
        check_assertion(a_f, "status_complete", rep_f.get("status") == "complete")
        check_assertion(a_f, "page_count_3", rep_f.get("page_count") == 3)
        check_assertion(a_f, "pages_needing_ocr_empty", rep_f.get("pages_needing_ocr") == [])
        if fmt_id == "markdown_default":
            out_f = str(val_f.get("output", ""))
            check_assertion(a_f, "format_markdown", val_f.get("format") == "markdown")
            check_assertion(a_f, "has_page_1_marker", '<!-- bodymatter:v1 <page number="1" origin="native"/> -->' in out_f)
            check_assertion(a_f, "has_page_3_text", "Closing Verification Clause" in out_f)
        elif fmt_id == "markdown_no_markers":
            out_f = str(val_f.get("output", ""))
            check_assertion(a_f, "format_markdown", val_f.get("format") == "markdown")
            check_assertion(a_f, "no_bodymatter_markers", "bodymatter:v1" not in out_f)
            check_assertion(a_f, "has_page_1_text", "Synthetic Policy Overview" in out_f)
        elif fmt_id == "text":
            out_f = str(val_f.get("output", ""))
            check_assertion(a_f, "format_text", val_f.get("format") == "text")
            check_assertion(a_f, "has_text_content", "Regional Resilience Budget" in out_f)
        else:
            check_assertion(a_f, "format_json", val_f.get("format") == "json")
            check_assertion(a_f, "no_output_key_on_json", "output" not in val_f, f"keys={sorted(val_f.keys())}")
            check_assertion(a_f, "report_v3", rep_f.get("schema_version") == 3)
        cases.append(
            {
                "id": f"pkg_pdf_digital_small_extract_{fmt_id}",
                "fixture": f_small["filename"],
                "verification_ids": ["V-PWA-01", "V-PWA-05"],
                "elapsed_ms": round(float(resp.get("elapsedMs", 0.0)), 2),
                "passed": all(item["passed"] for item in a_f),
                "assertions": a_f,
            }
        )

    # 5a-2. Verified PDF version controls: catalog /Version override (1.7) and locked omission (`smoke` & `acceptance`)
    f_ver_override = record_fixture_hash("pdf_catalog_version_override")
    ver_override_resp = call_default(
        {
            "type": "inspect",
            "fixtureUrl": f"/fixtures/{f_ver_override['filename']}",
            "filename": f_ver_override["filename"],
            "options": {"fullHash": True},
        }
    )
    a_vo: list[dict[str, object]] = []
    res_vo = ver_override_resp.get("result", {})
    val_vo = res_vo.get("value", {}) if isinstance(res_vo, dict) else {}
    vo_serialized = json.dumps(val_vo)
    check_assertion(a_vo, "envelope_ok", res_vo.get("ok") is True)
    check_assertion(a_vo, "status_complete", val_vo.get("status") == "complete")
    check_assertion(a_vo, "format_pdf", val_vo.get("format", {}).get("type") == "pdf")
    check_assertion(a_vo, "page_count_1", val_vo.get("structure", {}).get("counts", {}).get("pages") == 1)
    check_assertion(
        a_vo,
        "pdf_version_override_1_7",
        val_vo.get("structure", {}).get("pdf", {}).get("version") == "1.7",
        f"version={val_vo.get('structure', {}).get('pdf', {}).get('version')!r}",
    )
    check_assertion(a_vo, "sha256_matches", val_vo.get("file", {}).get("sha256") == f_ver_override["sha256"])
    check_assertion(
        a_vo,
        "zero_body_prose_leaked",
        "Catalog Version Override Sentinel" not in vo_serialized,
    )
    if suite == "acceptance":
        _, nat_vo, _ = _run_native_json(
            native_binary, "inspect", fixtures_dir / str(f_ver_override["filename"])
        )
        check_assertion(
            a_vo,
            "native_inspect_parity",
            isinstance(nat_vo, dict)
            and _canonical_inspect_projection(val_vo) == _canonical_inspect_projection(nat_vo),
        )
    cases.append(
        {
            "id": "pkg_pdf_catalog_version_override_inspect",
            "fixture": f_ver_override["filename"],
            "verification_ids": ["V-PWA-03", "V-PWA-05"],
            "elapsed_ms": round(float(ver_override_resp.get("elapsedMs", 0.0)), 2),
            "passed": all(item["passed"] for item in a_vo),
            "assertions": a_vo,
        }
    )

    f_locked = record_fixture_hash("pdf_encrypted_locked")
    locked_inspect_resp = call_default(
        {
            "type": "inspect",
            "fixtureUrl": f"/fixtures/{f_locked['filename']}",
            "filename": f_locked["filename"],
            "options": {"fullHash": True},
        }
    )
    a_lk: list[dict[str, object]] = []
    res_lk = locked_inspect_resp.get("result", {})
    val_lk = res_lk.get("value", {}) if isinstance(res_lk, dict) else {}
    lk_pdf_struct = val_lk.get("structure", {}).get("pdf", {})
    check_assertion(a_lk, "envelope_ok", res_lk.get("ok") is True)
    check_assertion(a_lk, "format_pdf", val_lk.get("format", {}).get("type") == "pdf")
    check_assertion(
        a_lk,
        "encrypted_locked",
        val_lk.get("readiness", {}).get("encrypted") == "locked",
        f"encrypted={val_lk.get('readiness', {}).get('encrypted')!r}",
    )
    check_assertion(
        a_lk,
        "pdf_version_omitted_when_locked",
        not isinstance(lk_pdf_struct, dict) or "version" not in lk_pdf_struct,
        f"pdf_struct={lk_pdf_struct!r}",
    )
    check_assertion(
        a_lk,
        "no_secret_sentinel",
        "SECRET_PDF_LOCKED_SENTINEL_9021" not in json.dumps(val_lk),
    )
    if suite == "acceptance":
        _, nat_lk, _ = _run_native_json(
            native_binary, "inspect", fixtures_dir / str(f_locked["filename"])
        )
        check_assertion(
            a_lk,
            "native_inspect_parity",
            isinstance(nat_lk, dict)
            and _canonical_inspect_projection(val_lk) == _canonical_inspect_projection(nat_lk),
        )
    cases.append(
        {
            "id": "pkg_pdf_encrypted_locked_inspect",
            "fixture": f_locked["filename"],
            "verification_ids": ["V-PWA-03", "V-PWA-05"],
            "elapsed_ms": round(float(locked_inspect_resp.get("elapsedMs", 0.0)), 2),
            "passed": all(item["passed"] for item in a_lk),
            "assertions": a_lk,
        }
    )

    # 5b. pdf_mixed_scan_p4_of_5 full + clean slice 1-3
    f_mixed = record_fixture_hash("pdf_mixed_scan_p4_of_5")
    mixed_full = call_default(
        {
            "type": "extract",
            "fixtureUrl": f"/fixtures/{f_mixed['filename']}",
            "filename": f_mixed["filename"],
            "options": {"format": "markdown", "includeMarkers": True},
        }
    )
    a_mf: list[dict[str, object]] = []
    val_mf = mixed_full.get("result", {}).get("value", {})
    rep_mf = val_mf.get("report", {})
    out_mf = str(val_mf.get("output", ""))
    unit_4 = next((u for u in rep_mf.get("content", {}).get("units", []) if u.get("unit_index") == 4), None)
    expected_ocr_marker = (
        '<!-- bodymatter:v1 <page number="4" label="iv" origin="native" '
        'completeness="partial" status="ocr_needed" placeholder="OCR needed."/> -->'
    )
    check_assertion(a_mf, "envelope_ok", mixed_full.get("result", {}).get("ok") is True)
    check_assertion(a_mf, "status_partial", rep_mf.get("status") == "partial")
    check_assertion(a_mf, "page_count_5", rep_mf.get("page_count") == 5)
    check_assertion(a_mf, "pages_needing_ocr_4", rep_mf.get("pages_needing_ocr") == [4])
    check_assertion(a_mf, "unit_4_ocr_needed", unit_4 is not None and unit_4.get("status") == "ocr_needed")
    check_assertion(a_mf, "unit_4_text_null", unit_4 is not None and unit_4.get("text") is None)
    check_assertion(a_mf, "unit_4_label_iv", unit_4 is not None and unit_4.get("label") == "iv")
    check_assertion(a_mf, "exact_col0_adr002_marker", expected_ocr_marker in out_mf.splitlines())
    cases.append(
        {
            "id": "pkg_pdf_mixed_scan_p4_of_5_full",
            "fixture": f_mixed["filename"],
            "verification_ids": ["V-PWA-01", "V-PWA-02", "V-PWA-05"],
            "elapsed_ms": round(float(mixed_full.get("elapsedMs", 0.0)), 2),
            "passed": all(item["passed"] for item in a_mf),
            "assertions": a_mf,
        }
    )

    mixed_slice = call_default(
        {
            "type": "extract",
            "fixtureUrl": f"/fixtures/{f_mixed['filename']}",
            "filename": f_mixed["filename"],
            "options": {"pages": "1-3", "format": "markdown"},
        }
    )
    a_ms: list[dict[str, object]] = []
    rep_ms = mixed_slice.get("result", {}).get("value", {}).get("report", {})
    check_assertion(a_ms, "envelope_ok", mixed_slice.get("result", {}).get("ok") is True)
    check_assertion(a_ms, "status_complete", rep_ms.get("status") == "complete")
    check_assertion(a_ms, "page_count_5", rep_ms.get("page_count") == 5)
    check_assertion(a_ms, "pages_needing_ocr_empty", rep_ms.get("pages_needing_ocr") == [])
    check_assertion(a_ms, "returned_1_to_3", rep_ms.get("selection", {}).get("returned_indices") == [1, 2, 3])
    cases.append(
        {
            "id": "pkg_pdf_mixed_scan_p4_of_5_slice_1_3",
            "fixture": f_mixed["filename"],
            "verification_ids": ["V-PWA-01", "V-PWA-02", "V-PWA-05"],
            "elapsed_ms": round(float(mixed_slice.get("elapsedMs", 0.0)), 2),
            "passed": all(item["passed"] for item in a_ms),
            "assertions": a_ms,
        }
    )

    # 5c. Verified blank, suspect annotated blank, compressed /ObjStm, stress, and 50p slice
    for fid, opts, expected_status, expected_pages, expected_ocr in (
        ("pdf_verified_blank", {"format": "markdown"}, "complete", 3, []),
        ("pdf_suspect_annotated_blank", {"format": "markdown"}, "partial", 2, [2]),
        ("pdf_compressed_objstm", {"format": "markdown"}, "complete", 5, []),
        ("pdf_compressed_stress", {"format": "markdown"}, "complete", 24, []),
        ("pdf_long_50p", {"pages": "25-25", "format": "markdown"}, "complete", 50, []),
    ):
        meta = record_fixture_hash(fid)
        resp = call_default(
            {
                "type": "extract",
                "fixtureUrl": f"/fixtures/{meta['filename']}",
                "filename": meta["filename"],
                "options": opts,
            }
        )
        a_p: list[dict[str, object]] = []
        val_p = resp.get("result", {}).get("value", {})
        rep_p = val_p.get("report", {})
        out_p = str(val_p.get("output", ""))
        mem_after = int(resp.get("memoryAfterBytes", 0))
        check_assertion(a_p, "envelope_ok", resp.get("result", {}).get("ok") is True)
        check_assertion(a_p, f"status_{expected_status}", rep_p.get("status") == expected_status)
        check_assertion(a_p, f"page_count_{expected_pages}", rep_p.get("page_count") == expected_pages)
        check_assertion(a_p, "pages_needing_ocr_matches", rep_p.get("pages_needing_ocr") == expected_ocr)
        check_assertion(a_p, "wasm_memory_within_256mib", mem_after <= R4_MEMORY_THRESHOLD_BYTES)
        if fid == "pdf_verified_blank":
            u2 = next((u for u in rep_p.get("content", {}).get("units", []) if u.get("unit_index") == 2), None)
            check_assertion(a_p, "unit_2_blank", u2 is not None and u2.get("status") == "blank" and u2.get("text") == "")
        elif fid == "pdf_long_50p":
            check_assertion(a_p, "slice_25_marker", "Section 25 Benchmark Marker" in out_p)
        cases.append(
            {
                "id": f"pkg_{fid}",
                "fixture": meta["filename"],
                "verification_ids": ["V-PWA-01", "V-PWA-03", "V-PWA-05"],
                "elapsed_ms": round(float(resp.get("elapsedMs", 0.0)), 2),
                "memory_before_bytes": resp.get("memoryBeforeBytes"),
                "memory_after_bytes": mem_after,
                "passed": all(item["passed"] for item in a_p),
                "assertions": a_p,
            }
        )

    # 6. Pre-copy admission proof (ZERO bytes copied & ZERO WASM memory growth on rejected calls)
    # 6a. Oversize 64 MiB + 1 default ceiling (both inspect and extract) and custom maxInputBytes
    assert_precopy_rejection(
        case_id="pkg_precopy_oversize_default_inspect",
        resp=call_default(
            {
                "type": "inspect",
                "oversizeLength": DEFAULT_BROWSER_MAX_INPUT_BYTES + 1,
                "filename": "oversize_64mib_plus_1.pdf",
            }
        ),
        expected_code="input_too_large",
        expected_field="bytes",
    )
    assert_precopy_rejection(
        case_id="pkg_precopy_oversize_default_extract",
        resp=call_default(
            {
                "type": "extract",
                "oversizeLength": DEFAULT_BROWSER_MAX_INPUT_BYTES + 1,
                "filename": "oversize_64mib_plus_1.pdf",
            }
        ),
        expected_code="input_too_large",
        expected_field="bytes",
    )
    assert_precopy_rejection(
        case_id="pkg_precopy_oversize_override_limit",
        resp=call_default(
            {
                "type": "extract",
                "bytes": list(b"0123456789"),
                "filename": "tiny.txt",
                "options": {"maxInputBytes": 4},
            }
        ),
        expected_code="input_too_large",
        expected_field="bytes",
    )

    # 6b. Non-Uint8Array bytes rejected pre-copy
    for raw_kind in ("null", "undefined", "arraybuffer", "plain_array", "string", "int8array"):
        assert_precopy_rejection(
            case_id=f"pkg_precopy_invalid_bytes_{raw_kind}",
            resp=call_default(
                {
                    "type": "inspect",
                    "rawBytesKind": raw_kind,
                    "filename": "doc.pdf",
                }
            ),
            expected_code="invalid_input",
            expected_field="bytes",
        )

    # 6c. Invalid logical filenames rejected pre-copy (including Windows/NTFS colon separators)
    for label, bad_name_payload in (
        ("empty", {"filename": ""}),
        ("dot", {"filename": "."}),
        ("dotdot", {"filename": ".."}),
        ("slash", {"filename": "../escape.pdf"}),
        ("backslash", {"filename": "dir\\escape.pdf"}),
        ("colon_drive", {"filename": "C:report.pdf"}),
        ("colon_stream", {"filename": "doc.pdf:zone"}),
        ("control_nul", {"filename": "bad\x00name.pdf"}),
        ("non_string", {"rawFilenamePresent": True, "rawFilename": 123}),
    ):
        assert_precopy_rejection(
            case_id=f"pkg_precopy_invalid_filename_{label}",
            resp=call_default(
                {
                    "type": "inspect",
                    "bytes": list(b"hello world"),
                    **bad_name_payload,
                }
            ),
            expected_code="invalid_input",
            expected_field="filename",
            verification_ids=["V-PWA-03", "V-PWA-04", "V-PWA-05"],
        )

    # 6c-2. Accepted Unicode basenames (PDF and UTF-8 text) preserve exact logical basename identity
    for case_id, unicode_name, req_base, expected_phrase in (
        (
            "pkg_unicode_basename_pdf",
            "résumé-東京-2026.pdf",
            {"fixtureUrl": f"/fixtures/{f_small['filename']}"},
            "Synthetic Policy Overview",
        ),
        (
            "pkg_unicode_basename_text",
            "café-über.txt",
            {"bytes": list("Café Zürich résumé line one.\nLine two.\n".encode("utf-8"))},
            "Café Zürich résumé",
        ),
    ):
        u_ins = call_default({"type": "inspect", "filename": unicode_name, **req_base})
        u_ext = call_default(
            {
                "type": "extract",
                "filename": unicode_name,
                "options": {"format": "markdown"},
                **req_base,
            }
        )
        a_u: list[dict[str, object]] = []
        u_ins_res = u_ins.get("result", {})
        u_ins_val = u_ins_res.get("value", {}) if isinstance(u_ins_res, dict) else {}
        u_ext_res = u_ext.get("result", {})
        u_ext_val = u_ext_res.get("value", {}) if isinstance(u_ext_res, dict) else {}
        u_ext_rep = u_ext_val.get("report", {}) if isinstance(u_ext_val, dict) else {}
        check_assertion(a_u, "inspect_envelope_ok", u_ins_res.get("ok") is True)
        check_assertion(a_u, "extract_envelope_ok", u_ext_res.get("ok") is True)
        check_assertion(
            a_u,
            "inspect_file_name_matches",
            u_ins_val.get("file", {}).get("name") == unicode_name,
            f"got={u_ins_val.get('file', {}).get('name')!r}",
        )
        check_assertion(
            a_u,
            "inspect_file_path_matches",
            u_ins_val.get("file", {}).get("path") == unicode_name,
            f"got={u_ins_val.get('file', {}).get('path')!r}",
        )
        check_assertion(
            a_u,
            "extract_file_name_matches",
            u_ext_rep.get("metadata", {}).get("file", {}).get("name") == unicode_name,
        )
        check_assertion(
            a_u,
            "extract_file_path_matches",
            u_ext_rep.get("metadata", {}).get("file", {}).get("path") == unicode_name,
        )
        check_assertion(a_u, "extract_status_complete", u_ext_rep.get("status") == "complete")
        check_assertion(
            a_u,
            "extract_contains_expected_phrase",
            expected_phrase in str(u_ext_val.get("output", "")),
        )
        cases.append(
            {
                "id": case_id,
                "filename": unicode_name,
                "verification_ids": ["V-PWA-03", "V-PWA-04", "V-PWA-05"],
                "elapsed_ms": round(
                    float(u_ins.get("elapsedMs", 0.0)) + float(u_ext.get("elapsedMs", 0.0)),
                    2,
                ),
                "passed": all(item["passed"] for item in a_u),
                "assertions": a_u,
            }
        )

    # 6d. Invalid options rejected pre-copy (including above Number.MAX_SAFE_INTEGER selectors)
    for label, op_type, extra in (
        ("options_null", "inspect", {"rawOptionsKind": "null"}),
        ("options_array", "inspect", {"rawOptionsKind": "array"}),
        ("options_primitive", "extract", {"rawOptionsKind": "primitive"}),
        ("unknown_key", "inspect", {"options": {"bogus": True}}),
        ("max_input_zero", "inspect", {"options": {"maxInputBytes": 0}}),
        ("max_input_over_ceiling", "inspect", {"options": {"maxInputBytes": MAX_BROWSER_INPUT_BYTES + 1}}),
        ("bad_format", "extract", {"options": {"format": "html"}}),
        ("bad_pages_descending", "extract", {"options": {"pages": "5-2"}}),
        (
            "bad_pages_above_max_safe_int",
            "extract",
            {"options": {"pages": str(MAX_JS_SAFE_INTEGER + 1)}},
        ),
        (
            "bad_pages_range_above_max_safe_int",
            "extract",
            {"options": {"pages": f"1-{MAX_JS_SAFE_INTEGER + 1}"}},
        ),
        ("bad_max_chars_zero", "extract", {"options": {"maxChars": 0}}),
        ("bad_max_tokens_negative", "extract", {"options": {"maxTokens": -1}}),
    ):
        expected_field = {
            "options_null": "options",
            "options_array": "options",
            "options_primitive": "options",
            "unknown_key": "bogus",
            "max_input_zero": "maxInputBytes",
            "max_input_over_ceiling": "maxInputBytes",
            "bad_format": "format",
            "bad_pages_descending": "pages",
            "bad_pages_above_max_safe_int": "pages",
            "bad_pages_range_above_max_safe_int": "pages",
            "bad_max_chars_zero": "maxChars",
            "bad_max_tokens_negative": "maxTokens",
        }[label]
        assert_precopy_rejection(
            case_id=f"pkg_precopy_invalid_options_{label}",
            resp=call_default(
                {
                    "type": op_type,
                    "bytes": list(b"hello world"),
                    "filename": "note.txt",
                    **extra,
                }
            ),
            expected_code="invalid_options",
            expected_field=expected_field,
            verification_ids=["V-PWA-05", "V-PWA-06"],
        )

    # 6d-2. Exact Number.MAX_SAFE_INTEGER (`9007199254740991`) selector accepted without IEEE-754 rounding
    max_safe_resp = call_default(
        {
            "type": "extract",
            "fixtureUrl": f"/fixtures/{f_small['filename']}",
            "filename": f_small["filename"],
            "options": {"pages": str(MAX_JS_SAFE_INTEGER), "format": "json"},
        }
    )
    a_msafe: list[dict[str, object]] = []
    res_msafe = max_safe_resp.get("result", {})
    val_msafe = res_msafe.get("value", {}) if isinstance(res_msafe, dict) else {}
    rep_msafe = val_msafe.get("report", {}) if isinstance(val_msafe, dict) else {}
    req_msafe = rep_msafe.get("selection", {}).get("requested", {})
    check_assertion(a_msafe, "transport_ok", max_safe_resp.get("ok") is True)
    check_assertion(a_msafe, "envelope_ok", res_msafe.get("ok") is True)
    check_assertion(a_msafe, "status_complete", rep_msafe.get("status") == "complete")
    check_assertion(a_msafe, "requested_mode_first_n", req_msafe.get("mode") == "first_n")
    check_assertion(
        a_msafe,
        "requested_count_exact_max_safe_integer",
        type(req_msafe.get("count")) is int and req_msafe.get("count") == MAX_JS_SAFE_INTEGER,
        f"requested={req_msafe!r}",
    )
    check_assertion(
        a_msafe,
        "returned_indices_1_to_3",
        rep_msafe.get("selection", {}).get("returned_indices") == [1, 2, 3],
    )
    cases.append(
        {
            "id": "pkg_pages_max_safe_integer_accepted",
            "fixture": f_small["filename"],
            "verification_ids": ["V-PWA-05", "V-PWA-06"],
            "elapsed_ms": round(float(max_safe_resp.get("elapsedMs", 0.0)), 2),
            "passed": all(item["passed"] for item in a_msafe),
            "assertions": a_msafe,
        }
    )

    # 7. Representative Office/CSV/JSON/Raster checks (`smoke`) or FULL 12-format + PDF/iWork/adversarial corpus (`acceptance`)
    smoke_parity_specs = [
        ("parity_docx", "office_docs", "complete", "Rich Office Extraction Title"),
        ("parity_xlsx", "spreadsheets", "partial", ""),
        ("parity_csv", None, "partial", "Zürich North"),
        ("parity_json", None, "partial", "unicode_version"),
        ("raster_control_png", "images", "unsupported", ""),
    ]
    acceptance_parity_specs = [
        ("parity_docx", "office_docs", "complete", "Rich Office Extraction Title"),
        ("parity_doc", "office_docs", "complete", "Legacy Contract Heading"),
        ("parity_xlsx", "spreadsheets", "partial", ""),
        ("parity_xls", "spreadsheets", "partial", ""),
        ("parity_pptx", "presentations", "complete", "Slide Two Findings"),
        ("parity_odt", "office_docs", "complete", "OpenDocument Heading"),
        ("parity_ods", "spreadsheets", "partial", ""),
        ("parity_odp", "presentations", "complete", "ODP Slide One"),
        ("parity_rtf", "office_docs", "complete", "Synthetic RTF Briefing"),
        ("parity_epub", "ebooks", "partial", ""),
        ("parity_csv", None, "partial", "Zürich North"),
        ("parity_json", None, "partial", "unicode_version"),
        ("raster_control_png", "images", "unsupported", ""),
        ("raster_control_jpg", "images", "unsupported", ""),
    ]
    selected_parity = acceptance_parity_specs if suite == "acceptance" else smoke_parity_specs
    if suite == "acceptance" and (not native_binary.is_file() or not os.access(native_binary, os.X_OK)):
        raise FileNotFoundError(
            f"acceptance suite requires executable native binary for parity checks: {rel_path(native_binary)}"
        )

    for fid, expected_fmt, expected_status, needle in selected_parity:
        meta = record_fixture_hash(fid)
        ins_resp = call_default(
            {
                "type": "inspect",
                "fixtureUrl": f"/fixtures/{meta['filename']}",
                "filename": meta["filename"],
                "options": {"fullHash": True},
            }
        )
        ext_resp = call_default(
            {
                "type": "extract",
                "fixtureUrl": f"/fixtures/{meta['filename']}",
                "filename": meta["filename"],
                "options": {"format": "markdown", "fullHash": True},
            }
        )
        a_par: list[dict[str, object]] = []
        ins_val = ins_resp.get("result", {}).get("value", {})
        ext_val = ext_resp.get("result", {}).get("value", {})
        ext_rep = ext_val.get("report", {})
        check_assertion(a_par, "inspect_ok", ins_resp.get("result", {}).get("ok") is True)
        check_assertion(a_par, "extract_ok", ext_resp.get("result", {}).get("ok") is True)
        if expected_fmt is not None:
            check_assertion(
                a_par,
                f"format_{expected_fmt}",
                ins_val.get("format", {}).get("type") == expected_fmt,
                f"got={ins_val.get('format', {}).get('type')}",
            )
        check_assertion(
            a_par,
            f"extract_status_{expected_status}",
            ext_rep.get("status") == expected_status,
            f"got={ext_rep.get('status')}",
        )
        if needle:
            check_assertion(
                a_par,
                "contains_expected_phrase",
                needle in str(ext_val.get("output", "")),
                f"needle={needle!r}",
            )
        if fid.startswith("raster_"):
            has_ocr = any(d.get("code") == "needs_ocr" for d in ext_rep.get("diagnostics", []))
            check_assertion(a_par, "raster_needs_ocr_diagnostic", has_ocr)

        if suite == "acceptance":
            fixture_path = fixtures_dir / str(meta["filename"])
            _, nat_ins, _ = _run_native_json(native_binary, "inspect", fixture_path)
            _, nat_ext, _ = _run_native_json(native_binary, "extract", fixture_path)
            check_assertion(
                a_par,
                "native_inspect_parity",
                isinstance(nat_ins, dict)
                and _canonical_inspect_projection(ins_val) == _canonical_inspect_projection(nat_ins),
            )
            check_assertion(
                a_par,
                "native_extract_parity",
                isinstance(nat_ext, dict)
                and _canonical_extract_projection(ext_rep) == _canonical_extract_projection(nat_ext),
            )

        cases.append(
            {
                "id": f"pkg_parity_{fid}",
                "fixture": meta["filename"],
                "verification_ids": ["V-PWA-05"],
                "elapsed_ms": round(
                    float(ins_resp.get("elapsedMs", 0.0)) + float(ext_resp.get("elapsedMs", 0.0)),
                    2,
                ),
                "passed": all(item["passed"] for item in a_par),
                "assertions": a_par,
            }
        )

    # 8. Extended acceptance corpus: remaining PDFs, iWork, adversarial, reload, and warm p50/p95 benchmarks
    if suite == "acceptance":
        extended_pdfs = [
            ("pdf_labeled_digital", "complete", 5, []),
            ("pdf_all_scanned", "partial", 2, [1, 2]),
            ("pdf_short_text_digital", "complete", 2, []),
            ("pdf_hostile_gfm", "complete", 2, []),
            ("pdf_encrypted_locked", "failed", None, None),
            ("pdf_encrypted_empty_password", None, None, None),
            ("pdf_cyclic_pages", "failed", None, None),
            ("pdf_malformed_truncated", "failed", None, None),
            ("pdf_incremental_update", "complete", 3, []),
            ("pdf_quality_oracle", "complete", 3, []),
        ]
        for fid, expected_status, expected_pages, expected_ocr in extended_pdfs:
            meta = record_fixture_hash(fid)
            ins_resp = call_default(
                {
                    "type": "inspect",
                    "fixtureUrl": f"/fixtures/{meta['filename']}",
                    "filename": meta["filename"],
                }
            )
            ext_resp = call_default(
                {
                    "type": "extract",
                    "fixtureUrl": f"/fixtures/{meta['filename']}",
                    "filename": meta["filename"],
                    "options": {"format": "markdown"},
                }
            )
            a_ep: list[dict[str, object]] = []
            ins_val = ins_resp.get("result", {}).get("value", {})
            ext_val = ext_resp.get("result", {}).get("value", {})
            ext_rep = ext_val.get("report", {})
            ext_out = str(ext_val.get("output", ""))
            check_assertion(a_ep, "inspect_envelope_ok", ins_resp.get("result", {}).get("ok") is True)
            check_assertion(a_ep, "extract_envelope_ok", ext_resp.get("result", {}).get("ok") is True)
            if expected_status is not None:
                check_assertion(a_ep, f"status_{expected_status}", ext_rep.get("status") == expected_status)
            if expected_pages is not None:
                check_assertion(a_ep, f"page_count_{expected_pages}", ext_rep.get("page_count") == expected_pages)
            if expected_ocr is not None:
                check_assertion(a_ep, "pages_needing_ocr_matches", ext_rep.get("pages_needing_ocr") == expected_ocr)
            if fid == "pdf_encrypted_locked":
                lk_pdf = ins_val.get("structure", {}).get("pdf", {})
                check_assertion(a_ep, "encrypted_locked", ins_val.get("readiness", {}).get("encrypted") == "locked")
                check_assertion(
                    a_ep,
                    "pdf_version_omitted_when_locked",
                    not isinstance(lk_pdf, dict) or "version" not in lk_pdf,
                    f"pdf_struct={lk_pdf!r}",
                )
                check_assertion(a_ep, "no_secret_sentinel", "SECRET_PDF_LOCKED_SENTINEL_9021" not in json.dumps(ins_val))
            elif fid == "pdf_encrypted_empty_password":
                check_assertion(a_ep, "encrypted_accessible", ins_val.get("readiness", {}).get("encrypted") == "accessible")
                check_assertion(a_ep, "no_accessible_sentinel", "ACCESSIBLE_ENCRYPTED_PROSE_SENTINEL_3141" not in json.dumps(ins_val))
            elif fid == "pdf_hostile_gfm":
                check_assertion(a_ep, "escapes_script_tag", "<script>alert(1)</script>" not in ext_out)
                check_assertion(a_ep, "strips_javascript_href", "](javascript:" not in ext_out.lower())
                check_assertion(a_ep, "retains_https_link", "https://example.com/docs" in ext_out)
            elif fid == "pdf_quality_oracle":
                oracle_path = fixtures_dir / str(meta["filename"])
                nat_md_rc, nat_md_out, nat_md_err = _run_native_markdown(native_binary, oracle_path)
                nat_json_rc, nat_json_rep, _ = _run_native_json(native_binary, "extract", oracle_path)
                oracle_locators = (
                    '<!-- bodymatter:v1 <page number="1" origin="native"/> -->',
                    '<!-- bodymatter:v1 <page number="2" origin="native"/> -->',
                    '<!-- bodymatter:v1 <page number="3" origin="native"/> -->',
                )
                oracle_table_lines = (
                    "Climate Exposure Matrix",
                    "| Hazard | Baseline | Projected | Confidence |",
                    "| --- | --- | --- | --- |",
                    "| Heatwave | 12 days | 28 days | High |",
                    "| Flooding | 4 events | 9 events | Medium |",
                    "| Drought | 2 months | 5 months | High |",
                )
                oracle_link = "https://example.com/climate-table"
                oracle_non_ascii = (
                    "Café",
                    "naïve",
                    "résumé",
                    "über",
                    "señor",
                    "—",
                    "£120",
                    "€450",
                    "Zürich",
                    "München",
                )
                oracle_headings = (
                    "Two-Column Quality Oracle",
                    "Left Column Overview",
                    "Right Column Findings",
                )

                check_assertion(a_ep, "native_markdown_exit_0", nat_md_rc == 0, f"rc={nat_md_rc} err={nat_md_err[:120]}")
                check_assertion(a_ep, "native_json_exit_0", nat_json_rc == 0 and isinstance(nat_json_rep, dict))

                worker_locators_ok = all(tok in ext_out for tok in oracle_locators)
                native_locators_ok = all(tok in nat_md_out for tok in oracle_locators)
                worker_table_ok = all(tok in ext_out for tok in oracle_table_lines)
                native_table_ok = all(tok in nat_md_out for tok in oracle_table_lines)
                worker_link_ok = oracle_link in ext_out
                native_link_ok = oracle_link in nat_md_out
                worker_non_ascii_ok = all(tok in ext_out for tok in oracle_non_ascii)
                native_non_ascii_ok = all(tok in nat_md_out for tok in oracle_non_ascii)
                worker_headings_ok = all(tok in ext_out for tok in oracle_headings)
                native_headings_ok = all(tok in nat_md_out for tok in oracle_headings)

                check_assertion(a_ep, "worker_oracle_physical_locators", worker_locators_ok)
                check_assertion(a_ep, "native_oracle_physical_locators", native_locators_ok)
                check_assertion(a_ep, "worker_oracle_two_column_headings", worker_headings_ok)
                check_assertion(a_ep, "native_oracle_two_column_headings", native_headings_ok)
                check_assertion(a_ep, "worker_oracle_gfm_table", worker_table_ok)
                check_assertion(a_ep, "native_oracle_gfm_table", native_table_ok)
                check_assertion(a_ep, "worker_oracle_https_link", worker_link_ok, oracle_link)
                check_assertion(a_ep, "native_oracle_https_link", native_link_ok, oracle_link)
                check_assertion(a_ep, "worker_oracle_non_ascii", worker_non_ascii_ok)
                check_assertion(a_ep, "native_oracle_non_ascii", native_non_ascii_ok)

                md_exact_match = ext_out == nat_md_out
                report_exact_match = (
                    isinstance(nat_json_rep, dict)
                    and _canonical_extract_projection(ext_rep)
                    == _canonical_extract_projection(nat_json_rep)
                )
                deviations: list[str] = []
                if not md_exact_match:
                    deviations.append(
                        f"markdown_mismatch: worker_len={len(ext_out)} native_len={len(nat_md_out)}"
                    )
                if not report_exact_match:
                    deviations.append("canonical_extract_report_projection_mismatch")

                check_assertion(
                    a_ep,
                    "native_vs_worker_markdown_exact_match",
                    md_exact_match,
                    "; ".join(deviations) if deviations else "exact match",
                )
                check_assertion(
                    a_ep,
                    "native_vs_worker_canonical_report_match",
                    report_exact_match,
                )
                quality_comparison = {
                    "fixture": meta["filename"],
                    "input_sha256": meta["sha256"],
                    "native_markdown_exit_code": nat_md_rc,
                    "native_markdown_sha256": sha256_bytes(nat_md_out.encode("utf-8")),
                    "worker_markdown_sha256": sha256_bytes(ext_out.encode("utf-8")),
                    "markdown_exact_match": md_exact_match,
                    "canonical_report_exact_match": report_exact_match,
                    "checks": {
                        "worker_physical_locators": worker_locators_ok,
                        "native_physical_locators": native_locators_ok,
                        "worker_two_column_headings": worker_headings_ok,
                        "native_two_column_headings": native_headings_ok,
                        "worker_gfm_table": worker_table_ok,
                        "native_gfm_table": native_table_ok,
                        "worker_https_link": worker_link_ok,
                        "native_https_link": native_link_ok,
                        "worker_non_ascii": worker_non_ascii_ok,
                        "native_non_ascii": native_non_ascii_ok,
                    },
                    "deviations": deviations,
                }
            cases.append(
                {
                    "id": f"pkg_acceptance_{fid}",
                    "fixture": meta["filename"],
                    "verification_ids": ["V-PWA-02", "V-PWA-03", "V-PWA-05", "V-PWA-06"],
                    "elapsed_ms": round(
                        float(ins_resp.get("elapsedMs", 0.0)) + float(ext_resp.get("elapsedMs", 0.0)),
                        2,
                    ),
                    "passed": all(item["passed"] for item in a_ep),
                    "assertions": a_ep,
                }
            )

        # iWork & adversarial controls
        for fid, expected_status in (
            ("iwork_raster_only", "partial"),
            ("iwork_pdf_only", "partial"),
            ("iwork_both_present", "partial"),
            ("iwork_image_only", "unsupported"),
            ("iwork_corrupt_preview", None),
            ("adversarial_duplicate_zip_docx", "failed"),
            ("adversarial_entry_cap_zip", None),
            ("adversarial_zip_bomb", None),
            ("adversarial_workbook_wide_xlsb", "partial"),
        ):
            meta = record_fixture_hash(fid)
            ins_resp = call_default(
                {
                    "type": "inspect",
                    "fixtureUrl": f"/fixtures/{meta['filename']}",
                    "filename": meta["filename"],
                }
            )
            ext_resp = call_default(
                {
                    "type": "extract",
                    "fixtureUrl": f"/fixtures/{meta['filename']}",
                    "filename": meta["filename"],
                    "options": {"format": "markdown"},
                }
            )
            a_adv: list[dict[str, object]] = []
            ins_val = ins_resp.get("result", {}).get("value", {})
            ext_rep = ext_resp.get("result", {}).get("value", {}).get("report", {})
            check_assertion(a_adv, "inspect_envelope_ok", ins_resp.get("result", {}).get("ok") is True)
            check_assertion(a_adv, "extract_envelope_ok", ext_resp.get("result", {}).get("ok") is True)
            if expected_status is not None:
                check_assertion(a_adv, f"status_{expected_status}", ext_rep.get("status") == expected_status)
            if fid in {"iwork_pdf_only", "iwork_both_present"}:
                check_assertion(a_adv, "pdf_fields_omitted_on_outer_iwork", "page_count" not in ext_rep and "pages_needing_ocr" not in ext_rep)
            if fid in {"adversarial_entry_cap_zip", "adversarial_zip_bomb"}:
                check_assertion(a_adv, "admission_rejected_status", ins_val.get("status") in {"failed", "partial"})
            cases.append(
                {
                    "id": f"pkg_acceptance_{fid}",
                    "fixture": meta["filename"],
                    "verification_ids": ["V-PWA-04", "V-PWA-05"],
                    "passed": all(item["passed"] for item in a_adv),
                    "assertions": a_adv,
                }
            )

        # Packaged-browser size boundary controls (V-PWA-04/05): exact 16 MiB limit vs 16 MiB + 1
        if boundary_dir is None or boundary_inputs is None:
            raise RuntimeError("acceptance suite requires staged 16 MiB synthetic boundary inputs")
        for spec_id, expected_len, kind, filename in SYNTHETIC_BOUNDARY_SPECS:
            b_meta = boundary_inputs[spec_id]
            b_path = boundary_dir / filename
            is_above_limit = expected_len > READER_RANGE_LIMIT_BYTES
            ext_opts: dict[str, object] = (
                {"format": "json", "pages": "1-2"} if kind == "text" else {"format": "json"}
            )
            nat_ext_args = ["--pages", "1-2"] if kind == "text" else None

            b_ins_resp = call_default(
                {
                    "type": "inspect",
                    "fixtureUrl": f"/boundary/{filename}",
                    "filename": filename,
                }
            )
            b_ext_resp = call_default(
                {
                    "type": "extract",
                    "fixtureUrl": f"/boundary/{filename}",
                    "filename": filename,
                    "options": ext_opts,
                }
            )
            _, nat_b_ins, _ = _run_native_json(native_binary, "inspect", b_path)
            _, nat_b_ext, _ = _run_native_json(native_binary, "extract", b_path, nat_ext_args)

            a_bd: list[dict[str, object]] = []
            b_ins_res = b_ins_resp.get("result", {})
            b_ext_res = b_ext_resp.get("result", {})
            b_ins_val = b_ins_res.get("value", {}) if isinstance(b_ins_res, dict) else {}
            b_ext_val = b_ext_res.get("value", {}) if isinstance(b_ext_res, dict) else {}
            b_ext_rep = b_ext_val.get("report", {}) if isinstance(b_ext_val, dict) else {}
            b_mem_after = max(
                int(b_ins_resp.get("memoryAfterBytes", 0)),
                int(b_ext_resp.get("memoryAfterBytes", 0)),
            )

            check_assertion(a_bd, "inspect_envelope_ok", b_ins_res.get("ok") is True)
            check_assertion(a_bd, "extract_envelope_ok", b_ext_res.get("ok") is True)
            check_assertion(
                a_bd,
                "byte_length_matches_spec",
                b_ins_resp.get("byteLength") == expected_len and b_ext_resp.get("byteLength") == expected_len,
                f"expected={expected_len} ins={b_ins_resp.get('byteLength')} ext={b_ext_resp.get('byteLength')}",
            )
            check_assertion(
                a_bd,
                "wasm_memory_within_256mib",
                b_mem_after <= R4_MEMORY_THRESHOLD_BYTES,
                f"memory_after={b_mem_after}",
            )
            check_assertion(
                a_bd,
                "native_inspect_parity",
                isinstance(nat_b_ins, dict)
                and _canonical_inspect_projection(b_ins_val) == _canonical_inspect_projection(nat_b_ins)
                and _canonical_diagnostics(b_ins_val) == _canonical_diagnostics(nat_b_ins),
            )
            check_assertion(
                a_bd,
                "native_extract_parity",
                isinstance(nat_b_ext, dict)
                and _canonical_extract_projection(b_ext_rep) == _canonical_extract_projection(nat_b_ext)
                and _canonical_diagnostics(b_ext_rep) == _canonical_diagnostics(nat_b_ext),
            )

            ins_diags = _canonical_diagnostics(b_ins_val)
            ext_diags = _canonical_diagnostics(b_ext_rep)
            ext_sel = b_ext_rep.get("selection", {}) if isinstance(b_ext_rep.get("selection"), dict) else {}
            if kind == "json" and not is_above_limit:
                check_assertion(a_bd, "json_16mib_inspect_complete", b_ins_val.get("status") == "complete")
                check_assertion(a_bd, "json_16mib_extract_admitted", ext_sel.get("returned_indices") == [1])
                check_assertion(
                    a_bd,
                    "json_16mib_available_exact",
                    ext_sel.get("available", {}).get("completeness") == "exact",
                )
                check_assertion(
                    a_bd,
                    "json_16mib_no_range_cap_error",
                    not any("per-range byte cap exceeded" in str(d.get("message", "")) for d in ext_diags),
                )
            elif kind == "json" and is_above_limit:
                check_assertion(a_bd, "json_over_16mib_inspect_complete", b_ins_val.get("status") == "complete")
                check_assertion(a_bd, "json_over_16mib_extract_partial", b_ext_rep.get("status") == "partial")
                check_assertion(a_bd, "json_over_16mib_omitted_partial_failure", ext_sel.get("omitted") == "partial_failure")
                check_assertion(a_bd, "json_over_16mib_returned_empty", ext_sel.get("returned_indices") == [])
                check_assertion(
                    a_bd,
                    "json_over_16mib_range_cap_diagnostic",
                    any(
                        d.get("code") == "json"
                        and "per-range byte cap exceeded" in str(d.get("message", ""))
                        for d in ext_diags
                    ),
                    f"ext_diags={ext_diags}",
                )
            elif kind == "text" and not is_above_limit:
                check_assertion(a_bd, "text_16mib_inspect_complete", b_ins_val.get("status") == "complete")
                check_assertion(
                    a_bd,
                    "text_16mib_inspect_lines_counted",
                    isinstance(b_ins_val.get("structure", {}).get("counts", {}).get("lines"), int)
                    and b_ins_val["structure"]["counts"]["lines"] > 0,
                )
                check_assertion(a_bd, "text_16mib_extract_complete", b_ext_rep.get("status") == "complete")
                check_assertion(
                    a_bd,
                    "text_16mib_available_exact",
                    ext_sel.get("available", {}).get("completeness") == "exact",
                )
                check_assertion(a_bd, "text_16mib_returned_1_2", ext_sel.get("returned_indices") == [1, 2])
                check_assertion(
                    a_bd,
                    "text_16mib_no_metadata_cap_diag",
                    not any(d.get("code") == "metadata_cap_exceeded" for d in ins_diags),
                )
            else:
                check_assertion(a_bd, "text_over_16mib_inspect_partial", b_ins_val.get("status") == "partial")
                check_assertion(
                    a_bd,
                    "text_over_16mib_inspect_cap_diag",
                    any(
                        d.get("code") == "metadata_cap_exceeded"
                        and "per-range byte cap exceeded" in str(d.get("message", ""))
                        for d in ins_diags
                    ),
                    f"ins_diags={ins_diags}",
                )
                check_assertion(a_bd, "text_over_16mib_extract_partial", b_ext_rep.get("status") == "partial")
                check_assertion(
                    a_bd,
                    "text_over_16mib_available_partial",
                    ext_sel.get("available", {}).get("completeness") == "partial",
                )
                check_assertion(a_bd, "text_over_16mib_omitted_safety_limit", ext_sel.get("omitted") == "safety_limit")
                check_assertion(a_bd, "text_over_16mib_returned_1_2", ext_sel.get("returned_indices") == [1, 2])

            cases.append(
                {
                    "id": f"pkg_boundary_{spec_id}",
                    "fixture": filename,
                    "input_sha256": b_meta["sha256"],
                    "size_bytes": expected_len,
                    "verification_ids": ["V-PWA-04", "V-PWA-05"],
                    "elapsed_ms": round(
                        float(b_ins_resp.get("elapsedMs", 0.0)) + float(b_ext_resp.get("elapsedMs", 0.0)),
                        2,
                    ),
                    "memory_after_bytes": b_mem_after,
                    "passed": all(item["passed"] for item in a_bd),
                    "assertions": a_bd,
                }
            )

        # Matched Wave 1 browser WASM linear-memory R4 resource checks (V-PWA-03/05)
        browser_r4_probe, wave1_pkg_cases = run_browser_wave1_r4_phases(
            call_default,
            wave1_inputs,
            case_prefix="pkg",
            require_wave1_hash_match=True,
        )
        cases.extend(wave1_pkg_cases)

        # Repeated calls & fresh worker reload check
        w_reload = spawn_worker()
        try:
            r_init = call_on(
                w_reload,
                {"type": "init", "mode": "package", "initKind": "default", "moduleUrl": "/dist/index.mjs"},
            )
            r_c1 = call_on(
                w_reload,
                {
                    "type": "extract",
                    "fixtureUrl": f"/fixtures/{f_small['filename']}",
                    "filename": f_small["filename"],
                    "options": {"format": "json"},
                },
            )
            r_c2 = call_on(
                w_reload,
                {
                    "type": "extract",
                    "fixtureUrl": f"/fixtures/{f_small['filename']}",
                    "filename": f_small["filename"],
                    "options": {"format": "json"},
                },
            )
            a_rl: list[dict[str, object]] = []
            check_assertion(a_rl, "reload_init_ok", r_init.get("ok") is True)
            check_assertion(a_rl, "repeat_call_1_ok", r_c1.get("result", {}).get("ok") is True)
            check_assertion(a_rl, "repeat_call_2_ok", r_c2.get("result", {}).get("ok") is True)
            check_assertion(
                a_rl,
                "repeat_calls_identical",
                r_c1.get("result") == r_c2.get("result"),
            )
            cases.append(
                {
                    "id": "pkg_worker_reload_and_repeat_calls",
                    "fixture": f_small["filename"],
                    "verification_ids": ["V-PWA-05"],
                    "passed": all(item["passed"] for item in a_rl),
                    "assertions": a_rl,
                }
            )
        finally:
            terminate_worker(w_reload)

        # V-PWA-06 warm p50/p95 timing benchmarks (5 warm-ups + 21 measured runs with individual samples)
        bench_specs: list[tuple[str, str, str, str, int, dict[str, object]]] = []
        for bench_id, fid, opts in (
            ("bench_pdf_digital_small", "pdf_digital_small", {"format": "markdown"}),
            ("bench_pdf_long_50p_slice_25", "pdf_long_50p", {"pages": "25-25", "format": "markdown"}),
            ("bench_pdf_compressed_objstm", "pdf_compressed_objstm", {"format": "markdown"}),
            ("bench_pdf_quality_oracle", "pdf_quality_oracle", {"format": "markdown"}),
        ):
            meta = record_fixture_hash(fid)
            bench_specs.append(
                (
                    bench_id,
                    str(meta["filename"]),
                    f"/fixtures/{meta['filename']}",
                    str(meta["sha256"]),
                    int(meta["size_bytes"]),
                    opts,
                )
            )
        for bench_id, w1_name, opts in (
            ("bench_wave1_compressed_objstm", "compressed_objstm.pdf", {"format": "markdown"}),
            (
                "bench_wave1_compressed_high_ratio_slice_1",
                "compressed_high_ratio.pdf",
                {"pages": "1-1", "format": "markdown"},
            ),
        ):
            w1_meta = wave1_inputs[w1_name]
            bench_specs.append(
                (
                    bench_id,
                    w1_name,
                    f"/wave1/{w1_name}",
                    str(w1_meta["sha256"]),
                    int(w1_meta["size_bytes"]),
                    opts,
                )
            )

        for bench_id, b_filename, b_url, b_sha256, b_size_bytes, opts in bench_specs:
            b_resp = call_default(
                {
                    "type": "benchmark",
                    "operation": "extract",
                    "fixtureUrl": b_url,
                    "filename": b_filename,
                    "options": opts,
                    "warmup": 5,
                    "iterations": 21,
                }
            )
            a_b: list[dict[str, object]] = []
            samples_ms = b_resp.get("samplesMs")
            expected_total_copied = b_size_bytes * (5 + 21)
            check_assertion(a_b, "benchmark_ok", b_resp.get("ok") is True and b_resp.get("lastResultOk") is True)
            check_assertion(
                a_b,
                "benchmark_samples_count_21",
                isinstance(samples_ms, list) and len(samples_ms) == 21,
                f"len={len(samples_ms) if isinstance(samples_ms, list) else None}",
            )
            check_assertion(
                a_b,
                "benchmark_bytes_copied_exact",
                b_resp.get("bytesCopiedDelta") == expected_total_copied
                and b_resp.get("wasmReceivedDelta") == expected_total_copied,
                f"copied_delta={b_resp.get('bytesCopiedDelta')} wasm_delta={b_resp.get('wasmReceivedDelta')} expected={expected_total_copied}",
            )
            check_assertion(
                a_b,
                "benchmark_memory_within_256mib",
                int(b_resp.get("peakMemoryBytes", 0)) <= R4_MEMORY_THRESHOLD_BYTES,
            )
            benchmarks.append(
                {
                    "id": bench_id,
                    "fixture": b_filename,
                    "input_sha256": b_sha256,
                    "input_size_bytes": b_size_bytes,
                    "options": opts,
                    "warmup": b_resp.get("warmup"),
                    "iterations": b_resp.get("iterations"),
                    "samples_ms": samples_ms,
                    "p50_ms": b_resp.get("p50Ms"),
                    "p95_ms": b_resp.get("p95Ms"),
                    "min_ms": b_resp.get("minMs"),
                    "max_ms": b_resp.get("maxMs"),
                    "mean_ms": b_resp.get("meanMs"),
                    "memory_before_bytes": b_resp.get("memoryBeforeBytes"),
                    "memory_after_bytes": b_resp.get("memoryAfterBytes"),
                    "peak_memory_bytes": b_resp.get("peakMemoryBytes"),
                    "bytes_copied_per_call": b_resp.get("bytesCopiedPerCall"),
                    "bytes_copied_total": b_resp.get("bytesCopiedTotal"),
                    "bytes_copied_delta": b_resp.get("bytesCopiedDelta"),
                    "wasm_received_delta": b_resp.get("wasmReceivedDelta"),
                }
            )
            cases.append(
                {
                    "id": f"pkg_{bench_id}",
                    "fixture": b_filename,
                    "input_sha256": b_sha256,
                    "verification_ids": ["V-PWA-06"],
                    "p50_ms": b_resp.get("p50Ms"),
                    "p95_ms": b_resp.get("p95Ms"),
                    "passed": all(item["passed"] for item in a_b),
                    "assertions": a_b,
                }
            )

    final_mem = call_default({"type": "memory"})
    final_memory_bytes = int(final_mem.get("memoryBytes", peak_memory_bytes))

    telemetry: dict[str, object] = {
        "cold_init_ms": cold_init_ms,
        "initial_wasm_memory_bytes": initial_memory_bytes,
        "final_wasm_memory_bytes": final_memory_bytes,
        "peak_wasm_memory_bytes": peak_memory_bytes,
        "total_copied_bytes": final_mem.get("totalCopiedBytes"),
        "wasm_received_bytes": final_mem.get("wasmReceivedBytes"),
    }
    if browser_r4_probe is not None:
        telemetry["browser_r4_probe"] = browser_r4_probe
    if quality_comparison is not None:
        telemetry["quality_comparison"] = quality_comparison
    if benchmarks:
        telemetry["benchmarks"] = benchmarks

    return telemetry, cases, used_fixture_hashes


def run_worker_verification(
    mode: str,
    run_id: str,
    suite: str,
    native_binary: Path,
) -> dict[str, object]:
    """Orchestrate fixture staging, loopback server, headless Playwright worker checks, and native R4 probe."""
    validated_run_id = validate_run_id(run_id)
    run_root = VERIFICATION_ROOT / validated_run_id
    fixtures_dir = run_root / "fixtures"
    dist_dir = run_root / "dist" / mode
    verify_dir = run_root / "verify"
    dogfood_dir = run_root / "dogfood"
    verify_dir.mkdir(parents=True, exist_ok=True)
    if suite == "dogfood":
        dogfood_dir.mkdir(parents=True, exist_ok=True)

    required_entry = "index.mjs" if mode == "package" else "glassbox_wasm.js"
    if not dist_dir.is_dir() or not (dist_dir / required_entry).is_file():
        raise FileNotFoundError(
            f"built `{mode}` dist directory missing `{required_entry}` at {rel_path(dist_dir)}; "
            f"run `python3 -B extensionalities/scripts/wasm/build.py {mode} --run-id {validated_run_id}` first"
        )

    if suite == "acceptance" and (not native_binary.is_file() or not os.access(native_binary, os.X_OK)):
        raise FileNotFoundError(
            f"acceptance suite requires an executable native `glassbox` binary at {rel_path(native_binary)} "
            "(browser-only CI without native binary is permitted only for `--mode core` or `--suite smoke`)"
        )

    manifest = ensure_fixtures_staged(validated_run_id, fixtures_dir)
    fixture_records = manifest["fixtures"]
    fixture_index = {entry["id"]: entry for entry in fixture_records}
    allowed_fixture_names = {entry["filename"] for entry in fixture_records}

    wave1_dir, wave1_inputs = resolve_wave1_baseline_inputs(run_root)
    allowed_wave1_names = set(WAVE1_EXPECTED_HASHES.keys())

    boundary_dir: Path | None = None
    boundary_inputs: dict[str, dict[str, object]] | None = None
    allowed_boundary_names: set[str] | None = None
    if mode == "package" and suite == "acceptance":
        boundary_dir = run_root / "boundary"
        boundary_inputs = stage_synthetic_boundary_inputs(boundary_dir)
        allowed_boundary_names = {str(item["filename"]) for item in boundary_inputs.values()}

    dist_assets = collect_dist_assets(dist_dir)

    from playwright.sync_api import sync_playwright

    server, thread, request_log = start_loopback_server(
        dist_dir=dist_dir,
        fixtures_dir=fixtures_dir,
        allowed_fixture_names=allowed_fixture_names,
        wave1_dir=wave1_dir,
        allowed_wave1_names=allowed_wave1_names,
        boundary_dir=boundary_dir,
        allowed_boundary_names=allowed_boundary_names,
    )
    port = server.server_address[1]
    origin = f"http://127.0.0.1:{port}"

    blocked_external_requests: list[dict[str, object]] = []
    console_errors: list[dict[str, object]] = []
    console_warnings: list[dict[str, object]] = []
    page_errors: list[str] = []
    failed_requests: list[dict[str, object]] = []
    unexpected_http_responses: list[dict[str, object]] = []
    expected_synthetic_404_events: list[dict[str, object]] = []
    worker_errors: list[dict[str, object]] = []

    try:
        with sync_playwright() as p:
            browser, browser_info = launch_headless_chromium(p)
            try:
                context = browser.new_context()

                def route_guard(route: object) -> None:
                    req = route.request
                    parsed = urllib.parse.urlsplit(req.url)
                    is_local = (
                        parsed.scheme == "http"
                        and parsed.hostname == "127.0.0.1"
                        and parsed.port == port
                    )
                    if is_local:
                        route.continue_()
                    else:
                        blocked_external_requests.append(
                            {
                                "url": req.url,
                                "method": req.method,
                                "resource_type": req.resource_type,
                            }
                        )
                        route.abort("blockedbyclient")

                context.route("**/*", route_guard)
                page = context.new_page()

                def on_console(msg: object) -> None:
                    loc = getattr(msg, "location", None) or {}
                    loc_url = str(loc.get("url", "")) if isinstance(loc, dict) else ""
                    if msg.type == "error":
                        if any(
                            p_path in loc_url or p_path in msg.text
                            for p_path in EXPECTED_SYNTHETIC_404_PATHS
                        ):
                            expected_synthetic_404_events.append(
                                {"kind": "console", "url": loc_url, "text": msg.text}
                            )
                        else:
                            console_errors.append({"type": msg.type, "text": msg.text, "url": loc_url})
                    elif msg.type == "warning":
                        console_warnings.append({"type": msg.type, "text": msg.text})

                def on_response(resp: object) -> None:
                    if resp.status < 400:
                        return
                    parsed = urllib.parse.urlsplit(resp.url)
                    if resp.status == 404 and parsed.path in EXPECTED_SYNTHETIC_404_PATHS:
                        expected_synthetic_404_events.append(
                            {"kind": "response", "url": resp.url, "status": resp.status}
                        )
                    else:
                        unexpected_http_responses.append(
                            {"url": resp.url, "status": resp.status}
                        )

                page.on("console", on_console)
                page.on("pageerror", lambda exc: page_errors.append(str(exc)))
                page.on(
                    "requestfailed",
                    lambda req: failed_requests.append(
                        {"url": req.url, "method": req.method, "failure": req.failure}
                    ),
                )
                page.on("response", on_response)

                page.goto(origin + "/", wait_until="domcontentloaded")
                page.evaluate("() => window.__glassboxReady()")

                if mode == "core":
                    worker_telemetry, cases, used_fixture_hashes = run_core_cases(
                        page=page,
                        mode=mode,
                        fixture_index=fixture_index,
                        wave1_inputs=wave1_inputs,
                    )
                else:
                    worker_telemetry, cases, used_fixture_hashes = run_package_cases(
                        page=page,
                        suite=suite,
                        fixture_index=fixture_index,
                        fixtures_dir=fixtures_dir,
                        native_binary=native_binary,
                        wave1_inputs=wave1_inputs,
                        boundary_dir=boundary_dir,
                        boundary_inputs=boundary_inputs,
                    )
                worker_errors = page.evaluate("() => window.__glassboxWorkerErrors()")
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)

    require_native_rss = suite == "acceptance"
    native_r4 = measure_native_r4_probe(
        native_binary,
        wave1_dir,
        wave1_inputs,
        require_rss=require_native_rss,
    )

    peak_wasm_bytes = int(worker_telemetry["peak_wasm_memory_bytes"])
    browser_within_r4 = peak_wasm_bytes <= R4_MEMORY_THRESHOLD_BYTES

    server_unexpected = [
        r
        for r in request_log
        if r["status"] != 200
        and not (
            r["status"] == 404
            and urllib.parse.urlsplit(str(r["path"])).path in EXPECTED_SYNTHETIC_404_PATHS
        )
    ]
    isolation_clean = (
        len(blocked_external_requests) == 0
        and len(console_errors) == 0
        and len(page_errors) == 0
        and len(worker_errors) == 0
        and len(failed_requests) == 0
        and len(unexpected_http_responses) == 0
        and len(server_unexpected) == 0
    )
    all_cases_passed = all(c["passed"] for c in cases)
    if suite == "acceptance":
        native_ok = (
            bool(native_r4.get("available"))
            and bool(native_r4.get("passed"))
            and native_r4.get("rss_method") == "gnu_time_v"
        )
    else:
        native_ok = (not native_r4.get("available")) or bool(native_r4.get("passed"))

    verdict = (
        "PASS"
        if (all_cases_passed and browser_within_r4 and isolation_clean and native_ok)
        else "FAIL"
    )

    git_info = collect_git_info()

    telemetry_block: dict[str, object] = {
        "cold_init_ms": worker_telemetry["cold_init_ms"],
        "initial_wasm_memory_bytes": worker_telemetry["initial_wasm_memory_bytes"],
        "final_wasm_memory_bytes": worker_telemetry.get("final_wasm_memory_bytes"),
        "peak_wasm_memory_bytes": peak_wasm_bytes,
        "peak_wasm_memory_mib": round(peak_wasm_bytes / (1024 * 1024), 4),
        "r4_threshold_bytes": R4_MEMORY_THRESHOLD_BYTES,
        "r4_threshold_mib": round(R4_MEMORY_THRESHOLD_BYTES / (1024 * 1024), 2),
        "browser_within_r4_threshold": browser_within_r4,
        "native_r4_probe": native_r4,
        "v_pwa_06_reference_points": V_PWA_06_REFERENCE_POINTS,
    }
    for extra_key in (
        "total_copied_bytes",
        "wasm_received_bytes",
        "browser_r4_probe",
        "quality_comparison",
        "benchmarks",
    ):
        if extra_key in worker_telemetry:
            telemetry_block[extra_key] = worker_telemetry[extra_key]

    wave1_comparisons = {str(v["wave1_baseline_comparison"]) for v in wave1_inputs.values()}
    fixtures_block: dict[str, object] = {
        "manifest": rel_path(fixtures_dir / "manifest.json"),
        "fixture_count": manifest["fixture_count"],
        "used_fixture_hashes": used_fixture_hashes,
        "wave1_baseline_comparison": (
            next(iter(wave1_comparisons)) if len(wave1_comparisons) == 1 else "mixed"
        ),
        "wave1_inputs": wave1_inputs,
    }
    if boundary_inputs is not None:
        fixtures_block["boundary_inputs"] = boundary_inputs

    candidate_hashes: dict[str, object] = {
        "worktree_manifest_sha256": git_info["worktree_manifest_sha256"],
        "wasm_sha256": dist_assets["wasm_sha256"],
        "wasm_raw_bytes": dist_assets["wasm_raw_bytes"],
        "wasm_gzip_bytes": dist_assets["wasm_gzip_bytes"],
        "dist_artifact_hashes": dist_assets["artifact_hashes"],
        "native_binary_sha256": native_r4.get("binary_sha256"),
        "wave1_input_hashes": {k: v["sha256"] for k, v in wave1_inputs.items()},
        "used_fixture_hashes": used_fixture_hashes,
    }
    if boundary_inputs is not None:
        candidate_hashes["boundary_input_hashes"] = {
            k: v["sha256"] for k, v in boundary_inputs.items()
        }

    receipt: dict[str, object] = {
        "schema": RECEIPT_SCHEMA,
        "work_id": WORK_ID,
        "run_id": validated_run_id,
        "mode": mode,
        "suite": suite,
        "verdict": verdict,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git": git_info,
        "candidate_hashes": candidate_hashes,
        "browser": browser_info,
        "server": {
            "bind_host": "127.0.0.1",
            "port": port,
            "total_requests": len(request_log),
            "unexpected_status_count": len(server_unexpected),
            "requests": request_log,
        },
        "assets": dist_assets,
        "fixtures": fixtures_block,
        "telemetry": telemetry_block,
        "isolation": {
            "clean": isolation_clean,
            "blocked_external_request_count": len(blocked_external_requests),
            "blocked_external_requests": blocked_external_requests,
            "console_error_count": len(console_errors),
            "console_errors": console_errors,
            "console_warning_count": len(console_warnings),
            "console_warnings": console_warnings,
            "page_error_count": len(page_errors),
            "page_errors": page_errors,
            "worker_error_count": len(worker_errors),
            "worker_errors": worker_errors,
            "failed_request_count": len(failed_requests),
            "failed_requests": failed_requests,
            "unexpected_http_response_count": len(unexpected_http_responses),
            "unexpected_http_responses": unexpected_http_responses,
            "expected_synthetic_404_count": len(expected_synthetic_404_events),
        },
        "summary": {
            "total_cases": len(cases),
            "passed_cases": sum(1 for c in cases if c["passed"]),
            "failed_cases": sum(1 for c in cases if not c["passed"]),
        },
        "cases": cases,
    }

    if mode == "core":
        receipt_path = verify_dir / "worker_core_receipt.json"
    elif suite == "dogfood":
        receipt_path = dogfood_dir / "worker_package_dogfood_receipt.json"
    else:
        receipt_path = verify_dir / f"worker_package_{suite}_receipt.json"
    receipt["receipt_path"] = rel_path(receipt_path)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for headless browser worker verification."""
    parser = argparse.ArgumentParser(
        description="Run Glassbox WASM verification in a real headless Chromium Web Worker."
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=("core", "package"),
        help="Verification target mode: `core` (Wave 5) or `package` (Wave 6/7).",
    )
    parser.add_argument(
        "--run-id",
        required=True,
        help="Verification run identifier under extensionalities/target/verification/20261213_pure-wasm-anydoc-extract/<run-id>/.",
    )
    parser.add_argument(
        "--suite",
        default="smoke",
        choices=("smoke", "acceptance", "dogfood"),
        help="Verification suite label (default: smoke).",
    )
    parser.add_argument(
        "--native-binary",
        type=Path,
        default=DEFAULT_NATIVE_BINARY,
        help="Path to native release `glassbox` binary for matched R4 RSS measurement.",
    )
    args = parser.parse_args(argv)

    try:
        receipt = run_worker_verification(
            mode=args.mode,
            run_id=args.run_id,
            suite=args.suite,
            native_binary=args.native_binary,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    telemetry = receipt["telemetry"]
    summary = receipt["summary"]
    iso = receipt["isolation"]
    assert isinstance(telemetry, dict) and isinstance(summary, dict) and isinstance(iso, dict)
    native_probe = telemetry["native_r4_probe"]
    native_rss_str = (
        f"{native_probe['peak_rss_mib']:.2f} MiB"
        if isinstance(native_probe, dict) and native_probe.get("available")
        else "unavailable"
    )
    print(
        f"{receipt['verdict']}: mode={args.mode} suite={args.suite} "
        f"cases={summary['passed_cases']}/{summary['total_cases']} "
        f"cold_init={telemetry['cold_init_ms']}ms "
        f"browser_peak_mem={telemetry['peak_wasm_memory_mib']:.2f} MiB "
        f"native_peak_rss={native_rss_str} "
        f"(R4 limit={telemetry['r4_threshold_mib']:.0f} MiB) "
        f"isolation_clean={iso['clean']}"
    )
    return 0 if receipt["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
