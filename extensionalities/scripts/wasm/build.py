#!/usr/bin/env python3
"""Module: Glassbox pure-WASM release build, wasm-bindgen glue, and locked-graph verifier.
File: extensionalities/scripts/wasm/build.py.
Responsibility: Enforce exact locked `wasm-bindgen-cli` parity, compile `glassbox-wasm`
for `wasm32-unknown-unknown` in an isolated verification build directory, emit `--target web`
ESM/WASM assets, verify locked Cargo dependency graphs against forbidden crates and exact pins,
and write a deterministic `build_receipt.json` under the run verification root.

Run from the repository root:
    python3 -B extensionalities/scripts/wasm/build.py core --run-id wave-5
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import tomllib

WORK_ID = "20261213_pure-wasm-anydoc-extract"
RECEIPT_SCHEMA = "glassbox.wasm-build-receipt/v1"
WASM_TARGET = "wasm32-unknown-unknown"
PACKAGE_NAME = "glassbox-wasm"
WASM_CRATE_STEM = "glassbox_wasm"

SCRIPT_DIR = Path(__file__).resolve().parent
EXT_DIR = SCRIPT_DIR.parent.parent
REPO_ROOT = EXT_DIR.parent
MANIFEST_PATH = EXT_DIR / "Cargo.toml"
LOCKFILE_PATH = EXT_DIR / "Cargo.lock"
VERIFICATION_ROOT = EXT_DIR / "target" / "verification" / WORK_ID

FORBIDDEN_CRATES = (
    "liteparse",
    "pdfium-sys",
    "tesseract-rs",
    "leptonica-sys",
    "ravif",
    "rav1e",
    "cc",
    "cmake",
    "bindgen",
)
EXPECTED_PDF_INSPECTOR_VERSION = "1.14.2"
EXPECTED_LOPDF_VERSION = "0.42.0"

CARGO_TREE_CRATE_RE = re.compile(r"([A-Za-z0-9_-]+)\s+v([0-9][^\s)]*)")


def validate_run_id(run_id: str) -> str:
    """Validate `--run-id` to reject empty strings and path traversal segments."""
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
    env: dict[str, str] | None = None,
    timeout: float = 900.0,
) -> subprocess.CompletedProcess[str]:
    """Execute a subprocess capturing UTF-8 stdout and stderr."""
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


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
            # Consume original path token emitted by `-z` for renames/copies.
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


def collect_git_info() -> dict[str, object]:
    """Collect current Git revision, branch, dirty worktree summary, and content manifest hash."""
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


def read_locked_package_versions(lockfile_path: Path, package_name: str) -> list[str]:
    """Return all sorted versions of `package_name` recorded in `Cargo.lock`."""
    with lockfile_path.open("rb") as handle:
        data = tomllib.load(handle)
    versions = sorted(
        {
            str(pkg["version"])
            for pkg in data.get("package", [])
            if pkg.get("name") == package_name and "version" in pkg
        }
    )
    return versions


def verify_wasm_bindgen_version() -> dict[str, str]:
    """Verify installed `wasm-bindgen` CLI version exactly matches `extensionalities/Cargo.lock`."""
    locked_versions = read_locked_package_versions(LOCKFILE_PATH, "wasm-bindgen")
    if len(locked_versions) != 1:
        raise RuntimeError(
            f"expected exactly one locked `wasm-bindgen` version in {rel_path(LOCKFILE_PATH)}, "
            f"found: {locked_versions!r}"
        )
    locked_version = locked_versions[0]

    binary = shutil.which("wasm-bindgen")
    if not binary:
        raise RuntimeError(
            f"`wasm-bindgen` CLI is not installed on PATH (required exact version {locked_version})"
        )

    proc = run_capture([binary, "--version"])
    if proc.returncode != 0:
        raise RuntimeError(
            f"`wasm-bindgen --version` failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    raw_version = proc.stdout.strip()
    match = re.search(r"([0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?)", raw_version)
    if not match:
        raise RuntimeError(f"could not parse version from `wasm-bindgen --version`: {raw_version!r}")
    cli_version = match.group(1)
    if cli_version != locked_version:
        raise RuntimeError(
            f"wasm-bindgen CLI version mismatch: installed {cli_version!r} != locked {locked_version!r} "
            f"in {rel_path(LOCKFILE_PATH)}"
        )
    return {
        "binary": binary,
        "cli_version_output": raw_version,
        "cli_version": cli_version,
        "locked_version": locked_version,
    }


def parse_cargo_tree_crates(tree_output: str) -> dict[str, set[str]]:
    """Parse resolved crate names and version sets from `cargo tree` text output."""
    resolved: dict[str, set[str]] = {}
    for line in tree_output.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("["):
            continue
        # Remove leading tree drawing characters and optional `feature "..."` lines.
        cleaned = re.sub(r"^[│├└─\s]+", "", line)
        if cleaned.startswith("feature "):
            continue
        match = CARGO_TREE_CRATE_RE.match(cleaned)
        if not match:
            continue
        crate_name, version = match.group(1), match.group(2)
        resolved.setdefault(crate_name, set()).add(version)
    return resolved


def audit_dependency_graphs(verify_dir: Path) -> dict[str, object]:
    """Capture and audit locked Cargo dependency graphs for native and wasm32 targets."""
    graphs_dir = verify_dir / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("glassbox_inspect_native", "glassbox-inspect", None),
        ("glassbox_inspect_wasm32", "glassbox-inspect", WASM_TARGET),
        ("glassbox_wasm_native", PACKAGE_NAME, None),
        ("glassbox_wasm_wasm32", PACKAGE_NAME, WASM_TARGET),
    ]

    results: dict[str, object] = {}
    all_passed = True

    for label, pkg, target in specs:
        cmd = [
            "cargo",
            "tree",
            "--locked",
            "--manifest-path",
            str(MANIFEST_PATH),
            "-p",
            pkg,
            "-e",
            "normal,build,features",
        ]
        if target:
            cmd.extend(["--target", target])

        proc = run_capture(cmd)
        snapshot_path = graphs_dir / f"{label}.txt"
        snapshot_path.write_text(proc.stdout, encoding="utf-8")

        if proc.returncode != 0:
            all_passed = False
            results[label] = {
                "command": cmd,
                "exit_code": proc.returncode,
                "passed": False,
                "error": proc.stderr.strip(),
                "snapshot": rel_path(snapshot_path),
            }
            continue

        resolved = parse_cargo_tree_crates(proc.stdout)
        forbidden_found = {
            crate: sorted(resolved[crate])
            for crate in FORBIDDEN_CRATES
            if crate in resolved
        }
        pdf_inspector_versions = sorted(resolved.get("pdf-inspector", set()))
        lopdf_versions = sorted(resolved.get("lopdf", set()))
        getrandom_versions = sorted(resolved.get("getrandom", set()))
        image_versions = sorted(resolved.get("image", set()))

        lopdf_wasm_js_feature = 'lopdf feature "wasm_js"' in proc.stdout
        getrandom_wasm_js_feature = 'getrandom feature "wasm_js"' in proc.stdout

        checks = {
            "zero_forbidden_crates": len(forbidden_found) == 0,
            "exact_pdf_inspector_pin": pdf_inspector_versions == [EXPECTED_PDF_INSPECTOR_VERSION],
            "single_exact_lopdf_pin": lopdf_versions == [EXPECTED_LOPDF_VERSION],
        }
        if target == WASM_TARGET:
            checks["lopdf_wasm_js_enabled"] = lopdf_wasm_js_feature

        passed = all(checks.values())
        if not passed:
            all_passed = False

        results[label] = {
            "command": cmd,
            "exit_code": proc.returncode,
            "passed": passed,
            "checks": checks,
            "forbidden_found": forbidden_found,
            "pdf_inspector_versions": pdf_inspector_versions,
            "lopdf_versions": lopdf_versions,
            "getrandom_versions": getrandom_versions,
            "image_versions": image_versions,
            "lopdf_wasm_js_feature": lopdf_wasm_js_feature,
            "getrandom_wasm_js_feature": getrandom_wasm_js_feature,
            "resolved_crate_count": len(resolved),
            "snapshot": rel_path(snapshot_path),
            "snapshot_sha256": sha256_file(snapshot_path),
        }

    return {
        "all_passed": all_passed,
        "forbidden_crates": list(FORBIDDEN_CRATES),
        "expected_pdf_inspector": EXPECTED_PDF_INSPECTOR_VERSION,
        "expected_lopdf": EXPECTED_LOPDF_VERSION,
        "graphs": results,
    }


def _compile_and_bindgen(
    *,
    validated_run_id: str,
    mode: str,
    profile: str,
    dist_dir: Path,
    verify_dir: Path,
    receipt_filename: str,
) -> tuple[dict[str, object], dict[str, object], dict[str, object], dict[str, object]]:
    """Run locked graph audit, isolated wasm32 Cargo build, and exact `wasm-bindgen --target web`."""
    run_root = VERIFICATION_ROOT / validated_run_id
    wasm_build_dir = run_root / "wasm-build"
    build_intermediates_dir = wasm_build_dir / "build"

    wasm_build_dir.mkdir(parents=True, exist_ok=True)
    build_intermediates_dir.mkdir(parents=True, exist_ok=True)
    verify_dir.mkdir(parents=True, exist_ok=True)

    rustc_proc = run_capture(["rustc", "--version"])
    cargo_proc = run_capture(["cargo", "--version"])
    bindgen_info = verify_wasm_bindgen_version()

    graph_audit = audit_dependency_graphs(verify_dir)
    if not graph_audit["all_passed"]:
        receipt_path = verify_dir / receipt_filename
        receipt_path.write_text(
            json.dumps(
                {
                    "schema": RECEIPT_SCHEMA,
                    "work_id": WORK_ID,
                    "run_id": validated_run_id,
                    "mode": mode,
                    "status": "FAIL",
                    "error": "locked dependency graph audit failed",
                    "graph_audit": graph_audit,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        raise RuntimeError(
            f"locked dependency graph audit failed; see {rel_path(receipt_path)}"
        )

    cargo_env = os.environ.copy()
    cargo_env["CARGO_TARGET_DIR"] = str(wasm_build_dir)
    cargo_env["CARGO_BUILD_BUILD_DIR"] = str(build_intermediates_dir)

    cargo_cmd = [
        "cargo",
        "build",
        "--locked",
        "--manifest-path",
        str(MANIFEST_PATH),
        "-p",
        PACKAGE_NAME,
        "--target",
        WASM_TARGET,
        "--profile",
        profile,
    ]
    t0 = time.perf_counter()
    build_proc = run_capture(cargo_cmd, env=cargo_env)
    build_elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if build_proc.returncode != 0:
        raise RuntimeError(
            f"cargo build failed (exit {build_proc.returncode}):\n"
            f"STDOUT:\n{build_proc.stdout}\nSTDERR:\n{build_proc.stderr}"
        )

    profile_dir_name = "release" if profile == "release" else profile
    raw_wasm_path = wasm_build_dir / WASM_TARGET / profile_dir_name / f"{WASM_CRATE_STEM}.wasm"
    if not raw_wasm_path.is_file():
        raise FileNotFoundError(f"expected compiled WASM artifact missing: {raw_wasm_path}")

    if dist_dir.exists():
        shutil.rmtree(dist_dir)
    dist_dir.mkdir(parents=True, exist_ok=True)

    bindgen_cmd = [
        bindgen_info["binary"],
        "--target",
        "web",
        "--out-dir",
        str(dist_dir),
        str(raw_wasm_path),
    ]
    t1 = time.perf_counter()
    bindgen_proc = run_capture(bindgen_cmd)
    bindgen_elapsed_ms = round((time.perf_counter() - t1) * 1000.0, 2)
    if bindgen_proc.returncode != 0:
        raise RuntimeError(
            f"wasm-bindgen failed (exit {bindgen_proc.returncode}):\n"
            f"STDOUT:\n{bindgen_proc.stdout}\nSTDERR:\n{bindgen_proc.stderr}"
        )

    bg_wasm_path = dist_dir / f"{WASM_CRATE_STEM}_bg.wasm"
    js_entry_path = dist_dir / f"{WASM_CRATE_STEM}.js"
    if not bg_wasm_path.is_file() or not js_entry_path.is_file():
        raise FileNotFoundError(
            f"expected wasm-bindgen outputs missing in {dist_dir}: "
            f"{bg_wasm_path.name}, {js_entry_path.name}"
        )

    tools_info: dict[str, object] = {
        "rustc": rustc_proc.stdout.strip() if rustc_proc.returncode == 0 else "unknown",
        "cargo": cargo_proc.stdout.strip() if cargo_proc.returncode == 0 else "unknown",
        "wasm_bindgen": bindgen_info,
        "wasm_opt": shutil.which("wasm-opt"),
        "python": sys.version.split()[0],
    }
    build_info: dict[str, object] = {
        "package": PACKAGE_NAME,
        "target": WASM_TARGET,
        "profile": profile,
        "isolated_target_dir": rel_path(wasm_build_dir),
        "isolated_build_dir": rel_path(build_intermediates_dir),
        "cargo_command": cargo_cmd,
        "cargo_exit_code": build_proc.returncode,
        "cargo_elapsed_ms": build_elapsed_ms,
        "wasm_bindgen_command": bindgen_cmd,
        "wasm_bindgen_exit_code": bindgen_proc.returncode,
        "wasm_bindgen_elapsed_ms": bindgen_elapsed_ms,
        "raw_cargo_wasm": {
            "path": rel_path(raw_wasm_path),
            "size_bytes": raw_wasm_path.stat().st_size,
            "sha256": sha256_file(raw_wasm_path),
        },
    }
    paths_info: dict[str, object] = {
        "bg_wasm_path": bg_wasm_path,
        "js_entry_path": js_entry_path,
    }
    return tools_info, build_info, graph_audit, paths_info


def _inventory_dist_dir(dist_dir: Path, js_entry_path: Path, bg_wasm_path: Path) -> dict[str, object]:
    """Build deterministic SHA-256 and raw/gzip size inventory for every file under `dist_dir`."""
    bg_wasm_bytes = bg_wasm_path.read_bytes()
    bg_wasm_gzip = gzip.compress(bg_wasm_bytes, compresslevel=9, mtime=0)
    raw_wasm_size = len(bg_wasm_bytes)
    gzip_wasm_size = len(bg_wasm_gzip)

    assets: list[dict[str, object]] = []
    for item in sorted(p for p in dist_dir.rglob("*") if p.is_file()):
        data = item.read_bytes()
        rel_inside = item.relative_to(dist_dir).as_posix()
        entry: dict[str, object] = {
            "name": rel_inside,
            "path": rel_path(item),
            "size_bytes": len(data),
            "sha256": sha256_bytes(data),
        }
        if item.suffix == ".wasm":
            gz = gzip.compress(data, compresslevel=9, mtime=0)
            entry["gzip_size_bytes"] = len(gz)
            entry["gzip_sha256"] = sha256_bytes(gz)
        assets.append(entry)

    return {
        "dir": rel_path(dist_dir),
        "js_entry": rel_path(js_entry_path),
        "wasm_binary": rel_path(bg_wasm_path),
        "wasm_raw_bytes": raw_wasm_size,
        "wasm_raw_mib": round(raw_wasm_size / (1024 * 1024), 4),
        "wasm_gzip_bytes": gzip_wasm_size,
        "wasm_gzip_mib": round(gzip_wasm_size / (1024 * 1024), 4),
        "artifact_hashes": {str(a["name"]): str(a["sha256"]) for a in assets},
        "assets": assets,
    }


def _run_packaged_typecheck(dist_dir: Path, verify_dir: Path) -> dict[str, object]:
    """Run pinned TypeScript `tsc --noEmit` directly against the packaged `dist/package` declarations."""
    local_tsc = SCRIPT_DIR / "node_modules" / ".bin" / "tsc"
    if not local_tsc.is_file():
        return {
            "status": "SKIPPED",
            "reason": f"pinned TypeScript compiler not installed at {rel_path(local_tsc)}; run `npm ci --prefix extensionalities/scripts/wasm`",
        }

    version_proc = run_capture([str(local_tsc), "--version"])
    tsc_version = version_proc.stdout.strip() if version_proc.returncode == 0 else "unknown"

    packaged_dts = (dist_dir / "index.d.ts").resolve()
    generated_dts = (dist_dir / f"{WASM_CRATE_STEM}.d.ts").resolve()
    consumer_ts = (SCRIPT_DIR / "types-consumer.ts").resolve()

    packaged_tsconfig = verify_dir / "tsconfig.package.json"
    packaged_tsconfig.write_text(
        json.dumps(
            {
                "compilerOptions": {
                    "target": "ES2022",
                    "lib": ["ES2022", "WebWorker"],
                    "module": "ESNext",
                    "moduleResolution": "Bundler",
                    "strict": True,
                    "noUncheckedIndexedAccess": True,
                    "noEmit": True,
                    "skipLibCheck": False,
                    "paths": {
                        "glassbox-wasm": [str(packaged_dts)],
                    },
                },
                "files": [str(consumer_ts), str(packaged_dts), str(generated_dts)],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    cmd = [str(local_tsc), "--project", str(packaged_tsconfig), "--noEmit"]
    t0 = time.perf_counter()
    proc = run_capture(cmd)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    result = {
        "status": "PASS" if proc.returncode == 0 else "FAIL",
        "tsc_version": tsc_version,
        "tsconfig": rel_path(packaged_tsconfig),
        "command": cmd,
        "exit_code": proc.returncode,
        "elapsed_ms": elapsed_ms,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }
    if proc.returncode != 0:
        raise RuntimeError(
            f"packaged TypeScript consumer check failed (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return result


def build_core(run_id: str, profile: str) -> dict[str, object]:
    """Build `glassbox-wasm` for `wasm32-unknown-unknown` and emit `--target web` glue."""
    validated_run_id = validate_run_id(run_id)
    run_root = VERIFICATION_ROOT / validated_run_id
    dist_dir = run_root / "dist" / "core"
    verify_dir = run_root / "verify"

    tools_info, build_info, graph_audit, paths_info = _compile_and_bindgen(
        validated_run_id=validated_run_id,
        mode="core",
        profile=profile,
        dist_dir=dist_dir,
        verify_dir=verify_dir,
        receipt_filename="build_receipt.json",
    )
    bg_wasm_path = paths_info["bg_wasm_path"]
    js_entry_path = paths_info["js_entry_path"]
    assert isinstance(bg_wasm_path, Path) and isinstance(js_entry_path, Path)

    receipt: dict[str, object] = {
        "schema": RECEIPT_SCHEMA,
        "work_id": WORK_ID,
        "run_id": validated_run_id,
        "mode": "core",
        "status": "PASS",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git": collect_git_info(),
        "tools": tools_info,
        "build": build_info,
        "dist": _inventory_dist_dir(dist_dir, js_entry_path, bg_wasm_path),
        "graph_audit": graph_audit,
    }

    receipt_path = verify_dir / "build_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def build_package(run_id: str, profile: str) -> dict[str, object]:
    """Build and assemble the self-contained typed `glassbox-wasm` ESM package artifact."""
    validated_run_id = validate_run_id(run_id)
    crate_dir = EXT_DIR / "crates" / "litx-wasm"
    src_pkg_json = crate_dir / "package.json"
    src_index_mjs = crate_dir / "js" / "index.mjs"
    src_index_dts = crate_dir / "js" / "index.d.ts"

    for required_src in (src_pkg_json, src_index_mjs, src_index_dts):
        if not required_src.is_file():
            raise FileNotFoundError(
                f"missing required package facade source: {rel_path(required_src)}"
            )

    run_root = VERIFICATION_ROOT / validated_run_id
    dist_dir = run_root / "dist" / "package"
    verify_dir = run_root / "verify"

    tools_info, build_info, graph_audit, paths_info = _compile_and_bindgen(
        validated_run_id=validated_run_id,
        mode="package",
        profile=profile,
        dist_dir=dist_dir,
        verify_dir=verify_dir,
        receipt_filename="package_build_receipt.json",
    )
    bg_wasm_path = paths_info["bg_wasm_path"]
    assert isinstance(bg_wasm_path, Path)

    # Assemble distributable package facade alongside wasm-bindgen `--target web` outputs.
    pkg_json_dst = dist_dir / "package.json"
    index_mjs_dst = dist_dir / "index.mjs"
    index_dts_dst = dist_dir / "index.d.ts"
    shutil.copy2(src_pkg_json, pkg_json_dst)
    shutil.copy2(src_index_mjs, index_mjs_dst)
    shutil.copy2(src_index_dts, index_dts_dst)

    expected_files = (
        "package.json",
        "index.mjs",
        "index.d.ts",
        f"{WASM_CRATE_STEM}.js",
        f"{WASM_CRATE_STEM}_bg.wasm",
        f"{WASM_CRATE_STEM}.d.ts",
        f"{WASM_CRATE_STEM}_bg.wasm.d.ts",
    )
    missing = [name for name in expected_files if not (dist_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"assembled package in {rel_path(dist_dir)} is missing expected files: {missing!r}"
        )

    pkg_manifest = json.loads(pkg_json_dst.read_text(encoding="utf-8"))
    if pkg_manifest.get("name") != PACKAGE_NAME or pkg_manifest.get("type") != "module":
        raise RuntimeError(
            f"unexpected package.json identity in {rel_path(pkg_json_dst)}: "
            f"name={pkg_manifest.get('name')!r}, type={pkg_manifest.get('type')!r}"
        )

    typecheck_info = _run_packaged_typecheck(dist_dir, verify_dir)
    if typecheck_info.get("tsc_version"):
        tools_info["tsc"] = typecheck_info["tsc_version"]

    dist_inventory = _inventory_dist_dir(dist_dir, index_mjs_dst, bg_wasm_path)
    dist_inventory["types_entry"] = rel_path(index_dts_dst)
    dist_inventory["package_json"] = rel_path(pkg_json_dst)

    receipt: dict[str, object] = {
        "schema": RECEIPT_SCHEMA,
        "work_id": WORK_ID,
        "run_id": validated_run_id,
        "mode": "package",
        "status": "PASS",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git": collect_git_info(),
        "tools": tools_info,
        "build": build_info,
        "package_manifest": pkg_manifest,
        "typecheck": typecheck_info,
        "dist": dist_inventory,
        "graph_audit": graph_audit,
    }

    receipt_path = verify_dir / "package_build_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Glassbox WASM builds and locked-graph verification."""
    parser = argparse.ArgumentParser(
        description="Build glassbox-wasm for wasm32-unknown-unknown and emit locked-graph + asset receipts."
    )
    parser.add_argument(
        "mode",
        choices=("core", "package"),
        help="Build mode: `core` (Wave 5 verification binding) or `package` (Wave 6 typed ESM package).",
    )
    parser.add_argument(
        "--run-id",
        required=True,
        help="Verification run identifier under extensionalities/target/verification/20261213_pure-wasm-anydoc-extract/<run-id>/.",
    )
    parser.add_argument(
        "--profile",
        default="wasm-release",
        choices=("wasm-release", "release"),
        help="Cargo release profile for wasm32-unknown-unknown (default: wasm-release).",
    )
    args = parser.parse_args(argv)

    try:
        if args.mode == "core":
            receipt = build_core(args.run_id, args.profile)
        else:
            receipt = build_package(args.run_id, args.profile)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    dist = receipt["dist"]
    assert isinstance(dist, dict)
    print(
        f"PASS: built glassbox-wasm ({args.mode}, profile={args.profile}) "
        f"raw={dist['wasm_raw_bytes']} bytes ({dist['wasm_raw_mib']:.3f} MiB) "
        f"gzip={dist['wasm_gzip_bytes']} bytes ({dist['wasm_gzip_mib']:.3f} MiB) "
        f"-> {dist['dir']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
