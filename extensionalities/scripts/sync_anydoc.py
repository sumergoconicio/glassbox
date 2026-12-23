#!/usr/bin/env python3
"""Module: Glassbox downstream automation.
File: sync_anydoc.py.
Responsibility: Pin, refresh, and verify offline the vendored MIT anydoc core snapshot and UPSTREAM.json receipt.

Supports two mutually exclusive modes:
- --check: 100% offline verification of UPSTREAM.json and firecrawl/anydoc against pinned metadata,
  exact file set, regular-file invariants (no symlinks or special files), and SHA-256 digests.
- --sync: Controlled refresh from a local Git mirror at a pinned commit, staging and verifying
  both the snapshot and receipt under extensionalities/target before replacing live targets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = 1
UPSTREAM_NAME = "anydoc"
UPSTREAM_REPOSITORY = "firecrawl/anydoc"
PINNED_COMMIT = "6feb6c2aedd69b97fa8af112ffeb187dcf79986e"
PINNED_LICENSE = "MIT"
TARGET_ROOT = "firecrawl/anydoc"
LICENSE_FILE = "firecrawl/anydoc/LICENSE"
ALLOWED_TOP_LEVEL = ("Cargo.toml", "LICENSE", "README.md")
ALLOWED_PREFIX = "src/"
SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
CHUNK_SIZE = 65536


class AnydocSyncError(RuntimeError):
    """Error raised when anydoc receipt validation, offline verification, or mirror sync fails."""


def _validate_commit_sha(commit: str) -> str:
    """Validate that a Git commit identifier is a 40-character lowercase hexadecimal SHA-1.

    Parameters:
        commit (str): Candidate Git commit hash.

    Returns:
        str: The validated commit SHA-1 string.

    Raises:
        AnydocSyncError: If commit is not a 40-character lowercase hexadecimal string.
    """
    if not isinstance(commit, str) or not SHA1_RE.fullmatch(commit):
        raise AnydocSyncError(f"Invalid Git commit SHA-1: {commit!r}")
    return commit


def _validate_relative_posix_path(path: str, prefix: str) -> str:
    """Validate that a manifest path is a safe normalized POSIX path beneath prefix.

    Parameters:
        path (str): Repository-relative POSIX path string from receipt or Git tree.
        prefix (str): Required leading directory prefix (with trailing slash) or empty string.

    Returns:
        str: The validated path string.

    Raises:
        AnydocSyncError: If path contains unsafe segments, backslashes, NUL bytes,
        leading/trailing slashes, or does not start with prefix.
    """
    if not isinstance(path, str) or not path:
        raise AnydocSyncError(f"Path must be a non-empty string: {path!r}")
    if "\x00" in path or "\\" in path or path.startswith("/") or path.endswith("/"):
        raise AnydocSyncError(f"Unsafe path syntax: {path!r}")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise AnydocSyncError(f"Unsafe path segment in {path!r}")
    if prefix and not path.startswith(prefix):
        raise AnydocSyncError(f"Path {path!r} must reside under {prefix!r}")
    return path


def _is_allowed_upstream_path(rel_path: str) -> bool:
    """Check whether an upstream-relative path is within the approved MIT core allowlist.

    Parameters:
        rel_path (str): Path relative to the anydoc repository root.

    Returns:
        bool: True for Cargo.toml, LICENSE, README.md, or any path under src/.

    Raises:
        None.
    """
    return rel_path in ALLOWED_TOP_LEVEL or rel_path.startswith(ALLOWED_PREFIX)


def _sha256_regular_file(path: Path) -> str:
    """Compute the SHA-256 hex digest of a regular file without following symlinks.

    Parameters:
        path (Path): Filesystem path to hash.

    Returns:
        str: Lowercase 64-character hexadecimal SHA-256 digest.

    Raises:
        AnydocSyncError: If path is a symlink, not a regular file, or cannot be read.
    """
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as error:
        raise AnydocSyncError(f"Cannot open regular file {path}: {error}") from error
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise AnydocSyncError(f"Non-regular file encountered: {path}")
        digest = hashlib.sha256()
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            while True:
                chunk = stream.read(CHUNK_SIZE)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()
    finally:
        if fd >= 0:
            os.close(fd)


def _ensure_real_directory_chain(root: Path, rel_parts: tuple[str, ...]) -> Path:
    """Verify every directory component from root through rel_parts exists and is not a symlink.

    Parameters:
        root (Path): Base repository directory.
        rel_parts (tuple[str, ...]): Ordered relative directory segments under root.

    Returns:
        Path: The verified leaf directory path.

    Raises:
        AnydocSyncError: If any component is missing, is a symlink, or is not a directory.
    """
    current = root
    for segment in rel_parts:
        current = current / segment
        try:
            st = os.lstat(current)
        except OSError as error:
            raise AnydocSyncError(f"Missing target directory component {current}: {error}") from error
        if stat.S_ISLNK(st.st_mode):
            raise AnydocSyncError(f"Symlink rejected at target path: {current}")
        if not stat.S_ISDIR(st.st_mode):
            raise AnydocSyncError(f"Expected directory at target path: {current}")
    return current


def _parse_and_validate_receipt(
    receipt_path: Path,
    expected_commit: str | None = None,
) -> tuple[str, dict[str, str]]:
    """Read and validate UPSTREAM.json schema, upstream metadata, and file digest map.

    Parameters:
        receipt_path (Path): Path to the UPSTREAM.json receipt file.
        expected_commit (str | None): Optional required 40-character hexadecimal Git commit
            SHA-1. When None, validates and returns the commit recorded in UPSTREAM.json.

    Returns:
        tuple[str, dict[str, str]]: Validated commit SHA-1 and mapping of repository-relative
            POSIX paths to SHA-256 digests.

    Raises:
        AnydocSyncError: If the receipt is missing, unreadable, malformed JSON, fails schema
        checks, has an invalid or mismatched commit/license/target_root, or contains invalid
        file entries.
    """
    if expected_commit is not None:
        _validate_commit_sha(expected_commit)
    try:
        st = os.lstat(receipt_path)
    except OSError as error:
        raise AnydocSyncError(f"Receipt file missing or unreadable ({receipt_path}): {error}") from error
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise AnydocSyncError(f"Receipt must be a regular file (not a symlink): {receipt_path}")

    try:
        raw = receipt_path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AnydocSyncError(f"Failed to parse receipt JSON ({receipt_path}): {error}") from error

    if not isinstance(data, dict):
        raise AnydocSyncError("Receipt root must be a JSON object")

    schema_version = data.get("schema_version")
    if type(schema_version) is not int or schema_version != SCHEMA_VERSION:
        raise AnydocSyncError(
            f"Unsupported receipt schema_version: expected {SCHEMA_VERSION}, got {schema_version!r}"
        )

    target_root = data.get("target_root")
    if target_root != TARGET_ROOT:
        raise AnydocSyncError(
            f"Unexpected target_root: expected {TARGET_ROOT!r}, got {target_root!r}"
        )

    upstream = data.get("upstream")
    if not isinstance(upstream, dict):
        raise AnydocSyncError("Receipt 'upstream' field must be an object")
    if upstream.get("name") != UPSTREAM_NAME:
        raise AnydocSyncError(
            f"Unexpected upstream.name: expected {UPSTREAM_NAME!r}, got {upstream.get('name')!r}"
        )
    if upstream.get("repository") != UPSTREAM_REPOSITORY:
        raise AnydocSyncError(
            f"Unexpected upstream.repository: expected {UPSTREAM_REPOSITORY!r}, "
            f"got {upstream.get('repository')!r}"
        )
    recorded_commit = _validate_commit_sha(upstream.get("commit"))
    if expected_commit is not None and recorded_commit != expected_commit:
        raise AnydocSyncError(
            f"Commit mismatch: expected {expected_commit!r}, got {recorded_commit!r}"
        )
    if upstream.get("license") != PINNED_LICENSE:
        raise AnydocSyncError(
            f"License mismatch: expected {PINNED_LICENSE!r}, got {upstream.get('license')!r}"
        )
    if upstream.get("license_file") != LICENSE_FILE:
        raise AnydocSyncError(
            f"Unexpected upstream.license_file: expected {LICENSE_FILE!r}, "
            f"got {upstream.get('license_file')!r}"
        )

    files = data.get("files")
    if not isinstance(files, dict) or not files:
        raise AnydocSyncError("Receipt 'files' field must be a non-empty object")

    validated: dict[str, str] = {}
    prefix = f"{TARGET_ROOT}/"
    for rel_path, digest in files.items():
        _validate_relative_posix_path(rel_path, prefix)
        inner_path = rel_path[len(prefix):]
        if not _is_allowed_upstream_path(inner_path):
            raise AnydocSyncError(f"Disallowed file path in receipt: {rel_path}")
        if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
            raise AnydocSyncError(f"Invalid SHA-256 digest for {rel_path}: {digest!r}")
        validated[rel_path] = digest

    if LICENSE_FILE not in validated:
        raise AnydocSyncError(f"Receipt must include license file {LICENSE_FILE}")

    return recorded_commit, validated


def check_snapshot(
    root: Path,
    receipt_path: Path,
    expected_commit: str | None = None,
) -> dict[str, object]:
    """Verify firecrawl/anydoc offline against UPSTREAM.json without accessing any mirror.

    Parameters:
        root (Path): Repository root containing firecrawl/anydoc.
        receipt_path (Path): Path to the UPSTREAM.json receipt file.
        expected_commit (str | None): Optional required 40-character hexadecimal Git commit
            SHA-1. When None, verifies the snapshot against the commit recorded in UPSTREAM.json.

    Returns:
        dict[str, object]: Summary containing commit, target_root, and verified file_count.

    Raises:
        AnydocSyncError: If receipt validation fails, firecrawl/anydoc is missing or symlinked,
        any symlink/special file/unexpected empty directory is present, any tracked file is
        missing or unexpected, or any file's SHA-256 digest does not match the receipt.
    """
    verified_commit, expected_files = _parse_and_validate_receipt(receipt_path, expected_commit)
    target_dir = _ensure_real_directory_chain(root, tuple(TARGET_ROOT.split("/")))

    expected_dirs: set[str] = {TARGET_ROOT}
    for rel_path in expected_files:
        parts = rel_path.split("/")[:-1]
        for idx in range(2, len(parts) + 1):
            expected_dirs.add("/".join(parts[:idx]))

    observed_files: dict[str, Path] = {}
    for dirpath, dirnames, filenames in os.walk(target_dir, topdown=True, followlinks=False):
        current_dir = Path(dirpath)
        rel_dir = current_dir.relative_to(root).as_posix()
        if rel_dir not in expected_dirs:
            raise AnydocSyncError(f"Unexpected directory under {TARGET_ROOT}: {rel_dir}")

        for name in sorted(dirnames):
            entry = current_dir / name
            try:
                st = os.lstat(entry)
            except OSError as error:
                raise AnydocSyncError(f"Cannot stat directory entry {entry}: {error}") from error
            if stat.S_ISLNK(st.st_mode):
                raise AnydocSyncError(f"Symlink rejected inside {TARGET_ROOT}: {entry}")
            if not stat.S_ISDIR(st.st_mode):
                raise AnydocSyncError(f"Non-directory entry rejected inside {TARGET_ROOT}: {entry}")

        for name in sorted(filenames):
            entry = current_dir / name
            try:
                st = os.lstat(entry)
            except OSError as error:
                raise AnydocSyncError(f"Cannot stat file entry {entry}: {error}") from error
            if stat.S_ISLNK(st.st_mode):
                raise AnydocSyncError(f"Symlink rejected inside {TARGET_ROOT}: {entry}")
            if not stat.S_ISREG(st.st_mode):
                raise AnydocSyncError(f"Non-regular file rejected inside {TARGET_ROOT}: {entry}")
            rel_path = entry.relative_to(root).as_posix()
            observed_files[rel_path] = entry

    expected_set = set(expected_files)
    observed_set = set(observed_files)
    missing = sorted(expected_set - observed_set)
    if missing:
        raise AnydocSyncError(f"Missing vendored files ({len(missing)}): {', '.join(missing[:5])}")
    extra = sorted(observed_set - expected_set)
    if extra:
        raise AnydocSyncError(f"Unexpected extra files ({len(extra)}): {', '.join(extra[:5])}")

    for rel_path in sorted(expected_set):
        actual_digest = _sha256_regular_file(observed_files[rel_path])
        expected_digest = expected_files[rel_path]
        if actual_digest != expected_digest:
            raise AnydocSyncError(
                f"SHA-256 mismatch for {rel_path}: expected {expected_digest}, got {actual_digest}"
            )

    return {
        "commit": verified_commit,
        "target_root": TARGET_ROOT,
        "file_count": len(expected_files),
    }


def _git(mirror: Path, *args: str) -> bytes:
    """Execute a read-only Git command against the local upstream mirror.

    Parameters:
        mirror (Path): Local Git repository path for the upstream mirror.
        *args (str): Git subcommand and arguments.

    Returns:
        bytes: Raw stdout bytes produced by Git.

    Raises:
        AnydocSyncError: If Git exits non-zero, times out, or cannot be invoked.
    """
    try:
        result = subprocess.run(
            ["git", "-C", str(mirror), *args],
            capture_output=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise AnydocSyncError(f"Failed to invoke git on {mirror}: {error}") from error
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise AnydocSyncError(f"git {' '.join(args[:2])} failed: {detail}")
    return result.stdout


def _read_mirror_blobs(mirror: Path, commit: str) -> list[tuple[str, str, str]]:
    """Read approved tracked regular blobs from the mirror at the exact pinned commit.

    Parameters:
        mirror (Path): Local Git repository path for the upstream mirror.
        commit (str): Exact 40-character hexadecimal commit SHA-1 to read.

    Returns:
        list[tuple[str, str, str]]: Sorted list of (rel_path, mode, git_blob_oid) tuples.

    Raises:
        AnydocSyncError: If the mirror or commit is invalid, any non-regular entry
        (symlink/submodule/non-blob) appears in the selected paths, or required files are absent.
    """
    if not mirror.exists():
        raise AnydocSyncError(f"Upstream mirror does not exist: {mirror}")
    resolved = _git(mirror, "rev-parse", "--verify", f"{commit}^{{commit}}").decode("ascii").strip()
    if resolved != commit:
        raise AnydocSyncError(f"Resolved commit {resolved} does not match requested {commit}")

    raw_tree = _git(
        mirror,
        "ls-tree",
        "-rz",
        "--full-tree",
        commit,
        "--",
        *ALLOWED_TOP_LEVEL,
        "src",
    )

    entries: list[tuple[str, str, str]] = []
    seen_paths: set[str] = set()
    for record in raw_tree.split(b"\x00"):
        if not record:
            continue
        try:
            header_bytes, path_bytes = record.split(b"\t", 1)
            header = header_bytes.decode("ascii")
            rel_path = path_bytes.decode("utf-8")
        except (ValueError, UnicodeDecodeError) as error:
            raise AnydocSyncError(f"Malformed git ls-tree record: {error}") from error

        parts = header.split()
        if len(parts) != 3:
            raise AnydocSyncError(f"Unexpected git ls-tree header for {rel_path}: {header!r}")
        mode, obj_type, blob_oid = parts
        if obj_type != "blob" or mode not in ("100644", "100755"):
            raise AnydocSyncError(
                f"Rejected non-regular Git entry {rel_path}: mode={mode}, type={obj_type}"
            )
        _validate_relative_posix_path(rel_path, "")
        if not _is_allowed_upstream_path(rel_path):
            raise AnydocSyncError(f"Path outside approved MIT core allowlist: {rel_path}")
        if rel_path in seen_paths:
            raise AnydocSyncError(f"Duplicate Git tree path: {rel_path}")
        seen_paths.add(rel_path)
        entries.append((rel_path, mode, blob_oid))

    for required in ALLOWED_TOP_LEVEL:
        if required not in seen_paths:
            raise AnydocSyncError(f"Required upstream file missing at {commit}: {required}")
    if not any(path.startswith(ALLOWED_PREFIX) for path in seen_paths):
        raise AnydocSyncError(f"No source blobs found under src/ at {commit}")

    entries.sort(key=lambda item: item[0])
    return entries


def _build_receipt_payload(commit: str, files: dict[str, str]) -> dict[str, object]:
    """Build the canonical UPSTREAM.json payload dictionary.

    Parameters:
        commit (str): Exact 40-character hexadecimal Git commit SHA-1.
        files (dict[str, str]): Mapping of repository-relative POSIX paths to SHA-256 digests.

    Returns:
        dict[str, object]: Structured schema v1 UPSTREAM.json payload.

    Raises:
        None.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "upstream": {
            "name": UPSTREAM_NAME,
            "repository": UPSTREAM_REPOSITORY,
            "commit": commit,
            "license": PINNED_LICENSE,
            "license_file": LICENSE_FILE,
        },
        "target_root": TARGET_ROOT,
        "files": {path: files[path] for path in sorted(files)},
    }


def _atomic_write_text(dest: Path, content: str) -> None:
    """Atomically write UTF-8 text to dest using a sibling temporary file and os.replace.

    Parameters:
        dest (Path): Destination file path.
        content (str): UTF-8 string content to write.

    Returns:
        None.

    Raises:
        AnydocSyncError: If parent directory creation, temp write, or replacement fails.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{dest.name}.",
            suffix=".tmp",
            dir=dest.parent,
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
        tmp_path = None
    except OSError as error:
        raise AnydocSyncError(f"Failed to write {dest}: {error}") from error
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def sync_snapshot(
    root: Path,
    mirror: Path,
    receipt_path: Path,
    commit: str = PINNED_COMMIT,
) -> dict[str, object]:
    """Extract the pinned MIT anydoc core from a local Git mirror, verify staged outputs, and swap live targets.

    Parameters:
        root (Path): Repository root where firecrawl/anydoc will be materialized.
        mirror (Path): Path to the local upstream Git mirror repository.
        receipt_path (Path): Destination path for UPSTREAM.json.
        commit (str): Exact 40-character hexadecimal Git commit SHA-1 to import.

    Returns:
        dict[str, object]: Verification summary from check_snapshot on the live tree.

    Raises:
        AnydocSyncError: If mirror extraction, MIT license verification, staged verification,
        or atomic live replacement fails.
    """
    _validate_commit_sha(commit)
    entries = _read_mirror_blobs(mirror, commit)

    scratch = root / "extensionalities" / "target"
    scratch.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="sync-anydoc-", dir=scratch) as tmp_dir:
        stage_root = Path(tmp_dir)
        stage_target = stage_root / TARGET_ROOT
        stage_target.mkdir(parents=True, exist_ok=True)

        digests: dict[str, str] = {}
        for rel_path, mode, blob_oid in entries:
            blob_bytes = _git(mirror, "cat-file", "blob", blob_oid)
            if rel_path == "LICENSE" and b"MIT License" not in blob_bytes:
                raise AnydocSyncError(
                    f"Upstream LICENSE at {commit} does not contain expected MIT License text"
                )
            dest_file = stage_target / rel_path
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            dest_file.write_bytes(blob_bytes)
            os.chmod(dest_file, 0o755 if mode == "100755" else 0o644)
            digests[f"{TARGET_ROOT}/{rel_path}"] = hashlib.sha256(blob_bytes).hexdigest()

        receipt_payload = _build_receipt_payload(commit, digests)
        receipt_text = json.dumps(receipt_payload, indent=2) + "\n"
        stage_receipt = stage_root / "extensionalities" / "UPSTREAM.json"
        stage_receipt.parent.mkdir(parents=True, exist_ok=True)
        stage_receipt.write_text(receipt_text, encoding="utf-8")

        # Verify staged snapshot and staged receipt together before touching live paths.
        check_snapshot(stage_root, stage_receipt, expected_commit=commit)

        live_parent = root / "firecrawl"
        if live_parent.exists():
            parent_st = os.lstat(live_parent)
            if stat.S_ISLNK(parent_st.st_mode) or not stat.S_ISDIR(parent_st.st_mode):
                raise AnydocSyncError(f"Live parent path must be a real directory: {live_parent}")
        else:
            live_parent.mkdir(parents=True, exist_ok=True)

        live_target = root / TARGET_ROOT
        backup_target: Path | None = None
        if os.path.lexists(live_target):
            live_st = os.lstat(live_target)
            if stat.S_ISLNK(live_st.st_mode):
                raise AnydocSyncError(f"Refusing to replace symlink at {live_target}")
            backup_target = Path(tmp_dir) / "previous-anydoc"
            shutil.move(str(live_target), str(backup_target))

        try:
            shutil.move(str(stage_target), str(live_target))
            _atomic_write_text(receipt_path, receipt_text)
        except Exception as error:
            if live_target.exists():
                shutil.rmtree(live_target, ignore_errors=True)
            if backup_target is not None and backup_target.exists():
                shutil.move(str(backup_target), str(live_target))
            if isinstance(error, AnydocSyncError):
                raise
            raise AnydocSyncError(f"Failed while installing verified snapshot: {error}") from error

    return check_snapshot(root, receipt_path, expected_commit=commit)


def _build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for sync_anydoc.py.

    Parameters:
        None.

    Returns:
        argparse.ArgumentParser: Configured CLI parser supporting --check and --sync modes.

    Raises:
        None.
    """
    parser = argparse.ArgumentParser(
        description="Verify offline or refresh the pinned MIT anydoc core snapshot and UPSTREAM.json receipt."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify firecrawl/anydoc offline against UPSTREAM.json without accessing any mirror.",
    )
    mode.add_argument(
        "--sync",
        action="store_true",
        help="Materialize the pinned MIT anydoc snapshot and UPSTREAM.json from a local Git mirror.",
    )
    parser.add_argument(
        "--mirror",
        type=Path,
        default=None,
        help="Path to the local Git mirror repository (required with --sync; forbidden with --check).",
    )
    parser.add_argument(
        "--commit",
        default=None,
        help=(
            "Optional 40-character Git commit SHA-1 (for --check, defaults to verifying "
            f"against the commit recorded in UPSTREAM.json; for --sync, defaults to {PINNED_COMMIT})."
        ),
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Repository root directory containing firecrawl/anydoc and extensionalities/.",
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=None,
        help="Path to UPSTREAM.json receipt (default: <root>/extensionalities/UPSTREAM.json).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the sync_anydoc CLI entrypoint and return a POSIX exit status.

    Parameters:
        argv (list[str] | None): Optional argument list overriding sys.argv[1:].

    Returns:
        int: 0 on successful verification or sync, non-zero on error.

    Raises:
        SystemExit: On invalid CLI argument syntax from argparse.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    root = args.root.resolve()
    receipt_path = (
        args.receipt.resolve()
        if args.receipt is not None
        else root / "extensionalities" / "UPSTREAM.json"
    )

    try:
        if args.check:
            if args.mirror is not None:
                raise AnydocSyncError("--mirror must not be supplied with offline --check")
            summary = check_snapshot(root, receipt_path, expected_commit=args.commit)
            print(
                f"OK: verified {summary['file_count']} files under {summary['target_root']} "
                f"at commit {summary['commit']}"
            )
            return 0

        if args.mirror is None:
            raise AnydocSyncError("--sync requires --mirror <path>")
        sync_commit = args.commit if args.commit is not None else PINNED_COMMIT
        summary = sync_snapshot(root, args.mirror, receipt_path, commit=sync_commit)
        print(
            f"SYNCED: materialized and verified {summary['file_count']} files under "
            f"{summary['target_root']} at commit {summary['commit']}"
        )
        return 0
    except AnydocSyncError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
