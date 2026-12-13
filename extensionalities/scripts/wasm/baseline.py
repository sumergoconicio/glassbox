#!/usr/bin/env python3
"""Module: Glassbox pure-WASM Wave 1 native incumbent baseline and PDF resource probe.
File: baseline.py.
Responsibility: Build or locate the incumbent native glassbox release binary in an isolated
Cargo build directory, generate deterministic synthetic PDFs (small, long 50-page,
PDF 1.5 compressed /ObjStm + /XRef, and high-ratio compressed streams), measure latency
and per-process peak RSS for inspect and extract, and emit machine-readable and Markdown
reports with proposed concrete PDF resource thresholds for Drive ratification.

Run from the repository root:
    python3 -B extensionalities/scripts/wasm/baseline.py --run-id wave-1

Requires Python 3.11+ (stdlib only), Git, Cargo/Rustc (unless --skip-build/--binary),
and optionally /usr/bin/time for exact per-process peak RSS measurement.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import resource
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import zlib

REPO_ROOT = Path(__file__).resolve().parents[3]
EXT_DIR = REPO_ROOT / "extensionalities"
MANIFEST_PATH = EXT_DIR / "Cargo.toml"
FEATURE_SLUG = "20261213_pure-wasm-anydoc-extract"
VERIFICATION_ROOT = EXT_DIR / "target" / "verification" / FEATURE_SLUG


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_capture(
    cmd: list[str],
    *,
    cwd: Path = REPO_ROOT,
    env: dict[str, str] | None = None,
    timeout: float = 600.0,
) -> subprocess.CompletedProcess[str]:
    """Run a command capturing UTF-8 text stdout and stderr."""
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def collect_git_info() -> dict[str, object]:
    """Collect current Git revision, branch, and dirty state."""
    rev = run_capture(["git", "rev-parse", "HEAD"])
    branch = run_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    status = run_capture(["git", "status", "--porcelain"])
    dirty_lines = [line for line in status.stdout.splitlines() if line.strip()]
    return {
        "revision": rev.stdout.strip() if rev.returncode == 0 else "unknown",
        "branch": branch.stdout.strip() if branch.returncode == 0 else "unknown",
        "dirty": bool(dirty_lines),
        "dirty_paths": dirty_lines,
    }


def collect_host_info() -> dict[str, object]:
    """Collect host OS, CPU, memory, and toolchain versions."""
    rustc = run_capture(["rustc", "--version"])
    cargo = run_capture(["cargo", "--version"])

    cpu_model = platform.processor() or "unknown"
    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.exists():
        try:
            for line in cpuinfo_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lower().startswith(("model name", "hardware", "cpu part")):
                    _, _, value = line.partition(":")
                    if value.strip():
                        cpu_model = value.strip()
                        break
        except OSError:
            pass

    mem_total_kib: int | None = None
    mem_avail_kib: int | None = None
    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.exists():
        try:
            for line in meminfo_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("MemTotal:"):
                    mem_total_kib = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    mem_avail_kib = int(line.split()[1])
        except (OSError, ValueError, IndexError):
            pass

    gnu_time = shutil.which("/usr/bin/time") or shutil.which("time")
    has_gnu_time = False
    if gnu_time and Path(gnu_time).exists():
        probe = run_capture([gnu_time, "-v", "--", "/bin/true"])
        has_gnu_time = "Maximum resident set size" in (probe.stderr or "")

    return {
        "hostname": socket.gethostname(),
        "os": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "cpu_model": cpu_model,
        "mem_total_kib": mem_total_kib,
        "mem_available_kib": mem_avail_kib,
        "rustc_version": rustc.stdout.strip() if rustc.returncode == 0 else "unknown",
        "cargo_version": cargo.stdout.strip() if cargo.returncode == 0 else "unknown",
        "python_version": sys.version.split()[0],
        "gnu_time_path": gnu_time if has_gnu_time else None,
        "rss_method": "gnu_time_v" if has_gnu_time else "rusage_children_fallback",
    }


# ---------------------------------------------------------------------------
# Deterministic pure-Python PDF 1.4 and PDF 1.5 generators (stdlib only)
# ---------------------------------------------------------------------------


def pdf_escape_literal(text: str) -> bytes:
    """Escape ASCII text for a PDF literal string (...)."""
    escaped = (
        text.replace("\\", "\\\\")
        .replace("(", "\\(")
        .replace(")", "\\)")
    )
    return escaped.encode("ascii")


def make_text_content_stream(lines: list[str], extra_comment_bytes: bytes = b"") -> bytes:
    """Build a valid PDF page content stream using standard Helvetica (/F1)."""
    parts = [b"BT\n/F1 11 Tf\n72 740 Td\n14 TL\n"]
    for index, line in enumerate(lines):
        escaped = pdf_escape_literal(line)
        if index == 0:
            parts.append(b"(" + escaped + b") Tj\n")
        else:
            parts.append(b"T* (" + escaped + b") Tj\n")
    parts.append(b"ET\n")
    if extra_comment_bytes:
        parts.append(extra_comment_bytes)
    return b"".join(parts)


def assemble_pdf_14(
    objects: dict[int, bytes],
    root_id: int,
    info_id: int,
) -> bytes:
    """Assemble a deterministic PDF 1.4 file with classic xref table."""
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    max_id = max(objects.keys())
    offsets: dict[int, int] = {}
    for obj_id in range(1, max_id + 1):
        if obj_id not in objects:
            continue
        offsets[obj_id] = len(out)
        out.extend(f"{obj_id} 0 obj\n".encode("ascii"))
        out.extend(objects[obj_id])
        if not objects[obj_id].endswith(b"\n"):
            out.extend(b"\n")
        out.extend(b"endobj\n")

    xref_offset = len(out)
    out.extend(f"xref\n0 {max_id + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for obj_id in range(1, max_id + 1):
        if obj_id in offsets:
            out.extend(f"{offsets[obj_id]:010d} 00000 n \n".encode("ascii"))
        else:
            out.extend(b"0000000000 65535 f \n")

    out.extend(
        (
            f"trailer\n<< /Size {max_id + 1} /Root {root_id} 0 R /Info {info_id} 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)


def assemble_pdf_15_with_objstm(
    normal_objects: dict[int, bytes],
    objstm_groups: list[tuple[int, list[tuple[int, bytes]]]],
    root_id: int,
    info_id: int,
) -> tuple[bytes, dict[str, int]]:
    """Assemble a deterministic PDF 1.5 file with FlateDecode /ObjStm and /XRef stream.

    Returns (pdf_bytes, compression_stats).
    """
    out = bytearray(b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n")
    offsets: dict[int, int] = {}
    compressed_index: dict[int, tuple[int, int]] = {}

    objstm_raw_bytes = 0
    objstm_compressed_bytes = 0
    compressed_object_count = 0

    all_normal = dict(normal_objects)

    for objstm_id, entries in objstm_groups:
        header_tokens: list[str] = []
        body_chunks: list[bytes] = []
        rel_offset = 0
        for idx, (inner_id, inner_body) in enumerate(entries):
            header_tokens.append(f"{inner_id} {rel_offset}")
            chunk = inner_body.strip() + b"\n"
            body_chunks.append(chunk)
            rel_offset += len(chunk)
            compressed_index[inner_id] = (objstm_id, idx)
            compressed_object_count += 1

        header_bytes = (" ".join(header_tokens) + "\n").encode("ascii")
        raw_stream = header_bytes + b"".join(body_chunks)
        comp_stream = zlib.compress(raw_stream, level=9)
        objstm_raw_bytes += len(raw_stream)
        objstm_compressed_bytes += len(comp_stream)

        all_normal[objstm_id] = (
            f"<< /Type /ObjStm /N {len(entries)} /First {len(header_bytes)} "
            f"/Filter /FlateDecode /Length {len(comp_stream)} >>\nstream\n"
        ).encode("ascii") + comp_stream + b"\nendstream"

    max_existing = max(
        max(all_normal.keys(), default=0),
        max(compressed_index.keys(), default=0),
    )
    xref_id = max_existing + 1

    for obj_id in sorted(all_normal.keys()):
        offsets[obj_id] = len(out)
        out.extend(f"{obj_id} 0 obj\n".encode("ascii"))
        out.extend(all_normal[obj_id])
        if not all_normal[obj_id].endswith(b"\n"):
            out.extend(b"\n")
        out.extend(b"endobj\n")

    size = xref_id + 1
    xref_offset = len(out)
    offsets[xref_id] = xref_offset

    # /W [1 4 2] -> type (1 byte), field2 (4-byte big-endian uint), field3 (2-byte big-endian uint)
    xref_rows = [struct.pack(">BIH", 0, 0, 65535)]
    for obj_id in range(1, size):
        if obj_id in offsets:
            xref_rows.append(struct.pack(">BIH", 1, offsets[obj_id], 0))
        elif obj_id in compressed_index:
            objstm_id, idx = compressed_index[obj_id]
            xref_rows.append(struct.pack(">BIH", 2, objstm_id, idx))
        else:
            xref_rows.append(struct.pack(">BIH", 0, 0, 65535))

    raw_xref = b"".join(xref_rows)
    comp_xref = zlib.compress(raw_xref, level=9)

    out.extend(f"{xref_id} 0 obj\n".encode("ascii"))
    out.extend(
        (
            f"<< /Type /XRef /Size {size} /W [1 4 2] "
            f"/Root {root_id} 0 R /Info {info_id} 0 R "
            f"/Filter /FlateDecode /Length {len(comp_xref)} >>\nstream\n"
        ).encode("ascii")
    )
    out.extend(comp_xref)
    out.extend(b"\nendstream\nendobj\n")
    out.extend(f"startxref\n{xref_offset}\n%%EOF\n".encode("ascii"))

    stats = {
        "total_indirect_objects": max_existing + 1,  # includes xref stream object
        "normal_object_count": len(all_normal) + 1,
        "compressed_object_count": compressed_object_count,
        "objstm_stream_count": len(objstm_groups),
        "objstm_uncompressed_bytes": objstm_raw_bytes,
        "objstm_compressed_bytes": objstm_compressed_bytes,
        "xref_uncompressed_bytes": len(raw_xref),
        "xref_compressed_bytes": len(comp_xref),
    }
    return bytes(out), stats


def generate_small_digital_pdf() -> tuple[bytes, dict[str, object]]:
    """Generate a deterministic 3-page clean digital PDF."""
    pages_id = 2
    font_id = 3
    info_id = 4
    objects: dict[int, bytes] = {
        1: f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii"),
        font_id: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        info_id: (
            b"<< /Title (Glassbox Baseline Small Digital PDF) "
            b"/Author (Glassbox Verification Harness) "
            b"/Producer (baseline.py pure-stdlib) >>"
        ),
    }

    page_ids: list[int] = []
    next_id = 5
    for page_num in range(1, 4):
        page_id = next_id
        content_id = next_id + 1
        next_id += 2
        page_ids.append(page_id)

        lines = [
            f"Glassbox Baseline Small Digital Document - Page {page_num} of 3",
            f"Section {page_num}.1: Deterministic synthetic text for baseline latency measurement.",
            f"Paragraph {page_num}: Spatial text extraction should preserve physical page {page_num}.",
            f"Key Metrics Row {page_num} | Metric-A: {page_num * 10} | Metric-B: {page_num * 25}",
            f"End of verified digital prose on page {page_num}.",
        ]
        stream = make_text_content_stream(lines)
        objects[content_id] = (
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"endstream"
        )
        objects[page_id] = (
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        ).encode("ascii")

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")

    data = assemble_pdf_14(objects, root_id=1, info_id=info_id)
    meta = {
        "kind": "small_digital",
        "pdf_version": "1.4",
        "page_count": 3,
        "total_indirect_objects": len(objects),
        "description": "3-page clean digital PDF with deterministic prose and tabular lines",
    }
    return data, meta


def generate_long_50p_digital_pdf() -> tuple[bytes, dict[str, object]]:
    """Generate a deterministic 50-page structured digital PDF with /PageLabels."""
    pages_id = 2
    font_id = 3
    info_id = 4
    labels_id = 5

    objects: dict[int, bytes] = {
        1: (
            f"<< /Type /Catalog /Pages {pages_id} 0 R /PageLabels {labels_id} 0 R >>"
        ).encode("ascii"),
        font_id: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        info_id: (
            b"<< /Title (Glassbox Baseline 50-Page Structured Report) "
            b"/Author (Glassbox Verification Harness) "
            b"/Subject (Single-Page Slice vs Full Extraction Benchmark) >>"
        ),
        # Pages 1..4 labeled i..iv, pages 5..50 labeled 1..46
        labels_id: b"<< /Nums [0 << /S /r >> 4 << /S /D /St 1 >>] >>",
    }

    page_ids: list[int] = []
    next_id = 6
    total_content_raw = 0
    total_content_comp = 0

    for page_num in range(1, 51):
        page_id = next_id
        content_id = next_id + 1
        next_id += 2
        page_ids.append(page_id)

        lines = [
            f"Quarterly Technical Report - Physical Page {page_num} of 50",
            f"Chapter {(page_num - 1) // 5 + 1}, Section {page_num}: Operational Summary",
            f"Item {page_num}-A: Verified deterministic digital text block for slice extraction.",
            f"Item {page_num}-B: Anchor locator token PAGE_SENTINEL_{page_num:03d} on physical page {page_num}.",
            f"Table Header | Region | Quarter | Observed | Baseline",
            f"Row 1 | North-{page_num} | Q1 | {100 + page_num} | {95 + page_num}",
            f"Row 2 | South-{page_num} | Q2 | {200 + page_num} | {190 + page_num}",
            f"Row 3 | East-{page_num} | Q3 | {300 + page_num} | {285 + page_num}",
            f"Row 4 | West-{page_num} | Q4 | {400 + page_num} | {390 + page_num}",
            f"Closing observation for page {page_num}: all figures verified against local synthetic oracle.",
        ]
        raw_stream = make_text_content_stream(lines)
        comp_stream = zlib.compress(raw_stream, level=6)
        total_content_raw += len(raw_stream)
        total_content_comp += len(comp_stream)

        objects[content_id] = (
            f"<< /Filter /FlateDecode /Length {len(comp_stream)} >>\nstream\n".encode("ascii")
            + comp_stream
            + b"\nendstream"
        )
        objects[page_id] = (
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        ).encode("ascii")

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")

    data = assemble_pdf_14(objects, root_id=1, info_id=info_id)
    meta = {
        "kind": "long_50p_digital",
        "pdf_version": "1.4",
        "page_count": 50,
        "total_indirect_objects": len(objects),
        "content_uncompressed_bytes": total_content_raw,
        "content_compressed_bytes": total_content_comp,
        "description": "50-page structured PDF with /PageLabels for single-page slice (--pages 1, --pages 25-25) vs full extraction",
    }
    return data, meta


def generate_compressed_objstm_pdf() -> tuple[bytes, dict[str, object]]:
    """Generate a PDF 1.5 with FlateDecode /ObjStm compressed object streams and /XRef stream.

    Packs 10 /Page dictionaries, /Info, and 300 auxiliary structured metadata/dictionary objects
    (~311 compressed indirect objects across 4 /ObjStm streams, ~350+ total objects, ~350 KiB
    uncompressed /ObjStm compressed down to a few KiB) to measure object-stream expansion safely.
    """
    catalog_id = 1
    pages_id = 2
    font_id = 3
    info_id = 4  # stored inside ObjStm to force ObjStm decompression during inspect

    normal_objects: dict[int, bytes] = {
        catalog_id: f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii"),
        font_id: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }

    page_ids: list[int] = []
    compressed_entries: list[tuple[int, bytes]] = [
        (
            info_id,
            b"<< /Title (Glassbox Compressed ObjStm Baseline PDF) "
            b"/Author (Glassbox Verification Harness) "
            b"/Subject (PDF 1.5 ObjStm and XRef Stream Probe) >>",
        )
    ]

    next_id = 5
    content_raw_total = 0
    content_comp_total = 0

    for page_num in range(1, 11):
        page_id = next_id
        content_id = next_id + 1
        next_id += 2
        page_ids.append(page_id)

        lines = [
            f"Compressed Object-Stream PDF 1.5 - Page {page_num} of 10",
            f"This page dictionary is stored inside a FlateDecode /ObjStm stream.",
            f"Verification token OBJSTM_PAGE_{page_num:02d} confirms compressed tree traversal.",
        ]
        raw_stream = make_text_content_stream(lines)
        comp_stream = zlib.compress(raw_stream, level=9)
        content_raw_total += len(raw_stream)
        content_comp_total += len(comp_stream)

        normal_objects[content_id] = (
            f"<< /Filter /FlateDecode /Length {len(comp_stream)} >>\nstream\n".encode("ascii")
            + comp_stream
            + b"\nendstream"
        )
        # Put /Page dictionaries inside /ObjStm so readers MUST decompress /ObjStm to count pages
        page_dict = (
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        ).encode("ascii")
        compressed_entries.append((page_id, page_dict))

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    normal_objects[pages_id] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    )

    # Add 300 indirect metadata/structural objects (~1 KiB each) inside /ObjStm streams
    aux_payload = "glassbox-objstm-structural-record-0123456789abcdef-" * 18  # ~900 bytes
    for aux_idx in range(300):
        aux_id = next_id
        next_id += 1
        aux_dict = (
            f"<< /Type /GlassboxAux /Index {aux_idx} "
            f"/Payload ({aux_payload}{aux_idx:04d}) >>"
        ).encode("ascii")
        compressed_entries.append((aux_id, aux_dict))

    # Split compressed entries across 4 /ObjStm streams (~78 objects per stream)
    chunk_size = 80
    objstm_groups: list[tuple[int, list[tuple[int, bytes]]]] = []
    for start in range(0, len(compressed_entries), chunk_size):
        objstm_id = next_id
        next_id += 1
        objstm_groups.append((objstm_id, compressed_entries[start : start + chunk_size]))

    data, stats = assemble_pdf_15_with_objstm(
        normal_objects=normal_objects,
        objstm_groups=objstm_groups,
        root_id=catalog_id,
        info_id=info_id,
    )
    ratio = (
        round(stats["objstm_uncompressed_bytes"] / stats["objstm_compressed_bytes"], 2)
        if stats["objstm_compressed_bytes"] > 0
        else 0.0
    )
    meta = {
        "kind": "compressed_objstm",
        "pdf_version": "1.5",
        "page_count": 10,
        "content_uncompressed_bytes": content_raw_total,
        "content_compressed_bytes": content_comp_total,
        "objstm_expansion_ratio": ratio,
        "overall_stream_uncompressed_bytes": (
            stats["objstm_uncompressed_bytes"]
            + stats["xref_uncompressed_bytes"]
            + content_raw_total
        ),
        **stats,
        "description": (
            "PDF 1.5 with FlateDecode /ObjStm (~311 compressed objects across 4 streams) "
            "and /XRef stream to measure object-stream decompression and structural load"
        ),
    }
    return data, meta


def generate_compressed_high_ratio_pdf() -> tuple[bytes, dict[str, object]]:
    """Generate a PDF 1.5 with high-ratio FlateDecode amplification (~10 MiB -> <200 KiB).

    Combines:
      - ~2 MiB uncompressed FlateDecode /ObjStm (hits structural loader / inspect)
      - ~8 MiB uncompressed FlateDecode /Contents across 4 pages (hits content stream decode / extract)
    Total uncompressed stream bytes ~10 MiB compressed into a <100 KiB valid PDF 1.5 file.
    """
    catalog_id = 1
    pages_id = 2
    font_id = 3
    info_id = 4

    normal_objects: dict[int, bytes] = {
        catalog_id: f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii"),
        font_id: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }

    compressed_entries: list[tuple[int, bytes]] = [
        (
            info_id,
            b"<< /Title (Glassbox High-Ratio Compression Probe PDF) "
            b"/Author (Glassbox Verification Harness) "
            b"/Subject (10 MiB Uncompressed Stream Amplification Measurement) >>",
        )
    ]

    # 4 pages, each with ~2 MiB of repetitive valid PDF comments + clean text lines (~8 MiB total)
    # Using valid PDF `%` comments keeps extracted text compact while forcing full zlib inflation
    # and content-stream tokenization of ~8 MiB during extraction.
    comment_line = (b"% " + (b"A" * 77) + b"\n")  # 80 bytes per line
    per_page_padding = comment_line * 26214  # ~2,097,120 bytes (~2.0 MiB) per page

    page_ids: list[int] = []
    next_id = 5
    content_raw_total = 0
    content_comp_total = 0

    for page_num in range(1, 5):
        page_id = next_id
        content_id = next_id + 1
        next_id += 2
        page_ids.append(page_id)

        lines = [
            f"High-Ratio Compressed Stream Probe - Page {page_num} of 4",
            f"This page stream inflates to ~2.0 MiB from a few KiB of FlateDecode data.",
            f"Verified extraction sentinel HIGH_RATIO_PAGE_{page_num:02d}.",
        ]
        raw_stream = make_text_content_stream(lines, extra_comment_bytes=per_page_padding)
        comp_stream = zlib.compress(raw_stream, level=9)
        content_raw_total += len(raw_stream)
        content_comp_total += len(comp_stream)

        normal_objects[content_id] = (
            f"<< /Filter /FlateDecode /Length {len(comp_stream)} >>\nstream\n".encode("ascii")
            + comp_stream
            + b"\nendstream"
        )
        page_dict = (
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        ).encode("ascii")
        compressed_entries.append((page_id, page_dict))

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    normal_objects[pages_id] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    )

    # Add 64 indirect dictionary objects each containing a ~32 KiB repetitive string (~2.0 MiB total /ObjStm)
    rep_block = "B" * 32768
    for idx in range(64):
        aux_id = next_id
        next_id += 1
        aux_dict = (
            f"<< /Type /GlassboxHighRatioObj /Index {idx} /Blob ({rep_block}) >>"
        ).encode("ascii")
        compressed_entries.append((aux_id, aux_dict))

    objstm_id = next_id
    objstm_groups = [(objstm_id, compressed_entries)]

    data, stats = assemble_pdf_15_with_objstm(
        normal_objects=normal_objects,
        objstm_groups=objstm_groups,
        root_id=catalog_id,
        info_id=info_id,
    )
    total_uncompressed = (
        stats["objstm_uncompressed_bytes"]
        + stats["xref_uncompressed_bytes"]
        + content_raw_total
    )
    overall_ratio = round(total_uncompressed / len(data), 2) if len(data) > 0 else 0.0
    objstm_ratio = (
        round(stats["objstm_uncompressed_bytes"] / stats["objstm_compressed_bytes"], 2)
        if stats["objstm_compressed_bytes"] > 0
        else 0.0
    )
    content_ratio = (
        round(content_raw_total / content_comp_total, 2)
        if content_comp_total > 0
        else 0.0
    )
    meta = {
        "kind": "compressed_high_ratio",
        "pdf_version": "1.5",
        "page_count": 4,
        "content_uncompressed_bytes": content_raw_total,
        "content_compressed_bytes": content_comp_total,
        "content_expansion_ratio": content_ratio,
        "objstm_expansion_ratio": objstm_ratio,
        "overall_stream_uncompressed_bytes": total_uncompressed,
        "overall_file_expansion_ratio": overall_ratio,
        **stats,
        "description": (
            "High-ratio FlateDecode PDF 1.5 (~2 MiB /ObjStm + ~8 MiB /Contents = ~10 MiB "
            "uncompressed streams compressed to <100 KiB) to measure decompression amplification and RSS"
        ),
    }
    return data, meta


def stage_inputs(inputs_dir: Path) -> list[dict[str, object]]:
    """Generate and write all four deterministic baseline synthetic PDFs."""
    inputs_dir.mkdir(parents=True, exist_ok=True)
    generators = [
        ("small_digital.pdf", generate_small_digital_pdf),
        ("long_50p_digital.pdf", generate_long_50p_digital_pdf),
        ("compressed_objstm.pdf", generate_compressed_objstm_pdf),
        ("compressed_high_ratio.pdf", generate_compressed_high_ratio_pdf),
    ]
    records: list[dict[str, object]] = []
    for filename, fn in generators:
        pdf_bytes, meta = fn()
        out_path = inputs_dir / filename
        out_path.write_bytes(pdf_bytes)
        records.append(
            {
                "name": filename,
                "path": str(out_path),
                "size_bytes": len(pdf_bytes),
                "sha256": sha256_file(out_path),
                **meta,
            }
        )
    return records


# ---------------------------------------------------------------------------
# Build / locate incumbent release binary
# ---------------------------------------------------------------------------


def prepare_binary(
    *,
    build_dir: Path,
    external_binary: str | None,
    skip_build: bool,
) -> dict[str, object]:
    """Build or locate the release glassbox binary in the isolated build directory."""
    existing_shared_release = EXT_DIR / "target" / "release" / "glassbox"
    shared_release_info = {
        "path": str(existing_shared_release),
        "exists": existing_shared_release.exists(),
        "size_bytes": existing_shared_release.stat().st_size if existing_shared_release.exists() else None,
        "sha256": sha256_file(existing_shared_release) if existing_shared_release.exists() else None,
    }

    if external_binary:
        binary_path = Path(external_binary).expanduser().resolve()
        if not binary_path.is_file() or not os.access(binary_path, os.X_OK):
            raise RuntimeError(f"Supplied --binary is not an executable file: {binary_path}")
        return {
            "mode": "external_binary",
            "binary_path": str(binary_path),
            "binary_size_bytes": binary_path.stat().st_size,
            "binary_sha256": sha256_file(binary_path),
            "isolated_build_dir": str(build_dir),
            "build_command": None,
            "build_exit_code": None,
            "build_duration_sec": None,
            "shared_release_observed": shared_release_info,
        }

    isolated_binary = build_dir / "release" / "glassbox"
    receipt_path = build_dir / "build_receipt.json"
    if skip_build and isolated_binary.is_file() and os.access(isolated_binary, os.X_OK):
        prior: dict[str, object] = {}
        if receipt_path.is_file():
            try:
                prior = json.loads(receipt_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                prior = {}
        return {
            "mode": "isolated_cached",
            "binary_path": str(isolated_binary),
            "binary_size_bytes": isolated_binary.stat().st_size,
            "binary_sha256": sha256_file(isolated_binary),
            "isolated_build_dir": str(build_dir),
            "isolated_build_home": prior.get("isolated_build_home", str(build_dir / "build-home")),
            "cargo_target_dir": str(build_dir),
            "cargo_build_build_dir": str(build_dir),
            "build_command": prior.get("build_command"),
            "build_exit_code": prior.get("build_exit_code", 0),
            "build_duration_sec": prior.get("build_duration_sec", 0.0),
            "shared_release_observed": shared_release_info,
        }

    build_dir.mkdir(parents=True, exist_ok=True)
    # Isolate build-time HOME so tesseract-rs builds architecture-native static archives
    # instead of reusing any stale cross-arch $HOME/.tesseract-rs cache (e.g. x86-64 on aarch64),
    # while pinning CARGO_HOME, RUSTUP_HOME, and XDG_CACHE_HOME to shared download caches.
    real_home = Path(os.environ.get("HOME") or Path.home())
    build_home = build_dir / "build-home"
    iso_tess_dir = build_home / ".tesseract-rs"
    iso_tess_dir.mkdir(parents=True, exist_ok=True)
    real_tess_dir = real_home / ".tesseract-rs"
    seeded_subdirs: list[str] = []
    for subdir in ("third_party", "tessdata"):
        src = real_tess_dir / subdir
        dst = iso_tess_dir / subdir
        if src.is_dir() and not dst.exists():
            shutil.copytree(src, dst)
            seeded_subdirs.append(subdir)

    cmd = [
        "cargo",
        "build",
        "--locked",
        "--release",
        "--manifest-path",
        str(MANIFEST_PATH.relative_to(REPO_ROOT)),
        "--bin",
        "glassbox",
    ]
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(build_dir)
    env["CARGO_BUILD_BUILD_DIR"] = str(build_dir)
    env["HOME"] = str(build_home)
    env["CARGO_HOME"] = os.environ.get("CARGO_HOME") or str(real_home / ".cargo")
    env["RUSTUP_HOME"] = os.environ.get("RUSTUP_HOME") or str(real_home / ".rustup")
    env["XDG_CACHE_HOME"] = os.environ.get("XDG_CACHE_HOME") or str(real_home / ".cache")

    print(
        f"[baseline] Building isolated release binary in {build_dir} (HOME={build_home}) ...",
        file=sys.stderr,
        flush=True,
    )
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = round(time.perf_counter() - t0, 3)

    if proc.returncode != 0 or not isolated_binary.is_file():
        stderr_tail = "\n".join((proc.stderr or "").splitlines()[-40:])
        raise RuntimeError(
            f"Isolated cargo build failed (exit {proc.returncode}) after {elapsed}s:\n{stderr_tail}"
        )

    result = {
        "mode": "isolated_cargo_build",
        "binary_path": str(isolated_binary),
        "binary_size_bytes": isolated_binary.stat().st_size,
        "binary_sha256": sha256_file(isolated_binary),
        "isolated_build_dir": str(build_dir),
        "isolated_build_home": str(build_home),
        "seeded_tesseract_subdirs": seeded_subdirs,
        "cargo_target_dir": str(build_dir),
        "cargo_build_build_dir": str(build_dir),
        "build_command": " ".join(cmd),
        "build_exit_code": proc.returncode,
        "build_duration_sec": elapsed,
        "shared_release_observed": shared_release_info,
    }
    receipt_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# Measurement harness (cold, warmups, measured runs, per-process peak RSS)
# ---------------------------------------------------------------------------


def percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile on a non-empty sorted list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_values[lo]
    frac = rank - lo
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])


def parse_gnu_time_metrics(text: str) -> dict[str, object]:
    """Extract peak RSS (KiB), user time, and sys time from /usr/bin/time -v output."""
    rss_kib: int | None = None
    user_sec: float | None = None
    sys_sec: float | None = None

    m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", text)
    if m_rss:
        rss_kib = int(m_rss.group(1))
    m_user = re.search(r"User time \(seconds\):\s*([0-9.]+)", text)
    if m_user:
        user_sec = float(m_user.group(1))
    m_sys = re.search(r"System time \(seconds\):\s*([0-9.]+)", text)
    if m_sys:
        sys_sec = float(m_sys.group(1))

    return {
        "peak_rss_kib": rss_kib,
        "user_sec": user_sec,
        "sys_sec": sys_sec,
    }


def summarize_json_output(stdout_bytes: bytes) -> dict[str, object]:
    """Summarize Glassbox v3 JSON stdout without persisting full extracted prose."""
    summary: dict[str, object] = {
        "stdout_bytes": len(stdout_bytes),
        "stdout_sha256": hashlib.sha256(stdout_bytes).hexdigest(),
        "json_valid": False,
    }
    try:
        payload = json.loads(stdout_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        summary["json_error"] = str(exc)
        return summary

    summary["json_valid"] = True
    summary["schema_version"] = payload.get("schema_version")
    summary["kind"] = payload.get("kind")
    summary["status"] = payload.get("status")
    summary["completeness"] = payload.get("completeness")

    if payload.get("kind") == "inspect":
        structure = payload.get("structure") or {}
        counts = structure.get("counts") or {}
        pdf_struct = structure.get("pdf") or {}
        readiness = payload.get("readiness") or {}
        summary["page_count"] = counts.get("pages", pdf_struct.get("pages"))
        summary["encrypted"] = readiness.get("encrypted")
        summary["extractable"] = readiness.get("extractable")
        summary["title"] = (payload.get("description") or {}).get("title")
    elif payload.get("kind") == "extract":
        metadata = payload.get("metadata") or {}
        structure = metadata.get("structure") or {}
        counts = structure.get("counts") or {}
        selection = payload.get("selection") or {}
        content = payload.get("content") or {}
        units = content.get("units") or []
        summary["page_count"] = counts.get("pages")
        summary["returned_indices"] = selection.get("returned_indices")
        summary["returned_unit_count"] = len(units)
        summary["selection_omitted"] = selection.get("omitted")
        summary["extracted_text_chars"] = sum(
            len(u.get("text") or "") for u in units if isinstance(u, dict)
        )
    diagnostics = payload.get("diagnostics") or []
    if diagnostics:
        summary["diagnostic_codes"] = [d.get("code") for d in diagnostics if isinstance(d, dict)]
    return summary


def measure_case(
    *,
    case_id: str,
    input_name: str,
    operation: str,
    cmd: list[str],
    warmups: int,
    runs: int,
    slow_threshold_ms: float,
    slow_runs: int,
    gnu_time_path: str | None,
    rss_probes: int = 3,
) -> dict[str, object]:
    """Run cold latency, warm-ups, measured warm runs, and per-process peak RSS probes."""
    print(f"[baseline] Measuring {case_id} ...", file=sys.stderr, flush=True)

    # 1. Cold run (direct subprocess, captures output summary and exit code)
    t0 = time.perf_counter()
    cold_proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, check=False)
    cold_ms = (time.perf_counter() - t0) * 1000.0
    output_summary = summarize_json_output(cold_proc.stdout)
    stderr_excerpt = cold_proc.stderr.decode("utf-8", errors="replace").strip()[:400]

    # Decide run counts (preserve 5 warmups + 21 runs unless genuinely slow > threshold)
    actual_warmups = warmups
    actual_runs = runs
    capped_for_runtime = False
    if cold_ms > slow_threshold_ms:
        actual_warmups = min(warmups, 2)
        actual_runs = min(runs, slow_runs)
        capped_for_runtime = True

    # 2. Warm-up runs
    exit_codes = [cold_proc.returncode]
    for _ in range(actual_warmups):
        w_proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, check=False)
        exit_codes.append(w_proc.returncode)

    # 3. Measured warm runs (pure wall-clock latency without /usr/bin/time wrapper)
    samples_ms: list[float] = []
    for _ in range(actual_runs):
        s0 = time.perf_counter()
        m_proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, check=False)
        s_ms = (time.perf_counter() - s0) * 1000.0
        samples_ms.append(round(s_ms, 3))
        exit_codes.append(m_proc.returncode)

    sorted_ms = sorted(samples_ms)
    timing = {
        "cold_ms": round(cold_ms, 3),
        "warmup_count": actual_warmups,
        "measured_count": actual_runs,
        "capped_for_runtime": capped_for_runtime,
        "warm_min_ms": round(sorted_ms[0], 3),
        "warm_p50_ms": round(percentile(sorted_ms, 50.0), 3),
        "warm_p95_ms": round(percentile(sorted_ms, 95.0), 3),
        "warm_max_ms": round(sorted_ms[-1], 3),
        "warm_mean_ms": round(statistics.mean(sorted_ms), 3),
        "samples_ms": samples_ms,
    }

    # 4. Per-process Peak RSS probes
    rss_samples_kib: list[int] = []
    user_secs: list[float] = []
    sys_secs: list[float] = []
    if gnu_time_path:
        with tempfile.TemporaryDirectory(prefix="gb-time-") as tmp_dir:
            time_out = Path(tmp_dir) / "time.txt"
            for _ in range(rss_probes):
                t_cmd = [gnu_time_path, "-v", "-o", str(time_out), "--", *cmd]
                t_proc = subprocess.run(
                    t_cmd, cwd=str(REPO_ROOT), capture_output=True, check=False
                )
                exit_codes.append(t_proc.returncode)
                if time_out.exists():
                    parsed = parse_gnu_time_metrics(
                        time_out.read_text(encoding="utf-8", errors="replace")
                    )
                    if parsed["peak_rss_kib"] is not None:
                        rss_samples_kib.append(int(parsed["peak_rss_kib"]))
                    if parsed["user_sec"] is not None:
                        user_secs.append(float(parsed["user_sec"]))
                    if parsed["sys_sec"] is not None:
                        sys_secs.append(float(parsed["sys_sec"]))
    else:
        # Fallback: RUSAGE_CHILDREN high-water mark (less isolated than /usr/bin/time -v)
        rss_samples_kib.append(int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss))

    rss = {
        "method": "gnu_time_v" if gnu_time_path else "rusage_children_fallback",
        "probe_count": len(rss_samples_kib),
        "peak_rss_kib_min": min(rss_samples_kib) if rss_samples_kib else None,
        "peak_rss_kib_median": int(statistics.median(rss_samples_kib)) if rss_samples_kib else None,
        "peak_rss_kib_max": max(rss_samples_kib) if rss_samples_kib else None,
        "peak_rss_mib_max": round(max(rss_samples_kib) / 1024.0, 2) if rss_samples_kib else None,
        "samples_kib": rss_samples_kib,
        "user_sec_median": round(statistics.median(user_secs), 4) if user_secs else None,
        "sys_sec_median": round(statistics.median(sys_secs), 4) if sys_secs else None,
    }

    return {
        "case_id": case_id,
        "input_name": input_name,
        "operation": operation,
        "command": " ".join(cmd),
        "exit_code_cold": cold_proc.returncode,
        "all_exit_codes_unique": sorted(set(exit_codes)),
        "stderr_excerpt": stderr_excerpt,
        "output_summary": output_summary,
        "timing": timing,
        "memory": rss,
    }


def build_proposed_thresholds(measurements: list[dict[str, object]]) -> dict[str, object]:
    """Assemble concrete numeric resource thresholds for Wave 3 Drive ratification."""
    max_rss_kib = max(
        (m["memory"]["peak_rss_kib_max"] or 0) for m in measurements
    )
    return {
        "status": "proposed_for_wave_3_drive_ratification",
        "observed_incumbent_peak_rss_kib": max_rss_kib,
        "observed_incumbent_peak_rss_mib": round(max_rss_kib / 1024.0, 2),
        "aggregate_admission_budgets": {
            "native_max_physical_input_bytes": 256 * 1024 * 1024,
            "native_aggregate_concurrent_pdf_bytes": 256 * 1024 * 1024,
            "browser_default_pre_copy_input_bytes": 64 * 1024 * 1024,
            "browser_max_override_pre_copy_input_bytes": 256 * 1024 * 1024,
            "reservation_discipline": (
                "Refactor LegacyPdfByteBudget into explicit RAII PdfByteBudget acquired before "
                "staging PDF bytes and released on success, error, or panic/cancellation; "
                "fail immediately without waiting when single request > limit or on non-blocking try_grow."
            ),
        },
        "object_stream_and_decompression_caps": {
            "max_single_objstm_expanded_bytes": 16 * 1024 * 1024,
            "max_total_objstm_expanded_bytes": 64 * 1024 * 1024,
            "max_total_decoded_stream_bytes_native": 256 * 1024 * 1024,
            "max_total_decoded_stream_bytes_browser": 128 * 1024 * 1024,
            "objstm_ratio_guard_min_compressed_bytes": 64 * 1024,
            "objstm_max_expansion_ratio_above_floor": 100,
            "rationale": (
                "16 MiB per /ObjStm matches existing archive::MAX_ENTRY_BYTES; 64 MiB cumulative "
                "/ObjStm bounds lopdf structural loading well below 32-bit WASM linear memory limits; "
                "a 64 KiB compressed floor avoids false-positive rejections on small benign PDFs "
                "whose repetitive syntax compresses >100x while still enforcing the absolute byte cap."
            ),
        },
        "structural_work_limits": {
            "max_pages": 4096,
            "max_page_tree_depth": 64,
            "max_xref_indirect_objects": 100_000,
            "max_structural_visited_nodes": 65_536,
            "max_page_label_tree_depth": 32,
            "max_page_label_segments": 4096,
            "max_page_label_chars": 64,
            "max_info_value_chars": 1024,
            "max_extracted_text_bytes": 64 * 1024 * 1024,
            "max_selected_pages_per_request": 4096,
            "cycle_detection": "required_visited_object_id_set_for_pages_and_page_labels",
            "rationale": (
                "Aligns directly with incumbent pdf::MAX_PAGES (4096), pdf::MAX_TEXT_BYTES (64 MiB), "
                "pdf::MAX_INFO_VALUE_CHARS (1024), and archive::MAX_ENTRIES (4096), adding explicit "
                "depth, visited-node, xref-object, and label-length ceilings for pure-Rust lopdf."
            ),
        },
        "runtime_memory_envelopes_for_wave_5_gate": {
            "native_candidate_peak_rss_cap_mib_for_10mib_compressed_probe": 256,
            "browser_worker_linear_memory_cap_mib_for_10mib_compressed_probe": 256,
            "reference_latency_points_unbinding": {
                "native_small_digital_p50_ms": 50.0,
                "browser_small_digital_p50_ms": 250.0,
                "wasm_raw_size_mib": 6.0,
                "wasm_gzip_size_mib": 2.5,
            },
        },
        "safe_failure_behavior": {
            "browser_oversize_input": (
                "Reject in JS facade before copying Uint8Array into WASM linear memory with "
                "{ ok: false, error: { code: 'input_too_large', field: 'bytes' } }."
            ),
            "native_oversize_or_budget_exhausted": (
                "Fail closed before staging full bytes; emit typed admission diagnostic and non-zero exit."
            ),
            "structural_or_expansion_cap_exceeded": (
                "Fail closed without panic or OOM; emit stable cap code (e.g. pdf_page_cap_exceeded, "
                "pdf_tree_depth_exceeded, pdf_tree_cycle_detected, pdf_object_cap_exceeded, "
                "pdf_stream_expansion_cap_exceeded); omit unverified page_count and pages_needing_ocr "
                "on fatal failure."
            ),
            "malformed_or_oversize_page_labels": (
                "Emit metadata warning and continue safely using physical 1-based page ordinals."
            ),
            "locked_vs_malformed_pdf": (
                "Keep readiness.encrypted independent of extraction support; preserve verified facts, "
                "qualify or omit inaccessible facts, emit zero body text on inspect."
            ),
            "wave_5_escalation_rule": (
                "If candidate lopdf 0.42.0 or pdf-inspector 1.14.2 exceeds the ratified expansion or "
                "memory envelope on native release or browser worker in Wave 5, hold Milestone 1 and "
                "obtain a master-refine ADR amendment for a bounded lazy reader or upstream seam."
            ),
        },
    }


def render_summary_markdown(report: dict[str, object]) -> str:
    """Render a concise, decision-ready Markdown summary of the baseline report."""
    git = report["git"]
    host = report["host"]
    build = report["binary"]
    inputs = report["inputs"]
    measurements = report["measurements"]
    thresholds = report["proposed_thresholds"]

    lines: list[str] = [
        f"# Glassbox Native Incumbent Baseline Report (`{report['run_id']}`)",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Source revision:** `{git['revision']}` (branch `{git['branch']}`, dirty: `{git['dirty']}`)",
        f"- **Host:** `{host['hostname']}` — `{host['os']}` ({host['cpu_count']} CPUs, {host['cpu_model']})",
        f"- **Toolchain:** `{host['rustc_version']}` / `{host['cargo_version']}`",
        f"- **RSS telemetry method:** `{host['rss_method']}` (`{host['gnu_time_path']}`)",
        "",
        "## Incumbent Binary",
        "",
        f"- **Build mode:** `{build['mode']}`",
        f"- **Binary path:** `{build['binary_path']}`",
        f"- **Isolated build dir:** `{build['isolated_build_dir']}`",
        f"- **Build duration:** `{build['build_duration_sec']}s` (exit `{build['build_exit_code']}`)",
        f"- **Binary size:** `{build['binary_size_bytes']:,}` bytes (`{build['binary_size_bytes'] / (1024 * 1024):.2f}` MiB)",
        f"- **Binary SHA-256:** `{build['binary_sha256']}`",
        "",
        "## Synthetic Baseline Inputs",
        "",
        "| Input | Pages | File Size | Uncompressed Streams | Ratio | SHA-256 (prefix) |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]

    for inp in inputs:
        uncomp = inp.get("overall_stream_uncompressed_bytes") or inp.get("content_uncompressed_bytes")
        uncomp_str = f"{uncomp:,} B" if isinstance(uncomp, int) else "n/a"
        ratio = (
            inp.get("overall_file_expansion_ratio")
            or inp.get("objstm_expansion_ratio")
            or "-"
        )
        ratio_str = f"{ratio}x" if isinstance(ratio, (int, float)) else str(ratio)
        lines.append(
            f"| `{inp['name']}` | {inp['page_count']} | {inp['size_bytes']:,} B | "
            f"{uncomp_str} | {ratio_str} | `{inp['sha256'][:16]}` |"
        )

    lines.extend(
        [
            "",
            "## Measured Latency & Peak RSS (Incumbent PDFium)",
            "",
            "| Case | Exit | Status | Pages / Units | Cold (ms) | Warm p50 (ms) | Warm p95 (ms) | Min–Max (ms) | N (W+M) | Peak RSS (KiB / MiB) |",
            "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- | ---: |",
        ]
    )

    for m in measurements:
        t = m["timing"]
        mem = m["memory"]
        out = m["output_summary"]
        pages_units = (
            f"{out.get('page_count')}p"
            if m["operation"] == "inspect"
            else f"{out.get('page_count')}p / {out.get('returned_unit_count')}u"
        )
        rss_str = (
            f"{mem['peak_rss_kib_max']:,} ({mem['peak_rss_mib_max']:.1f} MiB)"
            if mem["peak_rss_kib_max"] is not None
            else "n/a"
        )
        lines.append(
            f"| `{m['case_id']}` | {m['exit_code_cold']} | `{out.get('status')}` | "
            f"{pages_units} | {t['cold_ms']:.1f} | {t['warm_p50_ms']:.1f} | "
            f"{t['warm_p95_ms']:.1f} | {t['warm_min_ms']:.1f}–{t['warm_max_ms']:.1f} | "
            f"{t['warmup_count']}+{t['measured_count']} | {rss_str} |"
        )

    agg = thresholds["aggregate_admission_budgets"]
    exp = thresholds["object_stream_and_decompression_caps"]
    struct_lim = thresholds["structural_work_limits"]

    lines.extend(
        [
            "",
            "## Proposed Numeric Thresholds for Wave 3 Drive Ratification",
            "",
            "| Control | Proposed Limit | Basis |",
            "| --- | --- | --- |",
            f"| Native physical & aggregate concurrent PDF budget | `{agg['native_aggregate_concurrent_pdf_bytes'] // (1024*1024)} MiB` | Preserves `MAX_PDF_LEGACY_BYTES` & ZIP physical cap |",
            f"| Browser default pre-copy input cap | `{agg['browser_default_pre_copy_input_bytes'] // (1024*1024)} MiB` (override up to `{agg['browser_max_override_pre_copy_input_bytes'] // (1024*1024)} MiB`) | Enforced in JS before WASM linear-memory copy |",
            f"| Single `/ObjStm` expanded byte cap | `{exp['max_single_objstm_expanded_bytes'] // (1024*1024)} MiB` | Matches `archive::MAX_ENTRY_BYTES` |",
            f"| Cumulative `/ObjStm` expanded byte cap | `{exp['max_total_objstm_expanded_bytes'] // (1024*1024)} MiB` | Bounds `lopdf` structural load under WASM memory ceiling |",
            f"| Cumulative decoded stream bytes (native / browser) | `{exp['max_total_decoded_stream_bytes_native'] // (1024*1024)} MiB` / `{exp['max_total_decoded_stream_bytes_browser'] // (1024*1024)} MiB` | Caps decompression amplification during extract |",
            f"| `/ObjStm` expansion ratio guard | `{exp['objstm_max_expansion_ratio_above_floor']}x` above `{exp['objstm_ratio_guard_min_compressed_bytes'] // 1024} KiB` floor | Avoids tiny-PDF false positives while stopping zip-bomb object streams |",
            f"| Max physical pages / selected pages | `{struct_lim['max_pages']}` | Preserves incumbent `pdf::MAX_PAGES = 4096` |",
            f"| Max `/Pages` tree depth | `{struct_lim['max_page_tree_depth']}` + cycle set | Prevents stack/cycle DoS |",
            f"| Max XRef indirect objects / visited nodes | `{struct_lim['max_xref_indirect_objects']:,}` / `{struct_lim['max_structural_visited_nodes']:,}` | Bounds structural walk CPU and memory |",
            f"| Max `/PageLabels` depth / segments / label chars | `{struct_lim['max_page_label_tree_depth']}` / `{struct_lim['max_page_label_segments']}` / `{struct_lim['max_page_label_chars']}` | Prevents label tree and marker bloat |",
            f"| Max `/Info` value / extracted text bytes | `{struct_lim['max_info_value_chars']}` chars / `{struct_lim['max_extracted_text_bytes'] // (1024*1024)} MiB` | Preserves incumbent `MAX_INFO_VALUE_CHARS` & `MAX_TEXT_BYTES` |",
            "",
            "## Measurement Limitations & Wave 5 Follow-up",
            "",
        ]
    )
    for item in report["limitations"]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build/locate incumbent glassbox release binary and capture Wave 1 PDF baseline measurements."
    )
    parser.add_argument(
        "--run-id",
        required=True,
        help="Verification run identifier (e.g. wave-1, wave-5, acceptance).",
    )
    parser.add_argument(
        "--binary",
        default=None,
        help="Optional path to an existing glassbox release binary to benchmark instead of building.",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Reuse an already-built binary in the isolated baseline-build directory if present.",
    )
    parser.add_argument(
        "--warmups",
        type=int,
        default=5,
        help="Warm-up invocations per benchmark case (default: 5, per V-PWA-06).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=21,
        help="Measured warm invocations per benchmark case (default: 21, per V-PWA-06).",
    )
    parser.add_argument(
        "--slow-threshold-ms",
        type=float,
        default=500.0,
        help="If a case's cold run exceeds this threshold in ms, cap sample count to --slow-runs (default: 500ms).",
    )
    parser.add_argument(
        "--slow-runs",
        type=int,
        default=7,
        help="Measured run count used when a case exceeds --slow-threshold-ms (default: 7).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    run_root = VERIFICATION_ROOT / args.run_id
    baseline_dir = run_root / "baseline"
    inputs_dir = baseline_dir / "inputs"
    build_dir = run_root / "baseline-build"
    baseline_dir.mkdir(parents=True, exist_ok=True)

    git_info = collect_git_info()
    host_info = collect_host_info()
    binary_info = prepare_binary(
        build_dir=build_dir,
        external_binary=args.binary,
        skip_build=args.skip_build,
    )
    inputs = stage_inputs(inputs_dir)
    input_map = {rec["name"]: Path(rec["path"]) for rec in inputs}

    gb = str(binary_info["binary_path"])
    gnu_time_path = host_info["gnu_time_path"]

    # Note: In Glassbox's --pages grammar, a bare integer N selects first N pages,
    # whereas an inclusive range 25-25 selects physical page 25 only.
    # Both default extract (includes incumbent selective OCR probing overhead) and
    # --no-ocr extract (pure native PDFium text extraction) are measured so Wave 5/7
    # can compare the pure-Rust candidate against both incumbent baselines fairly.
    cases: list[tuple[str, str, str, list[str]]] = [
        (
            "small_digital__inspect",
            "small_digital.pdf",
            "inspect",
            [gb, "inspect", "--format", "json", str(input_map["small_digital.pdf"])],
        ),
        (
            "small_digital__extract_full",
            "small_digital.pdf",
            "extract",
            [gb, "extract", "--format", "json", str(input_map["small_digital.pdf"])],
        ),
        (
            "small_digital__extract_full_no_ocr",
            "small_digital.pdf",
            "extract",
            [gb, "extract", "--format", "json", "--no-ocr", str(input_map["small_digital.pdf"])],
        ),
        (
            "long_50p_digital__inspect",
            "long_50p_digital.pdf",
            "inspect",
            [gb, "inspect", "--format", "json", str(input_map["long_50p_digital.pdf"])],
        ),
        (
            "long_50p_digital__extract_pages_1",
            "long_50p_digital.pdf",
            "extract",
            [gb, "extract", "--format", "json", "--pages", "1", str(input_map["long_50p_digital.pdf"])],
        ),
        (
            "long_50p_digital__extract_pages_1_no_ocr",
            "long_50p_digital.pdf",
            "extract",
            [gb, "extract", "--format", "json", "--no-ocr", "--pages", "1", str(input_map["long_50p_digital.pdf"])],
        ),
        (
            "long_50p_digital__extract_slice_25",
            "long_50p_digital.pdf",
            "extract",
            [gb, "extract", "--format", "json", "--pages", "25-25", str(input_map["long_50p_digital.pdf"])],
        ),
        (
            "long_50p_digital__extract_full",
            "long_50p_digital.pdf",
            "extract",
            [gb, "extract", "--format", "json", str(input_map["long_50p_digital.pdf"])],
        ),
        (
            "long_50p_digital__extract_full_no_ocr",
            "long_50p_digital.pdf",
            "extract",
            [gb, "extract", "--format", "json", "--no-ocr", str(input_map["long_50p_digital.pdf"])],
        ),
        (
            "compressed_objstm__inspect",
            "compressed_objstm.pdf",
            "inspect",
            [gb, "inspect", "--format", "json", str(input_map["compressed_objstm.pdf"])],
        ),
        (
            "compressed_objstm__extract_full",
            "compressed_objstm.pdf",
            "extract",
            [gb, "extract", "--format", "json", str(input_map["compressed_objstm.pdf"])],
        ),
        (
            "compressed_objstm__extract_full_no_ocr",
            "compressed_objstm.pdf",
            "extract",
            [gb, "extract", "--format", "json", "--no-ocr", str(input_map["compressed_objstm.pdf"])],
        ),
        (
            "compressed_high_ratio__inspect",
            "compressed_high_ratio.pdf",
            "inspect",
            [gb, "inspect", "--format", "json", str(input_map["compressed_high_ratio.pdf"])],
        ),
        (
            "compressed_high_ratio__extract_pages_1",
            "compressed_high_ratio.pdf",
            "extract",
            [gb, "extract", "--format", "json", "--pages", "1", str(input_map["compressed_high_ratio.pdf"])],
        ),
        (
            "compressed_high_ratio__extract_full",
            "compressed_high_ratio.pdf",
            "extract",
            [gb, "extract", "--format", "json", str(input_map["compressed_high_ratio.pdf"])],
        ),
        (
            "compressed_high_ratio__extract_full_no_ocr",
            "compressed_high_ratio.pdf",
            "extract",
            [gb, "extract", "--format", "json", "--no-ocr", str(input_map["compressed_high_ratio.pdf"])],
        ),
    ]

    measurements: list[dict[str, object]] = []
    for case_id, input_name, operation, cmd in cases:
        measurements.append(
            measure_case(
                case_id=case_id,
                input_name=input_name,
                operation=operation,
                cmd=cmd,
                warmups=args.warmups,
                runs=args.runs,
                slow_threshold_ms=args.slow_threshold_ms,
                slow_runs=args.slow_runs,
                gnu_time_path=gnu_time_path if isinstance(gnu_time_path, str) else None,
            )
        )

    thresholds = build_proposed_thresholds(measurements)

    limitations = [
        (
            "Incumbent baseline only: this run measures the PDFium-backed incumbent native glassbox "
            "binary. Real registry resolution and WASM target probing for lopdf 0.42.0 and "
            "pdf-inspector 1.14.2 are owned by sibling Wave 1 task 1.1.1."
        ),
        (
            "Candidate engine memory and whole-document work (lopdf Document::load_mem_with_options "
            "and pdf_inspector::extract_pages_markdown_mem on native release and headless browser "
            "worker) will be re-measured in Wave 5 and Wave 7 against these same compressed fixtures "
            "and ratified thresholds."
        ),
        (
            "Single-page mid-document slicing uses `--pages 25-25` (inclusive range) because "
            "Glassbox's page grammar interprets a bare integer `--pages 25` as first-25 pages."
        ),
        (
            "Incumbent PDFium inspect loads page structure lazily and may not inflate /Contents "
            "streams during metadata-only inspection; candidate lopdf decompression of /ObjStm "
            "during structural load must be verified separately in Wave 5."
        ),
        (
            "Incumbent default `extract` runs selective OCR/render probing on pages within the "
            "first-N probe window even on digital PDFs (~70–90 MiB RSS and ~100–730 ms latency); "
            "`--no-ocr` cases isolate pure native PDFium extraction (~14–27 MiB RSS, ~8–35 ms) "
            "for an apples-to-apples Wave 5/7 comparison against the pure-Rust candidate."
        ),
    ]

    report = {
        "schema": "glassbox.wasm.baseline/v1",
        "work_id": FEATURE_SLUG,
        "verification_ids": ["V-PWA-03", "V-PWA-06"],
        "run_id": args.run_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_info,
        "host": host_info,
        "binary": binary_info,
        "inputs": inputs,
        "measurements": measurements,
        "proposed_thresholds": thresholds,
        "limitations": limitations,
    }

    report_path = baseline_dir / "baseline_report.json"
    summary_path = baseline_dir / "summary.md"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(render_summary_markdown(report), encoding="utf-8")

    # Verify all cases exited cleanly and returned valid JSON
    failed_cases = [
        m["case_id"]
        for m in measurements
        if m["exit_code_cold"] != 0 or not m["output_summary"].get("json_valid")
    ]
    print(f"[baseline] Wrote {report_path}", file=sys.stderr)
    print(f"[baseline] Wrote {summary_path}", file=sys.stderr)
    if failed_cases:
        print(f"[baseline] ERROR: non-zero or invalid JSON cases: {failed_cases}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
