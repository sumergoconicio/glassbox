#!/usr/bin/env python3
"""Module: Pure-WASM & Anydoc-Only Glassbox synthetic fixture staging driver.
File: extensionalities/scripts/wasm/fixtures.py.
Responsibility: Deterministically stage all public synthetic fixtures, oracles, and
stress inputs declared in `corpus.json` under an isolated verification evidence root,
and emit a SHA-256 `manifest.json` using only the Python 3 standard library.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import struct
import sys
import warnings
import zipfile
import zlib

MANIFEST_SCHEMA = "glassbox.wasm-fixture-manifest/v1"
WORK_ID = "20261213_pure-wasm-anydoc-extract"
DETERMINISTIC_ZIP_DATE = (2026, 1, 2, 3, 4, 6)

SCRIPT_DIR = Path(__file__).resolve().parent
CORPUS_PATH = SCRIPT_DIR / "corpus.json"
EXTENSIONALITIES_DIR = SCRIPT_DIR.parent.parent
REPO_ROOT = EXTENSIONALITIES_DIR.parent
PRIOR_OFFICE_BUILDER_PATH = (
    EXTENSIONALITIES_DIR / "fixtures" / "anydoc-office" / "build_fixtures.py"
)

# Security sentinels that must never leak in `glassbox inspect` output.
SENTINEL_PDF_LOCKED = "SECRET_PDF_LOCKED_SENTINEL_9021"
SENTINEL_PDF_ACCESSIBLE = "ACCESSIBLE_ENCRYPTED_PROSE_SENTINEL_3141"

# Standard PDF 32-byte encryption password padding (ISO 32000-1 Table 28 / Algorithm 2).
PDF_ENCRYPTION_PADDING = bytes(
    [
        0x28, 0xBF, 0x4E, 0x5E, 0x4E, 0x75, 0x8A, 0x41,
        0x64, 0x00, 0x4E, 0x56, 0xFF, 0xFA, 0x01, 0x08,
        0x2E, 0x2E, 0x00, 0xB6, 0xD0, 0x68, 0x3E, 0x80,
        0x2F, 0x0C, 0xA9, 0xFE, 0x64, 0x53, 0x69, 0x7A,
    ]
)

# Crisp 5x7 uppercase + digit bitmap font for pure-stdlib raster scan rendering.
BITMAP_FONT: dict[str, tuple[str, ...]] = {
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10001", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10001", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10011", "10101", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
}


def sha256_hex(data: bytes) -> str:
    """Return the lowercase SHA-256 hex digest of `data`."""
    return hashlib.sha256(data).hexdigest()


def _validate_run_id(run_id: str) -> str:
    """Validate `--run-id` to prevent directory traversal or empty segments."""
    if not run_id or not re.fullmatch(r"[A-Za-z0-9._-]+", run_id) or run_id in {".", ".."}:
        raise ValueError(
            f"invalid --run-id {run_id!r}: expected non-empty [A-Za-z0-9._-]+ without path separators"
        )
    return run_id


def _load_prior_office_builders() -> dict[str, object]:
    """Load the deterministic fixture builders from `anydoc-office/build_fixtures.py`."""
    if not PRIOR_OFFICE_BUILDER_PATH.is_file():
        raise FileNotFoundError(
            f"missing prior Office corpus generator: {PRIOR_OFFICE_BUILDER_PATH}"
        )
    spec = importlib.util.spec_from_file_location(
        "glassbox_prior_office_fixtures", PRIOR_OFFICE_BUILDER_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load module spec for {PRIOR_OFFICE_BUILDER_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {item["id"]: item["builder"] for item in mod.fixture_definitions()}


# ---------------------------------------------------------------------------
# Pure-Stdlib Deterministic Raster (PNG & Baseline JPEG) & ZIP Helpers
# ---------------------------------------------------------------------------


def build_zip_bytes(entries: list[tuple[str, bytes | str]]) -> bytes:
    """Build a deterministic `ZIP_STORED` archive with fixed timestamps and mode."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for arcname, payload in entries:
            data = payload.encode("utf-8") if isinstance(payload, str) else payload
            info = zipfile.ZipInfo(arcname, date_time=DETERMINISTIC_ZIP_DATE)
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o644 << 16
            zf.writestr(info, data, compress_type=zipfile.ZIP_STORED)
    return buf.getvalue()


def render_grayscale_text_lines(
    lines: list[str],
    *,
    width: int | None = None,
    height: int | None = None,
    scale: int = 6,
    margin_x: int = 36,
    margin_y: int = 40,
    line_gap: int = 24,
) -> tuple[int, int, bytes]:
    """Render one or more uppercase ASCII lines onto an 8-bit grayscale white canvas."""
    glyph_w, glyph_h, char_gap = 5, 7, 2
    max_cols = max((len(line) * (glyph_w + char_gap) - char_gap for line in lines if line), default=1)
    min_w = max_cols * scale + margin_x * 2
    min_h = len(lines) * (glyph_h * scale) + max(0, len(lines) - 1) * line_gap + margin_y * 2
    canvas_w = max(min_w, width or 0)
    canvas_h = max(min_h, height or 0)
    canvas = bytearray(b"\xff" * (canvas_w * canvas_h))

    for line_idx, raw_line in enumerate(lines):
        upper = raw_line.upper()
        y0 = margin_y + line_idx * (glyph_h * scale + line_gap)
        for ch_idx, ch in enumerate(upper):
            glyph = BITMAP_FONT.get(ch, BITMAP_FONT[" "])
            x0 = margin_x + ch_idx * (glyph_w + char_gap) * scale
            if x0 + glyph_w * scale > canvas_w:
                break
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit == "1":
                        for sy in range(scale):
                            py = y0 + gy * scale + sy
                            if py >= canvas_h:
                                continue
                            row_off = py * canvas_w + x0 + gx * scale
                            canvas[row_off : row_off + scale] = b"\x00" * scale
    return canvas_w, canvas_h, bytes(canvas)


def build_png_from_lines(lines: list[str], *, scale: int = 8) -> bytes:
    """Encode crisp grayscale text lines as a deterministic 300-DPI PNG."""
    width, height, pixels = render_grayscale_text_lines(lines, scale=scale)

    def chunk(kind: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)

    scanlines = bytearray()
    for y in range(height):
        scanlines.append(0)
        scanlines.extend(pixels[y * width : (y + 1) * width])
    compressed = zlib.compress(bytes(scanlines), level=6)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    phys = struct.pack(">IIB", 11811, 11811, 1)  # 300 DPI
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"pHYs", phys)
        + chunk(b"IDAT", compressed)
        + chunk(b"IEND", b"")
    )


def build_minimal_grayscale_jpeg(width: int = 128, height: int = 96) -> bytes:
    """Build a valid deterministic ITU-T T.81 baseline grayscale JPEG in pure Python.

    Produces an 8-bit SOF0 single-component JFIF image with striped 8x8 MCU DC blocks
    and standard Huffman coding so Rust's `image` crate and Pillow decode it cleanly.
    """
    if width % 8 != 0 or height % 8 != 0 or width <= 0 or height <= 0:
        raise ValueError("JPEG dimensions must be positive multiples of 8")

    # Standard Annex K.3.1 luminance DC Huffman table (categories 0..11).
    dc_bits = bytes([0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    dc_vals = bytes(range(12))
    # Build canonical Huffman code map for DC categories 0..11.
    dc_codes: dict[int, tuple[int, int]] = {}
    code = 0
    val_idx = 0
    for bit_len in range(1, 17):
        for _ in range(dc_bits[bit_len - 1]):
            dc_codes[dc_vals[val_idx]] = (code, bit_len)
            val_idx += 1
            code += 1
        code <<= 1

    # Valid minimal AC Huffman table: 0x00 (EOB) -> 0 (1 bit), 0xF0 (ZRL) -> 10 (2 bits).
    ac_bits = bytes([1, 1] + [0] * 14)
    ac_vals = bytes([0x00, 0xF0])

    # Bit writer with JPEG 0xFF byte stuffing.
    scan = bytearray()
    bit_buf = 0
    bit_count = 0

    def emit_bits(val: int, length: int) -> None:
        nonlocal bit_buf, bit_count
        bit_buf = (bit_buf << length) | (val & ((1 << length) - 1))
        bit_count += length
        while bit_count >= 8:
            bit_count -= 8
            byte = (bit_buf >> bit_count) & 0xFF
            scan.append(byte)
            if byte == 0xFF:
                scan.append(0x00)
        bit_buf &= (1 << bit_count) - 1

    def encode_dc_diff(diff: int) -> None:
        if diff == 0:
            c, n = dc_codes[0]
            emit_bits(c, n)
            return
        cat = abs(diff).bit_length()
        c, n = dc_codes[cat]
        emit_bits(c, n)
        if diff > 0:
            emit_bits(diff, cat)
        else:
            emit_bits((1 << cat) - 1 + diff, cat)

    # Emit alternating light/dark 8x8 blocks (quantization step = 16 -> +-40 DC = crisp contrast).
    prev_dc = 0
    for by in range(height // 8):
        for bx in range(width // 8):
            dc_val = 40 if ((bx + by) % 2 == 0) else -24
            encode_dc_diff(dc_val - prev_dc)
            prev_dc = dc_val
            # Emit AC EOB (0x00 -> code 0, length 1).
            emit_bits(0, 1)

    if bit_count > 0:
        # Pad remaining bits with 1s per ITU-T T.81 F.1.2.3.
        emit_bits((1 << (8 - bit_count)) - 1, 8 - bit_count)

    def segment(marker: bytes, payload: bytes) -> bytes:
        return marker + struct.pack(">H", len(payload) + 2) + payload

    app0 = b"JFIF\x00\x01\x01\x01\x01\x2c\x01\x2c\x00\x00"
    dqt = b"\x00" + bytes([16] * 64)
    sof0 = struct.pack(">BHHBBBB", 8, height, width, 1, 1, 0x11, 0)
    dht_dc = b"\x00" + dc_bits + dc_vals
    dht_ac = b"\x10" + ac_bits + ac_vals
    sos = b"\x01\x01\x00\x00\x3f\x00"

    return (
        b"\xff\xd8"
        + segment(b"\xff\xe0", app0)
        + segment(b"\xff\xdb", dqt)
        + segment(b"\xff\xc0", sof0)
        + segment(b"\xff\xc4", dht_dc)
        + segment(b"\xff\xc4", dht_ac)
        + segment(b"\xff\xda", sos)
        + bytes(scan)
        + b"\xff\xd9"
    )


# ---------------------------------------------------------------------------
# Pure-Stdlib Deterministic PDF Builders (1.4, 1.5 /ObjStm, RC4-128, Incremental)
# ---------------------------------------------------------------------------


def _pdf_escape(text: str) -> str:
    """Escape ASCII text for a PDF literal string `(...)`."""
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _pdf_winansi_literal(text: str) -> bytes:
    """Encode Unicode text as a WinAnsi (cp1252) PDF literal string with octal escapes."""
    raw = text.encode("cp1252")
    out = bytearray(b"(")
    for byte in raw:
        if byte in (ord("\\"), ord("("), ord(")")):
            out.extend(b"\\" + bytes([byte]))
        elif 0x20 <= byte <= 0x7E:
            out.append(byte)
        else:
            out.extend(f"\\{byte:03o}".encode("ascii"))
    out.append(ord(")"))
    return bytes(out)


def _stream_obj(payload: bytes, extra_dict: str = "", *, compress: bool = False) -> bytes:
    """Format a PDF stream object dictionary and stream body."""
    if compress:
        body = zlib.compress(payload, level=6)
        filter_entry = " /Filter /FlateDecode"
    else:
        body = payload
        filter_entry = ""
    extra = f" {extra_dict.strip()}" if extra_dict.strip() else ""
    header = f"<<{extra}{filter_entry} /Length {len(body)} >>\nstream\n".encode("ascii")
    return header + body + b"\nendstream"


def _assemble_pdf(
    objects: list[bytes],
    *,
    root_obj_num: int = 1,
    info_obj_num: int | None = None,
    encrypt_obj_num: int | None = None,
    file_id: bytes | None = None,
    version: str = "1.4",
) -> bytes:
    """Assemble numbered PDF objects with exact deterministic xref offsets and trailer."""
    out = bytearray(f"%PDF-{version}\n".encode("ascii") + b"%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    trailer_parts = [f"/Size {len(objects) + 1}", f"/Root {root_obj_num} 0 R"]
    if info_obj_num is not None:
        trailer_parts.append(f"/Info {info_obj_num} 0 R")
    if encrypt_obj_num is not None:
        trailer_parts.append(f"/Encrypt {encrypt_obj_num} 0 R")
    if file_id is not None:
        hex_id = file_id.hex()
        trailer_parts.append(f"/ID [<{hex_id}> <{hex_id}>]")
    out.extend(
        f"trailer\n<< {' '.join(trailer_parts)} >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(out)


def _assemble_pdf_15_objstm(
    compressed_objects: list[tuple[int, bytes]],
    uncompressed_objects: list[tuple[int, bytes]],
    *,
    root_obj_num: int,
    info_obj_num: int | None = None,
    version: str = "1.5",
) -> bytes:
    """Assemble a valid PDF 1.5+ file using FlateDecode `/ObjStm` and `/XRef` streams.

    All non-stream objects in `compressed_objects` are packed into one `/ObjStm` object;
    stream objects in `uncompressed_objects` remain top-level indirect objects.
    """
    all_nums = [n for n, _ in compressed_objects] + [n for n, _ in uncompressed_objects]
    max_num = max(all_nums)
    objstm_num = max_num + 1
    xref_num = max_num + 2
    size = xref_num + 1

    # Build /ObjStm payload: header pairs `<obj_num> <rel_offset>` followed by bodies.
    bodies = bytearray()
    header_tokens: list[str] = []
    for obj_num, body in compressed_objects:
        header_tokens.append(f"{obj_num} {len(bodies)}")
        bodies.extend(body)
        bodies.append(ord("\n"))
    header_bytes = (" ".join(header_tokens) + "\n").encode("ascii")
    objstm_raw = header_bytes + bytes(bodies)
    objstm_body = _stream_obj(
        objstm_raw,
        f"/Type /ObjStm /N {len(compressed_objects)} /First {len(header_bytes)}",
        compress=True,
    )

    out = bytearray(f"%PDF-{version}\n".encode("ascii") + b"%\xe2\xe3\xcf\xd3\n")
    # Track xref entries: obj_num -> (type, field2, field3)
    entries: dict[int, tuple[int, int, int]] = {0: (0, 0, 65535)}

    for idx, (obj_num, _body) in enumerate(compressed_objects):
        entries[obj_num] = (2, objstm_num, idx)

    for obj_num, body in uncompressed_objects:
        entries[obj_num] = (1, len(out), 0)
        out.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    entries[objstm_num] = (1, len(out), 0)
    out.extend(f"{objstm_num} 0 obj\n".encode("ascii"))
    out.extend(objstm_body)
    out.extend(b"\nendobj\n")

    xref_pos = len(out)
    entries[xref_num] = (1, xref_pos, 0)

    # Pack xref stream entries for objects 0..size-1 with /W [1 4 2].
    xref_raw = bytearray()
    for n in range(size):
        kind, f2, f3 = entries.get(n, (0, 0, 65535))
        xref_raw.extend(struct.pack(">BIH", kind, f2, f3))
    xref_extra = f"/Type /XRef /Size {size} /W [1 4 2] /Root {root_obj_num} 0 R"
    if info_obj_num is not None:
        xref_extra += f" /Info {info_obj_num} 0 R"
    xref_body = _stream_obj(bytes(xref_raw), xref_extra, compress=True)
    out.extend(f"{xref_num} 0 obj\n".encode("ascii"))
    out.extend(xref_body)
    out.extend(b"\nendobj\n")
    out.extend(f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    return bytes(out)


def _rc4(key: bytes, data: bytes) -> bytes:
    """Pure-Python RC4 stream cipher for ISO 32000-1 Standard Security Handler V=2 R=3."""
    s = list(range(256))
    j = 0
    klen = len(key)
    for i in range(256):
        j = (j + s[i] + key[i % klen]) & 0xFF
        s[i], s[j] = s[j], s[i]
    out = bytearray(len(data))
    i = j = 0
    for idx, b in enumerate(data):
        i = (i + 1) & 0xFF
        j = (j + s[i]) & 0xFF
        s[i], s[j] = s[j], s[i]
        out[idx] = b ^ s[(s[i] + s[j]) & 0xFF]
    return bytes(out)


def _pdf_standard_rc4_128_params(
    user_pw: bytes,
    owner_pw: bytes,
    permissions_p: int,
    file_id: bytes,
) -> tuple[bytes, bytes, bytes]:
    """Compute `(file_key, O_bytes, U_bytes)` for PDF Standard Security Handler V=2 R=3."""
    padded_user = (user_pw + PDF_ENCRYPTION_PADDING)[:32]
    padded_owner = ((owner_pw if owner_pw else user_pw) + PDF_ENCRYPTION_PADDING)[:32]

    # Algorithm 3: compute /O (32 bytes).
    h = hashlib.md5(padded_owner).digest()
    for _ in range(50):
        h = hashlib.md5(h).digest()
    o_key = h[:16]
    o_val = _rc4(o_key, padded_user)
    for i in range(1, 20):
        o_val = _rc4(bytes(b ^ i for b in o_key), o_val)

    # Algorithm 2: compute 128-bit file encryption key.
    m = hashlib.md5()
    m.update(padded_user)
    m.update(o_val)
    m.update(struct.pack("<i", permissions_p))
    m.update(file_id)
    h = m.digest()
    for _ in range(50):
        h = hashlib.md5(h[:16]).digest()
    enc_key = h[:16]

    # Algorithm 5: compute /U (32 bytes).
    u_hash = hashlib.md5(PDF_ENCRYPTION_PADDING + file_id).digest()
    u_val = _rc4(enc_key, u_hash)
    for i in range(1, 20):
        u_val = _rc4(bytes(b ^ i for b in enc_key), u_val)
    u_val = u_val + b"\x00" * 16
    return enc_key, o_val, u_val


def _pdf_rc4_encrypt_object(enc_key: bytes, obj_num: int, data: bytes) -> bytes:
    """Encrypt a string or stream belonging to indirect object `(obj_num, 0)` (Algorithm 1)."""
    obj_key = hashlib.md5(enc_key + struct.pack("<I", obj_num)[:3] + b"\x00\x00").digest()[:16]
    return _rc4(obj_key, data)


def _build_full_page_scan_xobject(lines: list[str]) -> tuple[int, int, bytes]:
    """Build a full-page 8-bit grayscale FlateDecode PDF Image XObject containing crisp text."""
    w, h, pixels = render_grayscale_text_lines(
        lines,
        width=612,
        height=792,
        scale=3,
        margin_x=48,
        margin_y=120,
        line_gap=36,
    )
    xobj = _stream_obj(
        pixels,
        f"/Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceGray /BitsPerComponent 8",
        compress=True,
    )
    return w, h, xobj


# ---------------------------------------------------------------------------
# Individual Synthetic Fixture Builders
# ---------------------------------------------------------------------------


def build_pdf_digital_small() -> bytes:
    """Build a clean 3-page digital PDF with headings, bullet list, metrics table, and Info."""
    p1 = "\n".join(
        [
            "BT /F2 20 Tf 72 728 Td (Synthetic Policy Overview) Tj ET",
            "BT /F1 12 Tf 72 692 Td (This three-page digital PDF provides stable citable text locators.) Tj ET",
            "BT /F1 12 Tf 84 666 Td (- First verified policy objective for local extraction) Tj ET",
            "BT /F1 12 Tf 84 646 Td (- Second verified policy objective for browser parity) Tj ET",
        ]
    ).encode("ascii")
    p2 = "\n".join(
        [
            "BT /F2 18 Tf 72 728 Td (Regional Resilience Budget) Tj ET",
            "BT /F2 11 Tf 72 692 Td (Region) Tj 180 0 Td (Allocation) Tj 160 0 Td (Status) Tj ET",
            "BT /F1 11 Tf 72 672 Td (North) Tj 180 0 Td (125000) Tj 160 0 Td (Approved) Tj ET",
            "BT /F1 11 Tf 72 652 Td (South) Tj 180 0 Td (184000) Tj 160 0 Td (Approved) Tj ET",
        ]
    ).encode("ascii")
    p3 = "\n".join(
        [
            "BT /F2 18 Tf 72 728 Td (Closing Verification Clause) Tj ET",
            "BT /F1 12 Tf 72 692 Td (Physical page three confirms complete digital coverage.) Tj ET",
        ]
    ).encode("ascii")
    # 1: Catalog, 2: Pages, 3: F1, 4: F2, 5: Info, 6..11: Pages + Contents
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [6 0 R 8 0 R 10 0 R] /Count 3 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
        b"<< /Title (Synthetic Policy Handbook) /Author (Glassbox Fixtures) /Subject (Digital PDF Baseline) >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents 7 0 R >>",
        _stream_obj(p1),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents 9 0 R >>",
        _stream_obj(p2),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents 11 0 R >>",
        _stream_obj(p3),
    ]
    return _assemble_pdf(objs, root_obj_num=1, info_obj_num=5)


def build_pdf_catalog_version_override() -> bytes:
    """Build a 1-page PDF 1.4 file with catalog `/Version /1.7` override (effective version 1.7)."""
    p1 = (
        "BT /F1 14 Tf 72 720 Td (Catalog Version Override Sentinel) Tj ET\n"
        "BT /F1 11 Tf 72 692 Td (Header declares 1.4 while catalog /Version upgrades to 1.7.) Tj ET"
    ).encode("ascii")
    objs = [
        b"<< /Type /Catalog /Version /1.7 /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [5 0 R] /Count 1 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Title (Catalog Version Override Fixture) /Author (Glassbox Fixtures) >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 6 0 R >>",
        _stream_obj(p1),
    ]
    return _assemble_pdf(objs, root_obj_num=1, info_obj_num=4, version="1.4")


def build_pdf_labeled_digital() -> bytes:
    """Build a 5-page digital PDF with /PageLabels (i, ii, 1, 2, 3), /Rotate, and /UserUnit."""
    texts = [
        ("Front Matter Cover", "Roman label i on physical page one."),
        ("Executive Preface", "Roman label ii on physical page two."),
        ("Chapter One Landscape", "Arabic label 1 on rotated physical page three."),
        ("Chapter Two Scaled", "Arabic label 2 on scaled UserUnit physical page four."),
        ("Chapter Three Summary", "Arabic label 3 on physical page five."),
    ]
    objs: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R /PageLabels << /Nums [0 << /S /r >> 2 << /S /D /St 1 >>] >> >>",
        b"",  # Placeholder for /Pages
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
        b"<< /Title (Labeled Geometry Specification) /Author (Glassbox Fixtures) >>",
    ]
    kid_refs: list[str] = []
    for idx, (heading, body) in enumerate(texts, start=1):
        content_stream = (
            f"BT /F2 18 Tf 72 720 Td ({_pdf_escape(heading)}) Tj ET\n"
            f"BT /F1 12 Tf 72 686 Td ({_pdf_escape(body)}) Tj ET"
        ).encode("ascii")
        content_num = len(objs) + 2
        extras = ""
        if idx == 3:
            extras = " /Rotate 90"
        elif idx == 4:
            extras = " /UserUnit 2.0"
        page_num = len(objs) + 1
        # Inherit /MediaBox from parent /Pages on pages 1-2; set explicit on page 3-5.
        box = "" if idx <= 2 else " /MediaBox [0 0 612 792]"
        objs.append(
            (
                f"<< /Type /Page /Parent 2 0 R{box}{extras} "
                f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content_num} 0 R >>"
            ).encode("ascii")
        )
        objs.append(_stream_obj(content_stream))
        kid_refs.append(f"{page_num} 0 R")
    objs[1] = (
        f"<< /Type /Pages /MediaBox [0 0 612 792] /Kids [{' '.join(kid_refs)}] /Count 5 >>"
    ).encode("ascii")
    return _assemble_pdf(objs, root_obj_num=1, info_obj_num=5)


def build_pdf_mixed_scan_p4_of_5() -> bytes:
    """Build a 5-page mixed PDF with /PageLabels (i, ii, iii, iv, 1) and a full-page scan at page 4."""
    _w, _h, scan_xobj = _build_full_page_scan_xobject(["SCANNED EXHIBIT", "PAGE FOUR"])
    digital_pages = {
        1: ("Appendix Introduction", "Physical page one label i carries native digital text."),
        2: ("Methodology Summary", "Physical page two label ii carries native digital text."),
        3: ("Evidence Inventory", "Physical page three label iii precedes the scanned exhibit."),
        5: ("Closing Digital Page", "Physical page five label 1 resumes digital extraction cleanly."),
    }
    # 1: Catalog, 2: Pages, 3: F1, 4: F2, 5: Info, 6: Scan Image XObject
    objs: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R /PageLabels << /Nums [0 << /S /r >> 4 << /S /D /St 1 >>] >> >>",
        b"",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
        b"<< /Title (Mixed Digital and Scanned Appendix) /Author (Glassbox Fixtures) >>",
        scan_xobj,
    ]
    kid_refs: list[str] = []
    for page_idx in range(1, 6):
        page_num = len(objs) + 1
        content_num = page_num + 1
        if page_idx == 4:
            p4_stream = b"q 612 0 0 792 0 0 cm /Im1 Do Q"
            objs.append(
                (
                    f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /XObject << /Im1 6 0 R >> >> /Contents {content_num} 0 R >>"
                ).encode("ascii")
            )
            objs.append(_stream_obj(p4_stream))
        else:
            heading, body = digital_pages[page_idx]
            stream = (
                f"BT /F2 18 Tf 72 720 Td ({_pdf_escape(heading)}) Tj ET\n"
                f"BT /F1 12 Tf 72 686 Td ({_pdf_escape(body)}) Tj ET"
            ).encode("ascii")
            objs.append(
                (
                    f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content_num} 0 R >>"
                ).encode("ascii")
            )
            objs.append(_stream_obj(stream))
        kid_refs.append(f"{page_num} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kid_refs)}] /Count 5 >>".encode("ascii")
    return _assemble_pdf(objs, root_obj_num=1, info_obj_num=5)


def build_pdf_all_scanned() -> bytes:
    """Build a 2-page all-scanned PDF where every page is a full-page raster image XObject."""
    _w1, _h1, img1 = _build_full_page_scan_xobject(["SCANNED PAGE ONE", "OCR REQUIRED"])
    _w2, _h2, img2 = _build_full_page_scan_xobject(["SCANNED PAGE TWO", "OCR REQUIRED"])
    draw_1 = b"q 612 0 0 792 0 0 cm /Im1 Do Q"
    draw_2 = b"q 612 0 0 792 0 0 cm /Im2 Do Q"
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [5 0 R 7 0 R] /Count 2 >>",
        img1,
        img2,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /XObject << /Im1 3 0 R >> >> /Contents 6 0 R >>",
        _stream_obj(draw_1),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /XObject << /Im2 4 0 R >> >> /Contents 8 0 R >>",
        _stream_obj(draw_2),
    ]
    return _assemble_pdf(objs, root_obj_num=1)


def build_pdf_short_text_digital() -> bytes:
    """Build a 2-page sparse legitimate digital PDF that must not be flagged blank or OCR."""
    p1 = b"BT /F1 12 Tf 72 720 Td (Policy ID: GB-2026-01.) Tj ET"
    p2 = b"BT /F1 12 Tf 72 720 Td (Approved.) Tj ET"
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [4 0 R 6 0 R] /Count 2 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>",
        _stream_obj(p1),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 7 0 R >>",
        _stream_obj(p2),
    ]
    return _assemble_pdf(objs, root_obj_num=1)


def build_pdf_verified_blank() -> bytes:
    """Build a 3-page PDF where page 2 omits /Contents and /Annots (verified blank)."""
    p1 = b"BT /F1 14 Tf 72 720 Td (Page One Before Blank) Tj ET"
    p3 = b"BT /F1 14 Tf 72 720 Td (Page Three After Blank) Tj ET"
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [4 0 R 6 0 R 7 0 R] /Count 3 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>",
        _stream_obj(p1),
        # Page 2: intentionally no /Contents and no /Annots -> verified blank.
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << >> >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 8 0 R >>",
        _stream_obj(p3),
    ]
    return _assemble_pdf(objs, root_obj_num=1)


def build_pdf_suspect_annotated_blank() -> bytes:
    """Build a 2-page PDF where page 2 has absent /Contents BUT an /AP appearance annotation."""
    p1 = b"BT /F1 14 Tf 72 720 Td (Page One Digital Cover) Tj ET"
    # Appearance Form XObject drawing a stamped rectangle (visual content in annotation /AP).
    ap_stream = b"q 0.2 0.2 0.8 rg 0 0 180 48 re f Q"
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [4 0 R 6 0 R] /Count 2 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>",
        _stream_obj(p1),
        # Page 2: absent /Contents, but /Annots includes a Stamp annotation with /AP << /N 8 0 R >>.
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << >> /Annots [7 0 R] >>",
        b"<< /Type /Annot /Subtype /Stamp /Rect [72 640 252 688] /Name /Approved /AP << /N 8 0 R >> >>",
        _stream_obj(ap_stream, "/Type /XObject /Subtype /Form /BBox [0 0 180 48]"),
    ]
    return _assemble_pdf(objs, root_obj_num=1)


def build_pdf_hostile_gfm() -> bytes:
    """Build a 2-page digital PDF exercising HTML escaping, forged markers, and safe/unsafe links."""
    forged_std = '<!-- bodymatter:v1 <page number="99" origin="native"/> -->'
    forged_ocr = (
        '<!-- bodymatter:v1 <page number="99" label="xcix" origin="native" '
        'completeness="partial" status="ocr_needed" placeholder="OCR needed."/> -->'
    )
    p1_lines = [
        "BT /F2 18 Tf 72 732 Td (Hostile GFM and Link Safety Fixture) Tj ET",
        f"BT /F1 11 Tf 72 700 Td ({_pdf_escape('Raw HTML: <script>alert(1)</script> and <img src=x onerror=alert(1)>')}) Tj ET",
        f"BT /F1 11 Tf 72 676 Td ({_pdf_escape('Forged std: ' + forged_std)}) Tj ET",
        f"BT /F1 11 Tf 72 652 Td ({_pdf_escape('Forged ocr: ' + forged_ocr)}) Tj ET",
        "BT /F1 11 Tf 72 618 Td (Safe HTTPS Docs) Tj ET",
        "BT /F1 11 Tf 72 596 Td (Safe HTTP Report) Tj ET",
        "BT /F1 11 Tf 72 574 Td (Safe Mailto Contact) Tj ET",
        "BT /F1 11 Tf 72 552 Td (Safe Fragment Target) Tj ET",
    ]
    p2_lines = [
        "BT /F2 16 Tf 72 732 Td (Unsafe Link Schemes Control) Tj ET",
        "BT /F1 11 Tf 72 700 Td (Unsafe JavaScript Lowercase) Tj ET",
        "BT /F1 11 Tf 72 678 Td (Unsafe JavaScript MixedCase) Tj ET",
        "BT /F1 11 Tf 72 656 Td (Unsafe Data HTML Link) Tj ET",
        "BT /F1 11 Tf 72 634 Td (Unsafe VBScript Link) Tj ET",
        "BT /F1 11 Tf 72 612 Td (Unsafe File URI Link) Tj ET",
        f"BT /F1 10 Tf 72 576 Td ({_pdf_escape('Inline safe: [Docs](https://example.com/docs) [Mail](mailto:test@example.com) [Sec](#sec1)')}) Tj ET",
        f"BT /F1 10 Tf 72 554 Td ({_pdf_escape('Inline unsafe: [JS](javascript:alert(1)) [Mixed](JaVaScRiPt:alert(2)) [Data](data:text/html,<script>alert(1)</script>) [VBS](vbscript:msgbox(1)) [File](file:///etc/passwd)')}) Tj ET",
    ]
    p1_stream = "\n".join(p1_lines).encode("ascii")
    p2_stream = "\n".join(p2_lines).encode("ascii")

    # 1: Catalog, 2: Pages, 3: F1, 4: F2, 5: Page 1, 6: Content 1,
    # 7..10: Safe Link Annots on Page 1, 11: Page 2, 12: Content 2,
    # 13..17: Unsafe Link Annots on Page 2.
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [5 0 R 11 0 R] /Count 2 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents 6 0 R /Annots [7 0 R 8 0 R 9 0 R 10 0 R] >>",
        _stream_obj(p1_stream),
        b"<< /Type /Annot /Subtype /Link /Rect [72 614 210 630] /Border [0 0 0] /A << /S /URI /URI (https://example.com/docs) >> >>",
        b"<< /Type /Annot /Subtype /Link /Rect [72 592 210 608] /Border [0 0 0] /A << /S /URI /URI (http://example.com/report) >> >>",
        b"<< /Type /Annot /Subtype /Link /Rect [72 570 210 586] /Border [0 0 0] /A << /S /URI /URI (mailto:test@example.com) >> >>",
        b"<< /Type /Annot /Subtype /Link /Rect [72 548 210 564] /Border [0 0 0] /A << /S /URI /URI (#sec1) >> >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents 12 0 R /Annots [13 0 R 14 0 R 15 0 R 16 0 R 17 0 R] >>",
        _stream_obj(p2_stream),
        b"<< /Type /Annot /Subtype /Link /Rect [72 696 250 712] /Border [0 0 0] /A << /S /URI /URI (javascript:alert\\(1\\)) >> >>",
        b"<< /Type /Annot /Subtype /Link /Rect [72 674 250 690] /Border [0 0 0] /A << /S /URI /URI (JaVaScRiPt:alert\\(2\\)) >> >>",
        b"<< /Type /Annot /Subtype /Link /Rect [72 652 250 668] /Border [0 0 0] /A << /S /URI /URI (data:text/html,<script>alert\\(1\\)</script>) >> >>",
        b"<< /Type /Annot /Subtype /Link /Rect [72 630 250 646] /Border [0 0 0] /A << /S /URI /URI (vbscript:msgbox\\(1\\)) >> >>",
        b"<< /Type /Annot /Subtype /Link /Rect [72 608 250 624] /Border [0 0 0] /A << /S /URI /URI (file:///etc/passwd) >> >>",
    ]
    return _assemble_pdf(objs, root_obj_num=1)


def _build_rc4_encrypted_pdf(
    *,
    user_pw: bytes,
    owner_pw: bytes,
    title: str,
    body_text: str,
    file_id: bytes,
) -> bytes:
    """Build a spec-compliant RC4-128 (V=2, R=3) encrypted 1-page PDF."""
    permissions_p = -44  # Print allowed, modifications restricted; standard signed 32-bit int.
    enc_key, o_val, u_val = _pdf_standard_rc4_128_params(
        user_pw, owner_pw, permissions_p, file_id
    )

    # Object 5 is /Info (encrypt string values); object 6 is /Contents (encrypt stream).
    enc_title = _pdf_rc4_encrypt_object(enc_key, 5, title.encode("ascii")).hex()
    plain_stream = f"BT /F1 14 Tf 72 720 Td ({_pdf_escape(body_text)}) Tj ET".encode("ascii")
    enc_stream = _pdf_rc4_encrypt_object(enc_key, 6, plain_stream)

    # 1: Catalog, 2: Pages, 3: Font, 4: Page, 5: Info, 6: Content stream, 7: Encrypt dict.
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [4 0 R] /Count 1 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 6 0 R >>",
        f"<< /Title <{enc_title}> >>".encode("ascii"),
        _stream_obj(enc_stream),
        (
            f"<< /Filter /Standard /V 2 /R 3 /Length 128 /P {permissions_p} "
            f"/O <{o_val.hex()}> /U <{u_val.hex()}> >>"
        ).encode("ascii"),
    ]
    return _assemble_pdf(
        objs,
        root_obj_num=1,
        info_obj_num=5,
        encrypt_obj_num=7,
        file_id=file_id,
    )


def build_pdf_encrypted_locked() -> bytes:
    """Build a user-password-locked RC4-128 encrypted PDF with an embedded prose sentinel."""
    return _build_rc4_encrypted_pdf(
        user_pw=b"glassbox-locked",
        owner_pw=b"glassbox-owner",
        title="Locked Confidential Report",
        body_text=f"Locked body sentinel {SENTINEL_PDF_LOCKED}",
        file_id=bytes.fromhex("0123456789abcdef0123456789abcdef"),
    )


def build_pdf_encrypted_empty_password() -> bytes:
    """Build an owner-restricted RC4-128 encrypted PDF accessible with an empty user password."""
    return _build_rc4_encrypted_pdf(
        user_pw=b"",
        owner_pw=b"glassbox-owner",
        title="Accessible Encrypted Report",
        body_text=f"Accessible body sentinel {SENTINEL_PDF_ACCESSIBLE}",
        file_id=bytes.fromhex("fedcba9876543210fedcba9876543210"),
    )


def build_pdf_cyclic_pages() -> bytes:
    """Build a malformed PDF containing a direct cycle in `/Pages` `/Kids`."""
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Pages /Parent 2 0 R /Kids [2 0 R] /Count 1 >>",
    ]
    return _assemble_pdf(objs, root_obj_num=1)


def build_pdf_incremental_update() -> bytes:
    """Build a base 2-page PDF with an appended incremental xref revision adding page 3."""
    p1 = b"BT /F1 14 Tf 72 720 Td (Base Revision Page One) Tj ET"
    p2 = b"BT /F1 14 Tf 72 720 Td (Base Revision Page Two) Tj ET"
    # Base objects 1..8
    base_objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [5 0 R 7 0 R] /Count 2 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Title (Initial Draft Title) /Author (Glassbox Fixtures) >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 6 0 R >>",
        _stream_obj(p1),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 8 0 R >>",
        _stream_obj(p2),
    ]
    base_pdf = _assemble_pdf(base_objs, root_obj_num=1, info_obj_num=4)
    # Locate the base startxref offset so /Prev points to it accurately.
    prev_xref = int(base_pdf.rsplit(b"startxref\n", 1)[1].split(b"\n", 1)[0])

    out = bytearray(base_pdf)
    # Incremental update overrides obj 2 (/Pages), obj 4 (/Info), and adds obj 9 (Page 3) + obj 10 (Content 3).
    p3 = b"BT /F1 14 Tf 72 720 Td (Incremental Revision Page Three) Tj ET"
    updates: list[tuple[int, bytes]] = [
        (2, b"<< /Type /Pages /Kids [5 0 R 7 0 R 9 0 R] /Count 3 >>"),
        (4, b"<< /Title (Incrementally Updated Title) /Author (Glassbox Fixtures) >>"),
        (
            9,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 10 0 R >>",
        ),
        (10, _stream_obj(p3)),
    ]
    upd_offsets: dict[int, int] = {}
    for obj_num, body in updates:
        upd_offsets[obj_num] = len(out)
        out.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref2_pos = len(out)
    out.extend(b"xref\n")
    out.extend(f"2 1\n{upd_offsets[2]:010d} 00000 n \n".encode("ascii"))
    out.extend(f"4 1\n{upd_offsets[4]:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"9 2\n{upd_offsets[9]:010d} 00000 n \n{upd_offsets[10]:010d} 00000 n \n".encode(
            "ascii"
        )
    )
    out.extend(
        (
            f"trailer\n<< /Size 11 /Root 1 0 R /Info 4 0 R /Prev {prev_xref} >>\n"
            f"startxref\n{xref2_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)


def build_pdf_compressed_objstm() -> bytes:
    """Build a PDF 1.5+ file packing non-stream objects into FlateDecode `/ObjStm` + `/XRef`."""
    page_titles = [
        "Compressed Object Stream Page One",
        "Compressed Object Stream Page Two",
        "Compressed Object Stream Page Three",
        "Compressed Object Stream Page Four",
        "Compressed Object Stream Page Five",
    ]
    compressed_objs: list[tuple[int, bytes]] = [
        (
            1,
            b"<< /Type /Catalog /Pages 2 0 R /PageLabels << /Nums [0 << /S /r >> 2 << /S /D /St 1 >>] >> >>",
        ),
        (2, b"<< /Type /Pages /Kids [5 0 R 6 0 R 7 0 R 8 0 R 9 0 R] /Count 5 >>"),
        (3, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"),
        (4, b"<< /Title (Compressed Object Stream Report) /Author (Glassbox Fixtures) >>"),
    ]
    uncompressed_objs: list[tuple[int, bytes]] = []
    for idx, title in enumerate(page_titles, start=1):
        page_num = 4 + idx  # 5..9
        content_num = 9 + idx  # 10..14
        compressed_objs.append(
            (
                page_num,
                (
                    f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_num} 0 R >>"
                ).encode("ascii"),
            )
        )
        raw_content = (
            f"BT /F1 14 Tf 72 720 Td ({_pdf_escape(title)}) Tj ET\n"
            f"BT /F1 11 Tf 72 690 Td (Stored behind PDF 1.5 FlateDecode ObjStm and XRef stream.) Tj ET"
        ).encode("ascii")
        uncompressed_objs.append((content_num, _stream_obj(raw_content, compress=True)))
    return _assemble_pdf_15_objstm(
        compressed_objs, uncompressed_objs, root_obj_num=1, info_obj_num=4, version="1.5"
    )


def build_pdf_compressed_stress() -> bytes:
    """Build a compact PDF 1.5+ `/ObjStm` stress fixture expanding to ~2.4 MiB across 24 pages."""
    num_pages = 24
    kid_refs = " ".join(f"{4 + i} 0 R" for i in range(1, num_pages + 1))
    compressed_objs: list[tuple[int, bytes]] = [
        (1, b"<< /Type /Catalog /Pages 2 0 R >>"),
        (2, f"<< /Type /Pages /Kids [{kid_refs}] /Count {num_pages} >>".encode("ascii")),
        (3, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"),
        (4, b"<< /Title (Compressed Stream Stress Fixture) /Author (Glassbox Fixtures) >>"),
    ]
    uncompressed_objs: list[tuple[int, bytes]] = []
    # ~100 KiB uncompressed content stream per page -> ~2.4 MiB total expanded, very compact compressed.
    padding_comment = b"% " + (b"COMPRESSIBLE_STRESS_BAND_0123456789 " * 2800) + b"\n"
    for idx in range(1, num_pages + 1):
        page_num = 4 + idx
        content_num = 4 + num_pages + idx
        compressed_objs.append(
            (
                page_num,
                (
                    f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_num} 0 R >>"
                ).encode("ascii"),
            )
        )
        raw_content = (
            padding_comment
            + f"BT /F1 14 Tf 72 720 Td (Compressed Stress Page {idx:02d} of {num_pages}) Tj ET\n".encode(
                "ascii"
            )
            + f"BT /F1 11 Tf 72 690 Td (Bounded FlateDecode expansion measurement target.) Tj ET".encode(
                "ascii"
            )
        )
        uncompressed_objs.append((content_num, _stream_obj(raw_content, compress=True)))
    return _assemble_pdf_15_objstm(
        compressed_objs, uncompressed_objs, root_obj_num=1, info_obj_num=4, version="1.5"
    )


def build_pdf_long_50p() -> bytes:
    """Build a 50-page digital PDF for single-page slice benchmarking (`--pages 25-25`)."""
    num_pages = 50
    objs: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
        b"<< /Title (Fifty Page Benchmark Corpus) /Author (Glassbox Fixtures) >>",
    ]
    kid_refs: list[str] = []
    for idx in range(1, num_pages + 1):
        page_num = len(objs) + 1
        content_num = page_num + 1
        lines = [
            f"BT /F2 16 Tf 72 730 Td (Section {idx:02d} Benchmark Marker) Tj ET",
            f"BT /F1 11 Tf 72 700 Td (Physical page {idx} of {num_pages} for single-slice extraction telemetry.) Tj ET",
        ]
        for row in range(1, 15):
            y = 670 - row * 18
            lines.append(
                f"BT /F1 10 Tf 72 {y} Td (Paragraph {row:02d} on page {idx:02d}: deterministic synthetic benchmark prose for latency checks.) Tj ET"
            )
        stream = "\n".join(lines).encode("ascii")
        objs.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content_num} 0 R >>"
            ).encode("ascii")
        )
        objs.append(_stream_obj(stream, compress=True))
        kid_refs.append(f"{page_num} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kid_refs)}] /Count {num_pages} >>".encode("ascii")
    return _assemble_pdf(objs, root_obj_num=1, info_obj_num=5)


def build_pdf_quality_oracle() -> bytes:
    """Build a 3-page quality oracle PDF (two-column layout, table+links, WinAnsi accents)."""
    # Page 1: two-column layout.
    p1 = "\n".join(
        [
            "BT /F2 18 Tf 54 736 Td (Two-Column Quality Oracle) Tj ET",
            "BT /F2 13 Tf 54 696 Td (Left Column Overview) Tj ET",
            "BT /F1 11 Tf 54 674 Td (Left paragraph one explains local) Tj ET",
            "BT /F1 11 Tf 54 656 Td (evidence extraction without cloud) Tj ET",
            "BT /F1 11 Tf 54 638 Td (dependencies or native runtimes.) Tj ET",
            "BT /F2 13 Tf 320 696 Td (Right Column Findings) Tj ET",
            "BT /F1 11 Tf 320 674 Td (Right paragraph one tracks column) Tj ET",
            "BT /F1 11 Tf 320 656 Td (reading order fidelity between) Tj ET",
            "BT /F1 11 Tf 320 638 Td (native and pure-Rust engines.) Tj ET",
        ]
    ).encode("ascii")

    # Page 2: structured metrics table + safe hyperlink.
    p2 = "\n".join(
        [
            "BT /F2 16 Tf 72 730 Td (Climate Exposure Matrix) Tj ET",
            "BT /F2 11 Tf 72 692 Td (Hazard) Tj 160 0 Td (Baseline) Tj 120 0 Td (Projected) Tj 120 0 Td (Confidence) Tj ET",
            "BT /F1 11 Tf 72 670 Td (Heatwave) Tj 160 0 Td (12 days) Tj 120 0 Td (28 days) Tj 120 0 Td (High) Tj ET",
            "BT /F1 11 Tf 72 650 Td (Flooding) Tj 160 0 Td (4 events) Tj 120 0 Td (9 events) Tj 120 0 Td (Medium) Tj ET",
            "BT /F1 11 Tf 72 630 Td (Drought) Tj 160 0 Td (2 months) Tj 120 0 Td (5 months) Tj 120 0 Td (High) Tj ET",
            "BT /F1 11 Tf 72 590 Td (Source table: https://example.com/climate-table) Tj ET",
        ]
    ).encode("ascii")

    # Page 3: WinAnsiEncoding non-ASCII accented characters & currency symbols.
    p3_lines = [
        b"BT /F2 16 Tf 72 730 Td (Multilingual Accents and Symbols) Tj ET",
        b"BT /F1 12 Tf 72 692 Td "
        + _pdf_winansi_literal("Caf\u00e9 analysis: na\u00efve r\u00e9sum\u00e9 \u00fcber se\u00f1or \u2014 verified.")
        + b" Tj ET",
        b"BT /F1 12 Tf 72 666 Td "
        + _pdf_winansi_literal("Budgets: \u00a3120 GBP and \u20ac450 EUR in Z\u00fcrich & M\u00fcnchen.")
        + b" Tj ET",
    ]
    p3 = b"\n".join(p3_lines)

    # 1: Catalog, 2: Pages, 3: F1 WinAnsi, 4: F2 Bold WinAnsi, 5: Info,
    # 6: Page 1, 7: Content 1, 8: Page 2, 9: Content 2, 10: Link Annot p2, 11: Page 3, 12: Content 3
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [6 0 R 8 0 R 11 0 R] /Count 3 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
        b"<< /Title (Quality Comparison Oracle) /Author (Glassbox Fixtures) >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents 7 0 R >>",
        _stream_obj(p1),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents 9 0 R /Annots [10 0 R] >>",
        _stream_obj(p2),
        b"<< /Type /Annot /Subtype /Link /Rect [140 586 380 602] /Border [0 0 0] /A << /S /URI /URI (https://example.com/climate-table) >> >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents 12 0 R >>",
        _stream_obj(p3),
    ]
    return _assemble_pdf(objs, root_obj_num=1, info_obj_num=5)


def _build_single_page_pdf_preview(text: str) -> bytes:
    """Build a tiny 1-page valid digital PDF for embedding inside synthetic iWork packages."""
    stream = f"BT /F1 14 Tf 72 720 Td ({_pdf_escape(text)}) Tj ET".encode("ascii")
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [4 0 R] /Count 1 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>",
        _stream_obj(stream),
    ]
    return _assemble_pdf(objs, root_obj_num=1)


def build_iwork_raster_only() -> bytes:
    """Build a `.pages` archive with `QuickLook/Preview.txt` and raster `QuickLook/Thumbnail.jpg`."""
    return build_zip_bytes(
        [
            ("Index/Document.iwa", b"\x00\x00\x00\x00IWA_SYNTHETIC_MARKER"),
            ("QuickLook/Preview.txt", "Synthetic Pages text preview content.\n"),
            ("QuickLook/Thumbnail.jpg", build_minimal_grayscale_jpeg(128, 96)),
        ]
    )


def build_iwork_pdf_only() -> bytes:
    """Build a B1 `.pages` archive whose sole thumbnail/preview source is `QuickLook/Preview.pdf`."""
    return build_zip_bytes(
        [
            ("Index/Document.iwa", b"\x00\x00\x00\x00IWA_SYNTHETIC_MARKER"),
            (
                "QuickLook/Preview.pdf",
                _build_single_page_pdf_preview("Pages Embedded PDF Preview Text"),
            ),
        ]
    )


def build_iwork_both_present() -> bytes:
    """Build a B1 `.key` archive containing both `QuickLook/Thumbnail.jpg` and `QuickLook/Preview.pdf`."""
    return build_zip_bytes(
        [
            ("Index/Presentation.iwa", b"\x00\x00\x00\x00IWA_SYNTHETIC_MARKER"),
            ("QuickLook/Thumbnail.jpg", build_minimal_grayscale_jpeg(128, 96)),
            (
                "QuickLook/Preview.pdf",
                _build_single_page_pdf_preview("Keynote Embedded PDF Preview Slide"),
            ),
        ]
    )


def build_iwork_image_only() -> bytes:
    """Build an image-only `.numbers` archive with only raster `preview.jpg` (triggers `needs_ocr`)."""
    return build_zip_bytes(
        [
            ("Index/CalculationEngine.iwa", b"\x00\x00\x00\x00IWA_SYNTHETIC_MARKER"),
            ("preview.jpg", build_minimal_grayscale_jpeg(128, 96)),
        ]
    )


def build_iwork_corrupt_preview() -> bytes:
    """Build a `.pages` archive with a truncated corrupt `QuickLook/Preview.pdf`."""
    return build_zip_bytes(
        [
            ("Index/Document.iwa", b"\x00\x00\x00\x00IWA_SYNTHETIC_MARKER"),
            ("QuickLook/Preview.pdf", b"%PDF-1.7\ncorrupt-truncated-preview"),
        ]
    )


def build_raster_control_png() -> bytes:
    """Build a 300-DPI grayscale PNG rendering crisp uppercase text for OCR control checks."""
    return build_png_from_lines(["GLASSBOX OCR", "CONTROL"], scale=8)


def build_raster_control_jpg() -> bytes:
    """Build a valid deterministic baseline JPEG raster control image."""
    return build_minimal_grayscale_jpeg(128, 96)


def build_parity_csv() -> bytes:
    """Build a deterministic synthetic UTF-8 CSV for native/browser parity."""
    rows = [
        "station_id,location,region,mean_temp_c,notes",
        'ST-01,"Z\u00fcrich North",CH,10.4,"Baseline, verified"',
        'ST-02,"M\u00fcnchen Central",DE,9.8,"Urban sensor"',
        'ST-03,"Lyon Rh\u00f4ne",FR,12.7,"River gauge"',
        'ST-04,"Sevilla Sur",ES,19.1,"High heat index"',
        'ST-05,"Bergen Fjord",NO,7.9,"Coastal rainfall"',
        'ST-06,"Edinburgh East",UK,9.2,"Wind exposure"',
        'ST-07,"Milano Nord",IT,13.6,"Valley inversion"',
        'ST-08,"Wien Donau",AT,11.1,"Reference station"',
    ]
    return ("\n".join(rows) + "\n").encode("utf-8")


def build_parity_tsv() -> bytes:
    """Build a deterministic synthetic UTF-8 TSV for native/browser parity."""
    rows = [
        "station_id\tlocation\tregion\tmean_temp_c\tnotes",
        "ST-01\tZ\u00fcrich North\tCH\t10.4\tBaseline verified",
        "ST-02\tM\u00fcnchen Central\tDE\t9.8\tUrban sensor",
        "ST-03\tLyon Rh\u00f4ne\tFR\t12.7\tRiver gauge",
        "ST-04\tSevilla Sur\tES\t19.1\tHigh heat index",
    ]
    return ("\n".join(rows) + "\n").encode("utf-8")


LOCAL_BUILDERS: dict[str, object] = {
    "build_pdf_digital_small": build_pdf_digital_small,
    "build_pdf_catalog_version_override": build_pdf_catalog_version_override,
    "build_pdf_labeled_digital": build_pdf_labeled_digital,
    "build_pdf_mixed_scan_p4_of_5": build_pdf_mixed_scan_p4_of_5,
    "build_pdf_all_scanned": build_pdf_all_scanned,
    "build_pdf_short_text_digital": build_pdf_short_text_digital,
    "build_pdf_verified_blank": build_pdf_verified_blank,
    "build_pdf_suspect_annotated_blank": build_pdf_suspect_annotated_blank,
    "build_pdf_hostile_gfm": build_pdf_hostile_gfm,
    "build_pdf_encrypted_locked": build_pdf_encrypted_locked,
    "build_pdf_encrypted_empty_password": build_pdf_encrypted_empty_password,
    "build_pdf_cyclic_pages": build_pdf_cyclic_pages,
    "build_pdf_incremental_update": build_pdf_incremental_update,
    "build_pdf_compressed_objstm": build_pdf_compressed_objstm,
    "build_pdf_compressed_stress": build_pdf_compressed_stress,
    "build_pdf_long_50p": build_pdf_long_50p,
    "build_pdf_quality_oracle": build_pdf_quality_oracle,
    "build_iwork_raster_only": build_iwork_raster_only,
    "build_iwork_pdf_only": build_iwork_pdf_only,
    "build_iwork_both_present": build_iwork_both_present,
    "build_iwork_image_only": build_iwork_image_only,
    "build_iwork_corrupt_preview": build_iwork_corrupt_preview,
    "build_raster_control_png": build_raster_control_png,
    "build_raster_control_jpg": build_raster_control_jpg,
    "build_parity_csv": build_parity_csv,
    "build_parity_tsv": build_parity_tsv,
}


def _materialize_fixture_bytes(
    entry: dict,
    prior_office_builders: dict[str, object],
) -> bytes:
    """Resolve and return exact deterministic bytes for one `corpus.json` fixture entry."""
    source = entry["source"]
    source_ref = entry["source_ref"]
    if source == "reused":
        src_path = REPO_ROOT / source_ref
        if not src_path.is_file():
            raise FileNotFoundError(
                f"reused fixture {entry['id']} missing at {src_path}"
            )
        return src_path.read_bytes()
    if source == "generated":
        if "#" not in source_ref:
            raise ValueError(f"invalid generated source_ref for {entry['id']}: {source_ref}")
        module_ref, symbol = source_ref.split("#", 1)
        if module_ref == "extensionalities/scripts/wasm/fixtures.py":
            builder = LOCAL_BUILDERS.get(symbol)
            if builder is None:
                raise KeyError(f"unknown local builder {symbol!r} for {entry['id']}")
            return builder()  # type: ignore[operator]
        if module_ref == "extensionalities/fixtures/anydoc-office/build_fixtures.py":
            builder = prior_office_builders.get(symbol)
            if builder is None:
                raise KeyError(f"unknown prior Office builder {symbol!r} for {entry['id']}")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                return builder()  # type: ignore[operator]
        raise ValueError(f"unsupported generator source_ref for {entry['id']}: {source_ref}")
    raise ValueError(f"unsupported source kind {source!r} for {entry['id']}")


def stage_corpus(run_id: str, out_dir: Path | None = None) -> dict:
    """Stage all fixtures declared in `corpus.json` and write deterministic `manifest.json`.

    Parameters:
      run_id: Validated run identifier (e.g. `wave-1`, `wave-5`, `acceptance`).
      out_dir: Optional explicit staging directory; defaults to
        `extensionalities/target/verification/20261213_pure-wasm-anydoc-extract/<run-id>/fixtures`.

    Returns:
      The written manifest dictionary containing SHA-256 digests, sizes, roles, sources,
      and expected metadata for every staged fixture.
    """
    validated_run_id = _validate_run_id(run_id)
    staging_dir = (
        out_dir.resolve()
        if out_dir is not None
        else (
            EXTENSIONALITIES_DIR
            / "target"
            / "verification"
            / WORK_ID
            / validated_run_id
            / "fixtures"
        ).resolve()
    )
    staging_dir.mkdir(parents=True, exist_ok=True)

    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    prior_office_builders = _load_prior_office_builders()

    records: list[dict] = []
    role_counts: dict[str, int] = {"input": 0, "oracle": 0, "stress": 0}
    source_counts: dict[str, int] = {"reused": 0, "generated": 0}

    for entry in corpus["fixtures"]:
        data = _materialize_fixture_bytes(entry, prior_office_builders)
        if not data:
            raise RuntimeError(f"fixture {entry['id']} produced zero bytes")
        target = staging_dir / entry["filename"]
        target.write_bytes(data)

        role = entry["role"]
        source = entry["source"]
        role_counts[role] = role_counts.get(role, 0) + 1
        source_counts[source] = source_counts.get(source, 0) + 1

        records.append(
            {
                "id": entry["id"],
                "filename": entry["filename"],
                "category": entry["category"],
                "format_family": entry["format_family"],
                "suffix": entry["suffix"],
                "role": role,
                "source": source,
                "source_ref": entry["source_ref"],
                "verification_ids": list(entry["verification_ids"]),
                "suites": list(entry["suites"]),
                "description": entry["description"],
                "size_bytes": len(data),
                "sha256": sha256_hex(data),
                "expected": entry["expected"],
            }
        )

    try:
        staging_rel = staging_dir.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        staging_rel = str(staging_dir)

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "work_id": WORK_ID,
        "run_id": validated_run_id,
        "provenance": corpus["provenance"],
        "license": corpus["license"],
        "corpus": "extensionalities/scripts/wasm/corpus.json",
        "driver": "extensionalities/scripts/wasm/fixtures.py",
        "staging_dir": staging_rel,
        "fixture_count": len(records),
        "role_counts": role_counts,
        "source_counts": source_counts,
        "covered_suffixes": sorted({r["suffix"] for r in records}),
        "resource_envelopes": corpus["resource_envelopes"],
        "fixtures": records,
    }
    manifest_path = staging_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for staging deterministic synthetic WASM/native verification fixtures."""
    parser = argparse.ArgumentParser(
        description="Stage deterministic synthetic fixtures and manifest.json for 20261213_pure-wasm-anydoc-extract."
    )
    parser.add_argument(
        "--run-id",
        required=True,
        help="Verification run identifier (staged under extensionalities/target/verification/20261213_pure-wasm-anydoc-extract/<run-id>/fixtures).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional explicit staging output directory overriding the default verification root.",
    )
    args = parser.parse_args(argv)
    manifest = stage_corpus(args.run_id, args.out_dir)
    print(
        f"Staged {manifest['fixture_count']} fixtures "
        f"(input={manifest['role_counts'].get('input', 0)}, "
        f"oracle={manifest['role_counts'].get('oracle', 0)}, "
        f"stress={manifest['role_counts'].get('stress', 0)}; "
        f"reused={manifest['source_counts'].get('reused', 0)}, "
        f"generated={manifest['source_counts'].get('generated', 0)}) "
        f"in {manifest['staging_dir']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
