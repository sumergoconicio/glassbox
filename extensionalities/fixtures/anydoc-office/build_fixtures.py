#!/usr/bin/env python3
"""Module: Synthetic offline Office/ODF/RTF/EPUB/PDF fixture generator.
File: build_fixtures.py.
Responsibility: Deterministically generate all binary and text test fixtures for feature
20261211_anydoc-office-extract using only the Python standard library, with identical
SHA-256 digests across runs and optional manifest verification or emission.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import warnings
import zipfile
import zlib

DETERMINISTIC_ZIP_DATE = (2026, 1, 2, 3, 4, 6)
MANIFEST_SCHEMA = "glassbox.fixture-manifest/v1"
PROVENANCE = "synthetic-offline"
LICENSE_ID = "Apache-2.0"

# XML namespaces
NS_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS_M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
NS_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
NS_P = "http://schemas.openxmlformats.org/presentationml/2006/main"
NS_S = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
NS_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS_PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
NS_CT = "http://schemas.openxmlformats.org/package/2006/content-types"
NS_DC = "http://purl.org/dc/elements/1.1/"
NS_CP = "http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
NS_ODF_OFFICE = "urn:oasis:names:tc:opendocument:xmlns:office:1.0"
NS_ODF_TEXT = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
NS_ODF_TABLE = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
NS_ODF_DRAW = "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"
NS_ODF_PRES = "urn:oasis:names:tc:opendocument:xmlns:presentation:1.0"
NS_ODF_META = "urn:oasis:names:tc:opendocument:xmlns:meta:1.0"
NS_ODF_STYLE = "urn:oasis:names:tc:opendocument:xmlns:style:1.0"
NS_ODF_FO = "urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0"
NS_OPF = "http://www.idpf.org/2007/opf"
NS_CONTAINER = "urn:oasis:names:tc:opendocument:xmlns:container"

# Security sentinels that must never leak in `glassbox inspect` output.
SENTINEL_OOXML = "SECRET_OOXML_SENTINEL_4401"
SENTINEL_XLS = "SECRET_XLS_SENTINEL_7733"
SENTINEL_WORD = "SECRET_WORD_SENTINEL_9911"
FORGED_MARKER = '<!-- bodymatter:v1 <page number="99" origin="native"/> -->'
HOSTILE_HTML = "<script>alert(1)</script>"

# Minimal 5x7 uppercase bitmap font for synthetic OCR raster rendering.
BITMAP_FONT: dict[str, tuple[str, ...]] = {
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10001", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10001", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
}


def sha256_hex(data: bytes) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a byte sequence.

    Parameters:
      data: Raw byte payload to hash.

    Returns:
      64-character lowercase SHA-256 hex digest string.

    Failure modes:
      Raises TypeError if data is not a bytes-like object.
    """
    return hashlib.sha256(data).hexdigest()


def build_zip_bytes(
    entries: list[tuple[str, bytes | str]],
    *,
    store_first: bool = False,
) -> bytes:
    """Build a deterministic ZIP archive in memory with fixed timestamps and permissions.

    Uses `ZIP_STORED` across all entries so generated archive bytes are bit-for-bit
    identical across platforms and zlib implementations (`zlib` vs `zlib-ng`).

    Parameters:
      entries: Ordered sequence of `(arcname, payload)` pairs. String payloads are
        encoded as UTF-8. Duplicate entry names are preserved when explicitly passed.
      store_first: Preserved for call-site clarity (ODF/EPUB `mimetype` first entry is
        always stored uncompressed via `ZIP_STORED`).

    Returns:
      Deterministic ZIP archive bytes.

    Failure modes:
      Raises TypeError or ValueError if entry names or payloads are invalid.
    """
    import io

    _ = store_first
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for arcname, payload in entries:
            data = payload.encode("utf-8") if isinstance(payload, str) else payload
            info = zipfile.ZipInfo(arcname, date_time=DETERMINISTIC_ZIP_DATE)
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o644 << 16
            zf.writestr(info, data, compress_type=zipfile.ZIP_STORED)
    return buf.getvalue()


def render_grayscale_text_raster(text: str, scale: int = 8, margin: int = 32) -> tuple[int, int, bytes]:
    """Render crisp uppercase ASCII text onto a white 8-bit grayscale bitmap for OCR tests.

    Parameters:
      text: Uppercase text string to draw (unknown characters render as spaces).
      scale: Integer pixel scaling factor per bitmap cell.
      margin: White pixel border around the rendered text block.

    Returns:
      Tuple `(width, height, raw_pixels)` where `raw_pixels` has `width * height` bytes
      (0x00 black ink on 0xFF white paper).

    Failure modes:
      Raises ValueError if scale < 1 or margin < 0.
    """
    if scale < 1 or margin < 0:
        raise ValueError("scale must be >= 1 and margin >= 0")
    upper = text.upper()
    glyph_w = 5
    glyph_h = 7
    gap = 2
    cols = max(1, len(upper) * (glyph_w + gap) - gap)
    width = cols * scale + margin * 2
    height = glyph_h * scale + margin * 2
    canvas = bytearray(b"\xff" * (width * height))
    for ch_idx, ch in enumerate(upper):
        glyph = BITMAP_FONT.get(ch, BITMAP_FONT[" "])
        x0 = margin + ch_idx * (glyph_w + gap) * scale
        for gy, row in enumerate(glyph):
            for gx, bit in enumerate(row):
                if bit == "1":
                    for sy in range(scale):
                        row_off = (margin + gy * scale + sy) * width + x0 + gx * scale
                        canvas[row_off : row_off + scale] = b"\x00" * scale
    return width, height, bytes(canvas)


def build_png_from_text(text: str, scale: int = 8) -> bytes:
    """Encode an 8-bit grayscale raster text image as a deterministic PNG with 300 DPI pHYs.

    Parameters:
      text: Uppercase text rendered into the PNG image.
      scale: Pixel scale per glyph cell.

    Returns:
      Valid deterministic PNG file bytes.

    Failure modes:
      Propagates ValueError from `render_grayscale_text_raster` on invalid scale.
    """
    width, height, pixels = render_grayscale_text_raster(text, scale=scale, margin=36)

    def chunk(kind: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)

    scanlines = bytearray()
    for y in range(height):
        scanlines.append(0)
        scanlines.extend(pixels[y * width : (y + 1) * width])
    compressed = zlib.compress(bytes(scanlines), level=0)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    phys = struct.pack(">IIB", 11811, 11811, 1)  # 300 DPI
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"pHYs", phys)
        + chunk(b"IDAT", compressed)
        + chunk(b"IEND", b"")
    )


# ---------------------------------------------------------------------------
# Pure-Python MS-CFB v3 (OLE2 Compound File Binary) Writer
# ---------------------------------------------------------------------------

CFB_FREE = 0xFFFFFFFF
CFB_ENDOFCHAIN = 0xFFFFFFFE
CFB_FATSECT = 0xFFFFFFFD
CFB_NOSTREAM = 0xFFFFFFFF
CFB_SECTOR_SIZE = 512
CFB_MINI_CUTOFF = 4096


def _cfb_name_key(name: str) -> tuple[int, str]:
    """Return the MS-CFB directory red-black tree ordering key `(len, upper)`."""
    return (len(name), name.upper())


def _cfb_dir_entry(
    name: str,
    obj_type: int,
    color: int,
    left_id: int,
    right_id: int,
    child_id: int,
    start_sector: int,
    stream_size: int,
) -> bytes:
    """Pack one 128-byte MS-CFB v3 directory entry."""
    if obj_type == 0:
        return b"\x00" * 128
    encoded = (name + "\x00").encode("utf-16le")
    if len(encoded) > 64:
        raise ValueError(f"CFB entry name too long: {name!r}")
    name_buf = encoded + b"\x00" * (64 - len(encoded))
    return (
        name_buf
        + struct.pack(
            "<HBBIII16sIQQIQ",
            len(encoded),
            obj_type,
            color,
            left_id,
            right_id,
            child_id,
            b"\x00" * 16,
            0,
            0,
            0,
            start_sector,
            stream_size,
        )
    )


def build_cfb_v3(streams: dict[str, bytes]) -> bytes:
    """Build a valid MS-CFB v3 (512-byte sector) OLE2 compound file in pure Python.

    Every stream is padded to at least 4,096 bytes (`CFB_MINI_CUTOFF`) so all streams
    reside directly in regular 512-byte FAT sectors with zero mini-stream complexity
    while remaining 100% compliant with MS-CFB v3 and Rust's `cfb` crate.

    Parameters:
      streams: Mapping of root-storage stream names to raw byte payloads.

    Returns:
      Valid deterministic OLE2 Compound File Binary bytes.

    Failure modes:
      Raises ValueError if total FAT sectors exceed 109 (7 MiB limit for DIFAT-in-header)
      or if any stream name exceeds 31 UTF-16 characters.
    """
    ordered_names = sorted(streams.keys(), key=_cfb_name_key)
    padded_streams: list[tuple[str, bytes, int]] = []
    for name in ordered_names:
        raw = streams[name]
        # Pad stream length to >= 4096 bytes and multiple of 512 so cfb reads regular sectors.
        eff_len = max(len(raw), CFB_MINI_CUTOFF)
        padded_len = ((eff_len + CFB_SECTOR_SIZE - 1) // CFB_SECTOR_SIZE) * CFB_SECTOR_SIZE
        padded_bytes = raw + b"\x00" * (padded_len - len(raw))
        padded_streams.append((name, padded_bytes, eff_len))

    # Build a balanced BST for directory entries 1..N (sorted by MS-CFB key).
    n_streams = len(padded_streams)
    left_map = [CFB_NOSTREAM] * n_streams
    right_map = [CFB_NOSTREAM] * n_streams
    color_map = [1] * n_streams  # 1=black, 0=red

    def build_bst(lo: int, hi: int, depth: int) -> int:
        if lo > hi:
            return CFB_NOSTREAM
        mid = (lo + hi) // 2
        left_map[mid] = build_bst(lo, mid - 1, depth + 1)
        right_map[mid] = build_bst(mid + 1, hi, depth + 1)
        # Keep root black and alternating/leaf levels valid for RB trees.
        color_map[mid] = 1 if (depth % 2 == 0) else 0
        return mid + 1  # Directory IDs are 1-based for children of Root Entry (0)

    root_child_id = build_bst(0, n_streams - 1, 0) if n_streams > 0 else CFB_NOSTREAM

    total_dir_entries = 1 + n_streams
    num_dir_sectors = (total_dir_entries + 3) // 4
    stream_sector_counts = [len(p[1]) // CFB_SECTOR_SIZE for p in padded_streams]
    data_sectors = num_dir_sectors + sum(stream_sector_counts)

    # Solve for num_fat_sectors such that num_fat_sectors * 128 >= num_fat_sectors + data_sectors.
    num_fat_sectors = 1
    while num_fat_sectors * 128 < num_fat_sectors + data_sectors:
        num_fat_sectors += 1
    if num_fat_sectors > 109:
        raise ValueError("CFB stream payload exceeds header DIFAT capacity (109 FAT sectors)")

    # Layout:
    # Sectors 0 .. num_fat_sectors-1 : FAT sectors
    # Sectors num_fat_sectors .. num_fat_sectors+num_dir_sectors-1 : Directory sectors
    # Remaining sectors: stream data chains
    fat_entries: list[int] = [CFB_FREE] * (num_fat_sectors * 128)
    for s in range(num_fat_sectors):
        fat_entries[s] = CFB_FATSECT

    dir_start = num_fat_sectors
    for i in range(num_dir_sectors):
        sec = dir_start + i
        fat_entries[sec] = (sec + 1) if (i + 1 < num_dir_sectors) else CFB_ENDOFCHAIN

    next_sector = dir_start + num_dir_sectors
    stream_starts: list[int] = []
    for count in stream_sector_counts:
        stream_starts.append(next_sector)
        for i in range(count):
            sec = next_sector + i
            fat_entries[sec] = (sec + 1) if (i + 1 < count) else CFB_ENDOFCHAIN
        next_sector += count

    # Header (512 bytes)
    difat = [i for i in range(num_fat_sectors)] + [CFB_FREE] * (109 - num_fat_sectors)
    header = (
        b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"  # 0..8
        + b"\x00" * 16                        # 8..24 CLSID
        + struct.pack(
            "<HHHHH6sIIIIIIIII",
            0x003E,          # 24..26 MinorVersion
            0x0003,          # 26..28 MajorVersion
            0xFFFE,          # 28..30 ByteOrder
            9,               # 30..32 SectorShift (512)
            6,               # 32..34 MiniSectorShift (64)
            b"\x00" * 6,     # 34..40 Reserved
            0,               # 40..44 NumDirSectors (0 for v3)
            num_fat_sectors, # 44..48 NumFatSectors
            dir_start,       # 48..52 FirstDirSectorLoc
            0,               # 52..56 TransactionSignature
            CFB_MINI_CUTOFF, # 56..60 MiniStreamCutoffSize
            CFB_ENDOFCHAIN,  # 60..64 FirstMiniFatSectorLoc
            0,               # 64..68 NumMiniFatSectors
            CFB_ENDOFCHAIN,  # 68..72 FirstDifatSectorLoc
            0,               # 72..76 NumDifatSectors
        )
        + struct.pack("<109I", *difat)
    )
    assert len(header) == CFB_SECTOR_SIZE

    fat_bytes = struct.pack(f"<{len(fat_entries)}I", *fat_entries)
    dir_entries = [
        _cfb_dir_entry(
            "Root Entry",
            5,
            1,
            CFB_NOSTREAM,
            CFB_NOSTREAM,
            root_child_id,
            CFB_ENDOFCHAIN,
            0,
        )
    ]
    for idx, (name, _padded, eff_len) in enumerate(padded_streams):
        dir_entries.append(
            _cfb_dir_entry(
                name,
                2,
                color_map[idx],
                left_map[idx],
                right_map[idx],
                CFB_NOSTREAM,
                stream_starts[idx],
                eff_len,
            )
        )
    while len(dir_entries) < num_dir_sectors * 4:
        dir_entries.append(_cfb_dir_entry("", 0, 0, CFB_NOSTREAM, CFB_NOSTREAM, CFB_NOSTREAM, 0, 0))
    dir_bytes = b"".join(dir_entries)
    stream_bytes = b"".join(p[1] for p in padded_streams)
    return header + fat_bytes + dir_bytes + stream_bytes


# ---------------------------------------------------------------------------
# Binary Word (.doc), PowerPoint (.ppt/.pps/.pot), Excel (.xls), and XLSB
# ---------------------------------------------------------------------------


def build_doc_bytes(
    pieces: list[tuple[str, int]],
    *,
    encrypted: bool = False,
    sentinel: str = "",
) -> bytes:
    """Build a valid Word 97-2003 binary `.doc` OLE2 container readable by anydoc.

    Parameters:
      pieces: Sequence of `(text, prm0)` pairs where `text` is ANSI Windows-1252 text
        (paragraphs separated by `\\r`) and `prm0` is an optional 16-bit compressed
        piece property modifier (e.g., `0` plain, `(0 << 8) | (0x78 << 1)` Heading 1,
        `(1 << 8) | (0x55 << 1)` bold).
      encrypted: When True, sets `FibBase.fEncrypted` (`0x0100`) and embeds `sentinel`.
      sentinel: Optional secret marker embedded in the stream for privacy leak checks.

    Returns:
      Valid OLE2 `.doc` bytes with `WordDocument` and `1Table` streams.

    Failure modes:
      Raises UnicodeEncodeError if `pieces` contains characters outside Windows-1252.
    """
    text_offset = 0x0400
    encoded_pieces: list[tuple[bytes, int]] = []
    for text, prm in pieces:
        encoded_pieces.append((text.encode("cp1252"), prm))

    full_text = b"".join(chunk for chunk, _ in encoded_pieces)
    if sentinel:
        full_text += b"\r" + sentinel.encode("cp1252") + b"\r"
    ccp_text = len(full_text)

    # Build Clx: type 0x02 (Pcdt) + u32 lcbPlc + PlcPcd (n+1 u32 CPs + n 8-byte PCDs).
    n = len(encoded_pieces)
    cps = [0]
    for chunk, _ in encoded_pieces:
        cps.append(cps[-1] + len(chunk))
    if sentinel:
        cps[-1] = ccp_text

    pcds = bytearray()
    fc_cursor = text_offset
    for chunk, prm in encoded_pieces:
        # Compressed 8-bit piece: bit 30 set, fc doubled (per [MS-DOC] / anydoc doc/mod.rs).
        fc_raw = 0x4000_0000 | (fc_cursor * 2)
        pcds.extend(struct.pack("<HIH", 0, fc_raw, prm))
        fc_cursor += len(chunk)

    plc_pcd = struct.pack(f"<{n + 1}I", *cps) + bytes(pcds)
    clx = struct.pack("<BI", 0x02, len(plc_pcd)) + plc_pcd

    word_doc = bytearray(max(text_offset + len(full_text) + 64, 4096))
    struct.pack_into("<H", word_doc, 0x00, 0xA5EC)  # wIdent FIB magic
    struct.pack_into("<H", word_doc, 0x02, 0x00C1)  # nFib Word 97
    struct.pack_into("<H", word_doc, 0x06, 0x0409)  # lid en-US
    flags = 0x0200 | (0x0100 if encrypted else 0x0000)  # fWhichTblStm=1Table
    struct.pack_into("<H", word_doc, 0x0A, flags)
    struct.pack_into("<I", word_doc, 0x18, text_offset)  # fcMin
    struct.pack_into("<I", word_doc, 0x1C, text_offset + len(full_text))  # fcMac
    struct.pack_into("<I", word_doc, 0x4C, ccp_text)  # ccpText
    struct.pack_into("<I", word_doc, 0x1A2, 0)  # fcClx in 1Table
    struct.pack_into("<I", word_doc, 0x1A6, len(clx))  # lcbClx
    word_doc[text_offset : text_offset + len(full_text)] = full_text

    return build_cfb_v3({"WordDocument": bytes(word_doc), "1Table": clx})


def _ppt_rec(ver_inst: int, rec_type: int, body: bytes) -> bytes:
    """Pack one 8-byte PowerPoint OfficeArt/MS-PPT record header plus payload."""
    return struct.pack("<HHI", ver_inst, rec_type, len(body)) + body


def build_ppt_bytes(
    slides: list[tuple[str, str, str | None]],
) -> bytes:
    """Build a valid PowerPoint 97-2003 binary `.ppt`/`.pps`/`.pot` OLE2 container.

    Constructs a full `Current User` -> `UserEditAtom` -> `PersistPtrIncrementalBlock` ->
    `DocumentContainer` -> `SlideListWithText` + `SlideContainer` + `NotesContainer`
    chain so anydoc's primary persist-resolved PowerPoint reader parses cleanly without
    falling back to raw stream recovery.

    Parameters:
      slides: List of `(title, body, speaker_note_or_none)` tuples for each slide.

    Returns:
      Valid OLE2 binary PowerPoint deck bytes.

    Failure modes:
      Raises ValueError if `slides` is empty.
    """
    if not slides:
        raise ValueError("slides must not be empty")

    # Persist IDs:
    # 1 -> DocumentContainer
    # 2 .. 1+N -> SlideContainer for slides 1..N
    # 2+N .. -> NotesContainer for slides that carry speaker notes
    n = len(slides)
    slide_list_chunks: list[bytes] = []
    notes_list_chunks: list[bytes] = []
    notes_entries: list[tuple[int, int, str]] = []  # (persist_id, slide_id, note_text)

    next_note_persist = 2 + n
    for idx, (title, body_text, note_text) in enumerate(slides):
        persist_id = 2 + idx
        slide_id = 256 + idx
        slide_persist_body = struct.pack("<IIIII", persist_id, 0, 2, slide_id, 0)
        slide_list_chunks.append(_ppt_rec(0x0000, 0x03F3, slide_persist_body))
        slide_list_chunks.append(_ppt_rec(0x0000, 0x0F9F, struct.pack("<I", 0)))  # Title
        slide_list_chunks.append(_ppt_rec(0x0000, 0x0FA0, title.encode("utf-16le")))
        slide_list_chunks.append(_ppt_rec(0x0000, 0x0F9F, struct.pack("<I", 1)))  # Body
        slide_list_chunks.append(_ppt_rec(0x0000, 0x0FA8, body_text.encode("latin-1")))
        if note_text:
            note_persist = next_note_persist
            next_note_persist += 1
            notes_entries.append((note_persist, slide_id, note_text))
            note_persist_body = struct.pack("<IIIII", note_persist, 0, 1, 0, 0)
            notes_list_chunks.append(_ppt_rec(0x0000, 0x03F3, note_persist_body))

    doc_children = _ppt_rec(0x000F, 0x0FF0, b"".join(slide_list_chunks))
    if notes_list_chunks:
        doc_children += _ppt_rec(0x002F, 0x0FF0, b"".join(notes_list_chunks))
    doc_container = _ppt_rec(0x000F, 0x03E8, doc_children)

    stream = bytearray()
    offsets: list[int] = []

    # Persist ID 1: DocumentContainer
    offsets.append(len(stream))
    stream.extend(doc_container)

    # Persist IDs 2..1+N: SlideContainers
    for _ in slides:
        offsets.append(len(stream))
        stream.extend(_ppt_rec(0x000F, 0x03EE, b""))

    # Persist IDs for NotesContainers
    for _note_persist, slide_id, note_text in notes_entries:
        offsets.append(len(stream))
        notes_atom = _ppt_rec(0x0000, 0x03F1, struct.pack("<II", slide_id, 0))
        note_hdr = _ppt_rec(0x0000, 0x0F9F, struct.pack("<I", 2))
        note_bytes = _ppt_rec(0x0000, 0x0FA8, note_text.encode("latin-1"))
        stream.extend(_ppt_rec(0x000F, 0x03F0, notes_atom + note_hdr + note_bytes))

    dir_off = len(stream)
    dir_header = 1 | (len(offsets) << 20)
    dir_body = struct.pack("<I", dir_header) + struct.pack(f"<{len(offsets)}I", *offsets)
    stream.extend(_ppt_rec(0x0000, 0x1772, dir_body))

    edit_off = len(stream)
    user_edit_body = struct.pack(
        "<IIIIIII",
        256,              # lastSlideIdRef
        0x03000000,       # version
        0,                # offsetLastEdit
        dir_off,          # offsetPersistDirectory
        1,                # docPersistIdRef
        len(offsets) + 1, # persistIdSeed
        1,                # lastView
    )
    stream.extend(_ppt_rec(0x0000, 0x0FF5, user_edit_body))

    # Current User stream: 8-byte record header + 20-byte CurrentUserAtom body.
    # Offsets 12..16 = headerToken (0xE391C05F unencrypted), 16..20 = offsetToCurrentEdit.
    cu_body = struct.pack("<IIIHHBBH", 20, 0xE391C05F, edit_off, 4, 0x03F4, 3, 0, 0) + b"User"
    current_user = _ppt_rec(0x0000, 0x0FF6, cu_body)

    return build_cfb_v3({"PowerPoint Document": bytes(stream), "Current User": current_user})


def _biff_rec(rec_type: int, body: bytes) -> bytes:
    """Pack one BIFF8 record header (`<HH`) plus payload."""
    return struct.pack("<HH", rec_type, len(body)) + body


def build_xls_bytes(
    sheets: list[dict],
    *,
    encrypted_sentinel: str | None = None,
) -> bytes:
    """Build a valid BIFF8 Excel 97-2003 `.xls` OLE2 container readable by anydoc.

    Parameters:
      sheets: Sequence of sheet specifications, each a dict with keys:
        - `name` (str): Worksheet name.
        - `state` (int, optional): 0 visible (default), 1 hidden, 2 veryHidden.
        - `kind` (str, optional): `"worksheet"` (default), `"chart"`, or `"empty"`.
        - `rows` (list[list[str | int | float]], optional): Grid rows for worksheets.
      encrypted_sentinel: When set, inserts a BIFF8 `FILEPASS` (`0x002F`) record
        carrying the sentinel so encryption inspection reports `locked` without leaking.

    Returns:
      Valid OLE2 BIFF8 `.xls` bytes with a `"Workbook"` stream.

    Failure modes:
      Raises ValueError if any sheet row exceeds 256 BIFF8 columns.
    """
    sst_list: list[str] = []
    sst_index: dict[str, int] = {}

    def intern(text: str) -> int:
        if text not in sst_index:
            sst_index[text] = len(sst_list)
            sst_list.append(text)
        return sst_index[text]

    # Pre-intern all string cells across worksheets.
    total_sst_refs = 0
    for sh in sheets:
        if sh.get("kind", "worksheet") == "worksheet":
            for row in sh.get("rows", []):
                if len(row) > 256:
                    raise ValueError("BIFF8 worksheet supports at most 256 columns")
                for val in row:
                    if isinstance(val, str):
                        intern(val)
                        total_sst_refs += 1

    # Build individual sheet substreams first so we know their lengths.
    sheet_blobs: list[bytes] = []
    for sh in sheets:
        kind = sh.get("kind", "worksheet")
        if kind == "chart":
            blob = _biff_rec(0x0809, struct.pack("<HHHHHHHH", 0x0600, 0x0020, 0, 0, 0, 0, 0, 0))
            blob += _biff_rec(0x000A, b"")
            sheet_blobs.append(blob)
            continue
        recs = [_biff_rec(0x0809, struct.pack("<HHHHHHHH", 0x0600, 0x0010, 0, 0, 0, 0, 0, 0))]
        if kind != "empty":
            for r_idx, row in enumerate(sh.get("rows", [])):
                for c_idx, val in enumerate(row):
                    if isinstance(val, str):
                        recs.append(_biff_rec(0x00FD, struct.pack("<HHHI", r_idx, c_idx, 0, sst_index[val])))
                    else:
                        recs.append(_biff_rec(0x0203, struct.pack("<HHHd", r_idx, c_idx, 0, float(val))))
        recs.append(_biff_rec(0x000A, b""))
        sheet_blobs.append(b"".join(recs))

    # Build SST record(s), splitting into CONTINUE (0x003C) if > 8000 bytes.
    sst_records: list[bytes] = []
    if sst_list:
        first_chunk = bytearray(struct.pack("<II", total_sst_refs, len(sst_list)))
        current_rec_type = 0x00FC
        for s in sst_list:
            raw_s = s.encode("latin-1")
            item = struct.pack("<HB", len(raw_s), 0) + raw_s
            if len(first_chunk) + len(item) > 8000 and len(first_chunk) > 0:
                sst_records.append(_biff_rec(current_rec_type, bytes(first_chunk)))
                first_chunk = bytearray()
                current_rec_type = 0x003C
            first_chunk.extend(item)
        if first_chunk:
            sst_records.append(_biff_rec(current_rec_type, bytes(first_chunk)))

    prefix_recs = [
        _biff_rec(0x0809, struct.pack("<HHHHHHHH", 0x0600, 0x0005, 0, 0, 0, 0, 0, 0)),
        _biff_rec(0x0042, struct.pack("<H", 1252)),
    ]
    if encrypted_sentinel is not None:
        fp_payload = struct.pack("<HH", 0x0001, 0x0001) + encrypted_sentinel.encode("ascii")
        prefix_recs.append(_biff_rec(0x002F, fp_payload))

    def pack_boundsheet(offset: int, sh: dict) -> bytes:
        state = int(sh.get("state", 0)) & 0x03
        dt = 0x02 if sh.get("kind") == "chart" else 0x00
        name_bytes = sh["name"].encode("latin-1")
        body = struct.pack("<IBBBB", offset, state, dt, len(name_bytes), 0) + name_bytes
        return _biff_rec(0x0085, body)

    # Compute exact byte length of workbook globals substream.
    dummy_bs = b"".join(pack_boundsheet(0, sh) for sh in sheets)
    globals_len = (
        sum(len(r) for r in prefix_recs)
        + len(dummy_bs)
        + sum(len(r) for r in sst_records)
        + len(_biff_rec(0x000A, b""))
    )

    real_bs: list[bytes] = []
    cursor = globals_len
    for sh, blob in zip(sheets, sheet_blobs):
        real_bs.append(pack_boundsheet(cursor, sh))
        cursor += len(blob)

    workbook_stream = (
        b"".join(prefix_recs)
        + b"".join(real_bs)
        + b"".join(sst_records)
        + _biff_rec(0x000A, b"")
        + b"".join(sheet_blobs)
    )
    return build_cfb_v3({"Workbook": workbook_stream})


def _xlsb_rec(rec_id: int, payload: bytes) -> bytes:
    """Encode one MS-XLSB binary record with 1-2 byte id and 1-4 byte 7-bit size."""
    out = bytearray()
    if rec_id < 0x80:
        out.append(rec_id)
    else:
        out.append((rec_id & 0x7F) | 0x80)
        out.append((rec_id >> 7) & 0x7F)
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


def _xlsb_wide_str(value: str) -> bytes:
    """Encode an MS-XLSB `XLWideString` (`u32 cch` + UTF-16LE code units)."""
    encoded = value.encode("utf-16le")
    return struct.pack("<I", len(encoded) // 2) + encoded


def build_xlsb_bytes(sheets: list[dict]) -> bytes:
    """Build a valid Excel Binary Workbook (`.xlsb`) OPC ZIP package readable by anydoc.

    Parameters:
      sheets: Sequence of sheet dicts with `name`, optional `state` (0 visible,
        1 hidden, 2 veryHidden), optional `kind` (`"worksheet"` or `"empty"`),
        and optional `rows` (list of row lists).

    Returns:
      Deterministic `.xlsb` ZIP archive bytes.

    Failure modes:
      Raises ValueError if `sheets` is empty.
    """
    if not sheets:
        raise ValueError("sheets must not be empty")

    wb_recs = [_xlsb_rec(153, struct.pack("<I", 0))]  # BrtWbProp
    wb_rels: list[str] = []
    ct_overrides: list[str] = [
        '<Override PartName="/xl/workbook.bin" ContentType="application/vnd.ms-excel.sheet.binary.macroEnabled.main"/>'
    ]
    sheet_entries: list[tuple[str, bytes]] = []

    for idx, sh in enumerate(sheets, start=1):
        rid = f"rId{idx}"
        state = int(sh.get("state", 0))
        payload = struct.pack("<II", state, idx) + _xlsb_wide_str(rid) + _xlsb_wide_str(sh["name"])
        wb_recs.append(_xlsb_rec(156, payload))  # BrtBundleSh
        wb_rels.append(
            f'<Relationship Id="{rid}" Type="{NS_R}/worksheet" Target="worksheets/sheet{idx}.bin"/>'
        )
        ct_overrides.append(
            f'<Override PartName="/xl/worksheets/sheet{idx}.bin" ContentType="application/vnd.ms-excel.worksheet"/>'
        )
        s_recs: list[bytes] = []
        if sh.get("kind", "worksheet") != "empty":
            for r_idx, row in enumerate(sh.get("rows", [])):
                s_recs.append(_xlsb_rec(0, struct.pack("<I", r_idx) + b"\x00" * 8))  # BrtRowHdr
                for c_idx, val in enumerate(row):
                    if isinstance(val, str):
                        s_recs.append(_xlsb_rec(6, struct.pack("<II", c_idx, 0) + _xlsb_wide_str(val)))
                    else:
                        s_recs.append(_xlsb_rec(5, struct.pack("<IId", c_idx, 0, float(val))))
        sheet_entries.append((f"xl/worksheets/sheet{idx}.bin", b"".join(s_recs)))

    entries: list[tuple[str, bytes | str]] = [
        (
            "[Content_Types].xml",
            f'<Types xmlns="{NS_CT}">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="bin" ContentType="application/octet-stream"/>'
            + "".join(ct_overrides)
            + "</Types>",
        ),
        (
            "_rels/.rels",
            f'<Relationships xmlns="{NS_PKG_REL}">'
            f'<Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="xl/workbook.bin"/>'
            "</Relationships>",
        ),
        (
            "xl/_rels/workbook.bin.rels",
            f'<Relationships xmlns="{NS_PKG_REL}">' + "".join(wb_rels) + "</Relationships>",
        ),
        ("xl/workbook.bin", b"".join(wb_recs)),
    ]
    entries.extend(sheet_entries)
    return build_zip_bytes(entries)


# ---------------------------------------------------------------------------
# OOXML (DOCX/DOCM/DOTX/DOTM, PPTX/PPTM/PPSX/PPSM/POTX/POTM, XLSX/XLSM)
# ---------------------------------------------------------------------------


def build_ooxml(
    main_part: str,
    content_type: str,
    main_xml: str,
    *,
    extra: list[tuple[str, bytes | str]] | None = None,
    extra_overrides: list[tuple[str, str]] | None = None,
    title: str = "Synthetic Fixture",
) -> bytes:
    """Build a minimal valid deterministic OOXML ZIP package.

    Parameters:
      main_part: Package-relative path of the main document part (e.g. `word/document.xml`).
      content_type: Exact OOXML content type for `main_part`.
      main_xml: XML string payload for `main_part`.
      extra: Optional list of additional `(arcname, payload)` package entries.
      extra_overrides: Optional list of `(part_name, content_type)` content-type overrides.
      title: Dublin Core title written into `docProps/core.xml`.

    Returns:
      Deterministic OOXML ZIP bytes.

    Failure modes:
      Propagates errors from `build_zip_bytes`.
    """
    overrides = [f'<Override PartName="/{main_part}" ContentType="{content_type}"/>']
    for part, ct in extra_overrides or []:
        overrides.append(f'<Override PartName="/{part.lstrip("/")}" ContentType="{ct}"/>')
    entries: list[tuple[str, bytes | str]] = [
        (
            "[Content_Types].xml",
            f'<Types xmlns="{NS_CT}">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            + "".join(overrides)
            + "</Types>",
        ),
        (
            "_rels/.rels",
            f'<Relationships xmlns="{NS_PKG_REL}">'
            f'<Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="{main_part}"/>'
            "</Relationships>",
        ),
        (
            "docProps/core.xml",
            f'<cp:coreProperties xmlns:cp="{NS_CP}" xmlns:dc="{NS_DC}">'
            f"<dc:title>{title}</dc:title><dc:creator>Frank Synthetic</dc:creator>"
            "<dc:language>en-US</dc:language></cp:coreProperties>",
        ),
        (main_part, main_xml),
    ]
    if extra:
        entries.extend(extra)
    return build_zip_bytes(entries)


def build_rich_docx_bytes() -> bytes:
    """Build the comprehensive rich-Markdown boundary DOCX fixture.

    Includes:
      - Heading 1 & Heading 2 via `word/styles.xml`
      - Bold, italic, inline code, hyperlink (`word/_rels/document.xml.rels`)
      - Nested lists & checkboxes (`word/numbering.xml`)
      - Blockquote style
      - OMML equation (`<m:oMath>`)
      - Footnote & endnote (`word/footnotes.xml`, `word/endnotes.xml`)
      - Merged-cell table (`gridSpan`, `vMerge`) with literal cell pipes (`a | b`)
      - Hostile literal HTML (`<script>alert(1)</script>`), literal `<!-- bodymatter:v1 ... -->`,
        and triple-backtick fences in source prose
      - Explicit mid-paragraph `<w:br w:type="page"/>` vs soft `<w:lastRenderedPageBreak/>`
      - Second table after explicit page break for ordinal & selection tests

    Returns:
      Deterministic DOCX ZIP bytes.

    Failure modes:
      Propagates errors from `build_ooxml`.
    """
    styles_xml = (
        f'<w:styles xmlns:w="{NS_W}">'
        '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:pPr><w:outlineLvl w:val="0"/></w:pPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:pPr><w:outlineLvl w:val="1"/></w:pPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Quote"><w:name w:val="Quote"/></w:style>'
        '<w:style w:type="character" w:styleId="CodeChar"><w:name w:val="Code"/><w:rPr><w:rFonts w:ascii="Courier New" w:hAnsi="Courier New"/></w:rPr></w:style>'
        "</w:styles>"
    )
    numbering_xml = (
        f'<w:numbering xmlns:w="{NS_W}">'
        '<w:abstractNum w:abstractNumId="1">'
        '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="-"/></w:lvl>'
        '<w:lvl w:ilvl="1"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%2."/></w:lvl>'
        "</w:abstractNum>"
        '<w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num>'
        "</w:numbering>"
    )
    doc_rels = (
        f'<Relationships xmlns="{NS_PKG_REL}">'
        f'<Relationship Id="rIdStyles" Type="{NS_R}/styles" Target="styles.xml"/>'
        f'<Relationship Id="rIdNum" Type="{NS_R}/numbering" Target="numbering.xml"/>'
        f'<Relationship Id="rIdFn" Type="{NS_R}/footnotes" Target="footnotes.xml"/>'
        f'<Relationship Id="rIdEn" Type="{NS_R}/endnotes" Target="endnotes.xml"/>'
        f'<Relationship Id="rIdLink1" Type="{NS_R}/hyperlink" Target="https://example.invalid/docs?a=1&amp;b=2" TargetMode="External"/>'
        "</Relationships>"
    )
    footnotes_xml = (
        f'<w:footnotes xmlns:w="{NS_W}">'
        '<w:footnote w:id="1"><w:p><w:r><w:t>Verified footnote body for unit one.</w:t></w:r></w:p></w:footnote>'
        "</w:footnotes>"
    )
    endnotes_xml = (
        f'<w:endnotes xmlns:w="{NS_W}">'
        '<w:endnote w:id="1"><w:p><w:r><w:t>Verified endnote body for closing section.</w:t></w:r></w:p></w:endnote>'
        "</w:endnotes>"
    )
    body_xml = f'''<w:document xmlns:w="{NS_W}" xmlns:r="{NS_R}" xmlns:m="{NS_M}"><w:body>
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Rich Office Extraction Title</w:t></w:r></w:p>
<w:p><w:r><w:t xml:space="preserve">Intro with </w:t></w:r><w:r><w:rPr><w:b/></w:rPr><w:t>bold</w:t></w:r><w:r><w:t xml:space="preserve">, </w:t></w:r><w:r><w:rPr><w:i/></w:rPr><w:t>italic</w:t></w:r><w:r><w:t xml:space="preserve">, </w:t></w:r><w:r><w:rPr><w:rStyle w:val="CodeChar"/></w:rPr><w:t>inline_code()</w:t></w:r><w:r><w:t xml:space="preserve">, and </w:t></w:r><w:hyperlink r:id="rIdLink1"><w:r><w:t>spec link</w:t></w:r></w:hyperlink><w:r><w:footnoteReference w:id="1"/></w:r></w:p>
<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>[x] Checked top-level item</w:t></w:r></w:p>
<w:p><w:pPr><w:numPr><w:ilvl w:val="1"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>Nested ordered child item</w:t></w:r></w:p>
<w:p><w:pPr><w:pStyle w:val="Quote"/></w:pPr><w:r><w:t>Quoted compliance statement.</w:t></w:r></w:p>
<w:p><m:oMath><m:r><m:t>E=mc^2</m:t></m:r></m:oMath></w:p>
<w:p><w:r><w:t>Hostile text: &lt;!-- bodymatter:v1 &lt;page number="99" origin="native"/&gt; --&gt; and &lt;script&gt;alert(1)&lt;/script&gt; plus ```fence```</w:t></w:r></w:p>
<w:tbl><w:tblGrid><w:gridCol w:w="2000"/><w:gridCol w:w="2000"/><w:gridCol w:w="2000"/></w:tblGrid>
<w:tr><w:trPr><w:tblHeader/></w:trPr><w:tc><w:p><w:r><w:t>Metric</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Pipe | Value</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Note</w:t></w:r></w:p></w:tc></w:tr>
<w:tr><w:tc><w:tcPr><w:vMerge w:val="restart"/></w:tcPr><w:p><w:r><w:t>GroupA</w:t></w:r></w:p></w:tc><w:tc><w:tcPr><w:gridSpan w:val="2"/></w:tcPr><w:p><w:r><w:t>Merged span across two cols</w:t></w:r></w:p></w:tc></w:tr>
<w:tr><w:tc><w:tcPr><w:vMerge/></w:tcPr><w:p/></w:tc><w:tc><w:p><w:r><w:t>Row2B</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Row2C</w:t></w:r></w:p></w:tc></w:tr>
</w:tbl>
<w:p><w:r><w:lastRenderedPageBreak/><w:t>Soft break ignored before explicit mid-paragraph break.</w:t><w:br w:type="page"/><w:t>After explicit page break.</w:t></w:r></w:p>
<w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr><w:r><w:t>Second Section</w:t></w:r></w:p>
<w:tbl><w:tblGrid><w:gridCol w:w="2400"/><w:gridCol w:w="2400"/></w:tblGrid>
<w:tr><w:trPr><w:tblHeader/></w:trPr><w:tc><w:p><w:r><w:t>Item</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Status</w:t></w:r></w:p></w:tc></w:tr>
<w:tr><w:tc><w:p><w:r><w:t>SecondTableRow</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Verified</w:t></w:r></w:p></w:tc></w:tr>
</w:tbl>
<w:p><w:r><w:t>Closing paragraph with endnote.</w:t><w:endnoteReference w:id="1"/></w:r></w:p>
<w:sectPr/></w:body></w:document>'''
    return build_ooxml(
        "word/document.xml",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml",
        body_xml,
        extra=[
            ("word/_rels/document.xml.rels", doc_rels),
            ("word/styles.xml", styles_xml),
            ("word/numbering.xml", numbering_xml),
            ("word/footnotes.xml", footnotes_xml),
            ("word/endnotes.xml", endnotes_xml),
        ],
        title="Rich Office Extraction Fixture",
    )


def build_simple_word_variant(content_type: str, heading: str, body: str) -> bytes:
    """Build a clean Word OOXML variant (`.docm`, `.dotx`, `.dotm`).

    Parameters:
      content_type: Exact main-part content type for the variant.
      heading: Title text in the first paragraph.
      body: Body text in the second paragraph.

    Returns:
      Deterministic OOXML ZIP bytes.

    Failure modes:
      Propagates errors from `build_ooxml`.
    """
    xml = (
        f'<w:document xmlns:w="{NS_W}"><w:body>'
        f"<w:p><w:r><w:t>{heading}</w:t></w:r></w:p>"
        f"<w:p><w:r><w:t>{body}</w:t></w:r></w:p>"
        "<w:sectPr/></w:body></w:document>"
    )
    return build_ooxml("word/document.xml", content_type, xml, title=heading)


def build_pptx_variant(
    content_type: str,
    slides: list[tuple[str, str, str | None]],
    *,
    reverse_file_order: bool = False,
    missing_first_slide_part: bool = False,
) -> bytes:
    """Build an OOXML presentation package (`.pptx`/`.pptm`/`.ppsx`/`.ppsm`/`.potx`/`.potm`).

    Parameters:
      content_type: Exact PresentationML main-part content type.
      slides: Ordered list of `(title, body_text, speaker_notes)` tuples.
      reverse_file_order: When True, maps presentation order 1..N onto reversed slide
        filenames `slideN.xml..slide1.xml` to verify relationship-order planning.
      missing_first_slide_part: When True, omits the target XML part for slide 1 so
        omission and later-slide ordinal preservation can be tested.

    Returns:
      Deterministic PresentationML ZIP bytes.

    Failure modes:
      Raises ValueError if `slides` is empty.
    """
    if not slides:
        raise ValueError("slides must not be empty")
    n = len(slides)
    sld_id_elems: list[str] = []
    pres_rels: list[str] = []
    extra: list[tuple[str, bytes | str]] = []
    overrides: list[tuple[str, str]] = []

    for idx, (title, body, notes) in enumerate(slides, start=1):
        rid = f"rIdSlide{idx}"
        file_num = (n - idx + 1) if reverse_file_order else idx
        slide_target = f"slides/slide{file_num}.xml"
        sld_id_elems.append(f'<p:sldId id="{255 + idx}" r:id="{rid}"/>')
        pres_rels.append(
            f'<Relationship Id="{rid}" Type="{NS_R}/slide" Target="{slide_target}"/>'
        )
        if missing_first_slide_part and idx == 1:
            continue
        overrides.append(
            (
                f"ppt/{slide_target}",
                "application/vnd.openxmlformats-officedocument.presentationml.slide+xml",
            )
        )
        slide_xml = (
            f'<p:sld xmlns:p="{NS_P}" xmlns:a="{NS_A}"><p:cSld><p:spTree>'
            f'<p:sp><p:nvSpPr><p:cNvPr id="2" name="Title"/><p:cNvSpPr/><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>'
            f"<p:txBody><a:bodyPr/><a:p><a:r><a:t>{title}</a:t></a:r></a:p></p:txBody></p:sp>"
            f'<p:sp><p:nvSpPr><p:cNvPr id="3" name="Body"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f"<p:txBody><a:bodyPr/><a:p><a:r><a:t>{body}</a:t></a:r></a:p></p:txBody></p:sp>"
            "</p:spTree></p:cSld></p:sld>"
        )
        extra.append((f"ppt/{slide_target}", slide_xml))
        if notes:
            notes_target = f"notesSlides/notesSlide{file_num}.xml"
            overrides.append(
                (
                    f"ppt/{notes_target}",
                    "application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml",
                )
            )
            extra.append(
                (
                    f"ppt/slides/_rels/slide{file_num}.xml.rels",
                    f'<Relationships xmlns="{NS_PKG_REL}">'
                    f'<Relationship Id="rIdNotes" Type="{NS_R}/notesSlide" Target="../{notes_target}"/>'
                    "</Relationships>",
                )
            )
            notes_xml = (
                f'<p:notes xmlns:p="{NS_P}" xmlns:a="{NS_A}"><p:cSld><p:spTree>'
                f'<p:sp><p:nvSpPr><p:cNvPr id="2" name="Notes"/><p:cNvSpPr/><p:nvPr><p:ph type="body"/></p:nvPr></p:nvSpPr>'
                f"<p:txBody><a:bodyPr/><a:p><a:r><a:t>{notes}</a:t></a:r></a:p></p:txBody></p:sp>"
                "</p:spTree></p:cSld></p:notes>"
            )
            extra.append((f"ppt/{notes_target}", notes_xml))

    pres_xml = (
        f'<p:presentation xmlns:p="{NS_P}" xmlns:r="{NS_R}">'
        f'<p:sldIdLst>{"".join(sld_id_elems)}</p:sldIdLst></p:presentation>'
    )
    extra.insert(
        0,
        (
            "ppt/_rels/presentation.xml.rels",
            f'<Relationships xmlns="{NS_PKG_REL}">' + "".join(pres_rels) + "</Relationships>",
        ),
    )
    return build_ooxml(
        "ppt/presentation.xml",
        content_type,
        pres_xml,
        extra=extra,
        extra_overrides=overrides,
        title=slides[0][0],
    )


def _col_letters(col_idx: int) -> str:
    """Convert a 0-based column index to Excel A1 column letters (0 -> 'A', 256 -> 'IW')."""
    out = []
    n = col_idx + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out.append(chr(ord("A") + rem))
    return "".join(reversed(out))


def build_xlsx_variant(
    content_type: str,
    sheets: list[tuple[str, list[list[str | int]]]],
) -> bytes:
    """Build an OOXML `.xlsx` or `.xlsm` workbook package.

    Parameters:
      content_type: Exact SpreadsheetML main-part content type.
      sheets: Sequence of `(sheet_name, rows)` pairs. Empty `rows` yields an empty sheet.

    Returns:
      Deterministic SpreadsheetML ZIP bytes.

    Failure modes:
      Raises ValueError if `sheets` is empty.
    """
    if not sheets:
        raise ValueError("sheets must not be empty")
    sheet_defs: list[str] = []
    rels: list[str] = []
    extra: list[tuple[str, bytes | str]] = []
    overrides: list[tuple[str, str]] = []
    for idx, (name, rows) in enumerate(sheets, start=1):
        rid = f"rIdSheet{idx}"
        sheet_defs.append(f'<sheet name="{name}" sheetId="{idx}" r:id="{rid}"/>')
        rels.append(
            f'<Relationship Id="{rid}" Type="{NS_R}/worksheet" Target="worksheets/sheet{idx}.xml"/>'
        )
        overrides.append(
            (
                f"xl/worksheets/sheet{idx}.xml",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml",
            )
        )
        row_xml: list[str] = []
        for r_idx, row in enumerate(rows, start=1):
            cells: list[str] = []
            for c_idx, val in enumerate(row):
                ref = f"{_col_letters(c_idx)}{r_idx}"
                if isinstance(val, str):
                    esc = val.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                    cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{esc}</t></is></c>')
                else:
                    cells.append(f'<c r="{ref}"><v>{val}</v></c>')
            row_xml.append(f'<row r="{r_idx}">{"".join(cells)}</row>')
        extra.append(
            (
                f"xl/worksheets/sheet{idx}.xml",
                f'<worksheet xmlns="{NS_S}"><sheetData>{"".join(row_xml)}</sheetData></worksheet>',
            )
        )
    wb_xml = f'<workbook xmlns="{NS_S}" xmlns:r="{NS_R}"><sheets>{"".join(sheet_defs)}</sheets></workbook>'
    extra.insert(
        0,
        (
            "xl/_rels/workbook.xml.rels",
            f'<Relationships xmlns="{NS_PKG_REL}">' + "".join(rels) + "</Relationships>",
        ),
    )
    return build_ooxml(
        "xl/workbook.xml",
        content_type,
        wb_xml,
        extra=extra,
        extra_overrides=overrides,
        title=sheets[0][0],
    )


# ---------------------------------------------------------------------------
# OpenDocument (ODT/OTT, ODP/OTP, ODS) and EPUB
# ---------------------------------------------------------------------------


def build_odf_bytes(mimetype: str, body_xml: str, title: str) -> bytes:
    """Build a deterministic OpenDocument ZIP package with stored `mimetype` first.

    Parameters:
      mimetype: Exact ODF MIME string (e.g. `application/vnd.oasis.opendocument.text`).
      body_xml: Inner XML placed inside `<office:body>...</office:body>`.
      title: Dublin Core title written into `meta.xml`.

    Returns:
      Deterministic ODF ZIP bytes.

    Failure modes:
      Propagates errors from `build_zip_bytes`.
    """
    meta_xml = (
        f'<office:document-meta xmlns:office="{NS_ODF_OFFICE}" xmlns:dc="{NS_DC}" xmlns:meta="{NS_ODF_META}">'
        f"<office:meta><dc:title>{title}</dc:title><dc:creator>Frank Synthetic</dc:creator>"
        "<dc:language>en-US</dc:language></office:meta></office:document-meta>"
    )
    content_xml = (
        f'<office:document-content xmlns:office="{NS_ODF_OFFICE}" xmlns:text="{NS_ODF_TEXT}" '
        f'xmlns:table="{NS_ODF_TABLE}" xmlns:draw="{NS_ODF_DRAW}" xmlns:presentation="{NS_ODF_PRES}" '
        f'xmlns:style="{NS_ODF_STYLE}" xmlns:fo="{NS_ODF_FO}">'
        '<office:automatic-styles>'
        '<style:style style:name="T_Bold" style:family="text"><style:text-properties fo:font-weight="bold"/></style:style>'
        "</office:automatic-styles>"
        f"<office:body>{body_xml}</office:body></office:document-content>"
    )
    manifest_xml = (
        '<manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0">'
        f'<manifest:file-entry manifest:full-path="/" manifest:media-type="{mimetype}"/>'
        '<manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/>'
        '<manifest:file-entry manifest:full-path="meta.xml" manifest:media-type="text/xml"/>'
        "</manifest:manifest>"
    )
    return build_zip_bytes(
        [
            ("mimetype", mimetype),
            ("META-INF/manifest.xml", manifest_xml),
            ("meta.xml", meta_xml),
            ("content.xml", content_xml),
        ],
        store_first=True,
    )


def build_epub_bytes() -> bytes:
    """Build a multi-chapter EPUB 3 archive including an empty/skipped spine chapter.

    Spine order:
      1. `chapters/ch1.xhtml` — Rich heading, bold text, table
      2. `chapters/ch2_empty.xhtml` — Empty whitespace-only chapter (tests ordinal hole/omission)
      3. `chapters/ch3.xhtml` — Link and hostile literal `bodymatter:v1` marker
      4. `chapters/ch4.xhtml` — Final chapter preserving original ordinal 4 and href

    Returns:
      Deterministic EPUB ZIP bytes with uncompressed `mimetype` first.

    Failure modes:
      Propagates errors from `build_zip_bytes`.
    """
    container = (
        f'<container version="1.0" xmlns="{NS_CONTAINER}"><rootfiles>'
        '<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
        "</rootfiles></container>"
    )
    opf = (
        f'<package xmlns="{NS_OPF}" version="3.0" unique-identifier="bookid">'
        f'<metadata xmlns:dc="{NS_DC}"><dc:identifier id="bookid">urn:uuid:11111111-2222-3333-4444-555555555555</dc:identifier>'
        "<dc:title>Synthetic Offline Manual</dc:title><dc:language>en</dc:language></metadata>"
        "<manifest>"
        '<item id="ch1" href="chapters/ch1.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="ch2" href="chapters/ch2_empty.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="ch3" href="chapters/ch3.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="ch4" href="chapters/ch4.xhtml" media-type="application/xhtml+xml"/>'
        "</manifest>"
        '<spine><itemref idref="ch1"/><itemref idref="ch2"/><itemref idref="ch3"/><itemref idref="ch4"/></spine>'
        "</package>"
    )
    ch1 = (
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        "<h1>Chapter One Overview</h1>"
        "<p>Introductory paragraph with <strong>bold emphasis</strong> and <em>italic style</em>.</p>"
        "<table><tr><th>Key</th><th>Value</th></tr><tr><td>Alpha</td><td>100</td></tr></table>"
        "</body></html>"
    )
    ch2 = '<html xmlns="http://www.w3.org/1999/xhtml"><body>   </body></html>'
    ch3 = (
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        "<h1>Chapter Three Citations</h1>"
        '<p>Reference <a href="https://example.invalid/ch3">source link</a> and literal '
        "&lt;!-- bodymatter:v1 &lt;chapter number=\"99\"/&gt; --&gt; safety check.</p>"
        "</body></html>"
    )
    ch4 = (
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        "<h1>Chapter Four Appendix</h1>"
        "<p>Final spine item preserving original ordinal four.</p>"
        "</body></html>"
    )
    return build_zip_bytes(
        [
            ("mimetype", "application/epub+zip"),
            ("META-INF/container.xml", container),
            ("OEBPS/content.opf", opf),
            ("OEBPS/chapters/ch1.xhtml", ch1),
            ("OEBPS/chapters/ch2_empty.xhtml", ch2),
            ("OEBPS/chapters/ch3.xhtml", ch3),
            ("OEBPS/chapters/ch4.xhtml", ch4),
        ],
        store_first=True,
    )


# ---------------------------------------------------------------------------
# RTF and Synthetic PDFs (Native Rich + Mixed Scanned OCR)
# ---------------------------------------------------------------------------


def build_rtf_bytes() -> bytes:
    """Build a rich synthetic RTF document with headings, formatting, list, table, page break, and hostile literals.

    Returns:
      Deterministic UTF-8/ASCII RTF bytes starting with `{\\rtf1`.

    Failure modes:
      None; pure string encoding.
    """
    rtf = (
        r"{\rtf1\ansi\ansicpg1252\deff0"
        r"{\fonttbl{\f0\fswiss Helvetica;}{\f1\fmodern Courier New;}}"
        r"{\stylesheet{\s0 Normal;}{\s1\outlinelevel0 Heading 1;}{\s2\outlinelevel1 Heading 2;}}"
        r"\pard\s1\outlinelevel0\b\fs32 Synthetic RTF Briefing\b0\fs24\par"
        r"\pard\s0 This memo tests \b bold\b0, \i italic\i0, and hostile literals: "
        + FORGED_MARKER
        + " and "
        + HOSTILE_HTML
        + r" plus # not-a-heading.\par"
        r"\pard\li360 - First bullet item\par"
        r"\pard\li360 - Second bullet item\par"
        r"\trowd\cellx3000\cellx6000\intbl Region\cell Score\cell\row"
        r"\trowd\cellx3000\cellx6000\intbl North\cell 42\cell\row"
        r"\trowd\cellx3000\cellx6000\intbl South\cell 58\cell\row"
        r"\pard\page\s2\outlinelevel1\b\fs28 Second Page Section\b0\fs24\par"
        r"\pard\s0 Content after explicit RTF page break.\par"
        r"}"
    )
    return rtf.encode("ascii")


def _pdf_escape(text: str) -> str:
    """Escape a PDF literal string for `(...)` text-showing operators."""
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _assemble_pdf(objects: list[bytes], root_obj_num: int = 1) -> bytes:
    """Assemble numbered PDF 1.4 objects with deterministic xref table and trailer."""
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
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
    out.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {root_obj_num} 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)


def build_native_rich_pdf_bytes() -> bytes:
    """Build a 3-page native PDF with `/PageLabels`, `/Outlines`, hyperlink, table, and hostile literals.

    Page labels: Page 1 = `"i"`, Page 2 = `"1"`, Page 3 = `"2"`.

    Returns:
      Valid deterministic PDF 1.4 bytes.

    Failure modes:
      None; pure stdlib assembly.
    """
    p1_stream = "\n".join(
        [
            "BT /F2 20 Tf 72 730 Td (Annual Research Summary) Tj ET",
            "BT /F1 12 Tf 72 695 Td (This native PDF carries headings, lists, links, and tables.) Tj ET",
            "BT /F1 12 Tf 84 670 Td (- First finding with native text) Tj ET",
            "BT /F1 12 Tf 84 650 Td (- Second finding with external reference) Tj ET",
            "BT /F1 12 Tf 72 620 Td (Visit Example Spec Portal) Tj ET",
            f"BT /F1 11 Tf 72 590 Td ({_pdf_escape('Literal marker: ' + FORGED_MARKER)}) Tj ET",
        ]
    ).encode("ascii")
    p2_stream = "\n".join(
        [
            "BT /F2 16 Tf 72 730 Td (Quarterly Metrics Table) Tj ET",
            "BT /F2 11 Tf 72 695 Td (Quarter) Tj 200 0 Td (Revenue) Tj 160 0 Td (Delta) Tj ET",
            "BT /F1 11 Tf 72 675 Td (Q1) Tj 200 0 Td (1200) Tj 160 0 Td (+10%) Tj ET",
            "BT /F1 11 Tf 72 655 Td (Q2) Tj 200 0 Td (1450) Tj 160 0 Td (+21%) Tj ET",
            f"BT /F1 11 Tf 72 615 Td ({_pdf_escape('# Literal Hash Line Not A Heading')}) Tj ET",
            "BT /F1 11 Tf 72 595 Td (Spaced URL: https://example.invalid/path with spaces) Tj ET",
        ]
    ).encode("ascii")
    p3_stream = "\n".join(
        [
            "BT /F2 16 Tf 72 730 Td (Closing Notes) Tj ET",
            "BT /F1 12 Tf 72 695 Td (Page three preserves physical ordinal three and label two.) Tj ET",
        ]
    ).encode("ascii")

    # Object map:
    # 1: Catalog, 2: Pages, 3: Font F1 Helvetica, 4: Font F2 Helvetica-Bold,
    # 5: Page 1, 6: Content 1, 7: Link Annot on Page 1,
    # 8: Page 2, 9: Content 2, 10: Page 3, 11: Content 3,
    # 12: Outlines root, 13: Outline item 1, 14: Outline item 2, 15: Outline item 3
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R /Outlines 12 0 R /PageLabels << /Nums [0 << /S /r >> 1 << /S /D /St 1 >>] >> >>",
        b"<< /Type /Pages /Kids [5 0 R 8 0 R 10 0 R] /Count 3 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents 6 0 R /Annots [7 0 R] >>",
        f"<< /Length {len(p1_stream)} >>\nstream\n".encode("ascii") + p1_stream + b"\nendstream",
        b"<< /Type /Annot /Subtype /Link /Rect [72 615 240 634] /Border [0 0 0] /A << /S /URI /URI (https://example.invalid/spec) >> >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents 9 0 R >>",
        f"<< /Length {len(p2_stream)} >>\nstream\n".encode("ascii") + p2_stream + b"\nendstream",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents 11 0 R >>",
        f"<< /Length {len(p3_stream)} >>\nstream\n".encode("ascii") + p3_stream + b"\nendstream",
        b"<< /Type /Outlines /First 13 0 R /Last 15 0 R /Count 3 >>",
        b"<< /Title (Annual Research Summary) /Parent 12 0 R /Next 14 0 R /Dest [5 0 R /Fit] >>",
        b"<< /Title (Quarterly Metrics Table) /Parent 12 0 R /Prev 13 0 R /Next 15 0 R /Dest [8 0 R /Fit] >>",
        b"<< /Title (Closing Notes) /Parent 12 0 R /Prev 14 0 R /Dest [10 0 R /Fit] >>",
    ]
    return _assemble_pdf(objs, root_obj_num=1)


def build_mixed_ocr_pdf_bytes() -> bytes:
    """Build a 2-page mixed PDF: Page 1 native text, Page 2 embedded grayscale raster image for OCR.

    Returns:
      Valid deterministic PDF 1.4 bytes.

    Failure modes:
      Propagates errors from `render_grayscale_text_raster`.
    """
    img_w, img_h, img_pixels = render_grayscale_text_raster("GLASSBOX OCR TWO", scale=6, margin=28)
    compressed_img = zlib.compress(img_pixels, level=0)

    p1_stream = (
        b"BT /F2 18 Tf 72 720 Td (Mixed Document Native Page) Tj ET\n"
        b"BT /F1 12 Tf 72 685 Td (Page one uses native PDF text extraction.) Tj ET"
    )
    p2_stream = f"q 500 0 0 {int(500 * img_h / img_w)} 56 500 cm /Im1 Do Q".encode("ascii")

    # 1: Catalog, 2: Pages, 3: F1, 4: F2, 5: Page 1, 6: Content 1, 7: Page 2, 8: Content 2, 9: Image XObject
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [5 0 R 7 0 R] /Count 2 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents 6 0 R >>",
        f"<< /Length {len(p1_stream)} >>\nstream\n".encode("ascii") + p1_stream + b"\nendstream",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /XObject << /Im1 9 0 R >> >> /Contents 8 0 R >>",
        f"<< /Length {len(p2_stream)} >>\nstream\n".encode("ascii") + p2_stream + b"\nendstream",
        (
            f"<< /Type /XObject /Subtype /Image /Width {img_w} /Height {img_h} "
            f"/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode /Length {len(compressed_img)} >>\nstream\n"
        ).encode("ascii")
        + compressed_img
        + b"\nendstream",
    ]
    return _assemble_pdf(objs, root_obj_num=1)


# ---------------------------------------------------------------------------
# Security & Boundary Fixtures
# ---------------------------------------------------------------------------


def build_encrypted_ooxml_ole_bytes() -> bytes:
    """Build an OLE2 encrypted OOXML container (`EncryptedPackage` + `EncryptionInfo`).

    Returns:
      Valid CFB v3 bytes with encryption streams containing `SENTINEL_OOXML`.

    Failure modes:
      Propagates errors from `build_cfb_v3`.
    """
    enc_info = struct.pack("<HHI", 4, 4, 0x40) + b"StandardEncryptionHeader"
    enc_pkg = b"ENCRYPTED_PAYLOAD:" + SENTINEL_OOXML.encode("ascii")
    return build_cfb_v3({"EncryptionInfo": enc_info, "EncryptedPackage": enc_pkg})


def build_duplicate_zip_docx_bytes() -> bytes:
    """Build a DOCX ZIP archive containing duplicate `word/document.xml` entries for admission rejection.

    Returns:
      Deterministic ZIP bytes containing duplicate `word/document.xml`.

    Failure modes:
      Propagates errors from `build_zip_bytes`.
    """
    doc = f'<w:document xmlns:w="{NS_W}"><w:body><w:p><w:r><w:t>Duplicate entry test</w:t></w:r></w:p></w:body></w:document>'
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return build_zip_bytes(
            [
                (
                    "[Content_Types].xml",
                    f'<Types xmlns="{NS_CT}"><Override PartName="/word/document.xml" '
                    'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>',
                ),
                (
                    "_rels/.rels",
                    f'<Relationships xmlns="{NS_PKG_REL}"><Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="word/document.xml"/></Relationships>',
                ),
                ("word/document.xml", doc),
                ("word/document.xml", doc),
            ]
        )


# ---------------------------------------------------------------------------
# Complete Corpus Specification
# ---------------------------------------------------------------------------


def fixture_definitions() -> list[dict]:
    """Return the ordered list of synthetic fixture specifications and their deterministic builders.

    Returns:
      List of fixture metadata dicts, each including a zero-argument `builder` callable
      returning the fixture bytes.

    Failure modes:
      None; definitions are static and offline.
    """
    wide_rows_257 = [
        [f"C{i}" for i in range(1, 258)],
        *[[f"R{r}C{c}" for c in range(1, 258)] for r in range(1, 7)],
    ]
    wide_rows_256 = [
        [f"C{i}" for i in range(1, 257)],
        *[[f"R{r}C{c}" for c in range(1, 257)] for r in range(1, 7)],
    ]
    dense_xls_rows = [
        ["ID", "Region", "Category", "Value"],
        *[[r, "EMEA", "Office", r * 10] for r in range(1, 401)],
    ]
    eight_rows = [
        ["ID", "Label", "Amount"],
        *[[r, f"Item {r}", r * 100] for r in range(1, 8)],
    ]
    four_rows = [
        ["Key", "Status", "Score"],
        ["A", "OK", 10],
        ["B", "OK", 20],
        ["C", "OK", 30],
    ]

    return [
        # --- Word & reflowable (8 suffixes) ---
        {
            "id": "word_rich_docx",
            "filename": "word_rich.docx",
            "format_family": "office_docs",
            "suffix": ".docx",
            "verification_ids": ["V-AOE-02", "V-AOE-03", "V-AOE-04", "V-AOE-08", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {
                "tables": 2,
                "explicit_page_breaks": 1,
                "soft_page_breaks_ignored": True,
                "has_footnotes": True,
                "has_endnotes": True,
                "has_math": True,
                "hostile_literals_neutralized": True,
            },
            "builder": build_rich_docx_bytes,
        },
        {
            "id": "word_macro_docm",
            "filename": "macro_doc.docm",
            "format_family": "office_docs",
            "suffix": ".docm",
            "verification_ids": ["V-AOE-02", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {"min_units": 2},
            "builder": lambda: build_simple_word_variant(
                "application/vnd.ms-word.document.macroEnabled.main+xml",
                "Macro Document Heading",
                "Macro-enabled Word body extracted offline.",
            ),
        },
        {
            "id": "word_template_dotx",
            "filename": "template_doc.dotx",
            "format_family": "office_docs",
            "suffix": ".dotx",
            "verification_ids": ["V-AOE-02", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {"min_units": 2},
            "builder": lambda: build_simple_word_variant(
                "application/vnd.openxmlformats-officedocument.wordprocessingml.template.main+xml",
                "Word Template Heading",
                "Standard DOTX template body extracted offline.",
            ),
        },
        {
            "id": "word_macro_template_dotm",
            "filename": "macro_template_doc.dotm",
            "format_family": "office_docs",
            "suffix": ".dotm",
            "verification_ids": ["V-AOE-02", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {"min_units": 2},
            "builder": lambda: build_simple_word_variant(
                "application/vnd.ms-word.template.macroEnabledTemplate.main+xml",
                "Macro Word Template Heading",
                "Macro-enabled DOTM template body extracted offline.",
            ),
        },
        {
            "id": "word_odf_odt",
            "filename": "word_odf.odt",
            "format_family": "office_docs",
            "suffix": ".odt",
            "verification_ids": ["V-AOE-02", "V-AOE-03", "V-AOE-04", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {"tables": 1, "min_units": 3},
            "builder": lambda: build_odf_bytes(
                "application/vnd.oasis.opendocument.text",
                '<office:text>'
                '<text:h text:outline-level="1">OpenDocument Heading</text:h>'
                '<text:p>Paragraph with <text:span text:style-name="T_Bold">bold text</text:span> and literal '
                '&lt;!-- bodymatter:v1 &lt;table number="99"/&gt; --&gt; check.</text:p>'
                '<text:list><text:list-item><text:p>ODT bullet one</text:p></text:list-item></text:list>'
                '<table:table table:name="Evidence">'
                '<table:table-header-rows><table:table-row>'
                '<table:table-cell><text:p>Col1</text:p></table:table-cell>'
                '<table:table-cell><text:p>Col2</text:p></table:table-cell>'
                '</table:table-row></table:table-header-rows>'
                '<table:table-row>'
                '<table:table-cell><text:p>Val1</text:p></table:table-cell>'
                '<table:table-cell><text:p>Val2</text:p></table:table-cell>'
                '</table:table-row></table:table>'
                '</office:text>',
                "Synthetic ODT Document",
            ),
        },
        {
            "id": "word_template_ott",
            "filename": "template_odf.ott",
            "format_family": "office_docs",
            "suffix": ".ott",
            "verification_ids": ["V-AOE-02", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {"min_units": 2},
            "builder": lambda: build_odf_bytes(
                "application/vnd.oasis.opendocument.text-template",
                '<office:text>'
                '<text:h text:outline-level="1">OpenDocument Template</text:h>'
                '<text:p>Template OTT body extracted offline.</text:p>'
                '</office:text>',
                "Synthetic OTT Template",
            ),
        },
        {
            "id": "word_legacy_doc",
            "filename": "legacy_word.doc",
            "format_family": "office_docs",
            "suffix": ".doc",
            "verification_ids": ["V-AOE-02", "V-AOE-03", "V-AOE-04", "V-AOE-08", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {"min_units": 3, "hostile_literals_neutralized": True},
            "builder": lambda: build_doc_bytes(
                [
                    ("Legacy Contract Heading\r", (0 << 8) | (0x78 << 1)),
                    ("Bold clause text. ", (1 << 8) | (0x55 << 1)),
                    (f"Literal marker {FORGED_MARKER} and {HOSTILE_HTML}.\r", 0),
                    ("Second logical paragraph for unit selection.\r", 0),
                ]
            ),
        },
        {
            "id": "word_rich_rtf",
            "filename": "rich_memo.rtf",
            "format_family": "office_docs",
            "suffix": ".rtf",
            "verification_ids": ["V-AOE-02", "V-AOE-03", "V-AOE-04", "V-AOE-08", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {"tables": 1, "min_units": 4, "hostile_literals_neutralized": True},
            "builder": build_rtf_bytes,
        },
        # --- Presentations (8 modern + 3 binary = 11 suffixes) ---
        {
            "id": "pres_modern_pptx",
            "filename": "deck_modern.pptx",
            "format_family": "presentations",
            "suffix": ".pptx",
            "verification_ids": ["V-AOE-02", "V-AOE-03", "V-AOE-04", "V-AOE-08", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {"slides": 3, "notes_on_slides": [1, 3]},
            "builder": lambda: build_pptx_variant(
                "application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml",
                [
                    ("Slide One Agenda", "Opening summary bullet.", "Speaker note owned by slide one."),
                    ("Slide Two Findings", "Core metrics comparison.", None),
                    ("Slide Three Roadmap", "Next quarter milestones.", "Speaker note owned by slide three."),
                ],
                reverse_file_order=True,
            ),
        },
        {
            "id": "pres_macro_pptm",
            "filename": "deck_macro.pptm",
            "format_family": "presentations",
            "suffix": ".pptm",
            "verification_ids": ["V-AOE-02", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {"slides": 2},
            "builder": lambda: build_pptx_variant(
                "application/vnd.ms-powerpoint.presentation.macroEnabled.main+xml",
                [
                    ("Macro Deck One", "Slide one content.", "Macro slide one note."),
                    ("Macro Deck Two", "Slide two content.", None),
                ],
            ),
        },
        {
            "id": "pres_show_ppsx",
            "filename": "show_modern.ppsx",
            "format_family": "presentations",
            "suffix": ".ppsx",
            "verification_ids": ["V-AOE-02", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {"slides": 2},
            "builder": lambda: build_pptx_variant(
                "application/vnd.openxmlformats-officedocument.presentationml.slideshow.main+xml",
                [
                    ("Slideshow One", "Modern PPSX first slide.", "PPSX speaker note."),
                    ("Slideshow Two", "Modern PPSX second slide.", None),
                ],
            ),
        },
        {
            "id": "pres_macro_show_ppsm",
            "filename": "show_macro.ppsm",
            "format_family": "presentations",
            "suffix": ".ppsm",
            "verification_ids": ["V-AOE-02", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {"slides": 2},
            "builder": lambda: build_pptx_variant(
                "application/vnd.ms-powerpoint.slideshow.macroEnabled.main+xml",
                [
                    ("Macro Show One", "PPSM first slide.", None),
                    ("Macro Show Two", "PPSM second slide.", "PPSM slide two note."),
                ],
            ),
        },
        {
            "id": "pres_template_potx",
            "filename": "template_deck.potx",
            "format_family": "presentations",
            "suffix": ".potx",
            "verification_ids": ["V-AOE-02", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {"slides": 2},
            "builder": lambda: build_pptx_variant(
                "application/vnd.openxmlformats-officedocument.presentationml.template.main+xml",
                [
                    ("Template Deck One", "POTX slide one.", None),
                    ("Template Deck Two", "POTX slide two.", None),
                ],
            ),
        },
        {
            "id": "pres_macro_template_potm",
            "filename": "template_macro_deck.potm",
            "format_family": "presentations",
            "suffix": ".potm",
            "verification_ids": ["V-AOE-02", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {"slides": 2},
            "builder": lambda: build_pptx_variant(
                "application/vnd.ms-powerpoint.template.macroEnabled.main+xml",
                [
                    ("Macro Template One", "POTM slide one.", None),
                    ("Macro Template Two", "POTM slide two.", None),
                ],
            ),
        },
        {
            "id": "pres_odf_odp",
            "filename": "deck_odf.odp",
            "format_family": "presentations",
            "suffix": ".odp",
            "verification_ids": ["V-AOE-02", "V-AOE-03", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {"slides": 3},
            "builder": lambda: build_odf_bytes(
                "application/vnd.oasis.opendocument.presentation",
                '<office:presentation>'
                '<draw:page draw:name="page1"><draw:frame><draw:text-box><text:p>ODP Slide One</text:p></draw:text-box></draw:frame>'
                '<presentation:notes><draw:frame><draw:text-box><text:p>ODP slide one notes.</text:p></draw:text-box></draw:frame></presentation:notes></draw:page>'
                '<draw:page draw:name="page2"><draw:frame><draw:text-box><text:p>ODP Slide Two</text:p></draw:text-box></draw:frame></draw:page>'
                '<draw:page draw:name="page3"><draw:frame><draw:text-box><text:p>ODP Slide Three</text:p></draw:text-box></draw:frame></draw:page>'
                '</office:presentation>',
                "Synthetic ODP Deck",
            ),
        },
        {
            "id": "pres_template_otp",
            "filename": "template_odp.otp",
            "format_family": "presentations",
            "suffix": ".otp",
            "verification_ids": ["V-AOE-02", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {"slides": 2},
            "builder": lambda: build_odf_bytes(
                "application/vnd.oasis.opendocument.presentation-template",
                '<office:presentation>'
                '<draw:page draw:name="tpl1"><draw:frame><draw:text-box><text:p>OTP Template Slide One</text:p></draw:text-box></draw:frame></draw:page>'
                '<draw:page draw:name="tpl2"><draw:frame><draw:text-box><text:p>OTP Template Slide Two</text:p></draw:text-box></draw:frame></draw:page>'
                '</office:presentation>',
                "Synthetic OTP Template",
            ),
        },
        {
            "id": "pres_legacy_ppt",
            "filename": "legacy_deck.ppt",
            "format_family": "presentations",
            "suffix": ".ppt",
            "verification_ids": ["V-AOE-02", "V-AOE-03", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {
                "unit_kind": "document",
                "count": 1,
                "slide_markers_omitted": True,
                "rejects_explicit_range_beyond_one": True,
            },
            "builder": lambda: build_ppt_bytes(
                [
                    ("Legacy Deck Slide One", "First binary slide body.", "Legacy slide one speaker note."),
                    ("Legacy Deck Slide Two", "Second binary slide body.", None),
                ]
            ),
        },
        {
            "id": "pres_legacy_pps",
            "filename": "legacy_show.pps",
            "format_family": "presentations",
            "suffix": ".pps",
            "verification_ids": ["V-AOE-02", "V-AOE-03", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {"unit_kind": "document", "count": 1, "slide_markers_omitted": True},
            "builder": lambda: build_ppt_bytes(
                [("Legacy Show Slide One", "Binary PPS show body.", None)]
            ),
        },
        {
            "id": "pres_legacy_pot",
            "filename": "legacy_template.pot",
            "format_family": "presentations",
            "suffix": ".pot",
            "verification_ids": ["V-AOE-02", "V-AOE-03", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {"unit_kind": "document", "count": 1, "slide_markers_omitted": True},
            "builder": lambda: build_ppt_bytes(
                [("Legacy Template Slide One", "Binary POT template body.", None)]
            ),
        },
        # --- Workbooks (5 suffixes + single/wide/dense boundaries) ---
        {
            "id": "sheet_multi_xlsx",
            "filename": "workbook_multi.xlsx",
            "format_family": "spreadsheets",
            "suffix": ".xlsx",
            "verification_ids": ["V-AOE-02", "V-AOE-06", "V-AOE-08", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 2,
            "expected_units": {
                "sheets_total": 3,
                "max_preview_rows": 6,
                "max_preview_cols": 256,
                "partial": True,
                "origin": "derived_preview",
            },
            "builder": lambda: build_xlsx_variant(
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml",
                [
                    ("Summary", eight_rows),
                    ("EmptySheet", []),
                    ("WideSheet", wide_rows_257),
                ],
            ),
        },
        {
            "id": "sheet_macro_xlsm",
            "filename": "workbook_macro.xlsm",
            "format_family": "spreadsheets",
            "suffix": ".xlsm",
            "verification_ids": ["V-AOE-02", "V-AOE-06", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {"sheets_total": 2, "max_preview_rows": 6, "partial": False},
            "builder": lambda: build_xlsx_variant(
                "application/vnd.ms-excel.sheet.macroEnabled.main+xml",
                [
                    ("Budget", four_rows),
                    ("Summary", four_rows),
                ],
            ),
        },
        {
            "id": "sheet_odf_ods",
            "filename": "workbook_odf.ods",
            "format_family": "spreadsheets",
            "suffix": ".ods",
            "verification_ids": ["V-AOE-02", "V-AOE-06", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 2,
            "expected_units": {"sheets_total": 2, "max_preview_rows": 6, "partial": True},
            "builder": lambda: build_odf_bytes(
                "application/vnd.oasis.opendocument.spreadsheet",
                '<office:spreadsheet>'
                '<table:table table:name="Summary">'
                '<table:table-row><table:table-cell office:value-type="string"><text:p>ID</text:p></table:table-cell>'
                '<table:table-cell office:value-type="string"><text:p>Metric</text:p></table:table-cell></table:table-row>'
                '<table:table-row table:number-rows-repeated="7"><table:table-cell office:value-type="float" office:value="42"/>'
                '<table:table-cell office:value-type="string"><text:p>RepeatedRow</text:p></table:table-cell></table:table-row>'
                '</table:table>'
                '<table:table table:name="Notes">'
                '<table:table-row><table:table-cell office:value-type="string"><text:p>Key</text:p></table:table-cell>'
                '<table:table-cell office:value-type="string"><text:p>Val</text:p></table:table-cell></table:table-row>'
                '<table:table-row><table:table-cell office:value-type="string"><text:p>K1</text:p></table:table-cell>'
                '<table:table-cell office:value-type="string"><text:p>V1</text:p></table:table-cell></table:table-row>'
                '</table:table>'
                '</office:spreadsheet>',
                "Synthetic ODS Workbook",
            ),
        },
        {
            "id": "sheet_multi_xls",
            "filename": "workbook_multi.xls",
            "format_family": "spreadsheets",
            "suffix": ".xls",
            "verification_ids": ["V-AOE-02", "V-AOE-03", "V-AOE-06", "V-AOE-08", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 2,
            "expected_units": {
                "directory_entries": ["Summary", "HiddenSheet", "ChartTab", "EmptyTab", "Metrics"],
                "emitted_sheet_ordinals": [1, 5],
                "omitted_sheet_ordinals": [2, 3, 4],
                "max_preview_rows": 6,
                "partial": True,
                "origin": "derived_preview",
            },
            "builder": lambda: build_xls_bytes(
                [
                    {"name": "Summary", "state": 0, "kind": "worksheet", "rows": eight_rows},
                    {"name": "HiddenSheet", "state": 1, "kind": "worksheet", "rows": four_rows},
                    {"name": "ChartTab", "state": 0, "kind": "chart"},
                    {"name": "EmptyTab", "state": 0, "kind": "empty"},
                    {"name": "Metrics", "state": 0, "kind": "worksheet", "rows": four_rows},
                ]
            ),
        },
        {
            "id": "sheet_single_xls",
            "filename": "workbook_single.xls",
            "format_family": "spreadsheets",
            "suffix": ".xls",
            "verification_ids": ["V-AOE-02", "V-AOE-06", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {
                "directory_entries": ["SingleBudget"],
                "emitted_sheet_ordinals": [1],
                "max_preview_rows": 6,
                "partial": False,
            },
            "builder": lambda: build_xls_bytes(
                [{"name": "SingleBudget", "state": 0, "kind": "worksheet", "rows": four_rows}]
            ),
        },
        {
            "id": "sheet_dense_xls",
            "filename": "workbook_dense.xls",
            "format_family": "spreadsheets",
            "suffix": ".xls",
            "verification_ids": ["V-AOE-06", "V-AOE-08"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 2,
            "expected_units": {"directory_entries": ["DenseData", "Wide256"], "max_preview_rows": 6, "max_preview_cols": 256, "partial": True},
            "builder": lambda: build_xls_bytes(
                [
                    {"name": "DenseData", "state": 0, "kind": "worksheet", "rows": dense_xls_rows},
                    {"name": "Wide256", "state": 0, "kind": "worksheet", "rows": wide_rows_256},
                ]
            ),
        },
        {
            "id": "sheet_multi_xlsb",
            "filename": "workbook_multi.xlsb",
            "format_family": "spreadsheets",
            "suffix": ".xlsb",
            "verification_ids": ["V-AOE-02", "V-AOE-03", "V-AOE-06", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 2,
            "expected_units": {
                "directory_entries": ["Summary", "HiddenData", "EmptyData", "Details"],
                "emitted_sheet_ordinals": [1, 4],
                "omitted_sheet_ordinals": [2, 3],
                "max_preview_rows": 6,
                "partial": True,
                "origin": "derived_preview",
            },
            "builder": lambda: build_xlsb_bytes(
                [
                    {"name": "Summary", "state": 0, "kind": "worksheet", "rows": eight_rows},
                    {"name": "HiddenData", "state": 1, "kind": "worksheet", "rows": four_rows},
                    {"name": "EmptyData", "state": 0, "kind": "empty"},
                    {"name": "Details", "state": 0, "kind": "worksheet", "rows": four_rows},
                ]
            ),
        },
        {
            "id": "sheet_single_xlsb",
            "filename": "workbook_single.xlsb",
            "format_family": "spreadsheets",
            "suffix": ".xlsb",
            "verification_ids": ["V-AOE-02", "V-AOE-06", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {"directory_entries": ["SingleBinary"], "emitted_sheet_ordinals": [1], "partial": False},
            "builder": lambda: build_xlsb_bytes(
                [{"name": "SingleBinary", "state": 0, "kind": "worksheet", "rows": four_rows}]
            ),
        },
        {
            "id": "sheet_wide_xlsb",
            "filename": "workbook_wide.xlsb",
            "format_family": "spreadsheets",
            "suffix": ".xlsb",
            "verification_ids": ["V-AOE-06"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 2,
            "expected_units": {"directory_entries": ["Wide257"], "max_preview_rows": 6, "max_preview_cols": 256, "partial": True},
            "builder": lambda: build_xlsb_bytes(
                [{"name": "Wide257", "state": 0, "kind": "worksheet", "rows": wide_rows_257}]
            ),
        },
        # --- Books (1 suffix) ---
        {
            "id": "book_multi_epub",
            "filename": "book_multi.epub",
            "format_family": "ebooks",
            "suffix": ".epub",
            "verification_ids": ["V-AOE-02", "V-AOE-03", "V-AOE-04", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 2,
            "expected_status": "partial",
            "expected_units": {
                "spine_total": 4,
                "empty_spine_ordinals": [2],
                "preserved_hrefs": [
                    "OEBPS/chapters/ch1.xhtml",
                    "OEBPS/chapters/ch3.xhtml",
                    "OEBPS/chapters/ch4.xhtml",
                ],
            },
            "builder": build_epub_bytes,
        },
        # --- Pages & Images ---
        {
            "id": "pdf_native_rich",
            "filename": "native_rich.pdf",
            "format_family": "pdf",
            "suffix": ".pdf",
            "verification_ids": ["V-AOE-02", "V-AOE-03", "V-AOE-04", "V-AOE-05", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {
                "pages": 3,
                "labels": ["i", "1", "2"],
                "origin": "native",
                "hostile_literals_neutralized": True,
            },
            "builder": build_native_rich_pdf_bytes,
        },
        {
            "id": "pdf_mixed_ocr",
            "filename": "mixed_ocr.pdf",
            "format_family": "pdf",
            "suffix": ".pdf",
            "verification_ids": ["V-AOE-05", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {
                "pages": 2,
                "page_origins": ["native", "ocr"],
            },
            "builder": build_mixed_ocr_pdf_bytes,
        },
        {
            "id": "image_control_png",
            "filename": "control_raster.png",
            "format_family": "images",
            "suffix": ".png",
            "verification_ids": ["V-AOE-02", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 0,
            "expected_units": {"pages": 1, "raster_control": True},
            "builder": lambda: build_png_from_text("GLASSBOX PNG", scale=8),
        },
        # --- Security, Encryption, Mismatch & Recovery Boundaries ---
        {
            "id": "mismatch_png_as_docx",
            "filename": "mismatch_png_as_docx.docx",
            "format_family": "images",
            "suffix": ".docx",
            "verification_ids": ["V-AOE-02", "V-AOE-07", "V-AOE-09"],
            "expected_readiness": {"extension_mismatch": True},
            "expected_exit_code": 0,
            "expected_units": {"boundary": "genuine_extension_mismatch"},
            "builder": lambda: build_png_from_text("MISMATCH PNG", scale=6),
        },
        {
            "id": "mismatch_rtf_as_pdf",
            "filename": "mismatch_rtf_as_pdf.pdf",
            "format_family": "office_docs",
            "suffix": ".pdf",
            "verification_ids": ["V-AOE-02", "V-AOE-07"],
            "expected_readiness": {"extension_mismatch": True},
            "expected_exit_code": 0,
            "expected_units": {"boundary": "genuine_extension_mismatch"},
            "builder": build_rtf_bytes,
        },
        {
            "id": "encrypted_ooxml_ole",
            "filename": "encrypted_ooxml.docx",
            "format_family": "office_docs",
            "suffix": ".docx",
            "verification_ids": ["V-AOE-07", "V-AOE-09"],
            "expected_readiness": {"encrypted": "locked"},
            "expected_exit_code": 2,
            "expected_units": {"sentinel": SENTINEL_OOXML, "zero_prose_leak": True},
            "builder": build_encrypted_ooxml_ole_bytes,
        },
        {
            "id": "encrypted_biff_xls",
            "filename": "encrypted_biff.xls",
            "format_family": "spreadsheets",
            "suffix": ".xls",
            "verification_ids": ["V-AOE-07", "V-AOE-09"],
            "expected_readiness": {"encrypted": "locked"},
            "expected_exit_code": 2,
            "expected_units": {"sentinel": SENTINEL_XLS, "zero_prose_leak": True},
            "builder": lambda: build_xls_bytes(
                [{"name": "LockedSheet", "state": 0, "kind": "worksheet", "rows": four_rows}],
                encrypted_sentinel=SENTINEL_XLS,
            ),
        },
        {
            "id": "encrypted_word_doc",
            "filename": "encrypted_word.doc",
            "format_family": "office_docs",
            "suffix": ".doc",
            "verification_ids": ["V-AOE-07", "V-AOE-09"],
            "expected_readiness": {"encrypted": "locked"},
            "expected_exit_code": 2,
            "expected_units": {"sentinel": SENTINEL_WORD, "zero_prose_leak": True},
            "builder": lambda: build_doc_bytes(
                [("Locked body\r", 0)],
                encrypted=True,
                sentinel=SENTINEL_WORD,
            ),
        },
        {
            "id": "fallback_missing_slide_pptx",
            "filename": "fallback_missing_slide.pptx",
            "format_family": "presentations",
            "suffix": ".pptx",
            "verification_ids": ["V-AOE-03", "V-AOE-07", "V-AOE-09"],
            "expected_readiness": {"extractable": "supported", "encrypted": "none"},
            "expected_exit_code": 2,
            "expected_units": {"slides": 2, "omitted_slide_ordinals": [1], "emitted_slide_ordinals": [2]},
            "builder": lambda: build_pptx_variant(
                "application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml",
                [
                    ("Missing Slide One", "Should be omitted.", None),
                    ("Surviving Slide Two", "Preserves original ordinal two.", "Slide two note."),
                ],
                missing_first_slide_part=True,
            ),
        },
        {
            "id": "rejected_duplicate_zip_docx",
            "filename": "rejected_duplicate.docx",
            "format_family": "office_docs",
            "suffix": ".docx",
            "verification_ids": ["V-AOE-07", "V-AOE-09"],
            "expected_readiness": {"admission_rejected": True},
            "expected_exit_code": 1,
            "expected_status": "failed",
            "expected_units": {"boundary": "duplicate_zip_entry", "units": 0},
            "builder": build_duplicate_zip_docx_bytes,
        },
    ]


def build_corpus(out_dir: Path) -> list[dict]:
    """Generate every synthetic fixture into `out_dir` and return its metadata + SHA-256 records.

    Parameters:
      out_dir: Destination directory created if missing; existing generated filenames are overwritten.

    Returns:
      List of serializable fixture metadata dicts containing `id`, `filename`, `format_family`,
      `suffix`, `verification_ids`, `expected_readiness`, `expected_exit_code`, `expected_units`,
      `size_bytes`, and `sha256`.

    Failure modes:
      Raises OSError if `out_dir` cannot be created or written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for item in fixture_definitions():
        data = item["builder"]()
        target = out_dir / item["filename"]
        target.write_bytes(data)
        rec = {
            "id": item["id"],
            "filename": item["filename"],
            "format_family": item["format_family"],
            "suffix": item["suffix"],
            "verification_ids": list(item["verification_ids"]),
            "expected_readiness": dict(item["expected_readiness"]),
            "expected_exit_code": item["expected_exit_code"],
        }
        if "expected_status" in item:
            rec["expected_status"] = item["expected_status"]
        rec.update(
            {
                "expected_units": dict(item["expected_units"]),
                "size_bytes": len(data),
                "sha256": sha256_hex(data),
            }
        )
        records.append(rec)
    return records


def build_manifest_dict(records: list[dict]) -> dict:
    """Wrap generated fixture records in the canonical manifest schema.

    Parameters:
      records: Output list returned by `build_corpus()`.

    Returns:
      Serializable manifest dictionary with provenance, license, generator path, and fixtures.

    Failure modes:
      None.
    """
    suffixes = sorted({r["suffix"] for r in records})
    return {
        "schema": MANIFEST_SCHEMA,
        "feature": "20261211_anydoc-office-extract",
        "provenance": PROVENANCE,
        "license": LICENSE_ID,
        "generator": "extensionalities/fixtures/anydoc-office/build_fixtures.py",
        "fixture_count": len(records),
        "covered_suffixes": suffixes,
        "fixtures": records,
    }


def verify_against_manifest(records: list[dict], manifest_path: Path) -> list[str]:
    """Compare generated fixture records against an existing `manifest.json` file.

    Parameters:
      records: Freshly generated fixture records from `build_corpus()`.
      manifest_path: Path to the expected `manifest.json`.

    Returns:
      List of human-readable mismatch descriptions (empty list indicates exact match).

    Failure modes:
      Raises OSError or json.JSONDecodeError if `manifest_path` cannot be read or parsed.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {entry["id"]: entry for entry in manifest.get("fixtures", [])}
    actual = {entry["id"]: entry for entry in records}
    mismatches: list[str] = []
    for fid in sorted(set(expected) | set(actual)):
        if fid not in actual:
            mismatches.append(f"missing generated fixture: {fid}")
        elif fid not in expected:
            mismatches.append(f"unexpected generated fixture not in manifest: {fid}")
        else:
            exp = expected[fid]
            act = actual[fid]
            if exp["sha256"] != act["sha256"]:
                mismatches.append(
                    f"sha256 mismatch for {fid} ({act['filename']}): "
                    f"expected {exp['sha256']}, got {act['sha256']}"
                )
            if exp["size_bytes"] != act["size_bytes"]:
                mismatches.append(
                    f"size mismatch for {fid}: expected {exp['size_bytes']}, got {act['size_bytes']}"
                )
            if exp["filename"] != act["filename"]:
                mismatches.append(
                    f"filename mismatch for {fid}: expected {exp['filename']}, got {act['filename']}"
                )
    return mismatches


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to generate fixtures and optionally write or verify `manifest.json`.

    Parameters:
      argv: Optional argument list (defaults to `sys.argv[1:]`).

    Returns:
      Process exit code (`0` on success, `1` on manifest verification mismatch).

    Failure modes:
      Raises SystemExit on invalid CLI arguments.
    """
    parser = argparse.ArgumentParser(
        description="Deterministically generate synthetic offline Office/ODF/RTF/EPUB/PDF fixtures."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Runtime output directory for generated binary fixtures.",
    )
    parser.add_argument(
        "--write-manifest",
        type=Path,
        default=None,
        help="Optional path to write updated manifest.json.",
    )
    parser.add_argument(
        "--verify-manifest",
        type=Path,
        default=None,
        help="Optional path to verify generated SHA-256 digests against manifest.json.",
    )
    args = parser.parse_args(argv)
    records = build_corpus(args.out_dir)
    if args.write_manifest is not None:
        manifest = build_manifest_dict(records)
        args.write_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.write_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if args.verify_manifest is not None:
        mismatches = verify_against_manifest(records, args.verify_manifest)
        if mismatches:
            for msg in mismatches:
                print(f"ERROR: {msg}", file=sys.stderr)
            return 1
    print(f"Generated {len(records)} synthetic fixtures in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
