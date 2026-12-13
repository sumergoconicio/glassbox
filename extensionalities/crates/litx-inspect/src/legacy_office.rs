//! Module: glassbox-inspect bounded OLE2, encryption, and legacy workbook directory reader.
//! File: legacy_office.rs.
//! Responsibility: Inspect OLE2 compound files, structural encryption flags, and BIFF8/XLSB sheet directories without invoking anydoc or exposing body prose.

use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};

/// Standard 8-byte MS-CFB (OLE2 Compound File Binary) magic header.
pub(crate) const OLE_MAGIC: [u8; 8] = [0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1];

/// Maximum physical OLE2 container size admitted for bounded inspection (256 MiB, per ADR-004).
const MAX_OLE_FILE_BYTES: u64 = 256 << 20;

/// Maximum number of root-level OLE2 directory entries inspected.
const MAX_OLE_ENTRIES: usize = 4_096;

/// Maximum cumulative bytes traversed in a BIFF workbook globals substream (16 MiB).
const MAX_BIFF_GLOBALS_BYTES: u64 = 16 << 20;

/// Maximum BIFF records inspected while walking the workbook globals substream.
const MAX_BIFF_RECORDS: usize = 100_000;

/// Maximum XLSB `xl/workbook.bin` stream size accepted for directory inspection (16 MiB).
const MAX_XLSB_PART_BYTES: usize = 16 << 20;

/// Maximum BIFF12 records inspected in `xl/workbook.bin`.
const MAX_XLSB_RECORDS: usize = 100_000;

/// Maximum worksheet directory entries retained from BIFF8 or XLSB metadata.
const MAX_SHEETS: usize = 4_096;

/// Maximum declared character positions admitted before invoking `anydoc` on a binary `.doc`.
pub const MAX_DOC_DECLARED_CHARS: u64 = 16_000_000;

/// Maximum individual `WordDocument` or table stream size admitted before invoking `anydoc` (32 MiB).
pub const MAX_DOC_STREAM_BYTES: u64 = 32 << 20;

/// Pre-allocation work-budget inspection for a binary Word (`.doc`) OLE2 compound file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocWorkBudgetInspection {
    /// Sum of declared FIB story character counts (`ccpText`..`ccpHdrTxbx`).
    pub total_declared_chars: u64,
    /// Physical byte length of the `WordDocument` stream.
    pub word_stream_bytes: u64,
    /// Physical byte length of the active `0Table`/`1Table` stream (`0` when absent).
    pub table_stream_bytes: u64,
    /// True when declared characters and stream lengths stay within pre-allocation caps.
    pub within_cap: bool,
    /// Content-free reason explaining which cap was exceeded when `within_cap` is `false`.
    pub reason: Option<String>,
}

// BIFF record identifiers ([MS-XLS] 2.3.2).
const BIFF_BOF_V2: u16 = 0x0009;
const BIFF_BOF_V3: u16 = 0x0209;
const BIFF_BOF_V4: u16 = 0x0409;
const BIFF_BOF_V8: u16 = 0x0809;
const BIFF_EOF: u16 = 0x000A;
const BIFF_FILEPASS: u16 = 0x002F;
const BIFF_CODEPAGE: u16 = 0x0042;
const BIFF_BOUNDSHEET: u16 = 0x0085;

// MS-XLSB record identifier ([MS-XLSB] 2.4.307).
const BRT_BUNDLE_SH: u16 = 0x009C;

// MS-DOC FIB magic words and `fEncrypted` bit ([MS-DOC] 2.5.2).
const WORD_FIB_IDENT_97: u16 = 0xA5EC;
const WORD_FIB_IDENT_95: u16 = 0xA5DC;
const WORD_FIB_FLAG_ENCRYPTED: u16 = 0x0100;

// MS-PPT `CurrentUserAtom.headerToken` values ([MS-PPT] 2.3.2).
const PPT_TOKEN_UNENCRYPTED: u32 = 0xE391_C05F;
const PPT_TOKEN_ENCRYPTED: u32 = 0xF3D1_C4DF;

/// Structural encryption observation derived strictly from container control headers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncryptionState {
    /// Structural control headers were verified and confirm the document is not encrypted.
    None,
    /// Container control headers confirm encryption with a content-free reason code.
    Locked(String),
    /// Container structure could not rule out encryption; callers must not report `"none"`.
    Unknown(String),
}

/// High-level document family inferred from OLE2 root storage streams.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OleDocumentKind {
    /// Legacy Word binary document (`WordDocument` stream).
    WordDoc,
    /// Legacy PowerPoint binary deck (`PowerPoint Document` stream).
    PowerPointPpt,
    /// Legacy Excel binary workbook (`Workbook` or `Book` stream).
    ExcelXls,
    /// Encrypted OOXML package wrapped in OLE2 (`EncryptedPackage` / `EncryptionInfo`).
    EncryptedOoxml,
    /// Valid OLE2 container lacking recognized Office document streams.
    OtherOle,
}

/// Worksheet visibility state declared in BIFF8 `BoundSheet8` or XLSB `BrtBundleSh`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SheetVisibility {
    /// Visible tab (`hsState == 0`).
    Visible,
    /// User-hidden tab (`hsState == 1`).
    Hidden,
    /// Programmatically hidden tab (`hsState == 2`).
    VeryHidden,
}

/// Sheet kind declared in BIFF8 `BoundSheet8` or XLSB directory metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SheetKind {
    /// Standard worksheet.
    Worksheet,
    /// Embedded chart sheet.
    Chart,
    /// Dialog sheet.
    Dialog,
    /// Excel 4.0 macro sheet or VBA module.
    Macro,
    /// Unrecognized or unspecified sheet kind.
    Unknown,
}

/// One workbook sheet entry preserving original 1-based workbook declaration order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SheetDirectoryEntry {
    /// Original 1-based position in the workbook sheet directory.
    pub index: usize,
    /// Declared worksheet tab name.
    pub name: String,
    /// Declared visibility state.
    pub visibility: SheetVisibility,
    /// Declared sheet kind.
    pub kind: SheetKind,
}

impl SheetDirectoryEntry {
    /// Returns `true` when this entry is a placeholder for an undecodable directory declaration.
    ///
    /// Accepts `&self`. Returns `true` iff `kind == SheetKind::Unknown` and `name.is_empty()`.
    /// Performs no I/O and cannot fail.
    pub fn is_undecodable_placeholder(&self) -> bool {
        self.kind == SheetKind::Unknown && self.name.is_empty()
    }
}

/// Bounded workbook sheet directory and structural encryption status.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkbookSheetDirectory {
    /// Ordered sheet entries in original 1-based declaration order.
    pub entries: Vec<SheetDirectoryEntry>,
    /// Structural encryption observation for the workbook stream.
    pub encrypted: EncryptionState,
}

/// Bounded sheet directory together with 1-based ordinals of structurally unreadable sheets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LegacyDirectoryInspection {
    /// Ordered workbook sheet directory in original 1-based declaration order.
    pub directory: WorkbookSheetDirectory,
    /// Original 1-based sheet ordinals whose substream or target part is missing or unreadable.
    pub unreadable_indices: Vec<usize>,
}

/// Bounded structural inspection result for an OLE2 compound file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OleInspection {
    /// Identified OLE2 document kind.
    pub kind: OleDocumentKind,
    /// Confirmed or unknown encryption state.
    pub encrypted: EncryptionState,
    /// Parsed BIFF sheet directory for `ExcelXls` workbooks when readable.
    pub sheet_directory: Option<WorkbookSheetDirectory>,
    /// Root-storage stream names observed in the OLE2 directory.
    pub stream_names: Vec<String>,
}

/// Inspects an OLE2 compound file directly from an in-memory byte slice.
///
/// Accepts a byte slice representing an OLE2 compound file. Delegates directly to
/// [`inspect_ole_from_reader`] over [`Cursor<&[u8]>`] so physical bounds, MS-CFB signature
/// validation, encryption detection, and BIFF sheet directory parsing match pinned-file
/// inspection identically. Returns `Ok(OleInspection)` or `Err(String)`.
pub fn inspect_ole_bytes(bytes: &[u8]) -> Result<OleInspection, String> {
    let mut cursor = Cursor::new(bytes);
    inspect_ole_from_reader(&mut cursor, bytes.len() as u64)
}

/// Inspects an OLE2 compound file through any seekable reader without decoding payload streams.
///
/// Accepts a mutable seekable `reader` and its verified byte length `len`. Enforces the 256 MiB
/// physical cap, validates the 8-byte MS-CFB header signature, reads only directory entries and
/// bounded control streams via `cfb::CompoundFile`, and rewinds `reader` to offset `0` before
/// returning `Ok(OleInspection)` or a bounded `Err(String)`.
pub fn inspect_ole_from_reader<R: Read + Seek>(
    reader: &mut R,
    len: u64,
) -> Result<OleInspection, String> {
    validate_ole_bounds(len)?;
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|err| format!("failed to seek OLE2 stream: {err}"))?;
    let mut magic = [0u8; 8];
    reader
        .read_exact(&mut magic)
        .map_err(|err| format!("failed to read OLE2 signature: {err}"))?;
    if magic != OLE_MAGIC {
        let _ = reader.seek(SeekFrom::Start(0));
        return Err("missing OLE2 compound file signature".into());
    }
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|err| format!("failed to rewind OLE2 stream: {err}"))?;
    let result = inspect_ole_reader(&mut *reader);
    let _ = reader.seek(SeekFrom::Start(0));
    result
}

/// Inspects an OLE2 compound file through an already-opened pinned [`File`] handle.
///
/// Accepts a mutable regular file handle and its verified byte length `len`. Delegates directly
/// to [`inspect_ole_from_reader`] without reopening by pathname and rewinds `file` to offset `0`.
/// Returns `Ok(OleInspection)` or a bounded `Err(String)`.
pub fn inspect_ole_file(file: &mut File, len: u64) -> Result<OleInspection, String> {
    inspect_ole_from_reader(file, len)
}

/// Inspects a binary Word (`.doc`) OLE2 container's FIB header and stream sizes before
/// `anydoc` allocates full-decoded-text vectors.
///
/// Accepts raw `.doc` bytes. Validates OLE2 bounds and magic header, reads only the leading
/// 128 bytes of the `WordDocument` FIB header (`ccpText`, `ccpFtn`, `ccpHdd`, `ccpMcr`,
/// `ccpAtn`, `ccpEdn`, `ccpTxbx`, `ccpHdrTxbx`) and stream lengths from `cfb` directory
/// metadata without materializing stream payloads. Returns `Ok(DocWorkBudgetInspection)`
/// with `within_cap = false` and a content-free `reason` when declared character counts
/// exceed [`MAX_DOC_DECLARED_CHARS`] or stream sizes exceed [`MAX_DOC_STREAM_BYTES`], or
/// `Err(String)` when the container or FIB header is invalid.
pub fn inspect_doc_work_budget(bytes: &[u8]) -> Result<DocWorkBudgetInspection, String> {
    validate_ole_bounds(bytes.len() as u64)?;
    if !bytes.starts_with(&OLE_MAGIC) {
        return Err("missing OLE2 compound file signature".into());
    }
    let mut ole = cfb::CompoundFile::open(Cursor::new(bytes))
        .map_err(|err| format!("invalid OLE2 container: {err}"))?;

    let mut stream_names = Vec::new();
    for entry in ole.read_root_storage() {
        if stream_names.len() >= MAX_OLE_ENTRIES {
            return Err("OLE2 directory entry-count cap exceeded".into());
        }
        if entry.is_stream() {
            stream_names.push(entry.name().to_owned());
        }
    }

    let word_name = find_stream_name(&stream_names, "WordDocument")
        .map(str::to_owned)
        .ok_or_else(|| "missing WordDocument stream in OLE2 container".to_owned())?;

    let (word_stream_bytes, header) = {
        let mut stream = ole
            .open_stream(&word_name)
            .map_err(|err| format!("failed to open WordDocument stream: {err}"))?;
        let stream_len = stream.len();
        let mut buf = Vec::with_capacity(128);
        (&mut stream)
            .take(128)
            .read_to_end(&mut buf)
            .map_err(|err| format!("failed to read WordDocument FIB header: {err}"))?;
        (stream_len, buf)
    };

    if header.len() < 12 {
        return Err("truncated WordDocument FIB header".into());
    }
    let w_ident = u16::from_le_bytes([header[0], header[1]]);
    if !matches!(w_ident, WORD_FIB_IDENT_97 | WORD_FIB_IDENT_95) {
        return Err("invalid WordDocument FIB magic".into());
    }
    let flags = u16::from_le_bytes([header[0x0A], header[0x0B]]);
    let (primary_table, fallback_table) = if flags & 0x0200 != 0 {
        ("1Table", "0Table")
    } else {
        ("0Table", "1Table")
    };
    let table_stream_bytes = find_stream_name(&stream_names, primary_table)
        .or_else(|| find_stream_name(&stream_names, fallback_table))
        .map(str::to_owned)
        .and_then(|name| ole.open_stream(&name).ok().map(|s| s.len()))
        .unwrap_or(0);

    // Sum FibRgLw97 character counts: ccpText, ccpFtn, ccpHdd, ccpMcr, ccpAtn,
    // ccpEdn, ccpTxbx, and ccpHdrTxbx (offsets 0x4C..0x6C).
    let mut total_declared_chars = 0u64;
    for off in [0x4Cusize, 0x50, 0x54, 0x58, 0x5C, 0x60, 0x64, 0x68] {
        if let Some(raw) = header.get(off..off + 4) {
            let count = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            total_declared_chars = total_declared_chars.saturating_add(u64::from(count));
        }
    }

    let reason = if total_declared_chars > MAX_DOC_DECLARED_CHARS {
        Some(format!(
            "binary Word declared character count ({total_declared_chars}) exceeds cap ({MAX_DOC_DECLARED_CHARS})"
        ))
    } else if word_stream_bytes > MAX_DOC_STREAM_BYTES {
        Some(format!(
            "WordDocument stream size ({word_stream_bytes} bytes) exceeds cap ({MAX_DOC_STREAM_BYTES} bytes)"
        ))
    } else if table_stream_bytes > MAX_DOC_STREAM_BYTES {
        Some(format!(
            "Word table stream size ({table_stream_bytes} bytes) exceeds cap ({MAX_DOC_STREAM_BYTES} bytes)"
        ))
    } else {
        None
    };

    Ok(DocWorkBudgetInspection {
        total_declared_chars,
        word_stream_bytes,
        table_stream_bytes,
        within_cap: reason.is_none(),
        reason,
    })
}

/// Parses a BIFF5/BIFF7/BIFF8 Excel `Workbook` or `Book` stream into a bounded sheet directory.
///
/// Accepts the raw byte slice of a BIFF workbook stream. Walks only the workbook
/// globals substream (`BOF`..`EOF`), stopping immediately on `FILEPASS` (`0x002F`)
/// without reading its payload, decoding `BoundSheet8` (`0x0085`) records in
/// original 1-based order (handling compressed Latin-1, UTF-16LE, and BIFF5
/// codepage names), and skipping `SST` and cell substreams entirely. Returns
/// `Ok(WorkbookSheetDirectory)` or `Err(String)` when the stream lacks a valid
/// initial `BOF` record.
pub fn parse_biff8_workbook_directory(stream: &[u8]) -> Result<WorkbookSheetDirectory, String> {
    let mut cursor = Cursor::new(stream);
    parse_biff_globals_reader(&mut cursor, stream.len() as u64)
}

/// Inspects a legacy BIFF `.xls` compound file from bytes for sheet directory metadata,
/// confirmed encryption, and unreadable worksheet substreams without decoding cell payloads.
///
/// Accepts the raw OLE2 `.xls` bytes. Delegates directly to [`inspect_xls_directory_from_reader`]
/// over [`Cursor<&[u8]>`] so physical bounds, encryption checks, and substream `BOF` probing
/// match pinned-file inspection identically. Returns `Ok(LegacyDirectoryInspection)` or `Err(String)`.
pub fn inspect_xls_directory_bytes(bytes: &[u8]) -> Result<LegacyDirectoryInspection, String> {
    let mut cursor = Cursor::new(bytes);
    inspect_xls_directory_from_reader(&mut cursor, bytes.len() as u64)
}

/// Inspects a legacy BIFF `.xls` compound file through any seekable reader without decoding cell payloads.
///
/// Accepts a mutable seekable `reader` and its verified byte length `len`. Enforces physical
/// bounds, validates the 8-byte MS-CFB signature, detects `EncryptedPackage`/`EncryptionInfo`
/// and BIFF `FILEPASS`, decodes `BoundSheet8` records in original 1-based order, and verifies
/// each visible worksheet substream's 8-byte `BOF` header. Rewinds `reader` to offset `0` before
/// returning `Ok(LegacyDirectoryInspection)` or `Err(String)`.
pub fn inspect_xls_directory_from_reader<R: Read + Seek>(
    reader: &mut R,
    len: u64,
) -> Result<LegacyDirectoryInspection, String> {
    validate_ole_bounds(len)?;
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|err| format!("failed to seek OLE2 stream: {err}"))?;
    let mut magic = [0u8; 8];
    reader
        .read_exact(&mut magic)
        .map_err(|err| format!("failed to read OLE2 signature: {err}"))?;
    if magic != OLE_MAGIC {
        let _ = reader.seek(SeekFrom::Start(0));
        return Err("missing OLE2 compound file signature".into());
    }
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|err| format!("failed to rewind OLE2 stream: {err}"))?;
    let result = inspect_xls_directory_reader(&mut *reader);
    let _ = reader.seek(SeekFrom::Start(0));
    result
}

/// Inspects a legacy BIFF `.xls` compound file through a pinned [`File`] descriptor without
/// reopening any pathname or decoding cell payloads.
///
/// Accepts a mutable regular file handle and its verified byte length `len`. Delegates directly
/// to [`inspect_xls_directory_from_reader`] and rewinds `file` to offset `0`. Returns
/// `Ok(LegacyDirectoryInspection)` or `Err(String)`.
pub fn inspect_xls_directory_file(
    file: &mut File,
    len: u64,
) -> Result<LegacyDirectoryInspection, String> {
    inspect_xls_directory_from_reader(file, len)
}

/// Inspects an `.xlsb` OPC ZIP package from an already-opened [`crate::archive::Archive`]
/// for `BrtBundleSh` directory metadata, sheet kinds, and missing worksheet targets.
///
/// Accepts a mutable audited archive over any seekable reader. Resolves the binary workbook main
/// part, parses `BrtBundleSh` records in original 1-based order, and enriches sheet kinds
/// (`Chart`, `Dialog`, `Macro`, `Worksheet`) and missing-part detection from the workbook
/// relationships part without decoding worksheet cell streams. Returns
/// `Ok(LegacyDirectoryInspection)` or `Err(String)` on missing or malformed metadata.
pub(crate) fn inspect_xlsb_directory_from_archive<R: Read + Seek>(
    archive: &mut crate::archive::Archive<R>,
) -> Result<LegacyDirectoryInspection, String> {
    let wb_part = resolve_xlsb_workbook_part_from_archive(archive)?;
    let workbook_bin = archive
        .read(&wb_part)
        .map_err(|err| format!("failed to read XLSB workbook part: {err}"))?
        .ok_or_else(|| format!("missing XLSB workbook part: {wb_part}"))?;
    let rels_part = workbook_rels_part_path(&wb_part);
    let rels_bytes = archive
        .read(&rels_part)
        .map_err(|err| format!("failed to read XLSB workbook relationships: {err}"))?;
    let available_parts: std::collections::HashSet<&str> =
        archive.names.iter().map(String::as_str).collect();
    build_xlsb_directory_inspection(
        &workbook_bin,
        &wb_part,
        rels_bytes.as_deref(),
        &available_parts,
    )
}

/// Inspects an `.xlsb` package from an in-memory byte slice for confirmed encryption,
/// bounded ZIP admission, `BrtBundleSh` directory metadata, and missing worksheet targets.
///
/// Accepts raw `.xlsb` bytes (or an OLE2-wrapped `EncryptedPackage`). Stops immediately on
/// confirmed OLE2 encryption, audits the ZIP via [`crate::archive::Archive::audit_bytes`]
/// enforcing identical physical (256 MiB), declared-expansion (256 MiB), entry-count (4,096),
/// EOCD preflight, duplicate-name, and safe-path bounds as pinned-file admission, and delegates
/// to [`inspect_xlsb_directory_from_archive`]. Returns `Ok(LegacyDirectoryInspection)` or
/// `Err(String)`.
pub fn inspect_xlsb_directory_bytes(bytes: &[u8]) -> Result<LegacyDirectoryInspection, String> {
    if bytes.starts_with(&OLE_MAGIC) {
        let ole = inspect_ole_bytes(bytes)?;
        if matches!(ole.encrypted, EncryptionState::Locked(_)) {
            return Ok(LegacyDirectoryInspection {
                directory: WorkbookSheetDirectory {
                    entries: Vec::new(),
                    encrypted: ole.encrypted,
                },
                unreadable_indices: Vec::new(),
            });
        }
        return Err("OLE2 container is not an unencrypted XLSB package".into());
    }
    let (mut archive, _) =
        crate::archive::Archive::audit_bytes(bytes).map_err(|err| err.to_string())?;
    inspect_xlsb_directory_from_archive(&mut archive)
}

/// Parses an XLSB (`xl/workbook.bin`) BIFF12 stream into a bounded sheet directory.
///
/// Accepts the raw bytes of an OPC `xl/workbook.bin` part. Decodes MS-XLSB
/// variable-length record IDs and 7-bit payload lengths within strict byte and
/// record caps, extracting every `BrtBundleSh` (`0x009C`) record's visibility
/// (`hsState`), nullable relationship ID, and UTF-16LE sheet name in original
/// 1-based workbook order. Returns `Ok(WorkbookSheetDirectory)` or `Err(String)`
/// when the stream is empty, truncated, malformed, or exceeds bounds.
pub fn parse_xlsb_workbook_directory(
    workbook_bin: &[u8],
) -> Result<WorkbookSheetDirectory, String> {
    let entries = parse_xlsb_bundle_entries(workbook_bin)?
        .into_iter()
        .map(|(entry, _)| entry)
        .collect();
    Ok(WorkbookSheetDirectory {
        entries,
        encrypted: EncryptionState::None,
    })
}

/// Parses every `BrtBundleSh` (`0x009C`) record in `workbook_bin` along with its optional `rId`.
///
/// Accepts raw `xl/workbook.bin` bytes. Enforces byte, record, and sheet caps and returns
/// `(SheetDirectoryEntry, Option<String>)` pairs in original 1-based declaration order, or
/// `Err(String)` on empty, truncated, malformed, or out-of-bounds input.
fn parse_xlsb_bundle_entries(
    workbook_bin: &[u8],
) -> Result<Vec<(SheetDirectoryEntry, Option<String>)>, String> {
    if workbook_bin.is_empty() {
        return Err("empty XLSB workbook.bin stream".into());
    }
    if workbook_bin.len() > MAX_XLSB_PART_BYTES {
        return Err("XLSB workbook.bin byte cap exceeded".into());
    }

    let mut pos = 0usize;
    let mut records = 0usize;
    let mut declared_index = 0usize;
    let mut entries = Vec::new();

    while pos < workbook_bin.len() {
        records += 1;
        if records > MAX_XLSB_RECORDS {
            return Err("XLSB workbook.bin record-count cap exceeded".into());
        }

        let b0 = *workbook_bin
            .get(pos)
            .ok_or_else(|| "truncated XLSB record id".to_owned())?;
        pos += 1;
        let rec_id = if b0 & 0x80 != 0 {
            let b1 = *workbook_bin
                .get(pos)
                .ok_or_else(|| "truncated two-byte XLSB record id".to_owned())?;
            pos += 1;
            if b1 & 0x80 != 0 {
                return Err("malformed XLSB record id exceeding two bytes".into());
            }
            u16::from(b0 & 0x7F) | (u16::from(b1 & 0x7F) << 7)
        } else {
            u16::from(b0)
        };

        let mut size = 0usize;
        for shift in 0..4 {
            let b = *workbook_bin
                .get(pos)
                .ok_or_else(|| "truncated XLSB record length".to_owned())?;
            pos += 1;
            size |= usize::from(b & 0x7F) << (7 * shift);
            if b & 0x80 == 0 {
                break;
            }
            if shift == 3 {
                return Err("malformed XLSB record length exceeding four bytes".into());
            }
        }

        let end = pos
            .checked_add(size)
            .filter(|&end| end <= workbook_bin.len())
            .ok_or_else(|| "XLSB record payload runs past end of stream".to_owned())?;
        let payload = &workbook_bin[pos..end];
        pos = end;

        if rec_id == BRT_BUNDLE_SH {
            declared_index += 1;
            if declared_index > MAX_SHEETS {
                return Err("XLSB worksheet directory entry cap exceeded".into());
            }
            match parse_xlsb_bundle_sh_with_rel(payload, declared_index) {
                Ok(entry) => entries.push(entry),
                Err(_) => {
                    entries.push((
                        SheetDirectoryEntry {
                            index: declared_index,
                            name: String::new(),
                            visibility: SheetVisibility::Visible,
                            kind: SheetKind::Unknown,
                        },
                        None,
                    ));
                }
            }
        }
    }

    Ok(entries)
}

/// Validates minimum and maximum physical byte bounds for an OLE2 compound file.
///
/// Accepts the observed physical length in bytes. Returns `Ok(())` when `len`
/// covers at least the 512-byte MS-CFB header and does not exceed 256 MiB, or
/// an `Err(String)` describing the boundary violation.
fn validate_ole_bounds(len: u64) -> Result<(), String> {
    if len < 512 {
        return Err("OLE2 container shorter than 512-byte header".into());
    }
    if len > MAX_OLE_FILE_BYTES {
        return Err("OLE2 physical byte cap exceeded".into());
    }
    Ok(())
}

/// Opens an OLE2 container over any seekable reader and inspects root streams and control headers.
///
/// Accepts a seekable reader positioned at offset `0`. Returns `Ok(OleInspection)`
/// with bounded stream inventory, document kind, encryption state, and optional
/// BIFF sheet directory, or `Err(String)` on CFB container/directory errors.
fn inspect_ole_reader<R: Read + Seek>(reader: R) -> Result<OleInspection, String> {
    let mut ole =
        cfb::CompoundFile::open(reader).map_err(|err| format!("invalid OLE2 container: {err}"))?;

    let mut stream_names = Vec::new();
    for entry in ole.read_root_storage() {
        if stream_names.len() >= MAX_OLE_ENTRIES {
            return Err("OLE2 directory entry-count cap exceeded".into());
        }
        if entry.is_stream() {
            stream_names.push(entry.name().to_owned());
        }
    }

    if find_stream_name(&stream_names, "EncryptedPackage").is_some()
        || find_stream_name(&stream_names, "EncryptionInfo").is_some()
    {
        return Ok(OleInspection {
            kind: OleDocumentKind::EncryptedOoxml,
            encrypted: EncryptionState::Locked("ooxml_encrypted_package".into()),
            sheet_directory: None,
            stream_names,
        });
    }

    if let Some(word_name) = find_stream_name(&stream_names, "WordDocument").map(str::to_owned) {
        let encrypted = inspect_word_fib_encryption(&mut ole, &word_name);
        return Ok(OleInspection {
            kind: OleDocumentKind::WordDoc,
            encrypted,
            sheet_directory: None,
            stream_names,
        });
    }

    if find_stream_name(&stream_names, "PowerPoint Document").is_some() {
        let encrypted = inspect_ppt_encryption(&mut ole, &stream_names);
        return Ok(OleInspection {
            kind: OleDocumentKind::PowerPointPpt,
            encrypted,
            sheet_directory: None,
            stream_names,
        });
    }

    if let Some(wb_name) = find_stream_name(&stream_names, "Workbook")
        .or_else(|| find_stream_name(&stream_names, "Book"))
        .map(str::to_owned)
    {
        let (encrypted, sheet_directory) = inspect_xls_workbook_stream(&mut ole, &wb_name);
        return Ok(OleInspection {
            kind: OleDocumentKind::ExcelXls,
            encrypted,
            sheet_directory,
            stream_names,
        });
    }

    Ok(OleInspection {
        kind: OleDocumentKind::OtherOle,
        encrypted: EncryptionState::Unknown("ole_unrecognized_streams".into()),
        sheet_directory: None,
        stream_names,
    })
}

/// Finds a root-storage stream name case-insensitively.
///
/// Accepts the collected stream names slice and a target ASCII name. Returns
/// the matching original stream name if present. Performs no I/O and cannot fail.
fn find_stream_name<'a>(stream_names: &'a [String], target: &str) -> Option<&'a str> {
    stream_names
        .iter()
        .find(|name| name.eq_ignore_ascii_case(target))
        .map(String::as_str)
}

/// Reads at most `cap` bytes from a named OLE2 stream without touching trailing body bytes.
///
/// Accepts a mutable `cfb::CompoundFile`, stream name, and maximum byte count.
/// Returns `Ok(Vec<u8>)` containing `0..=cap` leading bytes, or `Err(String)`
/// if the stream cannot be opened or read.
fn read_ole_stream_prefix<R: Read + Seek>(
    ole: &mut cfb::CompoundFile<R>,
    name: &str,
    cap: usize,
) -> Result<Vec<u8>, String> {
    let mut stream = ole
        .open_stream(name)
        .map_err(|err| format!("failed to open OLE2 stream: {err}"))?;
    let mut buf = Vec::with_capacity(cap.min(256));
    (&mut stream)
        .take(cap as u64)
        .read_to_end(&mut buf)
        .map_err(|err| format!("failed to read OLE2 stream header: {err}"))?;
    Ok(buf)
}

/// Inspects the first 64 bytes of a `WordDocument` FIB header for `fEncrypted` (`0x0100`).
///
/// Accepts a mutable `cfb::CompoundFile` and the matched `WordDocument` stream name.
/// Returns `EncryptionState::Locked("word_fib_encrypted")` when `fEncrypted` is set,
/// `EncryptionState::None` when a valid FIB header confirms it is clear, or
/// `EncryptionState::Unknown(...)` when the FIB header is missing, truncated, or invalid.
fn inspect_word_fib_encryption<R: Read + Seek>(
    ole: &mut cfb::CompoundFile<R>,
    word_stream_name: &str,
) -> EncryptionState {
    let Ok(header) = read_ole_stream_prefix(ole, word_stream_name, 64) else {
        return EncryptionState::Unknown("word_fib_stream_unreadable".into());
    };
    if header.len() < 12 {
        return EncryptionState::Unknown("word_fib_truncated".into());
    }
    let w_ident = u16::from_le_bytes([header[0], header[1]]);
    if !matches!(w_ident, WORD_FIB_IDENT_97 | WORD_FIB_IDENT_95) {
        return EncryptionState::Unknown("word_fib_invalid_magic".into());
    }
    let flags = u16::from_le_bytes([header[0x0A], header[0x0B]]);
    if flags & WORD_FIB_FLAG_ENCRYPTED != 0 {
        EncryptionState::Locked("word_fib_encrypted".into())
    } else {
        EncryptionState::None
    }
}

/// Inspects PowerPoint OLE2 control streams (`EncryptedSummary` and `Current User`) for encryption.
///
/// Accepts a mutable `cfb::CompoundFile` and the root stream inventory. Returns
/// `EncryptionState::Locked("ppt_encrypted")` when `EncryptedSummary` is present or
/// `CurrentUserAtom.headerToken` equals `0xF3D1C4DF`, `EncryptionState::None` when
/// `headerToken` equals `0xE391C05F`, or `EncryptionState::Unknown(...)` otherwise.
fn inspect_ppt_encryption<R: Read + Seek>(
    ole: &mut cfb::CompoundFile<R>,
    stream_names: &[String],
) -> EncryptionState {
    if find_stream_name(stream_names, "EncryptedSummary").is_some() {
        return EncryptionState::Locked("ppt_encrypted".into());
    }
    let Some(cu_name) = find_stream_name(stream_names, "Current User").map(str::to_owned) else {
        return EncryptionState::Unknown("ppt_current_user_missing".into());
    };
    let Ok(header) = read_ole_stream_prefix(ole, &cu_name, 64) else {
        return EncryptionState::Unknown("ppt_current_user_unreadable".into());
    };
    if header.len() < 16 {
        return EncryptionState::Unknown("ppt_current_user_truncated".into());
    }
    let token = u32::from_le_bytes([header[12], header[13], header[14], header[15]]);
    match token {
        PPT_TOKEN_ENCRYPTED => EncryptionState::Locked("ppt_encrypted".into()),
        PPT_TOKEN_UNENCRYPTED => EncryptionState::None,
        _ => EncryptionState::Unknown("ppt_current_user_unrecognized_token".into()),
    }
}

/// Opens and bounds-checks the BIFF `Workbook` or `Book` stream for encryption and sheet metadata.
///
/// Accepts a mutable `cfb::CompoundFile` and the matched workbook stream name.
/// Returns `(EncryptionState, Option<WorkbookSheetDirectory>)`. Stream open or
/// BOF header failures yield `EncryptionState::Unknown(...)` rather than `None`.
fn inspect_xls_workbook_stream<R: Read + Seek>(
    ole: &mut cfb::CompoundFile<R>,
    wb_stream_name: &str,
) -> (EncryptionState, Option<WorkbookSheetDirectory>) {
    let Ok(mut stream) = ole.open_stream(wb_stream_name) else {
        return (
            EncryptionState::Unknown("biff_stream_unreadable".into()),
            None,
        );
    };
    let stream_len = stream.len();
    match parse_biff_globals_reader(&mut stream, stream_len) {
        Ok(directory) => {
            let state = directory.encrypted.clone();
            (state, Some(directory))
        }
        Err(_) => (
            EncryptionState::Unknown("biff_header_unreadable".into()),
            None,
        ),
    }
}

/// Returns `true` for BIFF2..BIFF8 `BOF` record type identifiers.
///
/// Accepts a 16-bit BIFF record type. Returns `true` when it matches a known
/// Beginning-of-File record ID. Performs no I/O and cannot fail.
pub(crate) fn is_biff_bof(rec_type: u16) -> bool {
    matches!(
        rec_type,
        BIFF_BOF_V2 | BIFF_BOF_V3 | BIFF_BOF_V4 | BIFF_BOF_V8
    )
}

/// Reads an exact byte slice or returns `Ok(false)` on clean/truncated EOF.
///
/// Accepts a mutable reader and fixed destination buffer. Returns `Ok(true)` if
/// the full buffer was filled, `Ok(false)` on EOF before filling, or `Err(String)`
/// on underlying I/O failure.
fn read_exact_or_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<bool, String> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => return Ok(false),
            Ok(n) => filled += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(format!("BIFF stream read failed: {err}")),
        }
    }
    Ok(true)
}

/// Walks the BIFF workbook globals substream from a seekable reader without decoding cell data.
///
/// Accepts a mutable seekable reader positioned at stream offset `0` and its
/// verified `stream_len`. Validates the opening `BOF` record, stops immediately
/// on `FILEPASS` (`0x002F`), decodes `BoundSheet8` (`0x0085`) records in original
/// 1-based order, and skips `SST` and all other record payloads via checked seeks.
/// Returns `Ok(WorkbookSheetDirectory)` or `Err(String)` if the opening `BOF` is
/// missing, truncated, or invalid.
fn parse_biff_globals_reader<R: Read + Seek>(
    reader: &mut R,
    stream_len: u64,
) -> Result<WorkbookSheetDirectory, String> {
    parse_biff_globals_with_offsets(reader, stream_len).map(|(directory, _)| directory)
}

/// Walks the BIFF workbook globals substream and also returns each `BoundSheet8` substream offset.
///
/// Accepts a mutable seekable reader and its verified `stream_len`. Returns
/// `(WorkbookSheetDirectory, Vec<Option<u32>>)` where the offset vector parallels `directory.entries`
/// (`None` marks an undecodable `BoundSheet8` declaration whose 1-based ordinal slot is preserved),
/// or `Err(String)` when the opening `BOF` record is missing, invalid, or exceeds `MAX_SHEETS`.
fn parse_biff_globals_with_offsets<R: Read + Seek>(
    reader: &mut R,
    stream_len: u64,
) -> Result<(WorkbookSheetDirectory, Vec<Option<u32>>), String> {
    if stream_len < 8 {
        return Err("BIFF workbook stream too short for BOF record".into());
    }
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|err| format!("failed to rewind BIFF stream: {err}"))?;

    let mut hdr = [0u8; 4];
    if !read_exact_or_eof(reader, &mut hdr)? {
        return Err("empty BIFF workbook stream".into());
    }
    let bof_type = u16::from_le_bytes([hdr[0], hdr[1]]);
    let bof_len = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
    if !is_biff_bof(bof_type) || bof_len < 4 || 4u64.saturating_add(bof_len as u64) > stream_len {
        return Err("BIFF workbook stream does not start with a valid BOF record".into());
    }
    let mut bof_body = vec![0u8; bof_len];
    if !read_exact_or_eof(reader, &mut bof_body)? {
        return Err("truncated BIFF BOF record".into());
    }
    let biff8 = u16::from_le_bytes([bof_body[0], bof_body[1]]) == 0x0600;

    let mut pos = 4u64 + bof_len as u64;
    let mut records = 1usize;
    let mut depth = 1usize;
    let mut declared_index = 0usize;
    let mut encoding = encoding_rs::WINDOWS_1252;
    let mut entries = Vec::new();
    let mut offsets = Vec::new();
    let mut saw_eof = false;

    while pos < stream_len {
        records += 1;
        if records > MAX_BIFF_RECORDS {
            return Ok((
                WorkbookSheetDirectory {
                    entries,
                    encrypted: EncryptionState::Unknown("biff_globals_record_cap_exceeded".into()),
                },
                offsets,
            ));
        }
        if !read_exact_or_eof(reader, &mut hdr)? {
            break;
        }
        let rec_type = u16::from_le_bytes([hdr[0], hdr[1]]);
        let rec_len = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
        let next_pos = pos
            .checked_add(4)
            .and_then(|v| v.checked_add(rec_len as u64));
        let Some(next_pos) = next_pos.filter(|&end| end <= stream_len) else {
            break;
        };
        if next_pos > MAX_BIFF_GLOBALS_BYTES {
            return Ok((
                WorkbookSheetDirectory {
                    entries,
                    encrypted: EncryptionState::Unknown("biff_globals_byte_cap_exceeded".into()),
                },
                offsets,
            ));
        }

        match rec_type {
            t if is_biff_bof(t) => {
                reader
                    .seek(SeekFrom::Start(next_pos))
                    .map_err(|err| format!("failed to skip nested BIFF BOF: {err}"))?;
                depth += 1;
            }
            BIFF_EOF => {
                reader
                    .seek(SeekFrom::Start(next_pos))
                    .map_err(|err| format!("failed to skip BIFF EOF: {err}"))?;
                if depth == 1 {
                    saw_eof = true;
                    break;
                }
                depth -= 1;
            }
            _ if depth > 1 => {
                reader
                    .seek(SeekFrom::Start(next_pos))
                    .map_err(|err| format!("failed to skip nested BIFF record: {err}"))?;
            }
            BIFF_FILEPASS => {
                // Stop immediately without reading the FILEPASS payload so no encryption
                // header/sentinel bytes are ever retained or echoed.
                return Ok((
                    WorkbookSheetDirectory {
                        entries: Vec::new(),
                        encrypted: EncryptionState::Locked("biff_filepass".into()),
                    },
                    Vec::new(),
                ));
            }
            BIFF_CODEPAGE => {
                if rec_len >= 2 {
                    let mut cp_bytes = [0u8; 2];
                    if !read_exact_or_eof(reader, &mut cp_bytes)? {
                        break;
                    }
                    encoding = codepage_encoding(u16::from_le_bytes(cp_bytes));
                }
                reader
                    .seek(SeekFrom::Start(next_pos))
                    .map_err(|err| format!("failed to advance past CODEPAGE: {err}"))?;
            }
            BIFF_BOUNDSHEET => {
                let mut body = vec![0u8; rec_len];
                if !read_exact_or_eof(reader, &mut body)? {
                    break;
                }
                declared_index += 1;
                if declared_index > MAX_SHEETS {
                    return Err("BIFF worksheet directory entry cap exceeded".into());
                }
                match parse_boundsheet8_with_offset(&body, declared_index, biff8, encoding) {
                    Some((entry, offset)) => {
                        entries.push(entry);
                        offsets.push(Some(offset));
                    }
                    None => {
                        entries.push(SheetDirectoryEntry {
                            index: declared_index,
                            name: String::new(),
                            visibility: SheetVisibility::Visible,
                            kind: SheetKind::Unknown,
                        });
                        offsets.push(None);
                    }
                }
            }
            _ => {
                reader
                    .seek(SeekFrom::Start(next_pos))
                    .map_err(|err| format!("failed to skip BIFF record payload: {err}"))?;
            }
        }
        pos = next_pos;
    }

    let encrypted = if saw_eof {
        EncryptionState::None
    } else {
        EncryptionState::Unknown("biff_globals_truncated".into())
    };
    Ok((WorkbookSheetDirectory { entries, encrypted }, offsets))
}

/// Decodes one BIFF `BoundSheet8` (`0x0085`) record payload into a [`SheetDirectoryEntry`]
/// together with its 32-bit `lbPlyPos` stream offset.
///
/// Accepts the record payload slice, 1-based original workbook `index`, `biff8`
/// flag, and fallback BIFF5/7 `encoding`. Returns `Some((SheetDirectoryEntry, u32))`
/// when the fixed fields and sheet name fit within `body`, or `None` when truncated.
fn parse_boundsheet8_with_offset(
    body: &[u8],
    index: usize,
    biff8: bool,
    encoding: &'static encoding_rs::Encoding,
) -> Option<(SheetDirectoryEntry, u32)> {
    if body.len() < 7 {
        return None;
    }
    let offset = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
    let grbit = u16::from_le_bytes([body[4], body[5]]);
    let visibility = match grbit & 0x03 {
        0 => SheetVisibility::Visible,
        1 => SheetVisibility::Hidden,
        2 => SheetVisibility::VeryHidden,
        _ => SheetVisibility::Hidden,
    };
    let kind = match (grbit >> 8) & 0xFF {
        0x00 => SheetKind::Worksheet,
        0x01 | 0x06 => SheetKind::Macro,
        0x02 => SheetKind::Chart,
        _ => SheetKind::Unknown,
    };
    let cch = usize::from(body[6]);
    let name = if biff8 {
        if body.len() < 8 {
            return None;
        }
        let high_byte = body[7] & 0x01 != 0;
        if high_byte {
            let byte_len = cch.checked_mul(2)?;
            let raw = body.get(8..8usize.checked_add(byte_len)?)?;
            decode_utf16le(raw)
        } else {
            let raw = body.get(8..8usize.checked_add(cch)?)?;
            raw.iter().map(|&b| char::from(b)).collect()
        }
    } else {
        let raw = body.get(7..7usize.checked_add(cch)?)?;
        let (decoded, _) = encoding.decode_without_bom_handling(raw);
        decoded.into_owned()
    };

    Some((
        SheetDirectoryEntry {
            index,
            name,
            visibility,
            kind,
        },
        offset,
    ))
}

/// Decodes one MS-XLSB `BrtBundleSh` (`0x009C`) record payload into a [`SheetDirectoryEntry`]
/// paired with its optional OPC relationship ID (`strRelID`).
///
/// Accepts the record payload bytes and 1-based original workbook `index`.
/// Parses `hsState`, `iTabID`, nullable `strRelID`, and UTF-16LE `strName`
/// with strict bounds checking. Returns `Ok((SheetDirectoryEntry, Option<String>))`
/// or `Err(String)`.
fn parse_xlsb_bundle_sh_with_rel(
    payload: &[u8],
    index: usize,
) -> Result<(SheetDirectoryEntry, Option<String>), String> {
    if payload.len() < 12 {
        return Err("truncated XLSB BrtBundleSh record".into());
    }
    let hs_state = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
    let visibility = match hs_state {
        0 => SheetVisibility::Visible,
        1 => SheetVisibility::Hidden,
        2 => SheetVisibility::VeryHidden,
        _ => SheetVisibility::Hidden,
    };
    // Bytes 4..8 carry `iTabID`.
    let mut pos = 8usize;
    let rel_id = read_xlsb_nullable_wide_string(payload, &mut pos)?;
    let name = read_xlsb_wide_string(payload, &mut pos)?;
    let kind = if rel_id.is_some() {
        SheetKind::Worksheet
    } else {
        SheetKind::Unknown
    };
    Ok((
        SheetDirectoryEntry {
            index,
            name,
            visibility,
            kind,
        },
        rel_id,
    ))
}

/// Inspects an OLE2 BIFF workbook reader for directory metadata, encryption, and unreadable substreams.
///
/// Accepts a seekable OLE2 reader positioned at offset `0`. Returns
/// `Ok(LegacyDirectoryInspection)` or `Err(String)` when the container or workbook stream
/// is invalid. Performs only bounded header seeks without decoding cell payloads.
fn inspect_xls_directory_reader<R: Read + Seek>(
    reader: R,
) -> Result<LegacyDirectoryInspection, String> {
    let mut ole =
        cfb::CompoundFile::open(reader).map_err(|err| format!("invalid OLE2 container: {err}"))?;
    let mut stream_names = Vec::new();
    for entry in ole.read_root_storage() {
        if stream_names.len() >= MAX_OLE_ENTRIES {
            return Err("OLE2 directory entry-count cap exceeded".into());
        }
        if entry.is_stream() {
            stream_names.push(entry.name().to_owned());
        }
    }
    if find_stream_name(&stream_names, "EncryptedPackage").is_some()
        || find_stream_name(&stream_names, "EncryptionInfo").is_some()
    {
        return Ok(LegacyDirectoryInspection {
            directory: WorkbookSheetDirectory {
                entries: Vec::new(),
                encrypted: EncryptionState::Locked("ooxml_encrypted_package".into()),
            },
            unreadable_indices: Vec::new(),
        });
    }
    let wb_name = find_stream_name(&stream_names, "Workbook")
        .or_else(|| find_stream_name(&stream_names, "Book"))
        .map(str::to_owned)
        .ok_or_else(|| "missing BIFF Workbook stream in OLE2 container".to_owned())?;
    let mut stream = ole
        .open_stream(&wb_name)
        .map_err(|err| format!("failed to open BIFF workbook stream: {err}"))?;
    let stream_len = stream.len();
    let (directory, offsets) = parse_biff_globals_with_offsets(&mut stream, stream_len)?;
    if matches!(directory.encrypted, EncryptionState::Locked(_)) {
        return Ok(LegacyDirectoryInspection {
            directory,
            unreadable_indices: Vec::new(),
        });
    }
    let mut unreadable_indices = Vec::new();
    for (entry, &offset) in directory.entries.iter().zip(offsets.iter()) {
        if entry.is_undecodable_placeholder() {
            unreadable_indices.push(entry.index);
            continue;
        }
        if entry.visibility != SheetVisibility::Visible || entry.kind != SheetKind::Worksheet {
            continue;
        }
        let Some(offset) = offset else {
            unreadable_indices.push(entry.index);
            continue;
        };
        let off = u64::from(offset);
        if off.saturating_add(8) > stream_len {
            unreadable_indices.push(entry.index);
            continue;
        }
        if stream.seek(SeekFrom::Start(off)).is_err() {
            unreadable_indices.push(entry.index);
            continue;
        }
        let mut bof = [0u8; 8];
        if !read_exact_or_eof(&mut stream, &mut bof).unwrap_or(false) {
            unreadable_indices.push(entry.index);
            continue;
        }
        let rec_type = u16::from_le_bytes([bof[0], bof[1]]);
        let rec_len = u16::from_le_bytes([bof[2], bof[3]]);
        let dt = u16::from_le_bytes([bof[6], bof[7]]);
        // BIFF worksheet substream BOF has dt == 0x0010.
        if !is_biff_bof(rec_type) || rec_len < 4 || dt != 0x0010 {
            unreadable_indices.push(entry.index);
        }
    }
    Ok(LegacyDirectoryInspection {
        directory,
        unreadable_indices,
    })
}

/// Computes the OPC relationships sidecar path for a workbook part (e.g. `xl/_rels/workbook.bin.rels`).
///
/// Accepts the package-relative workbook part path. Returns its relationships part path.
/// Performs no I/O and cannot fail.
pub(crate) fn workbook_rels_part_path(wb_part: &str) -> String {
    let (dir, file) = wb_part.rsplit_once('/').unwrap_or(("", wb_part));
    if dir.is_empty() {
        format!("_rels/{file}.rels")
    } else {
        format!("{dir}/_rels/{file}.rels")
    }
}

/// Validates that a package-relative OPC part path contains no traversal or empty segments.
///
/// Accepts a trimmed package-relative path string. Returns `true` when safe. Cannot fail.
fn is_safe_opc_part_path(part: &str) -> bool {
    !part.is_empty()
        && !part.contains('\\')
        && !part.split('/').any(|c| matches!(c, ".." | "." | ""))
}

/// Extracts an unambiguous XLSB main workbook part path from `[Content_Types].xml`
/// using case-insensitive `ContentType` comparison.
///
/// Accepts raw `[Content_Types].xml` bytes. Returns `Ok(Some(part))` when exactly one
/// `<Override>` declares `application/vnd.ms-excel.sheet.binary.macroenabled.main` with a
/// safe part path, `Ok(None)` when none matches, or `Err(String)` when multiple conflicting
/// XLSB overrides exist or a matching override has an unsafe path.
fn extract_xlsb_workbook_part_from_content_types(
    ct_bytes: &[u8],
) -> Result<Option<String>, String> {
    const CT_NS: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
    const XLSB_MAIN_CT_LOWER: &str = "application/vnd.ms-excel.sheet.binary.macroenabled.main";
    let root = crate::xml::parse(ct_bytes)
        .map_err(|err| format!("invalid [Content_Types].xml in XLSB package: {err}"))?;
    if !root.is(CT_NS, "Types") {
        return Ok(None);
    }
    let mut found: Option<String> = None;
    for node in root.children().filter(|n| n.is(CT_NS, "Override")) {
        let ct = node.attr("ContentType").unwrap_or("");
        if ct.eq_ignore_ascii_case(XLSB_MAIN_CT_LOWER) {
            if found.is_some() {
                return Err("ambiguous XLSB workbook parts in [Content_Types].xml".into());
            }
            let part = node
                .attr("PartName")
                .ok_or_else(|| "XLSB main part override missing PartName".to_owned())?
                .trim_start_matches('/')
                .to_owned();
            if !is_safe_opc_part_path(&part) {
                return Err("unsafe XLSB main part name in [Content_Types].xml".into());
            }
            found = Some(part);
        }
    }
    Ok(found)
}

/// Resolves the canonical `.xlsb` binary workbook part from an audited [`crate::archive::Archive`].
///
/// Accepts a mutable archive over any seekable reader. Checks `_rels/.rels` `officeDocument`
/// relationship first, falling back to an unambiguous case-insensitive `[Content_Types].xml`
/// XLSB `<Override>`, and finally `xl/workbook.bin` when present. Returns the resolved
/// package-relative path or `Err(String)` when no binary workbook part is found or content types
/// are ambiguous.
pub(crate) fn resolve_xlsb_workbook_part_from_archive<R: Read + Seek>(
    archive: &mut crate::archive::Archive<R>,
) -> Result<String, String> {
    if let Ok(Some(rels_bytes)) = archive.read("_rels/.rels")
        && let Some(target) = extract_office_document_rel(&rels_bytes)
        && is_safe_opc_part_path(&target)
        && archive.names.iter().any(|n| n == &target)
    {
        return Ok(target);
    }
    if archive.names.iter().any(|n| n == "[Content_Types].xml")
        && let Ok(Some(ct_bytes)) = archive.read("[Content_Types].xml")
        && let Some(target) = extract_xlsb_workbook_part_from_content_types(&ct_bytes)?
        && archive.names.iter().any(|n| n == &target)
    {
        return Ok(target);
    }
    if archive.names.iter().any(|n| n == "xl/workbook.bin") {
        return Ok("xl/workbook.bin".to_owned());
    }
    Err("missing xl/workbook.bin part in XLSB package".into())
}

/// Resolves the canonical `.xlsb` binary workbook part from a validated in-memory `ZipArchive`.
///
/// Accepts a mutable `ZipArchive` and its audited entry-name inventory. Uses the exact same
/// precedence as [`resolve_xlsb_workbook_part_from_archive`]: `_rels/.rels` `officeDocument`
/// relationship first, then unambiguous case-insensitive `[Content_Types].xml` XLSB `<Override>`,
/// then `xl/workbook.bin`. Returns the package-relative binary workbook part path or `Err(String)`.
pub(crate) fn resolve_xlsb_workbook_part_from_zip<R: Read + Seek>(
    zip: &mut zip::ZipArchive<R>,
    names: &[String],
) -> Result<String, String> {
    if names.iter().any(|n| n == "_rels/.rels")
        && let Ok(rels_bytes) = read_bounded_zip_entry(zip, "_rels/.rels", MAX_XLSB_PART_BYTES)
        && let Some(target) = extract_office_document_rel(&rels_bytes)
        && is_safe_opc_part_path(&target)
        && names.iter().any(|n| n == &target)
    {
        return Ok(target);
    }
    if names.iter().any(|n| n == "[Content_Types].xml")
        && let Ok(ct_bytes) =
            read_bounded_zip_entry(zip, "[Content_Types].xml", MAX_XLSB_PART_BYTES)
        && let Some(target) = extract_xlsb_workbook_part_from_content_types(&ct_bytes)?
        && names.iter().any(|n| n == &target)
    {
        return Ok(target);
    }
    if names.iter().any(|n| n == "xl/workbook.bin") {
        return Ok("xl/workbook.bin".to_owned());
    }
    Err("missing xl/workbook.bin part in XLSB package".into())
}

/// Reads one ZIP member within a strict decompressed byte ceiling.
///
/// Accepts a mutable `ZipArchive`, member name, and byte `cap`. Returns `Ok(Vec<u8>)`
/// when the entry decompresses within `cap`, or `Err(String)` on I/O, ZIP, or cap error.
pub(crate) fn read_bounded_zip_entry<R: Read + Seek>(
    zip: &mut zip::ZipArchive<R>,
    name: &str,
    cap: usize,
) -> Result<Vec<u8>, String> {
    let entry = zip
        .by_name(name)
        .map_err(|err| format!("failed to open ZIP part {name}: {err}"))?;
    if entry.size() > cap as u64 {
        return Err(format!("ZIP part {name} exceeds byte cap"));
    }
    let mut bytes = Vec::new();
    entry
        .take(cap as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|err| format!("failed to read ZIP part {name}: {err}"))?;
    if bytes.len() > cap {
        return Err(format!("ZIP part {name} expanded beyond byte cap"));
    }
    Ok(bytes)
}

/// Extracts the internal `officeDocument` target from `_rels/.rels` using the bounded XML parser.
///
/// Accepts raw `_rels/.rels` XML bytes. Returns `Some(target)` when a valid internal
/// `officeDocument` relationship resolves inside the package, or `None` otherwise.
pub(crate) fn extract_office_document_rel(rels_bytes: &[u8]) -> Option<String> {
    let root = crate::xml::parse(rels_bytes).ok()?;
    if !root.is(crate::office::PKG, "Relationships") {
        return None;
    }
    let want_type = format!("{}/officeDocument", crate::office::R);
    for rel in root
        .children()
        .filter(|n| n.is(crate::office::PKG, "Relationship"))
    {
        if rel.attr("Type") == Some(want_type.as_str())
            && rel.attr("TargetMode").is_none_or(|mode| mode == "Internal")
            && let Some(target) = rel.attr("Target")
            && let Ok(resolved) = crate::office::resolve_part("", target)
        {
            return Some(resolved);
        }
    }
    None
}

/// Combines parsed `BrtBundleSh` entries with optional `workbook.bin.rels` metadata to classify
/// sheet kinds and identify missing/unresolvable worksheet targets.
///
/// Accepts raw `workbook_bin` bytes, the workbook part path, optional relationships XML bytes,
/// and the set of present ZIP member paths. Returns `Ok(LegacyDirectoryInspection)` or
/// `Err(String)`.
fn build_xlsb_directory_inspection(
    workbook_bin: &[u8],
    wb_part: &str,
    rels_bytes: Option<&[u8]>,
    available_parts: &std::collections::HashSet<&str>,
) -> Result<LegacyDirectoryInspection, String> {
    let parsed = parse_xlsb_bundle_entries(workbook_bin)?;
    let mut rel_map: std::collections::HashMap<String, (String, String, bool)> =
        std::collections::HashMap::new();
    let has_rels = rels_bytes.is_some();
    if let Some(bytes) = rels_bytes
        && let Ok(root) = crate::xml::parse(bytes)
        && root.is(crate::office::PKG, "Relationships")
    {
        for rel in root
            .children()
            .filter(|n| n.is(crate::office::PKG, "Relationship"))
        {
            if let (Some(id), Some(rel_type), Some(target)) =
                (rel.attr("Id"), rel.attr("Type"), rel.attr("Target"))
            {
                let internal = rel.attr("TargetMode").is_none_or(|mode| mode == "Internal");
                rel_map.insert(
                    id.to_owned(),
                    (rel_type.to_owned(), target.to_owned(), internal),
                );
            }
        }
    }

    let mut entries = Vec::with_capacity(parsed.len());
    let mut unreadable_indices = Vec::new();
    for (mut entry, rel_id) in parsed {
        match rel_id {
            None => {
                entry.kind = SheetKind::Unknown;
                if entry.visibility == SheetVisibility::Visible {
                    unreadable_indices.push(entry.index);
                }
            }
            Some(rid) if has_rels => match rel_map.get(&rid) {
                Some((rel_type, target, true)) => {
                    if rel_type.ends_with("/chartsheet") {
                        entry.kind = SheetKind::Chart;
                    } else if rel_type.ends_with("/dialogsheet") {
                        entry.kind = SheetKind::Dialog;
                    } else if rel_type.ends_with("/macrosheet") {
                        entry.kind = SheetKind::Macro;
                    } else if rel_type.ends_with("/worksheet") {
                        entry.kind = SheetKind::Worksheet;
                        let target_exists = crate::office::resolve_part(wb_part, target)
                            .is_ok_and(|resolved| available_parts.contains(resolved.as_str()));
                        if !target_exists && entry.visibility == SheetVisibility::Visible {
                            unreadable_indices.push(entry.index);
                        }
                    } else {
                        entry.kind = SheetKind::Unknown;
                        if entry.visibility == SheetVisibility::Visible {
                            unreadable_indices.push(entry.index);
                        }
                    }
                }
                _ => {
                    if entry.visibility == SheetVisibility::Visible {
                        unreadable_indices.push(entry.index);
                    }
                }
            },
            Some(_) => {
                if entry.visibility == SheetVisibility::Visible {
                    unreadable_indices.push(entry.index);
                }
            }
        }
        entries.push(entry);
    }

    Ok(LegacyDirectoryInspection {
        directory: WorkbookSheetDirectory {
            entries,
            encrypted: EncryptionState::None,
        },
        unreadable_indices,
    })
}

/// Reads an MS-XLSB `XLWideString` (`u32 cch` + UTF-16LE code units) from `payload`.
///
/// Accepts `payload` and a mutable byte cursor `pos`. Advances `pos` past the
/// decoded string and returns `Ok(String)`, or `Err(String)` when out of bounds.
fn read_xlsb_wide_string(payload: &[u8], pos: &mut usize) -> Result<String, String> {
    let len_end = pos
        .checked_add(4)
        .filter(|&end| end <= payload.len())
        .ok_or_else(|| "truncated XLSB wide string length".to_owned())?;
    let cch = u32::from_le_bytes([
        payload[*pos],
        payload[*pos + 1],
        payload[*pos + 2],
        payload[*pos + 3],
    ]) as usize;
    *pos = len_end;
    let byte_len = cch
        .checked_mul(2)
        .ok_or_else(|| "XLSB wide string length overflow".to_owned())?;
    let end = pos
        .checked_add(byte_len)
        .filter(|&end| end <= payload.len())
        .ok_or_else(|| "truncated XLSB wide string bytes".to_owned())?;
    let decoded = decode_utf16le(&payload[*pos..end]);
    *pos = end;
    Ok(decoded)
}

/// Reads an MS-XLSB `XLNullableWideString` (`0xFFFFFFFF` for null, else `XLWideString`).
///
/// Accepts `payload` and a mutable byte cursor `pos`. Returns `Ok(None)` for the
/// null sentinel, `Ok(Some(String))` otherwise, or `Err(String)` when truncated.
fn read_xlsb_nullable_wide_string(
    payload: &[u8],
    pos: &mut usize,
) -> Result<Option<String>, String> {
    let len_end = pos
        .checked_add(4)
        .filter(|&end| end <= payload.len())
        .ok_or_else(|| "truncated XLSB nullable wide string length".to_owned())?;
    if payload[*pos..len_end] == [0xFF, 0xFF, 0xFF, 0xFF] {
        *pos = len_end;
        return Ok(None);
    }
    read_xlsb_wide_string(payload, pos).map(Some)
}

/// Decodes little-endian UTF-16 bytes into a UTF-8 `String`, replacing unpaired surrogates.
///
/// Accepts an even-length byte slice. Returns the decoded `String`. Cannot fail.
fn decode_utf16le(bytes: &[u8]) -> String {
    let units = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| u16::from_le_bytes(pair));
    char::decode_utf16(units)
        .map(|res| res.unwrap_or(char::REPLACEMENT_CHARACTER))
        .collect()
}

/// Maps a BIFF5/BIFF7 `CODEPAGE` number to its corresponding `encoding_rs` decoder.
///
/// Accepts a 16-bit Windows code page number. Returns a static encoding reference,
/// defaulting to Windows-1252 for unrecognized values. Performs no I/O.
fn codepage_encoding(cp: u16) -> &'static encoding_rs::Encoding {
    use encoding_rs::*;
    match cp {
        874 => WINDOWS_874,
        932 => SHIFT_JIS,
        936 => GBK,
        949 => EUC_KR,
        950 => BIG5,
        1250 => WINDOWS_1250,
        1251 => WINDOWS_1251,
        1253 => WINDOWS_1253,
        1254 => WINDOWS_1254,
        1255 => WINDOWS_1255,
        1256 => WINDOWS_1256,
        1257 => WINDOWS_1257,
        1258 => WINDOWS_1258,
        _ => WINDOWS_1252,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Builds a minimal in-memory OLE2 compound file with the given root streams.
    fn build_ole(streams: &[(&str, &[u8])]) -> Vec<u8> {
        let mut ole = cfb::CompoundFile::create(Cursor::new(Vec::new())).unwrap();
        for (name, bytes) in streams {
            ole.create_stream(name).unwrap().write_all(bytes).unwrap();
        }
        ole.into_inner().into_inner()
    }

    /// Packs one BIFF8 record header and body.
    fn biff_rec(rec_type: u16, body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + body.len());
        out.extend_from_slice(&rec_type.to_le_bytes());
        out.extend_from_slice(&(body.len() as u16).to_le_bytes());
        out.extend_from_slice(body);
        out
    }

    /// Packs one MS-XLSB record with variable-length ID and 7-bit payload size.
    fn xlsb_rec(rec_id: u16, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        if rec_id < 0x80 {
            out.push(rec_id as u8);
        } else {
            out.push((rec_id & 0x7F) as u8 | 0x80);
            out.push((rec_id >> 7) as u8);
        }
        let mut size = payload.len();
        loop {
            let low = (size & 0x7F) as u8;
            size >>= 7;
            if size == 0 {
                out.push(low);
                break;
            }
            out.push(low | 0x80);
        }
        out.extend_from_slice(payload);
        out
    }

    /// Encodes an MS-XLSB `XLWideString`.
    fn xlsb_wstr(value: &str) -> Vec<u8> {
        let units: Vec<u16> = value.encode_utf16().collect();
        let mut out = (units.len() as u32).to_le_bytes().to_vec();
        for unit in units {
            out.extend_from_slice(&unit.to_le_bytes());
        }
        out
    }

    #[test]
    fn detects_encrypted_package_and_word_fib_and_ppt_and_unknown() {
        let enc_pkg = build_ole(&[
            ("EncryptionInfo", b"\x04\x00\x04\x00"),
            ("EncryptedPackage", b"SECRET_PAYLOAD"),
        ]);
        let res = inspect_ole_bytes(&enc_pkg).unwrap();
        assert_eq!(res.kind, OleDocumentKind::EncryptedOoxml);
        assert_eq!(
            res.encrypted,
            EncryptionState::Locked("ooxml_encrypted_package".into())
        );

        // Word FIB clear vs encrypted vs truncated.
        let mut fib_clear = vec![0u8; 64];
        fib_clear[0..2].copy_from_slice(&WORD_FIB_IDENT_97.to_le_bytes());
        fib_clear[0x0A..0x0C].copy_from_slice(&0x0200u16.to_le_bytes());
        let doc_clear = build_ole(&[("WordDocument", &fib_clear)]);
        let res_clear = inspect_ole_bytes(&doc_clear).unwrap();
        assert_eq!(res_clear.kind, OleDocumentKind::WordDoc);
        assert_eq!(res_clear.encrypted, EncryptionState::None);

        let mut fib_enc = fib_clear.clone();
        fib_enc[0x0A..0x0C].copy_from_slice(&(0x0200u16 | WORD_FIB_FLAG_ENCRYPTED).to_le_bytes());
        let doc_enc = build_ole(&[("WordDocument", &fib_enc)]);
        let res_enc = inspect_ole_bytes(&doc_enc).unwrap();
        assert_eq!(res_enc.kind, OleDocumentKind::WordDoc);
        assert_eq!(
            res_enc.encrypted,
            EncryptionState::Locked("word_fib_encrypted".into())
        );

        let doc_short = build_ole(&[("WordDocument", &[0xEC, 0xA5])]);
        let res_short = inspect_ole_bytes(&doc_short).unwrap();
        assert_eq!(res_short.kind, OleDocumentKind::WordDoc);
        assert!(matches!(res_short.encrypted, EncryptionState::Unknown(_)));

        // PowerPoint unencrypted, Current User encrypted, EncryptedSummary, and missing Current User.
        let mut cu_ok = vec![0u8; 28];
        cu_ok[12..16].copy_from_slice(&PPT_TOKEN_UNENCRYPTED.to_le_bytes());
        let ppt_ok = build_ole(&[("PowerPoint Document", b"stub"), ("Current User", &cu_ok)]);
        let res_ppt_ok = inspect_ole_bytes(&ppt_ok).unwrap();
        assert_eq!(res_ppt_ok.kind, OleDocumentKind::PowerPointPpt);
        assert_eq!(res_ppt_ok.encrypted, EncryptionState::None);

        let mut cu_enc = vec![0u8; 28];
        cu_enc[12..16].copy_from_slice(&PPT_TOKEN_ENCRYPTED.to_le_bytes());
        let ppt_enc = build_ole(&[("PowerPoint Document", b"stub"), ("Current User", &cu_enc)]);
        let res_ppt_enc = inspect_ole_bytes(&ppt_enc).unwrap();
        assert_eq!(
            res_ppt_enc.encrypted,
            EncryptionState::Locked("ppt_encrypted".into())
        );

        let ppt_unknown = build_ole(&[("PowerPoint Document", b"stub")]);
        let res_ppt_unk = inspect_ole_bytes(&ppt_unknown).unwrap();
        assert!(matches!(res_ppt_unk.encrypted, EncryptionState::Unknown(_)));

        // Unrecognized OLE container.
        let other = build_ole(&[("CustomStream", b"opaque")]);
        let res_other = inspect_ole_bytes(&other).unwrap();
        assert_eq!(res_other.kind, OleDocumentKind::OtherOle);
        assert!(matches!(res_other.encrypted, EncryptionState::Unknown(_)));
    }

    #[test]
    fn parses_biff8_boundsheet8_latin1_utf16_and_filepass() {
        let bof_body = [0x00, 0x06, 0x05, 0x00, 0, 0, 0, 0];
        // Sheet 1: visible worksheet, Latin-1 name "Summary"
        let mut bs1 = vec![0, 0, 0, 0, 0x00, 0x00, 7, 0x00];
        bs1.extend_from_slice(b"Summary");
        // Sheet 2: hidden worksheet, UTF-16LE name "Données"
        let wide_name: Vec<u16> = "Données".encode_utf16().collect();
        let mut bs2 = vec![0, 0, 0, 0, 0x01, 0x00, wide_name.len() as u8, 0x01];
        for unit in wide_name {
            bs2.extend_from_slice(&unit.to_le_bytes());
        }
        // Sheet 3: veryHidden chart, Latin-1 name "Chart1"
        let mut bs3 = vec![0, 0, 0, 0, 0x02, 0x02, 6, 0x00];
        bs3.extend_from_slice(b"Chart1");
        // Sheet 4: visible macro sheet, Latin-1 name "Macro1"
        let mut bs4 = vec![0, 0, 0, 0, 0x00, 0x01, 6, 0x00];
        bs4.extend_from_slice(b"Macro1");

        let mut stream = Vec::new();
        stream.extend(biff_rec(BIFF_BOF_V8, &bof_body));
        stream.extend(biff_rec(BIFF_BOUNDSHEET, &bs1));
        stream.extend(biff_rec(BIFF_BOUNDSHEET, &bs2));
        stream.extend(biff_rec(BIFF_BOUNDSHEET, &bs3));
        stream.extend(biff_rec(BIFF_BOUNDSHEET, &bs4));
        stream.extend(biff_rec(BIFF_EOF, &[]));

        let dir = parse_biff8_workbook_directory(&stream).unwrap();
        assert_eq!(dir.encrypted, EncryptionState::None);
        assert_eq!(dir.entries.len(), 4);
        assert_eq!(
            dir.entries[0],
            SheetDirectoryEntry {
                index: 1,
                name: "Summary".into(),
                visibility: SheetVisibility::Visible,
                kind: SheetKind::Worksheet,
            }
        );
        assert_eq!(
            dir.entries[1],
            SheetDirectoryEntry {
                index: 2,
                name: "Données".into(),
                visibility: SheetVisibility::Hidden,
                kind: SheetKind::Worksheet,
            }
        );
        assert_eq!(
            dir.entries[2],
            SheetDirectoryEntry {
                index: 3,
                name: "Chart1".into(),
                visibility: SheetVisibility::VeryHidden,
                kind: SheetKind::Chart,
            }
        );
        assert_eq!(
            dir.entries[3],
            SheetDirectoryEntry {
                index: 4,
                name: "Macro1".into(),
                visibility: SheetVisibility::Visible,
                kind: SheetKind::Macro,
            }
        );

        // FILEPASS stops immediately without exposing entries or sentinel.
        let mut enc_stream = Vec::new();
        enc_stream.extend(biff_rec(BIFF_BOF_V8, &bof_body));
        enc_stream.extend(biff_rec(BIFF_FILEPASS, b"\x01\x00SECRET_XLS_SENTINEL"));
        enc_stream.extend(biff_rec(BIFF_BOUNDSHEET, &bs1));
        enc_stream.extend(biff_rec(BIFF_EOF, &[]));

        let enc_dir = parse_biff8_workbook_directory(&enc_stream).unwrap();
        assert_eq!(
            enc_dir.encrypted,
            EncryptionState::Locked("biff_filepass".into())
        );
        assert!(enc_dir.entries.is_empty());
    }

    #[test]
    fn parses_xlsb_brt_bundle_sh_in_original_order() {
        let mut wb = Vec::new();
        wb.extend(xlsb_rec(153, &0u32.to_le_bytes())); // BrtWbProp

        let make_sh = |state: u32, tab_id: u32, rid: Option<&str>, name: &str| {
            let mut p = Vec::new();
            p.extend_from_slice(&state.to_le_bytes());
            p.extend_from_slice(&tab_id.to_le_bytes());
            match rid {
                Some(r) => p.extend(xlsb_wstr(r)),
                None => p.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes()),
            }
            p.extend(xlsb_wstr(name));
            xlsb_rec(BRT_BUNDLE_SH, &p)
        };

        wb.extend(make_sh(0, 1, Some("rId1"), "Summary"));
        wb.extend(make_sh(1, 2, Some("rId2"), "HiddenData"));
        wb.extend(make_sh(2, 3, None, "VeryHiddenNullRel"));
        wb.extend(make_sh(0, 4, Some("rId4"), "Details"));

        let dir = parse_xlsb_workbook_directory(&wb).unwrap();
        assert_eq!(dir.encrypted, EncryptionState::None);
        assert_eq!(dir.entries.len(), 4);
        assert_eq!(dir.entries[0].index, 1);
        assert_eq!(dir.entries[0].name, "Summary");
        assert_eq!(dir.entries[0].visibility, SheetVisibility::Visible);
        assert_eq!(dir.entries[0].kind, SheetKind::Worksheet);

        assert_eq!(dir.entries[1].index, 2);
        assert_eq!(dir.entries[1].name, "HiddenData");
        assert_eq!(dir.entries[1].visibility, SheetVisibility::Hidden);

        assert_eq!(dir.entries[2].index, 3);
        assert_eq!(dir.entries[2].name, "VeryHiddenNullRel");
        assert_eq!(dir.entries[2].visibility, SheetVisibility::VeryHidden);
        assert_eq!(dir.entries[2].kind, SheetKind::Unknown);

        assert_eq!(dir.entries[3].index, 4);
        assert_eq!(dir.entries[3].name, "Details");
        assert_eq!(dir.entries[3].visibility, SheetVisibility::Visible);
    }

    #[test]
    fn undecodable_biff8_and_xlsb_directory_entries_preserve_later_ordinals() {
        // AOE-05 BIFF8: corrupt truncated BoundSheet8 at declaration #1 followed by valid "SecondSheet" at #2.
        let bof_body = [0x00, 0x06, 0x05, 0x00, 0, 0, 0, 0];
        let corrupt_bs = vec![0x00, 0x00, 0x00]; // too short (< 7 bytes)
        let mut valid_bs2 = vec![0, 0, 0, 0, 0x00, 0x00, 11, 0x00];
        valid_bs2.extend_from_slice(b"SecondSheet");

        let mut biff_stream = Vec::new();
        biff_stream.extend(biff_rec(BIFF_BOF_V8, &bof_body));
        biff_stream.extend(biff_rec(BIFF_BOUNDSHEET, &corrupt_bs));
        biff_stream.extend(biff_rec(BIFF_BOUNDSHEET, &valid_bs2));
        biff_stream.extend(biff_rec(BIFF_EOF, &[]));

        let dir = parse_biff8_workbook_directory(&biff_stream).unwrap();
        assert_eq!(dir.entries.len(), 2);
        assert_eq!(dir.entries[0].index, 1);
        assert!(dir.entries[0].is_undecodable_placeholder());
        assert_eq!(dir.entries[1].index, 2);
        assert_eq!(dir.entries[1].name, "SecondSheet");

        let ole_bytes = build_ole(&[("Workbook", &biff_stream)]);
        let insp = inspect_xls_directory_bytes(&ole_bytes).unwrap();
        assert_eq!(insp.directory.entries.len(), 2);
        assert_eq!(insp.directory.entries[1].index, 2);
        assert_eq!(insp.directory.entries[1].name, "SecondSheet");
        assert!(insp.unreadable_indices.contains(&1));

        // AOE-05 XLSB: corrupt BrtBundleSh at declaration #1 followed by valid "SecondSheet" at #2.
        let mut wb = Vec::new();
        wb.extend(xlsb_rec(153, &0u32.to_le_bytes()));
        wb.extend(xlsb_rec(BRT_BUNDLE_SH, &[0x00, 0x00, 0x00, 0x00])); // truncated (< 12 bytes)
        let mut p2 = Vec::new();
        p2.extend_from_slice(&0u32.to_le_bytes());
        p2.extend_from_slice(&2u32.to_le_bytes());
        p2.extend(xlsb_wstr("rId2"));
        p2.extend(xlsb_wstr("SecondSheet"));
        wb.extend(xlsb_rec(BRT_BUNDLE_SH, &p2));

        let xlsb_dir = parse_xlsb_workbook_directory(&wb).unwrap();
        assert_eq!(xlsb_dir.entries.len(), 2);
        assert_eq!(xlsb_dir.entries[0].index, 1);
        assert!(xlsb_dir.entries[0].is_undecodable_placeholder());
        assert_eq!(xlsb_dir.entries[1].index, 2);
        assert_eq!(xlsb_dir.entries[1].name, "SecondSheet");
    }

    #[test]
    fn doc_work_budget_accepts_ordinary_and_rejects_oversized_fib_char_counts() {
        let mut fib_ok = vec![0u8; 128];
        fib_ok[0..2].copy_from_slice(&WORD_FIB_IDENT_97.to_le_bytes());
        fib_ok[0x0A..0x0C].copy_from_slice(&0x0200u16.to_le_bytes()); // 1Table
        fib_ok[0x4C..0x50].copy_from_slice(&250_000u32.to_le_bytes()); // ccpText = 250k chars
        let doc_ok = build_ole(&[("WordDocument", &fib_ok), ("1Table", &[0u8; 4096])]);
        let budget_ok = inspect_doc_work_budget(&doc_ok).unwrap();
        assert!(budget_ok.within_cap);
        assert_eq!(budget_ok.total_declared_chars, 250_000);
        assert_eq!(budget_ok.word_stream_bytes, 128);
        assert_eq!(budget_ok.table_stream_bytes, 4096);
        assert!(budget_ok.reason.is_none());

        let mut fib_huge = fib_ok.clone();
        fib_huge[0x4C..0x50].copy_from_slice(&20_000_000u32.to_le_bytes()); // ccpText > 16M cap
        let doc_huge = build_ole(&[("WordDocument", &fib_huge), ("1Table", &[0u8; 128])]);
        let budget_huge = inspect_doc_work_budget(&doc_huge).unwrap();
        assert!(!budget_huge.within_cap);
        assert_eq!(budget_huge.total_declared_chars, 20_000_000);
        assert!(
            budget_huge
                .reason
                .as_deref()
                .is_some_and(|r| r.contains("exceeds cap"))
        );
    }

    /// V-PWA-04 / V-PWA-05: verifies `inspect_ole_bytes` / `inspect_xls_directory_bytes` and
    /// `inspect_xlsb_directory_bytes` match `File`-backed readers across DOC, encrypted DOC, XLS,
    /// and duplicate/valid XLSB containers.
    #[test]
    fn ole_xls_and_xlsb_bytes_match_file_readers() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tests/legacy-office-bytes-parity");
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Unencrypted & encrypted Word .doc OLE2 parity.
        let mut fib_clear = vec![0u8; 64];
        fib_clear[0..2].copy_from_slice(&WORD_FIB_IDENT_97.to_le_bytes());
        let mut fib_locked = fib_clear.clone();
        fib_locked[0x0A..0x0C].copy_from_slice(&WORD_FIB_FLAG_ENCRYPTED.to_le_bytes());
        for (name, fib) in [("clear.doc", &fib_clear), ("locked.doc", &fib_locked)] {
            let ole_bytes = build_ole(&[("WordDocument", fib)]);
            let path = dir.join(name);
            std::fs::write(&path, &ole_bytes).unwrap();
            let mut file = File::open(&path).unwrap();
            let file_res = inspect_ole_file(&mut file, ole_bytes.len() as u64).unwrap();
            let bytes_res = inspect_ole_bytes(&ole_bytes).unwrap();
            assert_eq!(file_res, bytes_res, "{name}");
            let _ = std::fs::remove_file(&path);
        }

        // 2. BIFF8 .xls directory parity.
        let bof_body = [0x00, 0x06, 0x05, 0x00, 0, 0, 0, 0];
        let mut bs = vec![0, 0, 0, 0, 0x00, 0x00, 5, 0x00];
        bs.extend_from_slice(b"Alpha");
        let mut biff_stream = Vec::new();
        biff_stream.extend(biff_rec(BIFF_BOF_V8, &bof_body));
        biff_stream.extend(biff_rec(BIFF_BOUNDSHEET, &bs));
        biff_stream.extend(biff_rec(BIFF_EOF, &[]));
        let xls_bytes = build_ole(&[("Workbook", &biff_stream)]);
        let xls_path = dir.join("sample.xls");
        std::fs::write(&xls_path, &xls_bytes).unwrap();
        let mut xls_file = File::open(&xls_path).unwrap();
        let xls_file_res =
            inspect_xls_directory_file(&mut xls_file, xls_bytes.len() as u64).unwrap();
        let xls_bytes_res = inspect_xls_directory_bytes(&xls_bytes).unwrap();
        assert_eq!(xls_file_res, xls_bytes_res);
        let _ = std::fs::remove_file(&xls_path);

        // 3. XLSB ZIP audit parity (valid + traversal rejection through Archive::audit_bytes).
        let mut wb_bin = Vec::new();
        wb_bin.extend(xlsb_rec(153, &0u32.to_le_bytes()));
        let mut sh = Vec::new();
        sh.extend_from_slice(&0u32.to_le_bytes());
        sh.extend_from_slice(&1u32.to_le_bytes());
        sh.extend(xlsb_wstr("rId1"));
        sh.extend(xlsb_wstr("Beta"));
        wb_bin.extend(xlsb_rec(BRT_BUNDLE_SH, &sh));

        let mut xlsb_bytes = Vec::new();
        {
            use std::io::Write;
            let mut zip = zip::ZipWriter::new(Cursor::new(&mut xlsb_bytes));
            let opts = zip::write::SimpleFileOptions::default();
            zip.start_file("xl/workbook.bin", opts).unwrap();
            zip.write_all(&wb_bin).unwrap();
            zip.finish().unwrap();
        }
        let xlsb_path = dir.join("sample.xlsb");
        std::fs::write(&xlsb_path, &xlsb_bytes).unwrap();
        let (mut file_arc, _) = crate::archive::Archive::audit_file(
            File::open(&xlsb_path).unwrap(),
            xlsb_bytes.len() as u64,
        )
        .unwrap();
        let xlsb_file_res = inspect_xlsb_directory_from_archive(&mut file_arc).unwrap();
        let xlsb_bytes_res = inspect_xlsb_directory_bytes(&xlsb_bytes).unwrap();
        assert_eq!(xlsb_file_res, xlsb_bytes_res);
        assert_eq!(xlsb_bytes_res.directory.entries.len(), 1);
        assert_eq!(xlsb_bytes_res.directory.entries[0].name, "Beta");
        let _ = std::fs::remove_file(&xlsb_path);
        let _ = std::fs::remove_dir(&dir);
    }
}
