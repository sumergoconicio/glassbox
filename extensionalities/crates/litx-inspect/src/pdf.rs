//! Module: glassbox-inspect pure-Rust PDF structural inspection and extraction adapter.
//! File: pdf.rs.
//! Responsibility: Inspect PDF structure (`lopdf`), enforce ratified byte, object-stream,
//! and structural bounds, resolve physical page selection, extract per-page Markdown via
//! `pdf-inspector`, project untrusted GFM through [`crate::pdf_gfm`], and classify verified
//! blank versus OCR-needed physical page slots without PDFium or local OCR models.

use crate::office_admission::TerminalOutcome;
use crate::reports::{
    Completeness, ContentOrigin, ContentUnit, ContentUnitStatus, Diagnostic, DiagnosticSeverity,
    DiagnosticStage, DocumentMetadata, EmbeddedMetadataField, EncryptionStatus,
    ExtractionProvenance, FactSource, NativePageSignal, NativeSelection, NativeUnit,
    OcrRecommendation, PdfDocumentSignals, SupportStatus, TextLayerStatus,
};
use crate::rich_projection::{RichCompanion, SourceBudget, budget_unit_fragment};
use crate::{InspectOptions, InspectReport, xml};
use flate2::read::ZlibDecoder;
use lopdf::{Dictionary, Document, Error as LopdfError, LoadOptions, Object, ObjectId};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Read;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

/// Native aggregate concurrent PDF byte ceiling (256 MiB).
pub const MAX_PDF_BYTES_NATIVE: u64 = 256 << 20;
/// Browser/WASM default PDF byte ceiling (64 MiB).
pub const DEFAULT_PDF_BYTES_WASM: u64 = 64 << 20;
/// Browser/WASM maximum caller-override PDF byte ceiling (256 MiB).
pub const MAX_PDF_BYTES_WASM_OVERRIDE: u64 = 256 << 20;

/// Maximum expanded bytes permitted for any single `/ObjStm` stream (16 MiB).
pub(crate) const MAX_SINGLE_OBJSTM_EXPANDED_BYTES: usize = 16 << 20;
/// Maximum cumulative expanded bytes across all `/ObjStm` streams in one PDF (64 MiB).
pub(crate) const MAX_TOTAL_OBJSTM_EXPANDED_BYTES: usize = 64 << 20;
/// Maximum cumulative decoded stream bytes checked during preflight (256 MiB native / 128 MiB wasm32).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const MAX_TOTAL_DECODED_STREAM_BYTES: usize = 256 << 20;
#[cfg(target_arch = "wasm32")]
pub(crate) const MAX_TOTAL_DECODED_STREAM_BYTES: usize = 128 << 20;
/// Maximum expansion ratio for `/ObjStm` streams larger than [`OBJSTM_RATIO_MIN_COMPRESSED_BYTES`].
pub(crate) const OBJSTM_RATIO_GUARD: usize = 100;
/// Compressed size threshold (64 KiB) above which [`OBJSTM_RATIO_GUARD`] applies.
pub(crate) const OBJSTM_RATIO_MIN_COMPRESSED_BYTES: usize = 65_536;

/// Maximum physical pages admitted in one PDF document.
pub(crate) const MAX_PAGES: usize = 4096;
/// Maximum selected physical pages permitted in one extraction request.
pub(crate) const MAX_SELECTED_PAGES_PER_REQUEST: usize = 4096;
/// Maximum `/Pages` tree recursion depth.
pub(crate) const MAX_PAGE_TREE_DEPTH: usize = 64;
/// Maximum indirect objects admitted in xref / document tables.
pub(crate) const MAX_XREF_INDIRECT_OBJECTS: usize = 100_000;
/// Maximum structural tree nodes visited across `/Pages` and `/PageLabels` walks.
pub(crate) const MAX_STRUCTURAL_VISITED_NODES: usize = 65_536;
/// Maximum `/PageLabels` number tree depth.
pub(crate) const MAX_PAGE_LABEL_TREE_DEPTH: usize = 32;
/// Maximum `/PageLabels` segment entries retained.
pub(crate) const MAX_PAGE_LABEL_SEGMENTS: usize = 4096;
/// Maximum Unicode scalar characters retained per formatted page label.
pub(crate) const MAX_PAGE_LABEL_CHARS: usize = 64;
/// Maximum Unicode scalar characters retained per allowlisted `/Info` value.
pub(crate) const MAX_INFO_VALUE_CHARS: usize = 1024;
/// Cumulative cap on extracted PDF Markdown bytes across selected pages (64 MiB).
pub(crate) const MAX_EXTRACTED_TEXT_BYTES: usize = 64 << 20;
/// Maximum annotations checked on one page while verifying blankness.
const MAX_BLANK_CHECK_ANNOTS: usize = 1024;
/// Maximum decoded bytes inspected when checking whether a `/Contents` stream is whitespace-only.
const MAX_BLANK_CHECK_CONTENT_BYTES: usize = 4096;

/// Pure-Rust summary of PDF document properties (transitional report field).
#[derive(Debug, Clone, Default, Serialize)]
pub struct PdfDocumentSummary {
    pub version: Option<String>,
    pub title: Option<String>,
    pub author: Option<String>,
    pub subject: Option<String>,
    pub keywords: Option<String>,
    pub creator: Option<String>,
    pub producer: Option<String>,
    pub creation_date: Option<String>,
    pub mod_date: Option<String>,
    pub page_count: usize,
}

/// Pure-Rust legacy-compatible PDF analysis summary attached to [`InspectReport`].
#[derive(Debug, Serialize)]
pub struct PdfAnalysis {
    pub digital_signal: &'static str,
    pub identification_pages: Vec<PdfPageSignal>,
    pub preview_complete: bool,
    pub basis: &'static str,
    pub metadata: PdfDocumentSummary,
    pub geometry: Vec<PdfGeometry>,
    pub text_complete: bool,
}

/// Per-page signal retained in [`PdfAnalysis`].
#[derive(Debug, Serialize)]
pub struct PdfPageSignal {
    pub page_number: usize,
    pub text_layer: &'static str,
    pub native_chars: usize,
    pub needs_ocr: bool,
    pub ocr_status: &'static str,
}

/// Page geometry in PDF default user-space points (72 pt = 1 inch, scaled by `/UserUnit`).
#[derive(Debug, Clone, Copy, Serialize)]
pub struct PdfGeometry {
    pub page_number: usize,
    pub width_points: f32,
    pub height_points: f32,
}

/// Mutable utilization state tracked by [`PdfByteBudget`].
#[derive(Default)]
struct PdfBudgetState {
    in_use: u64,
    peak_in_use: u64,
}

/// Explicit aggregate memory budget capping concurrent in-memory PDF byte staging across callers.
///
/// Native builds enforce a 256 MiB aggregate ceiling with condvar-bounded waiting;
/// `wasm32` builds enforce non-blocking checks against the configured ceiling.
pub(crate) struct PdfByteBudget {
    limit: u64,
    state: std::sync::Mutex<PdfBudgetState>,
    #[cfg(not(target_arch = "wasm32"))]
    available: std::sync::Condvar,
}

impl PdfByteBudget {
    /// Creates an aggregate PDF byte budget capped at `limit` bytes.
    ///
    /// Accepts `limit`. Returns a zero-utilization [`PdfByteBudget`]. Cannot fail.
    pub(crate) fn new(limit: u64) -> Self {
        Self {
            limit,
            state: std::sync::Mutex::new(PdfBudgetState::default()),
            #[cfg(not(target_arch = "wasm32"))]
            available: std::sync::Condvar::new(),
        }
    }

    /// Returns the process-wide aggregate PDF byte budget.
    ///
    /// Accepts no parameters. Native and WASM share the 256 MiB aggregate ceiling
    /// (with per-request browser defaults enforced separately at the byte admission boundary).
    pub(crate) fn global() -> &'static Self {
        static GLOBAL: std::sync::OnceLock<PdfByteBudget> = std::sync::OnceLock::new();
        GLOBAL.get_or_init(|| Self::new(MAX_PDF_BYTES_NATIVE))
    }

    /// Reserves `bytes` against this aggregate budget, returning a RAII guard released on drop.
    ///
    /// Accepts `bytes` to reserve. Fails immediately with a budget error when `bytes > limit`
    /// (or when non-blocking WASM admission cannot fit `bytes`). On native hosts, waits for
    /// concurrent reservations to release before proceeding.
    pub(crate) fn reserve(&self, bytes: u64) -> Result<PdfByteReservation<'_>, PdfAdapterError> {
        if bytes > self.limit {
            return Err(PdfAdapterError::SafetyLimit(format!(
                "PDF byte budget exceeded: requested {bytes} bytes exceeds aggregate cap of {} bytes",
                self.limit
            )));
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        #[cfg(not(target_arch = "wasm32"))]
        while guard.in_use.saturating_add(bytes) > self.limit {
            guard = self
                .available
                .wait(guard)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        #[cfg(target_arch = "wasm32")]
        if guard.in_use.saturating_add(bytes) > self.limit {
            return Err(PdfAdapterError::SafetyLimit(format!(
                "PDF byte budget exceeded: {} active + {bytes} requested exceeds cap of {} bytes",
                guard.in_use, self.limit
            )));
        }
        guard.in_use = guard.in_use.saturating_add(bytes);
        if guard.in_use > guard.peak_in_use {
            guard.peak_in_use = guard.in_use;
        }
        Ok(PdfByteReservation {
            budget: self,
            reserved: bytes,
        })
    }

    #[cfg(test)]
    fn in_use(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .in_use
    }

    #[cfg(test)]
    fn peak_in_use(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .peak_in_use
    }
}

/// RAII reservation guard against a [`PdfByteBudget`], always releasing on success, error, or drop.
pub(crate) struct PdfByteReservation<'a> {
    budget: &'a PdfByteBudget,
    reserved: u64,
}

impl PdfByteReservation<'_> {
    /// Non-blocking growth of an active reservation to cover allocator capacity rounding.
    #[cfg(not(target_arch = "wasm32"))]
    fn sync_capacity(&mut self, actual_capacity: u64) -> Result<(), PdfAdapterError> {
        if actual_capacity <= self.reserved {
            return Ok(());
        }
        let additional = actual_capacity - self.reserved;
        let mut guard = self
            .budget
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let next = guard.in_use.checked_add(additional).ok_or_else(|| {
            PdfAdapterError::SafetyLimit("PDF aggregate byte budget overflow".into())
        })?;
        if next > self.budget.limit {
            return Err(PdfAdapterError::SafetyLimit(format!(
                "PDF byte budget exceeded: capacity {actual_capacity} exceeds aggregate cap of {} bytes",
                self.budget.limit
            )));
        }
        guard.in_use = next;
        if guard.in_use > guard.peak_in_use {
            guard.peak_in_use = guard.in_use;
        }
        self.reserved = actual_capacity;
        Ok(())
    }
}

impl Drop for PdfByteReservation<'_> {
    fn drop(&mut self) {
        let mut guard = self
            .budget
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.in_use = guard.in_use.saturating_sub(self.reserved);
        self.reserved = 0;
        #[cfg(not(target_arch = "wasm32"))]
        self.budget.available.notify_all();
    }
}

/// Typed internal error distinguishing safety-limit rejections from parse/I/O failures.
#[derive(Debug, Clone)]
pub(crate) enum PdfAdapterError {
    SafetyLimit(String),
    Parse(String),
    #[cfg(not(target_arch = "wasm32"))]
    Io(String),
}

impl PdfAdapterError {
    fn message(&self) -> &str {
        match self {
            Self::SafetyLimit(m) | Self::Parse(m) => m,
            #[cfg(not(target_arch = "wasm32"))]
            Self::Io(m) => m,
        }
    }
}

impl std::fmt::Display for PdfAdapterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for PdfAdapterError {}

/// Reads a pinned native PDF file descriptor into a single fixed-capacity buffer under
/// [`PdfByteBudget`], detecting in-place growth past `file_len` with a 1-byte probe.
#[cfg(not(target_arch = "wasm32"))]
fn read_admitted_pdf_bytes<'a>(
    file: &mut std::fs::File,
    file_len: u64,
    cap_bytes: u64,
    budget: &'a PdfByteBudget,
) -> Result<(Vec<u8>, PdfByteReservation<'a>), PdfAdapterError> {
    use std::io::{Seek, SeekFrom};

    let effective_cap = cap_bytes.min(budget.limit);
    if file_len > effective_cap {
        return Err(PdfAdapterError::SafetyLimit(format!(
            "PDF input size {file_len} exceeds byte cap exceeded limit of {effective_cap} bytes"
        )));
    }
    let exact_len = usize::try_from(file_len)
        .map_err(|_| PdfAdapterError::SafetyLimit("PDF buffer length overflow".into()))?;
    let mut reservation = budget.reserve(file_len)?;

    file.seek(SeekFrom::Start(0))
        .map_err(|e| PdfAdapterError::Io(e.to_string()))?;
    let mut bytes = Vec::new();
    if exact_len > 0 {
        bytes.try_reserve_exact(exact_len).map_err(|_| {
            PdfAdapterError::SafetyLimit("PDF buffer allocation cap exceeded".into())
        })?;
        reservation.sync_capacity(bytes.capacity() as u64)?;
        bytes.resize(exact_len, 0);
    }

    let mut total_read = 0usize;
    while total_read < exact_len {
        let n = file
            .read(&mut bytes[total_read..])
            .map_err(|e| PdfAdapterError::Io(e.to_string()))?;
        if n == 0 {
            bytes.truncate(total_read);
            break;
        }
        total_read += n;
    }

    let mut extra = [0u8; 1];
    if file
        .read(&mut extra)
        .map_err(|e| PdfAdapterError::Io(e.to_string()))?
        != 0
    {
        drop(bytes);
        drop(reservation);
        return Err(PdfAdapterError::SafetyLimit(
            "PDF source grew in place beyond byte reservation cap exceeded".into(),
        ));
    }

    Ok((bytes, reservation))
}

/// Pre-load structural and decompression guard run on raw PDF bytes before `lopdf` or `pdf-inspector`.
///
/// Enforces:
/// - `%PDF-` header presence within the first 1024 bytes
/// - Traditional `xref` and `/XRef` stream object count bounds (`MAX_XREF_INDIRECT_OBJECTS`)
/// - Streaming Flate decompression limits for `/ObjStm` streams (`MAX_SINGLE_OBJSTM_EXPANDED_BYTES`,
///   `MAX_TOTAL_OBJSTM_EXPANDED_BYTES`, `OBJSTM_RATIO_GUARD` above 64 KiB) and total decoded
///   non-image streams (`MAX_TOTAL_DECODED_STREAM_BYTES`), without retaining decompressed payloads.
///
/// Verified top-level `/Subtype /Image` XObjects (neither `/Type /ObjStm` nor `/Type /XRef`, with
/// `/Width` and `/Height`) are skipped here because text-only `inspect` and `extract` never decode
/// raster bitmaps; post-load structural inspection still enforces the remaining decoded-stream
/// budget on any stream referenced in a text/content/metadata role that spoofs `/Subtype /Image`.
///
/// Returns cumulative non-image decoded stream bytes accounted for during preflight.
pub(crate) fn preflight_pdf_bounds(bytes: &[u8]) -> Result<usize, PdfAdapterError> {
    let header_window = &bytes[..bytes.len().min(1024)];
    if !header_window.windows(5).any(|w| w == b"%PDF-") {
        return Err(PdfAdapterError::Parse("missing %PDF- file header".into()));
    }

    // 1. Bounded scan of traditional `xref` tables for declared indirect object counts.
    check_raw_xref_bounds(bytes)?;

    // 2. Bounded scan of `stream` ... `endstream` payloads for `/ObjStm`, `/XRef`, and Flate bombs.
    let mut total_objstm_expanded: usize = 0;
    let mut total_decoded_streams: usize = 0;
    let mut total_objstm_declared_objects: usize = 0;
    let mut pos = 0usize;
    let mut scratch = [0u8; 16 * 1024];

    while let Some(rel) = find_subslice(&bytes[pos..], b"stream") {
        let kw_pos = pos + rel;
        let after_kw = kw_pos + 6;
        // Must not be preceded by `end` (i.e. `endstream`) or identifier byte.
        let prev_ok =
            kw_pos == 0 || bytes[kw_pos - 1] == b'>' || is_pdf_whitespace(bytes[kw_pos - 1]);
        if !prev_ok || after_kw >= bytes.len() {
            pos = after_kw;
            continue;
        }
        // Per PDF 1.7 §7.3.8.1, `stream` must be followed by `\r\n` or `\n`.
        let data_start = if bytes.get(after_kw..after_kw + 2) == Some(b"\r\n") {
            after_kw + 2
        } else if bytes.get(after_kw) == Some(&b'\n') {
            after_kw + 1
        } else {
            pos = after_kw;
            continue;
        };

        // Inspect preceding dictionary slice (bounded 4 KiB window before `stream`).
        let dict_window_start = kw_pos.saturating_sub(4096);
        let dict_slice = extract_preceding_dict(&bytes[dict_window_start..kw_pos]);
        let is_objstm = dict_slice.is_some_and(|d| dict_has_type_name(d, b"ObjStm"));
        let is_xref = dict_slice.is_some_and(|d| dict_has_type_name(d, b"XRef"));
        let is_flate = dict_slice.is_some_and(dict_mentions_flate);
        let is_image_xobject =
            !is_objstm && !is_xref && dict_slice.is_some_and(dict_is_top_level_image_xobject);

        if (is_objstm || is_xref)
            && let Some(dict) = dict_slice
            && let Some(cols) = parse_direct_dict_usize(dict, b"/Columns")
        {
            let colors = parse_direct_dict_usize(dict, b"/Colors").unwrap_or(1);
            let max_row = cols.checked_mul(colors).and_then(|v| v.checked_mul(4));
            if max_row.is_none_or(|b| b > MAX_SINGLE_OBJSTM_EXPANDED_BYTES) {
                return Err(PdfAdapterError::SafetyLimit(format!(
                    "PDF structural stream /DecodeParms /Columns ({cols}) exceeds predictor scratch cap ({MAX_SINGLE_OBJSTM_EXPANDED_BYTES} bytes)"
                )));
            }
        }
        if is_xref
            && let Some(dict) = dict_slice
            && let Some(size) = parse_direct_dict_usize(dict, b"/Size")
            && size > MAX_XREF_INDIRECT_OBJECTS
        {
            return Err(PdfAdapterError::SafetyLimit(format!(
                "PDF /XRef /Size {size} exceeds indirect object cap exceeded ({MAX_XREF_INDIRECT_OBJECTS})"
            )));
        }
        if is_objstm
            && let Some(dict) = dict_slice
            && let Some(n) = parse_direct_dict_usize(dict, b"/N")
        {
            total_objstm_declared_objects = total_objstm_declared_objects.saturating_add(n);
            if total_objstm_declared_objects > MAX_XREF_INDIRECT_OBJECTS {
                return Err(PdfAdapterError::SafetyLimit(format!(
                    "PDF /ObjStm declared object count exceeds cap exceeded ({MAX_XREF_INDIRECT_OBJECTS})"
                )));
            }
        }

        // Determine compressed slice end: prefer valid direct `/Length` if present and matching `endstream`.
        let direct_len = dict_slice.and_then(|d| parse_direct_dict_usize(d, b"/Length"));
        let data_end = if let Some(len) = direct_len
            && let Some(end) = data_start.checked_add(len)
            && end <= bytes.len()
        {
            end
        } else if let Some(end_rel) = find_subslice(&bytes[data_start..], b"endstream") {
            trim_stream_trailing_eol(&bytes[data_start..data_start + end_rel]).len() + data_start
        } else {
            bytes.len()
        };

        if is_flate && !is_image_xobject && data_end > data_start {
            let compressed = &bytes[data_start..data_end];
            let compressed_len = compressed.len();
            let single_cap = if is_objstm {
                MAX_SINGLE_OBJSTM_EXPANDED_BYTES
            } else {
                MAX_TOTAL_DECODED_STREAM_BYTES.saturating_sub(total_decoded_streams)
            };
            let ratio_cap = if is_objstm && compressed_len > OBJSTM_RATIO_MIN_COMPRESSED_BYTES {
                compressed_len.saturating_mul(OBJSTM_RATIO_GUARD)
            } else {
                usize::MAX
            };
            let remaining_objstm = if is_objstm {
                MAX_TOTAL_OBJSTM_EXPANDED_BYTES.saturating_sub(total_objstm_expanded)
            } else {
                usize::MAX
            };
            let remaining_total =
                MAX_TOTAL_DECODED_STREAM_BYTES.saturating_sub(total_decoded_streams);
            let effective_limit = single_cap
                .min(ratio_cap)
                .min(remaining_objstm)
                .min(remaining_total);

            match bounded_zlib_count(compressed, effective_limit, &mut scratch) {
                Ok(expanded) => {
                    total_decoded_streams = total_decoded_streams.saturating_add(expanded);
                    if is_objstm {
                        total_objstm_expanded = total_objstm_expanded.saturating_add(expanded);
                    }
                }
                Err(ZlibBoundError::CapExceeded(expanded)) => {
                    if is_objstm {
                        if compressed_len > OBJSTM_RATIO_MIN_COMPRESSED_BYTES
                            && expanded > compressed_len.saturating_mul(OBJSTM_RATIO_GUARD)
                        {
                            return Err(PdfAdapterError::SafetyLimit(format!(
                                "PDF /ObjStm compression ratio guard exceeded ({expanded} expanded from {compressed_len} bytes; cap exceeded)"
                            )));
                        }
                        return Err(PdfAdapterError::SafetyLimit(format!(
                            "PDF /ObjStm decompression cap exceeded ({expanded} bytes expanded; single limit {MAX_SINGLE_OBJSTM_EXPANDED_BYTES}, total limit {MAX_TOTAL_OBJSTM_EXPANDED_BYTES})"
                        )));
                    }
                    return Err(PdfAdapterError::SafetyLimit(format!(
                        "PDF decoded stream byte cap exceeded ({MAX_TOTAL_DECODED_STREAM_BYTES} bytes)"
                    )));
                }
                Err(ZlibBoundError::InvalidStream) => {
                    // Encrypted or non-standard stream: let lopdf handle decryption or parse errors.
                }
            }
        }

        pos = data_end.max(data_start);
    }

    Ok(total_decoded_streams)
}

/// Checks traditional `xref` table subsection headers for excessive indirect object counts.
fn check_raw_xref_bounds(bytes: &[u8]) -> Result<(), PdfAdapterError> {
    let mut total_entries: usize = 0;
    let mut pos = 0usize;
    while let Some(rel) = find_subslice(&bytes[pos..], b"xref") {
        let kw_pos = pos + rel;
        let after = kw_pos + 4;
        let prev_ok = kw_pos == 0 || matches!(bytes[kw_pos - 1], b'\r' | b'\n' | b' ' | b'\t');
        let next_ok = matches!(bytes.get(after), Some(b'\r' | b'\n' | b' ' | b'\t'));
        if !prev_ok || !next_ok {
            pos = after;
            continue;
        }
        // Skip whitespace after `xref` and scan subsection header pairs `start count`.
        let mut cursor = after;
        let mut subsections = 0usize;
        while cursor < bytes.len() && subsections < 1024 {
            while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
                cursor += 1;
            }
            if bytes[cursor..].starts_with(b"trailer") || cursor >= bytes.len() {
                break;
            }
            let Some((_, next_after_start)) = read_ascii_usize(bytes, cursor) else {
                break;
            };
            let mut ws = next_after_start;
            while ws < bytes.len() && matches!(bytes[ws], b' ' | b'\t') {
                ws += 1;
            }
            let Some((count, next_after_count)) = read_ascii_usize(bytes, ws) else {
                break;
            };
            total_entries = total_entries.saturating_add(count);
            if total_entries > MAX_XREF_INDIRECT_OBJECTS {
                return Err(PdfAdapterError::SafetyLimit(format!(
                    "PDF xref entry count {total_entries} exceeds indirect object cap exceeded ({MAX_XREF_INDIRECT_OBJECTS})"
                )));
            }
            subsections += 1;
            // Advance past the subsection header line and skip `count * 20` bytes if bounded.
            cursor = next_after_count;
            while cursor < bytes.len() && matches!(bytes[cursor], b' ' | b'\t' | b'\r' | b'\n') {
                cursor += 1;
            }
            cursor = cursor.saturating_add(count.saturating_mul(20));
        }
        pos = after;
    }
    Ok(())
}

enum ZlibBoundError {
    CapExceeded(usize),
    InvalidStream,
}

/// Counts exact decompressed bytes of a zlib/Flate stream without retaining output, stopping past `limit`.
fn bounded_zlib_count(
    compressed: &[u8],
    limit: usize,
    scratch: &mut [u8],
) -> Result<usize, ZlibBoundError> {
    let mut decoder = ZlibDecoder::new(compressed);
    let mut total = 0usize;
    loop {
        match decoder.read(scratch) {
            Ok(0) => return Ok(total),
            Ok(n) => {
                total = total.saturating_add(n);
                if total > limit {
                    return Err(ZlibBoundError::CapExceeded(total));
                }
            }
            Err(_) => return Err(ZlibBoundError::InvalidStream),
        }
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// ISO 32000-1 §7.2.2 PDF whitespace characters (includes NUL `0x00`).
fn is_pdf_whitespace(b: u8) -> bool {
    matches!(b, b'\0' | b'\t' | b'\n' | b'\x0C' | b'\r' | b' ')
}

/// Forward token-aware matcher for a balanced PDF dictionary `<< ... >>`, skipping literal
/// strings, hex strings, and `%` comments. Returns the exact byte length of the balanced dict.
fn match_balanced_pdf_dict(slice: &[u8]) -> Option<usize> {
    if !slice.starts_with(b"<<") {
        return None;
    }
    let mut i = 2usize;
    let mut depth = 1usize;
    while i < slice.len() && depth > 0 {
        match slice[i] {
            b'(' => i = skip_pdf_literal_string(slice, i)?,
            b'%' => {
                let next = skip_pdf_ws_and_comments(slice, i);
                if next <= i {
                    return None;
                }
                i = next;
            }
            b'<' if slice.get(i + 1) == Some(&b'<') => {
                depth += 1;
                i += 2;
            }
            b'>' if slice.get(i + 1) == Some(&b'>') => {
                depth -= 1;
                i += 2;
            }
            b'<' => {
                i += 1;
                while i < slice.len() && slice[i] != b'>' {
                    i += 1;
                }
                if i >= slice.len() {
                    return None;
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    (depth == 0).then_some(i)
}

/// Token-aware extraction of the outermost balanced `<< ... >>` dictionary immediately preceding
/// `stream`, allowing ISO 32000-1 PDF whitespace (including NUL) and `%` comments between `>>`
/// and `stream`, and ignoring `<<` / `>>` or keywords inside strings or comments.
fn extract_preceding_dict(window: &[u8]) -> Option<&[u8]> {
    let mut i = 0usize;
    while i + 1 < window.len() {
        match window[i] {
            b'(' => {
                i = skip_pdf_literal_string(window, i).unwrap_or(window.len());
            }
            b'%' => {
                let next = skip_pdf_ws_and_comments(window, i);
                i = next.max(i + 1);
            }
            b'<' if window.get(i + 1) == Some(&b'<') => {
                if let Some(dict_len) = match_balanced_pdf_dict(&window[i..]) {
                    let dict_end = i + dict_len;
                    if skip_pdf_ws_and_comments(window, dict_end) == window.len() {
                        return Some(&window[i..dict_end]);
                    }
                    i = dict_end;
                } else {
                    i += 2;
                }
            }
            _ => i += 1,
        }
    }
    None
}

fn is_pdf_name_delimiter(b: u8) -> bool {
    is_pdf_whitespace(b)
        || matches!(
            b,
            b'/' | b'<' | b'>' | b'[' | b']' | b'(' | b')' | b'{' | b'}' | b'%'
        )
}

fn decode_pdf_name_equals(raw_name: &[u8], target: &[u8]) -> bool {
    if !raw_name.contains(&b'#') {
        return raw_name == target;
    }
    let mut decoded = Vec::with_capacity(raw_name.len());
    let mut i = 0usize;
    while i < raw_name.len() {
        if raw_name[i] == b'#'
            && i + 2 < raw_name.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(raw_name[i + 1]), hex_nibble(raw_name[i + 2]))
        {
            decoded.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        decoded.push(raw_name[i]);
        i += 1;
    }
    decoded == target
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn skip_pdf_ws_and_comments(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() {
        if is_pdf_whitespace(bytes[i]) {
            i += 1;
        } else if bytes[i] == b'%' {
            while i < bytes.len() && !matches!(bytes[i], b'\r' | b'\n') {
                i += 1;
            }
        } else {
            break;
        }
    }
    i
}

fn read_pdf_name_token(bytes: &[u8], slash_pos: usize) -> Option<(&[u8], usize)> {
    if bytes.get(slash_pos) != Some(&b'/') {
        return None;
    }
    let start = slash_pos + 1;
    let end = bytes[start..]
        .iter()
        .position(|&b| is_pdf_name_delimiter(b))
        .map(|o| start + o)
        .unwrap_or(bytes.len());
    Some((&bytes[start..end], end))
}

fn skip_pdf_literal_string(bytes: &[u8], start: usize) -> Option<usize> {
    if bytes.get(start) != Some(&b'(') {
        return None;
    }
    let mut i = start + 1;
    let mut depth = 1usize;
    while i < bytes.len() && depth > 0 {
        match bytes[i] {
            b'\\' => {
                if i + 1 >= bytes.len() {
                    return None;
                }
                i += 2;
            }
            b'(' => {
                depth += 1;
                i += 1;
            }
            b')' => {
                depth -= 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    (depth == 0).then_some(i)
}

fn is_valid_pdf_uint(tok: &[u8]) -> bool {
    !tok.is_empty() && tok.iter().all(|b| b.is_ascii_digit())
}

fn is_valid_pdf_number(tok: &[u8]) -> bool {
    let body = tok
        .strip_prefix(b"+")
        .or_else(|| tok.strip_prefix(b"-"))
        .unwrap_or(tok);
    if body.is_empty() {
        return false;
    }
    let mut digits = 0usize;
    let mut dots = 0usize;
    for &b in body {
        if b.is_ascii_digit() {
            digits += 1;
        } else if b == b'.' {
            dots += 1;
            if dots > 1 {
                return false;
            }
        } else {
            return false;
        }
    }
    digits > 0
}

fn is_valid_pdf_positive_int_or_ref(tokens: &[&[u8]]) -> bool {
    match tokens {
        [t0] => {
            let body = t0.strip_prefix(b"+").unwrap_or(t0);
            is_valid_pdf_uint(body) && body.iter().any(|&b| b != b'0')
        }
        [t0, t1, t2] => {
            is_valid_pdf_uint(t0)
                && t0.iter().any(|&b| b != b'0')
                && is_valid_pdf_uint(t1)
                && *t2 == b"R"
        }
        _ => false,
    }
}

fn skip_pdf_scalar_or_ref(bytes: &[u8], start: usize) -> Option<(usize, [&[u8]; 3], usize)> {
    let mut i = start;
    let mut tokens: [&[u8]; 3] = [b"", b"", b""];
    let mut token_count = 0usize;
    while i < bytes.len() {
        i = skip_pdf_ws_and_comments(bytes, i);
        if i >= bytes.len() || bytes[i] == b'/' || bytes.get(i..i + 2) == Some(b">>") {
            break;
        }
        if is_pdf_name_delimiter(bytes[i]) {
            return None;
        }
        let token_start = i;
        while i < bytes.len() && !is_pdf_name_delimiter(bytes[i]) {
            i += 1;
        }
        if i <= token_start || token_count >= 3 {
            return None;
        }
        tokens[token_count] = &bytes[token_start..i];
        token_count += 1;
    }
    let valid = match token_count {
        1 => {
            let t0 = tokens[0];
            t0 == b"true" || t0 == b"false" || t0 == b"null" || is_valid_pdf_number(t0)
        }
        3 => is_valid_pdf_positive_int_or_ref(&tokens[..3]),
        _ => false,
    };
    valid.then_some((i, tokens, token_count))
}
fn skip_pdf_dict_value(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = skip_pdf_ws_and_comments(bytes, start);
    if i >= bytes.len() {
        return None;
    }
    match bytes[i] {
        b'/' => read_pdf_name_token(bytes, i).map(|(_, end)| end),
        b'(' => skip_pdf_literal_string(bytes, i),
        b'<' if bytes.get(i + 1) == Some(&b'<') => {
            match_balanced_pdf_dict(&bytes[i..]).map(|len| i + len)
        }
        b'<' => {
            i += 1;
            while i < bytes.len() && bytes[i] != b'>' {
                i += 1;
            }
            (i < bytes.len()).then_some(i + 1)
        }
        b'[' => {
            i += 1;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                match bytes[i] {
                    b'(' => i = skip_pdf_literal_string(bytes, i)?,
                    b'%' => {
                        let next = skip_pdf_ws_and_comments(bytes, i);
                        if next <= i {
                            return None;
                        }
                        i = next;
                    }
                    b'[' => {
                        depth += 1;
                        i += 1;
                    }
                    b']' => {
                        depth -= 1;
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            (depth == 0).then_some(i)
        }
        b']' | b')' | b'>' | b'{' | b'}' => None,
        _ => skip_pdf_scalar_or_ref(bytes, i).map(|(end, _, _)| end),
    }
}

/// Checks whether a raw PDF stream dictionary represents a top-level `/Subtype /Image` XObject.
///
/// Walks only top-level `Key Value` entries inside `<< ... >>` (skipping nested dictionaries,
/// arrays, strings, and comments), canonicalizes legal PDF `#XX` name escapes identically to
/// `lopdf`, validates scalar/indirect-reference grammar (including positive integer or indirect
/// `/Width` and `/Height`), and fails closed on malformed syntax or structural-stream keys
/// (`/First`, `/W`, or any `/Type` other than `/XObject`).
fn dict_is_top_level_image_xobject(dict: &[u8]) -> bool {
    let Some(inner) = dict.strip_prefix(b"<<").and_then(|d| d.strip_suffix(b">>")) else {
        return false;
    };
    let mut has_subtype_image = false;
    let mut has_width = false;
    let mut has_height = false;
    let mut i = 0usize;
    while i < inner.len() {
        i = skip_pdf_ws_and_comments(inner, i);
        if i >= inner.len() {
            break;
        }
        let Some((raw_key, after_key)) = read_pdf_name_token(inner, i) else {
            return false;
        };
        let val_start = skip_pdf_ws_and_comments(inner, after_key);
        if val_start >= inner.len() {
            return false;
        }
        if decode_pdf_name_equals(raw_key, b"Type") {
            let Some((raw_val, after_val)) = read_pdf_name_token(inner, val_start) else {
                return false;
            };
            if !decode_pdf_name_equals(raw_val, b"XObject") {
                return false;
            }
            i = after_val;
            continue;
        }
        if decode_pdf_name_equals(raw_key, b"First") || decode_pdf_name_equals(raw_key, b"W") {
            return false;
        }
        if decode_pdf_name_equals(raw_key, b"Subtype") {
            let Some((raw_val, after_val)) = read_pdf_name_token(inner, val_start) else {
                return false;
            };
            if decode_pdf_name_equals(raw_val, b"Image") {
                has_subtype_image = true;
            } else {
                return false;
            }
            i = after_val;
            continue;
        }
        if decode_pdf_name_equals(raw_key, b"Width") {
            let Some((next, tokens, count)) = skip_pdf_scalar_or_ref(inner, val_start) else {
                return false;
            };
            if !is_valid_pdf_positive_int_or_ref(&tokens[..count]) {
                return false;
            }
            has_width = true;
            i = next;
            continue;
        }
        if decode_pdf_name_equals(raw_key, b"Height") {
            let Some((next, tokens, count)) = skip_pdf_scalar_or_ref(inner, val_start) else {
                return false;
            };
            if !is_valid_pdf_positive_int_or_ref(&tokens[..count]) {
                return false;
            }
            has_height = true;
            i = next;
            continue;
        }
        let Some(next) = skip_pdf_dict_value(inner, val_start) else {
            return false;
        };
        if next <= val_start {
            return false;
        }
        i = next;
    }
    has_subtype_image && has_width && has_height
}

fn dict_has_type_name(dict: &[u8], target_name: &[u8]) -> bool {
    let mut pos = 0usize;
    while pos < dict.len() {
        let Some(rel) = dict[pos..].iter().position(|&b| b == b'/') else {
            break;
        };
        let slash = pos + rel;
        let Some((raw_key, after_key)) = read_pdf_name_token(dict, slash) else {
            pos = slash + 1;
            continue;
        };
        if decode_pdf_name_equals(raw_key, b"Type") {
            let val_start = skip_pdf_ws_and_comments(dict, after_key);
            if let Some((raw_val, _)) = read_pdf_name_token(dict, val_start)
                && decode_pdf_name_equals(raw_val, target_name)
            {
                return true;
            }
        }
        pos = after_key;
    }
    false
}

fn dict_mentions_flate(dict: &[u8]) -> bool {
    let mut pos = 0usize;
    while pos < dict.len() {
        let Some(rel) = dict[pos..].iter().position(|&b| b == b'/') else {
            break;
        };
        let slash = pos + rel;
        let Some((raw_name, after_name)) = read_pdf_name_token(dict, slash) else {
            pos = slash + 1;
            continue;
        };
        if decode_pdf_name_equals(raw_name, b"FlateDecode")
            || decode_pdf_name_equals(raw_name, b"Fl")
        {
            return true;
        }
        pos = after_name;
    }
    false
}

fn parse_direct_dict_usize(dict: &[u8], key: &[u8]) -> Option<usize> {
    let mut pos = 0usize;
    while let Some(rel) = find_subslice(&dict[pos..], key) {
        let mut cursor = pos + rel + key.len();
        if cursor < dict.len() && !is_pdf_whitespace(dict[cursor]) && dict[cursor] != b'%' {
            pos = cursor;
            continue;
        }
        cursor = skip_pdf_ws_and_comments(dict, cursor);
        if let Some((value, next)) = read_ascii_usize(dict, cursor) {
            // Make sure it's NOT an indirect reference (`N G R`)!
            let ws = skip_pdf_ws_and_comments(dict, next);
            if let Some((_, after_gen)) = read_ascii_usize(dict, ws) {
                let ws2 = skip_pdf_ws_and_comments(dict, after_gen);
                if dict.get(ws2) == Some(&b'R') {
                    return None;
                }
            }
            return Some(value);
        }
        pos = cursor;
    }
    None
}

fn read_ascii_usize(bytes: &[u8], start: usize) -> Option<(usize, usize)> {
    let mut i = start;
    let mut acc: usize = 0;
    let mut digits = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        acc = acc
            .checked_mul(10)?
            .checked_add((bytes[i] - b'0') as usize)?;
        i += 1;
        digits += 1;
    }
    (digits > 0).then_some((acc, i))
}

fn trim_stream_trailing_eol(slice: &[u8]) -> &[u8] {
    if let Some(s) = slice.strip_suffix(b"\r\n") {
        s
    } else if let Some(s) = slice.strip_suffix(b"\n") {
        s
    } else if let Some(s) = slice.strip_suffix(b"\r") {
        s
    } else {
        slice
    }
}

/// Verified structural facts for one physical PDF page.
#[derive(Debug, Clone)]
struct StructuralPage {
    page_number: u32,
    width_points: Option<f32>,
    height_points: Option<f32>,
    rotation_quarter_turns: Option<i32>,
    verified_blank: bool,
    label: Option<String>,
    annot_subtypes: Vec<String>,
}

/// Result of the bounded `lopdf` structural pass over admitted PDF bytes.
#[derive(Debug)]
struct StructuralAnalysis {
    version: Option<String>,
    encryption: EncryptionStatus,
    pdf_signals: PdfDocumentSignals,
    info_fields: Vec<(EmbeddedMetadataField, String, Completeness)>,
    info_clipped: bool,
    catalog_cap_exceeded: bool,
    embedded_files: Vec<String>,
    pages: Vec<StructuralPage>,
    page_labels_malformed: bool,
    locked: bool,
}

/// Runs the bounded `lopdf` structural pass on already-admitted PDF bytes.
///
/// Enforces [`preflight_pdf_bounds`] and all structural tree caps before returning verified
/// physical page order, effective version, inherited geometry, `/Rotate`, `/UserUnit`,
/// `/PageLabels`, allowlisted `/Info` properties, and encryption state (`none`, `accessible`,
/// `locked`). Never extracts page prose or invokes OCR.
fn analyze_pdf_structure(bytes: &[u8]) -> Result<StructuralAnalysis, PdfAdapterError> {
    let mut total_decoded_streams = preflight_pdf_bounds(bytes)?;

    let doc = match Document::load_mem_with_options(bytes, LoadOptions::default()) {
        Ok(doc) => doc,
        Err(
            LopdfError::Decryption(_)
            | LopdfError::InvalidPassword
            | LopdfError::UnsupportedSecurityHandler(_),
        ) => {
            // Catalog cannot be inspected when decryption fails before document load,
            // so effective version (header vs catalog `/Version`) cannot be verified and is omitted.
            return Ok(StructuralAnalysis {
                version: None,
                encryption: EncryptionStatus::EncryptedInaccessible,
                pdf_signals: PdfDocumentSignals::default(),
                info_fields: Vec::new(),
                info_clipped: false,
                catalog_cap_exceeded: false,
                embedded_files: Vec::new(),
                pages: Vec::new(),
                page_labels_malformed: false,
                locked: true,
            });
        }
        Err(error) => return Err(PdfAdapterError::Parse(error.to_string())),
    };

    if doc.reference_table.entries.len() > MAX_XREF_INDIRECT_OBJECTS
        || doc.objects.len() > MAX_XREF_INDIRECT_OBJECTS
    {
        return Err(PdfAdapterError::SafetyLimit(format!(
            "PDF indirect object count exceeds cap exceeded ({MAX_XREF_INDIRECT_OBJECTS})"
        )));
    }

    // Check encryption state cleanly: locked (`doc.is_encrypted()`), accessible (`doc.was_encrypted()`), or none.
    if doc.is_encrypted() {
        let (revision, permissions) = extract_locked_encrypt_signals(&doc);
        // Per ISO 32000-1 §7.6.1, dictionary keys and Name objects outside encrypted object streams
        // remain cleartext. Verify effective version ONLY when `/Root` catalog and any `/Version`
        // entry resolve cleanly; otherwise omit `version` (`None`) rather than emitting an unverified claim.
        let verified_version = resolve_catalog(&doc)
            .ok()
            .and_then(|catalog| effective_pdf_version(&doc, catalog));
        return Ok(StructuralAnalysis {
            version: verified_version.clone(),
            encryption: EncryptionStatus::EncryptedInaccessible,
            pdf_signals: PdfDocumentSignals {
                version: verified_version,
                security_handler_revision: revision,
                permissions,
                ..PdfDocumentSignals::default()
            },
            info_fields: Vec::new(),
            info_clipped: false,
            catalog_cap_exceeded: false,
            embedded_files: Vec::new(),
            pages: Vec::new(),
            page_labels_malformed: false,
            locked: true,
        });
    }

    let (encryption, mut pdf_signals) = if let Some(ref state) = doc.encryption_state {
        (
            EncryptionStatus::EncryptedAccessible,
            PdfDocumentSignals {
                version: None,
                security_handler_revision: i32::try_from(state.revision()).ok(),
                permissions: Some(state.permissions().bits()),
                ..PdfDocumentSignals::default()
            },
        )
    } else {
        (
            EncryptionStatus::NotEncrypted,
            PdfDocumentSignals::default(),
        )
    };

    // For empty-password encrypted PDFs, lopdf decrypted streams after our raw preflight;
    // verify cumulative in-memory non-image stream sizes stay within the decoded stream cap.
    if encryption == EncryptionStatus::EncryptedAccessible {
        let mut total_stream_bytes: usize = 0;
        for obj in doc.objects.values() {
            if let Ok(stream) = obj.as_stream()
                && !stream_dict_is_image_xobject(&stream.dict)
            {
                total_stream_bytes = total_stream_bytes.saturating_add(stream.content.len());
                if total_stream_bytes > MAX_TOTAL_DECODED_STREAM_BYTES {
                    return Err(PdfAdapterError::SafetyLimit(format!(
                        "PDF decrypted stream byte cap exceeded ({MAX_TOTAL_DECODED_STREAM_BYTES} bytes)"
                    )));
                }
            }
        }
    }

    // Verify whole-document image-only reference roles, `/DecodeParms` predictor scratch bounds,
    // and occurrence-weighted `/Contents` materialization before any downstream decoder runs.
    let exempt_image_ids = verify_image_xobject_roles(&doc, &mut total_decoded_streams)?;
    verify_non_exempt_decode_parms_and_repeated_contents(
        &doc,
        &exempt_image_ids,
        total_decoded_streams,
    )?;

    let catalog = resolve_catalog(&doc)?;
    let version = effective_pdf_version(&doc, catalog);
    pdf_signals.version = version.clone();
    let (mut info_fields, info_clipped) = extract_allowlisted_info(&doc);
    let mut embedded_files = Vec::new();
    let catalog_cap_exceeded = populate_pdf_catalog_signals(
        &doc,
        catalog,
        &mut pdf_signals,
        &mut embedded_files,
        &mut info_fields,
    );

    let mut visited_nodes: usize = 0;
    let mut pages = walk_page_tree(&doc, catalog, &mut visited_nodes)?;
    collect_pdf_annotation_counts(&pages, &mut pdf_signals);

    let (labels_map, page_labels_malformed) =
        extract_page_labels(&doc, catalog, pages.len(), &mut visited_nodes);
    for page in &mut pages {
        if let Some(label) = labels_map.get(&page.page_number) {
            page.label = Some(label.clone());
        }
    }

    Ok(StructuralAnalysis {
        version,
        encryption,
        pdf_signals,
        info_fields,
        info_clipped,
        catalog_cap_exceeded,
        embedded_files,
        pages,
        page_labels_malformed,
        locked: false,
    })
}

/// Parses a canonical `major.minor` PDF version string into numeric `(major, minor)` components.
///
/// Rejects empty, non-ASCII-digit, or multi-dot strings so version comparisons are strictly
/// numeric (for example `(1, 10) > (1, 7)`) and malformed tokens never leak as verified facts.
fn parse_pdf_version(raw: &str) -> Option<(u32, u32)> {
    let (maj_str, min_str) = raw.split_once('.')?;
    if maj_str.is_empty()
        || min_str.is_empty()
        || !maj_str.bytes().all(|b| b.is_ascii_digit())
        || !min_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    Some((maj_str.parse().ok()?, min_str.parse().ok()?))
}

fn extract_locked_encrypt_signals(doc: &Document) -> (Option<i32>, Option<u64>) {
    let Ok(dict) = doc.get_encrypted() else {
        return (None, None);
    };
    let rev = dict
        .get(b"R")
        .ok()
        .and_then(|o| o.as_i64().ok())
        .and_then(|v| i32::try_from(v).ok());
    let perms = dict
        .get(b"P")
        .ok()
        .and_then(|o| o.as_i64().ok())
        .map(|p| (p as i32) as u32 as u64);
    (rev, perms)
}

fn resolve_catalog(doc: &Document) -> Result<&Dictionary, PdfAdapterError> {
    let root_obj = doc
        .trailer
        .get(b"Root")
        .map_err(|_| PdfAdapterError::Parse("PDF trailer missing /Root catalog".into()))?;
    let (_, resolved) = doc
        .dereference(root_obj)
        .map_err(|e| PdfAdapterError::Parse(format!("failed resolving PDF /Root catalog: {e}")))?;
    resolved
        .as_dict()
        .map_err(|_| PdfAdapterError::Parse("PDF /Root catalog is not a dictionary".into()))
}

/// Resolves the verified effective PDF version (`major.minor`) from the header and optional
/// `/Root` catalog `/Version` Name entry (ISO 32000-1 §7.5.2 & §7.7.2).
///
/// Compares numeric `(major, minor)` tuples so `1.10 > 1.7` holds cleanly. Returns `None`
/// when the header version is not a valid `major.minor` pair or a present catalog `/Version`
/// reference cannot be dereferenced/verified.
fn effective_pdf_version(doc: &Document, catalog: &Dictionary) -> Option<String> {
    let header_tuple = parse_pdf_version(&doc.version)?;
    let header_canonical = format!("{}.{}", header_tuple.0, header_tuple.1);
    if let Ok(ver_obj) = catalog.get(b"Version") {
        let (_, resolved) = doc.dereference(ver_obj).ok()?;
        if let Ok(name_bytes) = resolved.as_name()
            && let Ok(cat_ver) = std::str::from_utf8(name_bytes)
            && let Some(cat_tuple) = parse_pdf_version(cat_ver)
            && cat_tuple > header_tuple
        {
            return Some(format!("{}.{}", cat_tuple.0, cat_tuple.1));
        }
    }
    Some(header_canonical)
}

fn extract_allowlisted_info(
    doc: &Document,
) -> (Vec<(EmbeddedMetadataField, String, Completeness)>, bool) {
    let Ok(info_ref) = doc.trailer.get(b"Info") else {
        return (Vec::new(), false);
    };
    let Ok((_, info_obj)) = doc.dereference(info_ref) else {
        return (Vec::new(), false);
    };
    let Ok(info_dict) = info_obj.as_dict() else {
        return (Vec::new(), false);
    };

    let mut out = Vec::new();
    let mut clipped = false;
    for (tag, field) in [
        (b"Title".as_slice(), EmbeddedMetadataField::Title),
        (b"Author".as_slice(), EmbeddedMetadataField::Author),
        (b"Subject".as_slice(), EmbeddedMetadataField::Subject),
        (b"Keywords".as_slice(), EmbeddedMetadataField::Keywords),
        (b"Creator".as_slice(), EmbeddedMetadataField::Creator),
        (b"Producer".as_slice(), EmbeddedMetadataField::Producer),
        (b"CreationDate".as_slice(), EmbeddedMetadataField::CreatedAt),
        (b"ModDate".as_slice(), EmbeddedMetadataField::ModifiedAt),
    ] {
        let Ok(raw_obj) = info_dict.get(tag) else {
            continue;
        };
        let Ok((_, resolved)) = doc.dereference(raw_obj) else {
            continue;
        };
        let Ok(value) = lopdf::decode_text_string(resolved) else {
            continue;
        };
        if value.is_empty() {
            continue;
        }
        if value.chars().count() > MAX_INFO_VALUE_CHARS {
            clipped = true;
            let truncated: String = value.chars().take(MAX_INFO_VALUE_CHARS).collect();
            out.push((field, truncated, Completeness::Partial));
        } else {
            out.push((field, value, Completeness::Exact));
        }
    }
    (out, clipped)
}

#[derive(Debug, Clone, Copy, Default)]
struct InheritedPageProps {
    media_box: Option<[f64; 4]>,
    crop_box: Option<[f64; 4]>,
    rotate: Option<i64>,
}

/// Maximum AST nodes inspected across `doc.objects` and `doc.trailer` during post-load image-role verification.
const MAX_AST_AUDIT_NODES: usize = 1_000_000;

/// Checks whether a parsed `lopdf` stream dictionary matches the `/Subtype /Image` XObject shape
/// skipped during raw preflight.
fn stream_dict_is_image_xobject(dict: &Dictionary) -> bool {
    let subtype_is_image =
        dict.get(b"Subtype").ok().and_then(|o| o.as_name().ok()) == Some(b"Image");
    let type_ok = match dict.get(b"Type") {
        Ok(obj) => obj.as_name().ok() == Some(b"XObject"),
        Err(_) => true,
    };
    subtype_is_image
        && type_ok
        && dict.has(b"Width")
        && dict.has(b"Height")
        && !dict.has(b"First")
        && !dict.has(b"W")
}

/// Classifies a stream's `/Filter` entry for bounded decoded-byte accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamFilterKind {
    None,
    SingleFlate,
    UnsupportedOrChained,
}

fn classify_stream_filter(doc: &Document, dict: &Dictionary) -> StreamFilterKind {
    let Ok(filter_obj) = dict.get(b"Filter") else {
        return StreamFilterKind::None;
    };
    let resolved = doc
        .dereference(filter_obj)
        .map(|(_, obj)| obj)
        .unwrap_or(filter_obj);
    match resolved {
        Object::Null => StreamFilterKind::None,
        Object::Name(name) if name == b"FlateDecode" || name == b"Fl" => {
            StreamFilterKind::SingleFlate
        }
        Object::Array(items) if items.is_empty() => StreamFilterKind::None,
        Object::Array(items) if items.len() == 1 => {
            let item_resolved = doc
                .dereference(&items[0])
                .map(|(_, obj)| obj)
                .unwrap_or(&items[0]);
            if matches!(item_resolved, Object::Name(name) if name == b"FlateDecode" || name == b"Fl")
            {
                StreamFilterKind::SingleFlate
            } else {
                StreamFilterKind::UnsupportedOrChained
            }
        }
        _ => StreamFilterKind::UnsupportedOrChained,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RoleScanParent {
    TopLevel(Option<ObjectId>),
    ResourcesValue,
    XObjectInResources,
    TopLevelXObject(ObjectId),
    AlternatesOnImage,
    AlternatesInlineArrayElement,
    TopLevelArrayElement(ObjectId),
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ImageAuditContext {
    Other,
    ImageStreamDict,
    AlternatesArray,
    AlternatesEntryDict,
    PageDict,
    ResourcesDict,
    XObjectMapDict,
    SafeImageRef,
}

fn bump_ast_audit_nodes(visited: &mut usize) -> Result<(), PdfAdapterError> {
    *visited = visited.saturating_add(1);
    if *visited > MAX_AST_AUDIT_NODES {
        return Err(PdfAdapterError::SafetyLimit(format!(
            "PDF structural audit node cap exceeded ({MAX_AST_AUDIT_NODES})"
        )));
    }
    Ok(())
}

/// Exhaustively verifies over `doc.objects` and `doc.trailer` that every stream skipped in raw
/// preflight via `/Subtype /Image` is referenced exclusively in non-decoded raster roles
/// (`/Resources -> /XObject`, image `/SMask` / `/Mask` / `/Alternates -> /Image` including
/// exclusive indirect `/Alternates` arrays and entry dictionaries, or page `/Thumb`).
///
/// Any `/Subtype /Image` stream referenced anywhere else (such as `/Contents`, font `/ToUnicode`,
/// `/Encoding`, `/CIDToGIDMap`, `/FontFile*`, `/Metadata`, `/AP`, or aliased `/Resources`/`/XObject`
/// dictionaries — regardless of Form nesting depth or `/Parent` vs `/Kids` tree structure) is
/// charged against `MAX_TOTAL_DECODED_STREAM_BYTES` before any downstream decoder runs. Fails
/// closed with [`PdfAdapterError::SafetyLimit`] if AST traversal bounds are exceeded or if a
/// disguised stream uses an unverified non-Flate / chained filter pipeline.
///
/// Returns the set of verified raster-only exempt image stream `ObjectId`s.
fn verify_image_xobject_roles(
    doc: &Document,
    total_decoded_streams: &mut usize,
) -> Result<HashSet<ObjectId>, PdfAdapterError> {
    let mut image_stream_ids: HashSet<ObjectId> = HashSet::new();
    for (&id, obj) in &doc.objects {
        if let Ok(stream) = obj.as_stream()
            && stream_dict_is_image_xobject(&stream.dict)
        {
            image_stream_ids.insert(id);
        }
    }
    if image_stream_ids.is_empty() {
        return Ok(HashSet::new());
    }

    // Pass 1 (flat over doc.objects + trailer): identify indirect `/Resources`, `/XObject` map,
    // `/Alternates` array, and `/Alternates` entry dictionaries referenced exclusively in those
    // roles so aliased containers cannot grant exemption.
    let mut resources_refs: HashSet<ObjectId> = HashSet::new();
    let mut non_resources_refs: HashSet<ObjectId> = HashSet::new();
    let mut inline_resources_xobj_refs: HashSet<ObjectId> = HashSet::new();
    let mut top_level_xobj_refs: Vec<(ObjectId, ObjectId)> = Vec::new();
    let mut non_xobj_refs: HashSet<ObjectId> = HashSet::new();
    let mut alt_array_refs: HashSet<ObjectId> = HashSet::new();
    let mut non_alt_array_refs: HashSet<ObjectId> = HashSet::new();
    let mut inline_alt_entry_refs: HashSet<ObjectId> = HashSet::new();
    let mut top_level_array_elem_refs: Vec<(ObjectId, ObjectId)> = Vec::new();
    let mut non_alt_entry_refs: HashSet<ObjectId> = HashSet::new();
    let mut visited_nodes: usize = 0;

    let mut scan_pass1 = |owner_id: Option<ObjectId>,
                          root: &Object|
     -> Result<(), PdfAdapterError> {
        let mut stack: Vec<(&Object, usize, RoleScanParent)> =
            vec![(root, 0, RoleScanParent::TopLevel(owner_id))];
        while let Some((node, depth, parent_role)) = stack.pop() {
            if depth > MAX_PAGE_TREE_DEPTH {
                return Err(PdfAdapterError::SafetyLimit(format!(
                    "PDF object nesting depth cap exceeded ({MAX_PAGE_TREE_DEPTH})"
                )));
            }
            bump_ast_audit_nodes(&mut visited_nodes)?;
            match node {
                Object::Reference(target) => {
                    if parent_role == RoleScanParent::ResourcesValue {
                        resources_refs.insert(*target);
                    } else {
                        non_resources_refs.insert(*target);
                    }
                    match parent_role {
                        RoleScanParent::XObjectInResources => {
                            inline_resources_xobj_refs.insert(*target);
                        }
                        RoleScanParent::TopLevelXObject(owner) => {
                            top_level_xobj_refs.push((owner, *target));
                        }
                        _ => {
                            non_xobj_refs.insert(*target);
                        }
                    }
                    if parent_role == RoleScanParent::AlternatesOnImage {
                        alt_array_refs.insert(*target);
                    } else {
                        non_alt_array_refs.insert(*target);
                    }
                    match parent_role {
                        RoleScanParent::AlternatesInlineArrayElement => {
                            inline_alt_entry_refs.insert(*target);
                        }
                        RoleScanParent::TopLevelArrayElement(owner) => {
                            top_level_array_elem_refs.push((owner, *target));
                        }
                        _ => {
                            non_alt_entry_refs.insert(*target);
                        }
                    }
                }
                Object::Dictionary(dict) | Object::Stream(lopdf::Stream { dict, .. }) => {
                    let is_bare_dict = matches!(node, Object::Dictionary(_));
                    let is_top_image = matches!(
                        parent_role,
                        RoleScanParent::TopLevel(Some(owner)) if image_stream_ids.contains(&owner)
                    );
                    for (key, val) in dict.iter() {
                        let child_role = if key == b"Resources" {
                            RoleScanParent::ResourcesValue
                        } else if key == b"XObject" && parent_role == RoleScanParent::ResourcesValue
                        {
                            RoleScanParent::XObjectInResources
                        } else if key == b"XObject"
                            && is_bare_dict
                            && let RoleScanParent::TopLevel(Some(owner)) = parent_role
                        {
                            RoleScanParent::TopLevelXObject(owner)
                        } else if key == b"Alternates" && is_top_image {
                            RoleScanParent::AlternatesOnImage
                        } else {
                            RoleScanParent::Other
                        };
                        stack.push((val, depth + 1, child_role));
                    }
                }
                Object::Array(items) => {
                    let elem_role = match parent_role {
                        RoleScanParent::AlternatesOnImage => {
                            RoleScanParent::AlternatesInlineArrayElement
                        }
                        RoleScanParent::TopLevel(Some(owner)) => {
                            RoleScanParent::TopLevelArrayElement(owner)
                        }
                        _ => RoleScanParent::Other,
                    };
                    for item in items {
                        stack.push((item, depth + 1, elem_role));
                    }
                }
                _ => {}
            }
        }
        Ok(())
    };

    for (&id, obj) in &doc.objects {
        scan_pass1(Some(id), obj)?;
    }
    let trailer_obj = Object::Dictionary(doc.trailer.clone());
    scan_pass1(None, &trailer_obj)?;

    let safe_resources_ids: HashSet<ObjectId> = resources_refs
        .into_iter()
        .filter(|id| !non_resources_refs.contains(id))
        .collect();
    let mut xobj_refs = inline_resources_xobj_refs;
    for (owner, target) in top_level_xobj_refs {
        if safe_resources_ids.contains(&owner) {
            xobj_refs.insert(target);
        }
    }
    let safe_xobject_map_ids: HashSet<ObjectId> = xobj_refs
        .into_iter()
        .filter(|id| !non_xobj_refs.contains(id))
        .collect();

    let safe_alt_array_ids: HashSet<ObjectId> = alt_array_refs
        .into_iter()
        .filter(|id| !non_alt_array_refs.contains(id))
        .collect();
    let mut alt_entry_refs = inline_alt_entry_refs;
    for (owner, target) in top_level_array_elem_refs {
        if safe_alt_array_ids.contains(&owner) {
            alt_entry_refs.insert(target);
        }
    }
    let safe_alt_entry_ids: HashSet<ObjectId> = alt_entry_refs
        .into_iter()
        .filter(|id| !non_alt_entry_refs.contains(id))
        .collect();

    // Pass 2 (flat over doc.objects + trailer): disqualify any image-shaped stream referenced
    // outside the four safe image-only slots.
    let mut unsafe_image_ids: Vec<ObjectId> = Vec::new();
    let mut unsafe_image_set: HashSet<ObjectId> = HashSet::new();

    let mut scan_pass2 = |owner_id: Option<ObjectId>,
                          root: &Object|
     -> Result<(), PdfAdapterError> {
        let root_ctx = if let Some(id) = owner_id {
            if image_stream_ids.contains(&id) {
                ImageAuditContext::ImageStreamDict
            } else if safe_xobject_map_ids.contains(&id) && matches!(root, Object::Dictionary(_)) {
                ImageAuditContext::XObjectMapDict
            } else if safe_resources_ids.contains(&id) && matches!(root, Object::Dictionary(_)) {
                ImageAuditContext::ResourcesDict
            } else if safe_alt_array_ids.contains(&id) && matches!(root, Object::Array(_)) {
                ImageAuditContext::AlternatesArray
            } else if safe_alt_entry_ids.contains(&id) && matches!(root, Object::Dictionary(_)) {
                ImageAuditContext::AlternatesEntryDict
            } else if root.as_dict().ok().and_then(|d| d.get_type().ok()) == Some(b"Page") {
                ImageAuditContext::PageDict
            } else {
                ImageAuditContext::Other
            }
        } else {
            ImageAuditContext::Other
        };

        let mut stack: Vec<(&Object, usize, ImageAuditContext)> = vec![(root, 0, root_ctx)];
        while let Some((node, depth, ctx)) = stack.pop() {
            if depth > MAX_PAGE_TREE_DEPTH {
                return Err(PdfAdapterError::SafetyLimit(format!(
                    "PDF object nesting depth cap exceeded ({MAX_PAGE_TREE_DEPTH})"
                )));
            }
            bump_ast_audit_nodes(&mut visited_nodes)?;
            match node {
                Object::Reference(target)
                    if image_stream_ids.contains(target)
                        && ctx != ImageAuditContext::SafeImageRef
                        && unsafe_image_set.insert(*target) =>
                {
                    unsafe_image_ids.push(*target);
                }
                Object::Dictionary(dict) | Object::Stream(lopdf::Stream { dict, .. }) => {
                    for (key, val) in dict.iter() {
                        let child_ctx = match ctx {
                            ImageAuditContext::XObjectMapDict => {
                                if matches!(val, Object::Reference(_)) {
                                    ImageAuditContext::SafeImageRef
                                } else {
                                    ImageAuditContext::Other
                                }
                            }
                            ImageAuditContext::ResourcesDict => {
                                if key == b"XObject" && matches!(val, Object::Dictionary(_)) {
                                    ImageAuditContext::XObjectMapDict
                                } else if key == b"Resources"
                                    && matches!(val, Object::Dictionary(_))
                                {
                                    ImageAuditContext::ResourcesDict
                                } else {
                                    ImageAuditContext::Other
                                }
                            }
                            ImageAuditContext::ImageStreamDict => match key.as_slice() {
                                b"SMask" | b"Mask" if matches!(val, Object::Reference(_)) => {
                                    ImageAuditContext::SafeImageRef
                                }
                                b"Alternates" if matches!(val, Object::Array(_)) => {
                                    ImageAuditContext::AlternatesArray
                                }
                                b"Resources" if matches!(val, Object::Dictionary(_)) => {
                                    ImageAuditContext::ResourcesDict
                                }
                                _ => ImageAuditContext::Other,
                            },
                            ImageAuditContext::AlternatesEntryDict => {
                                if key == b"Image" && matches!(val, Object::Reference(_)) {
                                    ImageAuditContext::SafeImageRef
                                } else {
                                    ImageAuditContext::Other
                                }
                            }
                            ImageAuditContext::PageDict => match key.as_slice() {
                                b"Thumb" if matches!(val, Object::Reference(_)) => {
                                    ImageAuditContext::SafeImageRef
                                }
                                b"Resources" if matches!(val, Object::Dictionary(_)) => {
                                    ImageAuditContext::ResourcesDict
                                }
                                _ => ImageAuditContext::Other,
                            },
                            ImageAuditContext::Other
                            | ImageAuditContext::AlternatesArray
                            | ImageAuditContext::SafeImageRef => {
                                if key == b"Resources" && matches!(val, Object::Dictionary(_)) {
                                    ImageAuditContext::ResourcesDict
                                } else {
                                    ImageAuditContext::Other
                                }
                            }
                        };
                        stack.push((val, depth + 1, child_ctx));
                    }
                }
                Object::Array(items) => {
                    for item in items {
                        let item_ctx = if ctx == ImageAuditContext::AlternatesArray
                            && matches!(item, Object::Dictionary(_))
                        {
                            ImageAuditContext::AlternatesEntryDict
                        } else {
                            ImageAuditContext::Other
                        };
                        stack.push((item, depth + 1, item_ctx));
                    }
                }
                _ => {}
            }
        }
        Ok(())
    };

    for (&id, obj) in &doc.objects {
        scan_pass2(Some(id), obj)?;
    }
    scan_pass2(None, &trailer_obj)?;

    let mut scratch = [0u8; 16 * 1024];
    for &id in &unsafe_image_ids {
        let Some(stream) = doc.objects.get(&id).and_then(|o| o.as_stream().ok()) else {
            continue;
        };
        let remaining = MAX_TOTAL_DECODED_STREAM_BYTES.saturating_sub(*total_decoded_streams);
        match classify_stream_filter(doc, &stream.dict) {
            StreamFilterKind::None => {
                *total_decoded_streams = total_decoded_streams.saturating_add(stream.content.len());
                if *total_decoded_streams > MAX_TOTAL_DECODED_STREAM_BYTES {
                    return Err(PdfAdapterError::SafetyLimit(format!(
                        "PDF decoded stream byte cap exceeded ({MAX_TOTAL_DECODED_STREAM_BYTES} bytes)"
                    )));
                }
            }
            StreamFilterKind::SingleFlate => {
                match bounded_zlib_count(&stream.content, remaining, &mut scratch) {
                    Ok(expanded) => {
                        *total_decoded_streams = total_decoded_streams.saturating_add(expanded);
                    }
                    Err(ZlibBoundError::CapExceeded(_)) => {
                        return Err(PdfAdapterError::SafetyLimit(format!(
                            "PDF decoded stream byte cap exceeded ({MAX_TOTAL_DECODED_STREAM_BYTES} bytes)"
                        )));
                    }
                    Err(ZlibBoundError::InvalidStream) => {
                        return Err(PdfAdapterError::SafetyLimit(
                            "PDF stream labeled /Subtype /Image in non-image role failed bounded Flate verification"
                                .into(),
                        ));
                    }
                }
            }
            StreamFilterKind::UnsupportedOrChained => {
                return Err(PdfAdapterError::SafetyLimit(
                    "PDF stream labeled /Subtype /Image in non-image role uses an unverified filter pipeline"
                        .into(),
                ));
            }
        }
    }

    for id in unsafe_image_ids {
        image_stream_ids.remove(&id);
    }
    Ok(image_stream_ids)
}

/// Validates PNG/TIFF `/DecodeParms` predictor dimensions with overflow-safe arithmetic so
/// downstream `lopdf::Stream::decompressed_content()` cannot overflow or allocate oversized
/// predictor scratch row buffers on any non-exempt stream.
fn verify_stream_decode_parms(doc: &Document, dict: &Dictionary) -> Result<(), PdfAdapterError> {
    let Ok(raw_parms) = dict.get(b"DecodeParms") else {
        return Ok(());
    };
    let resolved = doc
        .dereference(raw_parms)
        .map(|(_, obj)| obj)
        .unwrap_or(raw_parms);

    let check_one = |parm_dict: &Dictionary| -> Result<(), PdfAdapterError> {
        let predictor = parse_pdf_int(doc, parm_dict, b"Predictor").unwrap_or(1);
        if predictor <= 1 {
            return Ok(());
        }
        let columns = parse_pdf_int(doc, parm_dict, b"Columns").unwrap_or(1);
        let colors = parse_pdf_int(doc, parm_dict, b"Colors").unwrap_or(1);
        let bpc = parse_pdf_int(doc, parm_dict, b"BitsPerComponent").unwrap_or(8);
        if columns <= 0 || colors <= 0 || !matches!(bpc, 1 | 2 | 4 | 8 | 16) {
            return Err(PdfAdapterError::SafetyLimit(
                "PDF /DecodeParms predictor specifies invalid dimensions".into(),
            ));
        }
        let Ok(cols_u) = usize::try_from(columns) else {
            return Err(PdfAdapterError::SafetyLimit(
                "PDF /DecodeParms predictor /Columns overflows platform bounds".into(),
            ));
        };
        let Ok(colors_u) = usize::try_from(colors) else {
            return Err(PdfAdapterError::SafetyLimit(
                "PDF /DecodeParms predictor /Colors overflows platform bounds".into(),
            ));
        };
        let Ok(bpc_u) = usize::try_from(bpc) else {
            return Err(PdfAdapterError::SafetyLimit(
                "PDF /DecodeParms predictor /BitsPerComponent overflows platform bounds".into(),
            ));
        };
        let Some(row_bits) = cols_u
            .checked_mul(colors_u)
            .and_then(|v| v.checked_mul(bpc_u))
        else {
            return Err(PdfAdapterError::SafetyLimit(
                "PDF /DecodeParms predictor row size overflows arithmetic bounds".into(),
            ));
        };
        let Some(packed_row_bytes) = row_bits.checked_add(7).map(|v| v / 8) else {
            return Err(PdfAdapterError::SafetyLimit(
                "PDF /DecodeParms predictor row byte size overflows arithmetic bounds".into(),
            ));
        };
        let Some(unpacked_row_bytes) = cols_u.checked_mul(colors_u) else {
            return Err(PdfAdapterError::SafetyLimit(
                "PDF /DecodeParms predictor unpacked row size overflows arithmetic bounds".into(),
            ));
        };
        let row_bytes = packed_row_bytes.max(unpacked_row_bytes);
        let Some(scratch_rows) = row_bytes.checked_mul(2) else {
            return Err(PdfAdapterError::SafetyLimit(
                "PDF /DecodeParms predictor scratch buffer overflows arithmetic bounds".into(),
            ));
        };
        if scratch_rows > MAX_SINGLE_OBJSTM_EXPANDED_BYTES {
            return Err(PdfAdapterError::SafetyLimit(format!(
                "PDF /DecodeParms predictor scratch size {scratch_rows} exceeds cap ({MAX_SINGLE_OBJSTM_EXPANDED_BYTES} bytes)"
            )));
        }
        Ok(())
    };

    match resolved {
        Object::Null => Ok(()),
        Object::Dictionary(parm_dict) => check_one(parm_dict),
        Object::Array(items) => {
            for item in items {
                let item_resolved = doc.dereference(item).map(|(_, obj)| obj).unwrap_or(item);
                if let Object::Dictionary(parm_dict) = item_resolved {
                    check_one(parm_dict)?;
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Enforces `/DecodeParms` predictor scratch bounds on every non-exempt stream and charges
/// repeated `/Contents` stream references per occurrence across all `/Page` objects so shared
/// `/Contents` arrays cannot amplify downstream allocations beyond `MAX_TOTAL_DECODED_STREAM_BYTES`.
fn verify_non_exempt_decode_parms_and_repeated_contents(
    doc: &Document,
    exempt_image_ids: &HashSet<ObjectId>,
    base_decoded_streams: usize,
) -> Result<(), PdfAdapterError> {
    for (&id, obj) in &doc.objects {
        if !exempt_image_ids.contains(&id)
            && let Ok(stream) = obj.as_stream()
        {
            verify_stream_decode_parms(doc, &stream.dict)?;
        }
    }

    // Count how many times each terminal stream `ObjectId` appears in `/Contents` across all
    // `/Page` dicts, resolving indirect reference chains via `doc.dereference`.
    let mut content_occurrences: HashMap<ObjectId, usize> = HashMap::new();
    let mut visited_entries: usize = 0;
    for obj in doc.objects.values() {
        let Ok(dict) = obj.as_dict() else {
            continue;
        };
        if dict.get_type().ok() != Some(b"Page") && !dict.has(b"Contents") {
            continue;
        }
        let Ok(contents_obj) = dict.get(b"Contents") else {
            continue;
        };
        let Ok((resolved_id, resolved_obj)) = doc.dereference(contents_obj) else {
            continue;
        };
        match resolved_obj {
            Object::Stream(_) => {
                if let Some(stream_id) = resolved_id {
                    *content_occurrences.entry(stream_id).or_insert(0) += 1;
                }
            }
            Object::Array(items) => {
                for item in items {
                    bump_ast_audit_nodes(&mut visited_entries)?;
                    if let Ok((Some(stream_id), Object::Stream(_))) = doc.dereference(item) {
                        *content_occurrences.entry(stream_id).or_insert(0) += 1;
                    }
                }
            }
            _ => {}
        }
    }

    // Charge occurrence-weighted `/Contents` materialization:
    // - For Flate streams (whose first copy was already accounted for in `base_decoded_streams`),
    //   add `(count - 1) * expanded`.
    // - For unfiltered streams (not counted in Flate preflight), add all `count * content.len()`.
    let mut extra_materialized: usize = base_decoded_streams;
    let mut scratch = [0u8; 16 * 1024];
    for (id, count) in content_occurrences {
        let Some(stream) = doc.objects.get(&id).and_then(|o| o.as_stream().ok()) else {
            continue;
        };
        let (copies_to_charge, single_decoded) = match classify_stream_filter(doc, &stream.dict) {
            StreamFilterKind::None => (count, stream.content.len()),
            StreamFilterKind::SingleFlate => {
                if count <= 1 {
                    continue;
                }
                let extra_copies = count - 1;
                let remaining = MAX_TOTAL_DECODED_STREAM_BYTES.saturating_sub(extra_materialized);
                let per_copy_limit = remaining / extra_copies;
                match bounded_zlib_count(&stream.content, per_copy_limit, &mut scratch) {
                    Ok(expanded) => (extra_copies, expanded),
                    Err(ZlibBoundError::CapExceeded(_)) => {
                        return Err(PdfAdapterError::SafetyLimit(format!(
                            "PDF repeated /Contents decoded stream byte cap exceeded ({MAX_TOTAL_DECODED_STREAM_BYTES} bytes)"
                        )));
                    }
                    Err(ZlibBoundError::InvalidStream) => continue,
                }
            }
            StreamFilterKind::UnsupportedOrChained => (count, stream.content.len()),
        };
        let Some(added) = single_decoded.checked_mul(copies_to_charge) else {
            return Err(PdfAdapterError::SafetyLimit(format!(
                "PDF repeated /Contents decoded stream byte cap exceeded ({MAX_TOTAL_DECODED_STREAM_BYTES} bytes)"
            )));
        };
        extra_materialized = extra_materialized.saturating_add(added);
        if extra_materialized > MAX_TOTAL_DECODED_STREAM_BYTES {
            return Err(PdfAdapterError::SafetyLimit(format!(
                "PDF repeated /Contents decoded stream byte cap exceeded ({MAX_TOTAL_DECODED_STREAM_BYTES} bytes)"
            )));
        }
    }

    Ok(())
}

/// Mutable traversal state threaded through recursive `/Pages` tree walks.
struct PageWalkState<'a> {
    ancestors: HashSet<ObjectId>,
    visited_nodes: &'a mut usize,
    annot_budget: usize,
    pages: Vec<StructuralPage>,
}

fn walk_page_tree(
    doc: &Document,
    catalog: &Dictionary,
    visited_nodes: &mut usize,
) -> Result<Vec<StructuralPage>, PdfAdapterError> {
    let pages_obj = catalog
        .get(b"Pages")
        .map_err(|_| PdfAdapterError::Parse("PDF catalog missing /Pages tree".into()))?;
    let root_id = pages_obj.as_reference().ok();
    let (_, resolved) = doc
        .dereference(pages_obj)
        .map_err(|e| PdfAdapterError::Parse(format!("failed resolving /Pages root: {e}")))?;
    let root_dict = resolved
        .as_dict()
        .map_err(|_| PdfAdapterError::Parse("PDF /Pages root is not a dictionary".into()))?;

    let mut ancestors = HashSet::new();
    if let Some(id) = root_id {
        ancestors.insert(id);
    }
    let mut state = PageWalkState {
        ancestors,
        visited_nodes,
        annot_budget: 0,
        pages: Vec::new(),
    };
    walk_pages_node(doc, root_dict, InheritedPageProps::default(), 0, &mut state)?;
    Ok(state.pages)
}

fn walk_pages_node(
    doc: &Document,
    dict: &Dictionary,
    inherited: InheritedPageProps,
    depth: usize,
    state: &mut PageWalkState<'_>,
) -> Result<(), PdfAdapterError> {
    if depth > MAX_PAGE_TREE_DEPTH {
        return Err(PdfAdapterError::SafetyLimit(format!(
            "PDF /Pages tree depth exceeded cap exceeded ({MAX_PAGE_TREE_DEPTH})"
        )));
    }
    *state.visited_nodes = state.visited_nodes.saturating_add(1);
    if *state.visited_nodes > MAX_STRUCTURAL_VISITED_NODES {
        return Err(PdfAdapterError::SafetyLimit(format!(
            "PDF structural visited node cap exceeded ({MAX_STRUCTURAL_VISITED_NODES})"
        )));
    }

    let props = InheritedPageProps {
        media_box: parse_pdf_rect(doc, dict, b"MediaBox").or(inherited.media_box),
        crop_box: parse_pdf_rect(doc, dict, b"CropBox").or(inherited.crop_box),
        rotate: parse_pdf_int(doc, dict, b"Rotate").or(inherited.rotate),
    };

    let node_type = dict.get_type().ok();
    let is_pages_node = node_type == Some(b"Pages") || (node_type.is_none() && dict.has(b"Kids"));

    if is_pages_node {
        let kids_obj = dict
            .get(b"Kids")
            .map_err(|_| PdfAdapterError::Parse("PDF /Pages node missing /Kids array".into()))?;
        let (_, kids_resolved) = doc
            .dereference(kids_obj)
            .map_err(|e| PdfAdapterError::Parse(format!("failed resolving /Kids: {e}")))?;
        let kids = kids_resolved
            .as_array()
            .map_err(|_| PdfAdapterError::Parse("PDF /Kids entry is not an array".into()))?;
        for kid in kids {
            let kid_id = kid.as_reference().ok();
            if let Some(id) = kid_id
                && !state.ancestors.insert(id)
            {
                return Err(PdfAdapterError::Parse(format!(
                    "cycle detected in PDF /Pages tree at object {} {}",
                    id.0, id.1
                )));
            }
            let (_, kid_resolved) = doc
                .dereference(kid)
                .map_err(|e| PdfAdapterError::Parse(format!("failed resolving /Pages kid: {e}")))?;
            let kid_dict = kid_resolved
                .as_dict()
                .map_err(|_| PdfAdapterError::Parse("PDF /Pages kid is not a dictionary".into()))?;
            walk_pages_node(doc, kid_dict, props, depth + 1, state)?;
            if let Some(id) = kid_id {
                state.ancestors.remove(&id);
            }
        }
        return Ok(());
    }

    if node_type != Some(b"Page") && node_type.is_some() {
        return Err(PdfAdapterError::Parse(
            "unexpected object type inside PDF /Pages tree".into(),
        ));
    }

    if state.pages.len() >= MAX_PAGES {
        return Err(PdfAdapterError::SafetyLimit(format!(
            "PDF physical page count exceeds cap exceeded ({MAX_PAGES} pages)"
        )));
    }

    let user_unit = parse_pdf_number(doc, dict, b"UserUnit")
        .filter(|u| u.is_finite() && *u > 0.0)
        .unwrap_or(1.0);
    let rot_quarters = props.rotate.map(|r| (r.rem_euclid(360) / 90) as i32);
    let effective_box = props.crop_box.or(props.media_box);
    let (width_points, height_points) = match effective_box {
        Some([x0, y0, x1, y1]) => {
            let mut w = (x1 - x0).abs() * user_unit;
            let mut h = (y1 - y0).abs() * user_unit;
            if matches!(rot_quarters, Some(1 | 3)) {
                std::mem::swap(&mut w, &mut h);
            }
            if w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0 {
                (Some(w as f32), Some(h as f32))
            } else {
                (None, None)
            }
        }
        None => (None, None),
    };

    let verified_blank = is_verified_blank_page(doc, dict);
    let annot_subtypes = collect_page_annot_subtypes(doc, dict, &mut state.annot_budget);
    let page_number = (state.pages.len() + 1) as u32;
    state.pages.push(StructuralPage {
        page_number,
        width_points,
        height_points,
        rotation_quarter_turns: rot_quarters.or(Some(0)),
        verified_blank,
        label: None,
        annot_subtypes,
    });
    Ok(())
}

/// Bounded structural check establishing a verified blank PDF page ONLY when `/Contents` is
/// absent (or resolves to missing/empty/whitespace-only) AND no annotation in `/Annots` has `/AP`.
fn is_verified_blank_page(doc: &Document, page_dict: &Dictionary) -> bool {
    if !contents_are_verified_empty(doc, page_dict) {
        return false;
    }
    annotations_have_no_appearance(doc, page_dict)
}

fn contents_are_verified_empty(doc: &Document, page_dict: &Dictionary) -> bool {
    let Ok(contents_obj) = page_dict.get(b"Contents") else {
        return true;
    };
    let Ok((_, resolved)) = doc.dereference(contents_obj) else {
        return false;
    };
    match resolved {
        Object::Null => true,
        Object::Stream(stream) => stream_is_verified_empty(stream),
        Object::Array(items) => {
            if items.is_empty() {
                return true;
            }
            if items.len() > 64 {
                return false;
            }
            for item in items {
                let Ok((_, item_resolved)) = doc.dereference(item) else {
                    return false;
                };
                match item_resolved {
                    Object::Null => {}
                    Object::Stream(stream) => {
                        if !stream_is_verified_empty(stream) {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            true
        }
        _ => false,
    }
}

fn stream_is_verified_empty(stream: &lopdf::Stream) -> bool {
    if stream.content.is_empty() {
        return true;
    }
    if stream.dict.get(b"Filter").is_err() {
        if stream.content.len() > MAX_BLANK_CHECK_CONTENT_BYTES {
            return false;
        }
        return stream
            .content
            .iter()
            .all(|&b| matches!(b, b'\0' | b'\t' | b'\n' | b'\x0C' | b'\r' | b' '));
    }
    // Single FlateDecode filter with tiny bounded decode check.
    let is_single_flate = stream
        .dict
        .get(b"Filter")
        .ok()
        .and_then(|o| o.as_name().ok())
        .is_some_and(|name| name == b"FlateDecode" || name == b"Fl");
    if !is_single_flate {
        return false;
    }
    let mut decoder = ZlibDecoder::new(stream.content.as_slice());
    let mut buf = [0u8; MAX_BLANK_CHECK_CONTENT_BYTES + 1];
    let mut total = 0usize;
    loop {
        match decoder.read(&mut buf[total..]) {
            Ok(0) => {
                return buf[..total]
                    .iter()
                    .all(|&b| matches!(b, b'\0' | b'\t' | b'\n' | b'\x0C' | b'\r' | b' '));
            }
            Ok(n) => {
                total += n;
                if total > MAX_BLANK_CHECK_CONTENT_BYTES {
                    return false;
                }
            }
            Err(_) => return false,
        }
    }
}

fn annotations_have_no_appearance(doc: &Document, page_dict: &Dictionary) -> bool {
    let Ok(annots_obj) = page_dict.get(b"Annots") else {
        return true;
    };
    let Ok((_, resolved)) = doc.dereference(annots_obj) else {
        return false;
    };
    match resolved {
        Object::Null => true,
        Object::Array(annots) => {
            if annots.len() > MAX_BLANK_CHECK_ANNOTS {
                return false;
            }
            for annot in annots {
                let Ok((_, annot_resolved)) = doc.dereference(annot) else {
                    return false;
                };
                let Ok(annot_dict) = annot_resolved.as_dict() else {
                    return false;
                };
                if let Ok(ap) = annot_dict.get(b"AP") {
                    match doc.dereference(ap) {
                        Ok((_, Object::Null)) => {}
                        _ => return false,
                    }
                }
            }
            true
        }
        _ => false,
    }
}

fn parse_pdf_number(doc: &Document, dict: &Dictionary, key: &[u8]) -> Option<f64> {
    let obj = dict.get(key).ok()?;
    let (_, resolved) = doc.dereference(obj).ok()?;
    match resolved {
        Object::Integer(i) => Some(*i as f64),
        Object::Real(r) => Some(f64::from(*r)),
        _ => None,
    }
}

fn parse_pdf_int(doc: &Document, dict: &Dictionary, key: &[u8]) -> Option<i64> {
    let obj = dict.get(key).ok()?;
    let (_, resolved) = doc.dereference(obj).ok()?;
    resolved.as_i64().ok()
}

fn parse_pdf_rect(doc: &Document, dict: &Dictionary, key: &[u8]) -> Option<[f64; 4]> {
    let obj = dict.get(key).ok()?;
    let (_, resolved) = doc.dereference(obj).ok()?;
    let arr = resolved.as_array().ok()?;
    if arr.len() != 4 {
        return None;
    }
    let mut coords = [0.0f64; 4];
    for (slot, item) in coords.iter_mut().zip(arr.iter()) {
        let (_, item_res) = doc.dereference(item).ok()?;
        *slot = match item_res {
            Object::Integer(i) => *i as f64,
            Object::Real(r) => f64::from(*r),
            _ => return None,
        };
    }
    Some(coords)
}

#[derive(Debug, Clone)]
struct ValidPageLabelSpec {
    style: Option<u8>,
    prefix: String,
    start_value: u32,
}

#[derive(Debug, Clone)]
struct PageLabelSegment {
    start_0: u32,
    /// `Some(spec)` for a fully verified segment, or `None` as a tombstone for a known `start_0`
    /// whose label specification was invalid or duplicated (so covered pages omit unverified labels
    /// rather than inheriting an earlier segment or emitting a partial/clipped fallback).
    spec: Option<ValidPageLabelSpec>,
}

/// Reports whether a character is disallowed inside a verified PDF page label.
fn is_invalid_page_label_char(ch: char) -> bool {
    ch.is_control() || matches!(ch, '\u{2028}' | '\u{2029}' | '\u{FFFE}' | '\u{FFFF}')
}

/// Decodes a `/PageLabels` `/P` prefix string strictly without silent zero-padding or byte drops.
///
/// Handles the three PDF 2.0 text-string encodings explicitly:
/// - **UTF-16BE** (`\xFE\xFF` BOM): requires an even-length payload (rejecting odd trailing bytes
///   that `lopdf::decode_text_string` would silently zero-pad) and decodes via
///   [`String::from_utf16`] (rejecting lone or invalid surrogates).
/// - **UTF-8** (`\xEF\xBB\xBF` BOM): strips the 3-byte BOM and decodes strictly via
///   [`std::str::from_utf8`].
/// - **PDFDocEncoding** (no BOM): rejects every C0/DEL byte and every undefined `PDF_DOC_ENCODING`
///   mapping (`0x00..=0x17`, `0x7F`, `0x9F`, `0xAD`) before decoding via
///   [`lopdf::decode_text_string`], and verifies a 1:1 byte-to-character mapping with zero drops.
///
/// Across all encodings, rejects decoded control characters, Unicode line/paragraph separators,
/// noncharacters (`U+FFFE`, `U+FFFF`), and lengths exceeding [`MAX_PAGE_LABEL_CHARS`]. Returns
/// `None` if invalid, ambiguous, or oversized.
fn decode_verified_page_label_prefix(resolved: &Object) -> Option<String> {
    let raw = resolved.as_str().ok()?;
    let decoded = if let Some(payload) = raw.strip_prefix(b"\xFE\xFF") {
        let (pairs, remainder) = payload.as_chunks::<2>();
        if !remainder.is_empty() {
            return None;
        }
        let units: Vec<u16> = pairs.iter().copied().map(u16::from_be_bytes).collect();
        String::from_utf16(&units).ok()?
    } else if let Some(payload) = raw.strip_prefix(b"\xEF\xBB\xBF") {
        std::str::from_utf8(payload).ok()?.to_owned()
    } else {
        if raw
            .iter()
            .any(|&b| b <= 0x17 || matches!(b, 0x7F | 0x9F | 0xAD))
        {
            return None;
        }
        let text = lopdf::decode_text_string(resolved).ok()?;
        if text.chars().count() != raw.len() {
            return None;
        }
        text
    };

    if decoded.chars().count() > MAX_PAGE_LABEL_CHARS
        || decoded.chars().any(is_invalid_page_label_char)
    {
        return None;
    }
    Some(decoded)
}

/// Resolves the PDF `/PageLabels` number tree (`/Kids` and `/Nums`) within strict bounds.
///
/// Returns `(1-based ordinal -> verified label, malformed_warning)`. NEVER emits a clipped,
/// control-character-bearing, malformed, or ambiguous label as verified:
/// - Tree-wide structural ambiguity (unresolvable root, cycle, depth/node/segment cap,
///   non-array/odd `/Nums`, unreadable `/Kids`, or unparseable `/Nums` key) omits all labels.
/// - Segment-local invalidity (bad value dict, invalid `/S`, undecodable/control-char `/P`,
///   invalid `/St`, or duplicate `start_0`) omits labels for every page covered by that segment.
/// - Per-page overflow, out-of-range Roman/alpha numbering, or formatted length exceeding
///   [`MAX_PAGE_LABEL_CHARS`] omits that page's label without clipping.
///
/// Physical ordinals are always preserved cleanly with a deterministic malformed warning.
fn extract_page_labels(
    doc: &Document,
    catalog: &Dictionary,
    page_count: usize,
    visited_nodes: &mut usize,
) -> (BTreeMap<u32, String>, bool) {
    let Ok(tree_obj) = catalog.get(b"PageLabels") else {
        return (BTreeMap::new(), false);
    };
    let root_id = tree_obj.as_reference().ok();
    let Ok((_, resolved)) = doc.dereference(tree_obj) else {
        return (BTreeMap::new(), true);
    };
    let Ok(root_dict) = resolved.as_dict() else {
        return (BTreeMap::new(), true);
    };

    let mut ancestors = HashSet::new();
    if let Some(id) = root_id {
        ancestors.insert(id);
    }
    let mut segments: Vec<PageLabelSegment> = Vec::new();
    let mut malformed = false;
    let mut tree_ambiguous = false;
    walk_page_label_tree(
        doc,
        root_dict,
        0,
        &mut ancestors,
        visited_nodes,
        &mut segments,
        &mut malformed,
        &mut tree_ambiguous,
    );

    if tree_ambiguous {
        return (BTreeMap::new(), true);
    }
    if segments.is_empty() {
        return (BTreeMap::new(), malformed);
    }
    segments.sort_by_key(|s| s.start_0);
    // Duplicate start_0 keys in a PDF number tree are ambiguous: convert duplicates into a
    // tombstone (`spec: None`) and warn instead of guessing which definition wins.
    let mut deduped: Vec<PageLabelSegment> = Vec::with_capacity(segments.len());
    for seg in segments {
        if let Some(last) = deduped.last_mut()
            && last.start_0 == seg.start_0
        {
            malformed = true;
            last.spec = None;
        } else {
            deduped.push(seg);
        }
    }

    let mut labels = BTreeMap::new();
    for idx0 in 0..page_count {
        let idx0_u32 = idx0 as u32;
        let pos = deduped.partition_point(|s| s.start_0 <= idx0_u32);
        if pos == 0 {
            continue;
        }
        let Some(spec) = &deduped[pos - 1].spec else {
            continue;
        };
        let offset = idx0_u32 - deduped[pos - 1].start_0;
        let Some(num) = spec.start_value.checked_add(offset) else {
            malformed = true;
            continue;
        };
        let mut label = spec.prefix.clone();
        if let Some(style) = spec.style {
            let Some(formatted) = format_page_label_number(style, num) else {
                malformed = true;
                continue;
            };
            label.push_str(&formatted);
        }
        if label.chars().count() > MAX_PAGE_LABEL_CHARS
            || label.chars().any(is_invalid_page_label_char)
        {
            malformed = true;
            continue;
        }
        if !label.is_empty() {
            labels.insert(idx0_u32 + 1, label);
        }
    }
    (labels, malformed)
}

#[allow(clippy::too_many_arguments)]
fn walk_page_label_tree(
    doc: &Document,
    dict: &Dictionary,
    depth: usize,
    ancestors: &mut HashSet<ObjectId>,
    visited_nodes: &mut usize,
    segments: &mut Vec<PageLabelSegment>,
    malformed: &mut bool,
    tree_ambiguous: &mut bool,
) {
    if depth > MAX_PAGE_LABEL_TREE_DEPTH {
        *malformed = true;
        *tree_ambiguous = true;
        return;
    }
    *visited_nodes = visited_nodes.saturating_add(1);
    if *visited_nodes > MAX_STRUCTURAL_VISITED_NODES {
        *malformed = true;
        *tree_ambiguous = true;
        return;
    }

    if let Ok(nums_obj) = dict.get(b"Nums") {
        match doc.dereference(nums_obj).and_then(|(_, o)| o.as_array()) {
            Ok(nums) => {
                let (pairs, remainder) = nums.as_chunks::<2>();
                if !remainder.is_empty() {
                    *malformed = true;
                    *tree_ambiguous = true;
                }
                for pair in pairs {
                    if segments.len() >= MAX_PAGE_LABEL_SEGMENTS {
                        *malformed = true;
                        *tree_ambiguous = true;
                        return;
                    }
                    let Ok((_, key_obj)) = doc.dereference(&pair[0]) else {
                        *malformed = true;
                        *tree_ambiguous = true;
                        continue;
                    };
                    let Ok(start_i64) = key_obj.as_i64() else {
                        *malformed = true;
                        *tree_ambiguous = true;
                        continue;
                    };
                    let Ok(start_0) = u32::try_from(start_i64) else {
                        *malformed = true;
                        *tree_ambiguous = true;
                        continue;
                    };
                    let Ok((_, val_obj)) = doc.dereference(&pair[1]) else {
                        *malformed = true;
                        segments.push(PageLabelSegment {
                            start_0,
                            spec: None,
                        });
                        continue;
                    };
                    let Ok(val_dict) = val_obj.as_dict() else {
                        *malformed = true;
                        segments.push(PageLabelSegment {
                            start_0,
                            spec: None,
                        });
                        continue;
                    };
                    let mut segment_valid = true;
                    let style = match val_dict.get(b"S") {
                        Ok(s_obj) => match doc.dereference(s_obj).and_then(|(_, o)| o.as_name()) {
                            Ok(name)
                                if name.len() == 1
                                    && matches!(name[0], b'D' | b'R' | b'r' | b'A' | b'a') =>
                            {
                                Some(name[0])
                            }
                            _ => {
                                *malformed = true;
                                segment_valid = false;
                                None
                            }
                        },
                        Err(_) => None,
                    };
                    let prefix = match val_dict.get(b"P") {
                        Ok(p_obj) => match doc.dereference(p_obj) {
                            Ok((_, resolved)) => {
                                match decode_verified_page_label_prefix(resolved) {
                                    Some(decoded) => decoded,
                                    None => {
                                        *malformed = true;
                                        segment_valid = false;
                                        String::new()
                                    }
                                }
                            }
                            Err(_) => {
                                *malformed = true;
                                segment_valid = false;
                                String::new()
                            }
                        },
                        Err(_) => String::new(),
                    };
                    let start_value = match val_dict.get(b"St") {
                        Ok(st_obj) => match doc.dereference(st_obj).and_then(|(_, o)| o.as_i64()) {
                            Ok(v) if v >= 1 => match u32::try_from(v) {
                                Ok(parsed) => parsed,
                                Err(_) => {
                                    *malformed = true;
                                    segment_valid = false;
                                    1
                                }
                            },
                            _ => {
                                *malformed = true;
                                segment_valid = false;
                                1
                            }
                        },
                        Err(_) => 1,
                    };
                    segments.push(PageLabelSegment {
                        start_0,
                        spec: segment_valid.then_some(ValidPageLabelSpec {
                            style,
                            prefix,
                            start_value,
                        }),
                    });
                }
            }
            Err(_) => {
                *malformed = true;
                *tree_ambiguous = true;
            }
        }
    }

    if let Ok(kids_obj) = dict.get(b"Kids") {
        match doc.dereference(kids_obj).and_then(|(_, o)| o.as_array()) {
            Ok(kids) => {
                for kid in kids {
                    if segments.len() >= MAX_PAGE_LABEL_SEGMENTS {
                        *malformed = true;
                        *tree_ambiguous = true;
                        return;
                    }
                    let kid_id = kid.as_reference().ok();
                    if let Some(id) = kid_id
                        && !ancestors.insert(id)
                    {
                        *malformed = true;
                        *tree_ambiguous = true;
                        continue;
                    }
                    if let Ok((_, kid_resolved)) = doc.dereference(kid)
                        && let Ok(kid_dict) = kid_resolved.as_dict()
                    {
                        walk_page_label_tree(
                            doc,
                            kid_dict,
                            depth + 1,
                            ancestors,
                            visited_nodes,
                            segments,
                            malformed,
                            tree_ambiguous,
                        );
                    } else {
                        *malformed = true;
                        *tree_ambiguous = true;
                    }
                    if let Some(id) = kid_id {
                        ancestors.remove(&id);
                    }
                }
            }
            Err(_) => {
                *malformed = true;
                *tree_ambiguous = true;
            }
        }
    }
}

fn format_page_label_number(style: u8, n: u32) -> Option<String> {
    match style {
        b'D' => Some(n.to_string()),
        b'R' => format_roman(n, true),
        b'r' => format_roman(n, false),
        b'A' => format_alpha(n, true),
        b'a' => format_alpha(n, false),
        _ => None,
    }
}

fn format_roman(mut n: u32, upper: bool) -> Option<String> {
    if n == 0 || n > 3999 {
        return None;
    }
    const TABLE: &[(u32, &str)] = &[
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ];
    let mut out = String::new();
    for &(val, sym) in TABLE {
        while n >= val {
            out.push_str(sym);
            n -= val;
        }
    }
    Some(if upper { out } else { out.to_ascii_lowercase() })
}

fn format_alpha(n: u32, upper: bool) -> Option<String> {
    if n == 0 {
        return None;
    }
    let idx = (n - 1) % 26;
    let repeat = ((n - 1) / 26) + 1;
    if repeat as usize > MAX_PAGE_LABEL_CHARS {
        return None;
    }
    let base = if upper { b'A' } else { b'a' };
    let ch = (base + idx as u8) as char;
    Some(std::iter::repeat_n(ch, repeat as usize).collect())
}

/// Records the ADR-003 unsupported PDF thumbnail warning without touching the destination path.
pub(crate) fn record_pdf_thumbnail_unsupported(metadata: &mut DocumentMetadata) {
    crate::metadata::add_diagnostic(
        metadata,
        DiagnosticStage::Thumbnail,
        DiagnosticSeverity::Warning,
        "pdf_thumbnail_unsupported",
        "PDF thumbnail rendering is not supported in inspect/extract; use `glassbox screenshot` to render PDF pages",
        None,
    );
    crate::metadata::mark_partial(metadata);
}

/// Populates content-free [`DocumentMetadata`] from already-reserved PDF bytes.
///
/// Caller MUST hold an active [`PdfByteReservation`] covering `bytes`. Performs bounded
/// structural inspection via `lopdf` without acquiring a second budget reservation,
/// extracting page prose, or running OCR. Preserves verified facts for locked PDFs,
/// leaves unsubstantiated text-layer and OCR readiness `unknown`, and records
/// `pdf_thumbnail_unsupported` without opening any destination path when `thumbnail` is
/// requested on a valid PDF.
fn metadata_from_admitted_bytes(
    bytes: &[u8],
    metadata: &mut DocumentMetadata,
    thumbnail: Option<&crate::reports::ThumbnailOptions>,
) -> xml::Result<()> {
    let analysis =
        analyze_pdf_structure(bytes).map_err(|e| Box::new(e) as Box<dyn std::error::Error>)?;

    metadata.encryption = analysis.encryption;
    metadata.pdf = Some(analysis.pdf_signals);
    metadata.extraction_support = SupportStatus::Supported;
    metadata.text_layer = TextLayerStatus::Unknown;
    metadata.ocr_recommended = OcrRecommendation::Unknown;

    if analysis.locked {
        crate::metadata::add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Info,
            "encrypted_document",
            "PDF is password-protected (locked); encrypted structure and counts are inaccessible",
            None,
        );
        crate::metadata::add_provenance(
            metadata,
            "lopdf-structure",
            "pdf-encryption-and-trailer",
            FactSource::NativeStructure,
        );
        if thumbnail.is_some() {
            record_pdf_thumbnail_unsupported(metadata);
        }
        return Ok(());
    }

    crate::metadata::add_count(
        metadata,
        NativeUnit::PhysicalPage,
        Some(analysis.pages.len() as u64),
        FactSource::NativeStructure,
        Completeness::Exact,
    );

    for (field, value, completeness) in analysis.info_fields {
        crate::metadata::add_property(metadata, field, value, completeness);
    }
    for name in analysis.embedded_files {
        crate::metadata::add_schema(
            metadata,
            crate::reports::SchemaKind::Embedded,
            name,
            FactSource::NativeStructure,
        );
    }
    if analysis.info_clipped {
        crate::metadata::add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "metadata_cap_exceeded",
            format!("PDF /Info value character cap of {MAX_INFO_VALUE_CHARS} exceeded"),
            None,
        );
        crate::metadata::mark_partial(metadata);
    }
    if analysis.catalog_cap_exceeded {
        crate::metadata::add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "metadata_cap_exceeded",
            format!(
                "PDF catalog metadata inspection cap exceeded (node budget {MAX_CATALOG_VISITED_NODES}, XMP cap {MAX_PDF_XMP_BYTES} bytes); retaining partial catalog signals"
            ),
            None,
        );
        crate::metadata::mark_partial(metadata);
    }
    if analysis.page_labels_malformed {
        crate::metadata::add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "pdf_page_labels_malformed",
            "PDF /PageLabels tree contained malformed or unverified entries; omitting unverified labels and retaining physical ordinals",
            None,
        );
    }

    for page in &analysis.pages {
        metadata.native_page_signals.push(NativePageSignal {
            page_index: (page.page_number - 1) as u64,
            text_layer: TextLayerStatus::Unknown,
            ocr_recommended: OcrRecommendation::Unknown,
            object_counts: Vec::new(),
            coverage: Completeness::Exact,
            uncertainties: Vec::new(),
            width_points: page.width_points,
            height_points: page.height_points,
            rotation_quarter_turns: page.rotation_quarter_turns,
        });
    }

    crate::metadata::add_provenance(
        metadata,
        "lopdf-structure",
        "pdf-catalog-pages-info-and-labels",
        FactSource::NativeStructure,
    );

    if thumbnail.is_some() {
        record_pdf_thumbnail_unsupported(metadata);
    }
    Ok(())
}

/// Acquires one [`PdfByteBudget`] reservation for borrowed PDF bytes and delegates to
/// [`metadata_from_admitted_bytes`].
fn metadata_from_bytes_with_budget(
    bytes: &[u8],
    metadata: &mut DocumentMetadata,
    thumbnail: Option<&crate::reports::ThumbnailOptions>,
    budget: &PdfByteBudget,
) -> xml::Result<()> {
    let _reservation = budget
        .reserve(bytes.len() as u64)
        .map_err(|e| Box::new(e) as Box<dyn std::error::Error>)?;
    metadata_from_admitted_bytes(bytes, metadata, thumbnail)
}

/// Populates content-free [`DocumentMetadata`] from borrowed PDF bytes under the global
/// aggregate [`PdfByteBudget`].
pub(crate) fn metadata_from_bytes(
    bytes: &[u8],
    metadata: &mut DocumentMetadata,
    thumbnail: Option<&crate::reports::ThumbnailOptions>,
) -> xml::Result<()> {
    metadata_from_bytes_with_budget(bytes, metadata, thumbnail, PdfByteBudget::global())
}

/// Reads content-free PDF metadata from an already-opened pinned native file handle under a
/// single [`PdfByteBudget`] reservation across staging and analysis.
#[cfg(not(target_arch = "wasm32"))]
fn metadata_from_file_with_budget(
    file: &mut std::fs::File,
    file_len: u64,
    metadata: &mut DocumentMetadata,
    thumbnail: Option<&crate::reports::ThumbnailOptions>,
    budget: &PdfByteBudget,
) -> xml::Result<()> {
    let (bytes, reservation) =
        read_admitted_pdf_bytes(file, file_len, MAX_PDF_BYTES_NATIVE, budget)
            .map_err(|e| Box::new(e) as Box<dyn std::error::Error>)?;
    let outcome = metadata_from_admitted_bytes(&bytes, metadata, thumbnail);
    drop(bytes);
    drop(reservation);
    outcome
}

/// Reads content-free PDF metadata directly from an already-opened pinned native file handle.
///
/// Acquires exactly one aggregate [`PdfByteBudget`] reservation before staging bytes with a
/// 1-byte growth probe, then delegates directly to [`metadata_from_admitted_bytes`] and
/// releases the reservation on success, error, or unwind.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn metadata_from_file(
    file: &mut std::fs::File,
    file_len: u64,
    metadata: &mut DocumentMetadata,
    thumbnail: Option<&crate::reports::ThumbnailOptions>,
) -> xml::Result<()> {
    metadata_from_file_with_budget(file, file_len, metadata, thumbnail, PdfByteBudget::global())
}

/// Extracts selected physical PDF pages from a pinned native file descriptor under `budget`.
#[cfg(not(target_arch = "wasm32"))]
fn inspect_from_file_with_budget(
    file: &mut std::fs::File,
    file_len: u64,
    report: &mut InspectReport,
    options: &InspectOptions,
    budget: &PdfByteBudget,
) {
    match read_admitted_pdf_bytes(file, file_len, MAX_PDF_BYTES_NATIVE, budget) {
        Ok((bytes, reservation)) => {
            inspect_admitted_bytes(&bytes, report, options);
            drop(bytes);
            drop(reservation);
        }
        Err(error) => record_extract_error(report, error),
    }
}

/// Extracts selected physical PDF pages from a pinned native file descriptor without reopening path.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn inspect_from_file(
    file: &mut std::fs::File,
    file_len: u64,
    report: &mut InspectReport,
    options: &InspectOptions,
) {
    inspect_from_file_with_budget(file, file_len, report, options, PdfByteBudget::global());
}

/// Extracts selected physical PDF pages from a filesystem path (native fallback when no pinned fd).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn inspect(path: &Path, report: &mut InspectReport, options: &InspectOptions) {
    match std::fs::File::open(path) {
        Ok(mut file) => match file.metadata() {
            Ok(meta) => inspect_from_file(&mut file, meta.len(), report, options),
            Err(error) => report.error("pdf", error),
        },
        Err(error) => report.error("pdf", error),
    }
}

/// Extracts selected physical PDF pages from a borrowed byte buffer under `budget`.
fn inspect_bytes_with_budget(
    bytes: &[u8],
    report: &mut InspectReport,
    options: &InspectOptions,
    budget: &PdfByteBudget,
) {
    match budget.reserve(bytes.len() as u64) {
        Ok(reservation) => {
            inspect_admitted_bytes(bytes, report, options);
            drop(reservation);
        }
        Err(error) => record_extract_error(report, error),
    }
}

/// Extracts selected physical PDF pages from an owned or borrowed byte buffer (native and WASM).
pub(crate) fn inspect_bytes(bytes: &[u8], report: &mut InspectReport, options: &InspectOptions) {
    inspect_bytes_with_budget(bytes, report, options, PdfByteBudget::global());
}

/// Structured outcome of extracting page 1 from an embedded iWork `QuickLook/Preview.pdf`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum IworkPdfPreviewOutcome {
    /// Page 1 yielded usable digital or verified-blank text, possibly bounded by PDF GFM
    /// retention limits or the caller/preview character budget (including when clipping removes
    /// every retained fragment).
    Usable {
        text: String,
        retention: crate::pdf_gfm::PdfRetentionOutcome,
        budget_truncated: bool,
    },
    /// Page 1 is image-only or lacks an extractable text layer and requires OCR.
    NeedsOcr,
}

/// Extracts a bounded first-page preview from an embedded iWork `QuickLook/Preview.pdf`
/// using production PDF GFM retention limits.
///
/// Accepts raw embedded PDF bytes and the caller/preview character cap `max_chars`.
/// Returns [`IworkPdfPreviewOutcome::Usable`] when page 1 yields digital or verified-blank text
/// (including when PDF GFM retention or `max_chars` clipping removes every retained fragment),
/// [`IworkPdfPreviewOutcome::NeedsOcr`] when page 1 genuinely lacks an extractable text layer,
/// or `Err` on parse/safety-limit failure. Never leaks outer PDF `page_count` or `PhysicalPage`
/// units.
pub(crate) fn extract_iwork_preview_bytes(
    bytes: &[u8],
    max_chars: usize,
) -> Result<IworkPdfPreviewOutcome, String> {
    extract_iwork_preview_bytes_with_limits(bytes, max_chars, PdfRetentionLimits::default())
}

/// Extracts a bounded first-page preview from an embedded iWork `QuickLook/Preview.pdf`
/// with explicit PDF Markdown retention limits.
///
/// Accepts raw embedded PDF bytes, character cap `max_chars`, and explicit `retention_limits`.
/// Propagates [`crate::pdf_gfm::PdfRetentionOutcome`] and `budget_truncated` instead of
/// discarding retention outcomes or misclassifying a clipped-to-empty preview as `NeedsOcr`.
pub(crate) fn extract_iwork_preview_bytes_with_limits(
    bytes: &[u8],
    max_chars: usize,
    retention_limits: PdfRetentionLimits,
) -> Result<IworkPdfPreviewOutcome, String> {
    let _reservation = PdfByteBudget::global()
        .reserve(bytes.len() as u64)
        .map_err(|e| e.to_string())?;
    let analysis = analyze_pdf_structure(bytes).map_err(|e| e.to_string())?;
    if analysis.locked {
        return Err("embedded iWork PDF preview is password-protected".into());
    }
    if analysis.pages.is_empty() {
        return Ok(IworkPdfPreviewOutcome::Usable {
            text: String::new(),
            retention: crate::pdf_gfm::PdfRetentionOutcome::default(),
            budget_truncated: false,
        });
    }
    let page1_info = &analysis.pages[0];
    let extracted =
        pdf_inspector::extract_pages_markdown_mem(bytes, Some(&[0])).map_err(|e| e.to_string())?;
    let Some(page_md) = extracted.pages.first() else {
        return Err("pdf-inspector returned no page result for iWork PDF preview".into());
    };
    if page_md.page != 0 {
        return Err("pdf-inspector returned unexpected page index for iWork PDF preview".into());
    }
    let engine_needs_ocr = page_md.needs_ocr || extracted.pages_needing_ocr.contains(&1);
    if page1_info.verified_blank && page_md.markdown.trim().is_empty() {
        return Ok(IworkPdfPreviewOutcome::Usable {
            text: String::new(),
            retention: crate::pdf_gfm::PdfRetentionOutcome::default(),
            budget_truncated: false,
        });
    }
    if engine_needs_ocr || page_md.markdown.trim().is_empty() {
        return Ok(IworkPdfPreviewOutcome::NeedsOcr);
    }
    let (fragment, retention) = if page_md.markdown.len() <= retention_limits.max_extracted_bytes
        && retention_limits.max_gfm_events == crate::pdf_gfm::MAX_GFM_EVENTS
        && retention_limits.max_gfm_depth == crate::pdf_gfm::MAX_GFM_DEPTH
    {
        crate::pdf_gfm::parse_pdf_markdown_to_fragment(1, &page_md.markdown)
    } else {
        crate::pdf_gfm::parse_pdf_markdown_to_fragment_with_limits(
            1,
            &page_md.markdown,
            retention_limits.max_gfm_events,
            retention_limits.max_gfm_depth,
            retention_limits.max_extracted_bytes,
        )
    };
    let budgeted = budget_unit_fragment(&fragment, &[], SourceBudget::new(max_chars, None));
    let budget_truncated = budgeted.telemetry.truncated;
    if retention.is_truncated() || budget_truncated {
        return Ok(IworkPdfPreviewOutcome::Usable {
            text: budgeted.plain_text,
            retention,
            budget_truncated,
        });
    }
    if budgeted.plain_text.trim().is_empty() {
        if page1_info.verified_blank {
            return Ok(IworkPdfPreviewOutcome::Usable {
                text: String::new(),
                retention,
                budget_truncated: false,
            });
        }
        return Ok(IworkPdfPreviewOutcome::NeedsOcr);
    }
    Ok(IworkPdfPreviewOutcome::Usable {
        text: budgeted.plain_text,
        retention,
        budget_truncated: false,
    })
}

fn record_extract_error(report: &mut InspectReport, error: PdfAdapterError) {
    match error {
        PdfAdapterError::SafetyLimit(msg) => {
            let terminal = TerminalOutcome::ResourceCap {
                code: "pdf_safety_limit",
                message: msg,
            };
            report
                .structured_diagnostics
                .push(terminal.to_diagnostic(None));
            report.terminal_outcome = Some(terminal);
        }
        PdfAdapterError::Parse(msg) => {
            report.error("pdf", msg);
        }
        #[cfg(not(target_arch = "wasm32"))]
        PdfAdapterError::Io(msg) => {
            report.error("input", msg);
        }
    }
}

/// Retention ceilings applied during per-page PDF Markdown GFM projection.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PdfRetentionLimits {
    pub(crate) max_gfm_events: usize,
    pub(crate) max_gfm_depth: usize,
    pub(crate) max_extracted_bytes: usize,
}

impl Default for PdfRetentionLimits {
    fn default() -> Self {
        Self {
            max_gfm_events: crate::pdf_gfm::MAX_GFM_EVENTS,
            max_gfm_depth: crate::pdf_gfm::MAX_GFM_DEPTH,
            max_extracted_bytes: MAX_EXTRACTED_TEXT_BYTES,
        }
    }
}

/// Core shared pure-Rust PDF extraction on already-reserved bytes using production limits.
fn inspect_admitted_bytes(bytes: &[u8], report: &mut InspectReport, options: &InspectOptions) {
    inspect_admitted_bytes_with_limits(bytes, report, options, PdfRetentionLimits::default());
}

/// Core shared pure-Rust PDF extraction on already-reserved bytes with explicit retention bounds.
fn inspect_admitted_bytes_with_limits(
    bytes: &[u8],
    report: &mut InspectReport,
    options: &InspectOptions,
    retention_limits: PdfRetentionLimits,
) {
    let analysis = match analyze_pdf_structure(bytes) {
        Ok(analysis) => analysis,
        Err(error) => {
            record_extract_error(report, error);
            return;
        }
    };

    if analysis.locked {
        let terminal = TerminalOutcome::ConfirmedEncrypted {
            code: "encrypted_document",
            message: "PDF is password-protected (locked); content extraction requires unlocking"
                .to_owned(),
        };
        report
            .structured_diagnostics
            .push(terminal.to_diagnostic(None));
        report.terminal_outcome = Some(terminal);
        return;
    }

    let page_count = analysis.pages.len();
    report.counts.pages = Some(page_count);

    // Populate summary/geometry for legacy callers.
    let mut summary = PdfDocumentSummary {
        version: analysis.version.clone(),
        page_count,
        ..PdfDocumentSummary::default()
    };
    for (field, value, _) in &analysis.info_fields {
        match field {
            EmbeddedMetadataField::Title => summary.title = Some(value.clone()),
            EmbeddedMetadataField::Author => summary.author = Some(value.clone()),
            EmbeddedMetadataField::Subject => summary.subject = Some(value.clone()),
            EmbeddedMetadataField::Keywords => summary.keywords = Some(value.clone()),
            EmbeddedMetadataField::Creator => summary.creator = Some(value.clone()),
            EmbeddedMetadataField::Producer => summary.producer = Some(value.clone()),
            EmbeddedMetadataField::CreatedAt => summary.creation_date = Some(value.clone()),
            EmbeddedMetadataField::ModifiedAt => summary.mod_date = Some(value.clone()),
            _ => {}
        }
    }
    let geometry: Vec<PdfGeometry> = analysis
        .pages
        .iter()
        .filter_map(|p| {
            Some(PdfGeometry {
                page_number: p.page_number as usize,
                width_points: p.width_points?,
                height_points: p.height_points?,
            })
        })
        .collect();

    if analysis.page_labels_malformed {
        report.structured_diagnostics.push(Diagnostic {
            stage: DiagnosticStage::Metadata,
            severity: DiagnosticSeverity::Warning,
            code: "pdf_page_labels_malformed".into(),
            message:
                "PDF /PageLabels tree contained malformed or unverified entries; omitting unverified labels and retaining physical ordinals"
                    .into(),
            unit_index: None,
        });
    }

    // Resolve selection against verified physical page count BEFORE allocating any index list.
    let effective_selection = options
        .native_selection
        .clone()
        .unwrap_or(match options.max_pages {
            Some(cap) => NativeSelection::FirstN { count: cap as u64 },
            None => NativeSelection::All,
        });
    let plan = match crate::selection::begin(
        report,
        &effective_selection,
        NativeUnit::PhysicalPage,
        page_count as u64,
    ) {
        Ok(plan) => plan,
        Err(_) => return,
    };

    let selected_count = plan.selected_existing_count();
    if selected_count > MAX_SELECTED_PAGES_PER_REQUEST as u64 {
        record_extract_error(
            report,
            PdfAdapterError::SafetyLimit(format!(
                "selected PDF page count {selected_count} exceeds per-request cap exceeded ({MAX_SELECTED_PAGES_PER_REQUEST})"
            )),
        );
        return;
    }

    if selected_count == 0 {
        report.pdf = Some(PdfAnalysis {
            digital_signal: "empty",
            identification_pages: Vec::new(),
            preview_complete: true,
            basis: "lopdf+pdf-inspector",
            metadata: summary,
            geometry,
            text_complete: true,
        });
        return;
    }

    let selected_1based = plan.indices();
    let mut selected_0based = Vec::with_capacity(selected_1based.len());
    for &p1 in &selected_1based {
        let Ok(p0) = u32::try_from(p1.saturating_sub(1)) else {
            report.error("pdf", format!("PDF page index {p1} overflows u32"));
            return;
        };
        selected_0based.push(p0);
    }

    // Call pdf-inspector ONCE for the entire selected page set.
    let extracted = match pdf_inspector::extract_pages_markdown_mem(bytes, Some(&selected_0based)) {
        Ok(res) => res,
        Err(error) => {
            report.error("pdf", format!("PDF extraction failed: {error}"));
            return;
        }
    };

    // Reconcile 0-based `PageMarkdown.page` and 1-based `pages_needing_ocr` strictly 1-to-1.
    if extracted.pages.len() != selected_1based.len() {
        report.error(
            "pdf",
            format!(
                "pdf-inspector page count mismatch: requested {}, received {}",
                selected_1based.len(),
                extracted.pages.len()
            ),
        );
        return;
    }

    let selected_set: HashSet<u32> = selected_1based.iter().map(|&p| p as u32).collect();
    let mut returned_by_page: HashMap<u32, &pdf_inspector::PageMarkdown> =
        HashMap::with_capacity(extracted.pages.len());
    for page_md in &extracted.pages {
        let Some(page_1based) = page_md.page.checked_add(1) else {
            report.error("pdf", "pdf-inspector returned overflowing page index");
            return;
        };
        if !selected_set.contains(&page_1based) {
            report.error(
                "pdf",
                format!("pdf-inspector returned unexpected page ordinal {page_1based}"),
            );
            return;
        }
        if returned_by_page.insert(page_1based, page_md).is_some() {
            report.error(
                "pdf",
                format!("pdf-inspector returned duplicate page ordinal {page_1based}"),
            );
            return;
        }
    }
    if returned_by_page.len() != selected_1based.len() {
        report.error(
            "pdf",
            "pdf-inspector omitted one or more selected physical pages",
        );
        return;
    }

    let ocr_flagged_1based: HashSet<u32> = extracted.pages_needing_ocr.iter().copied().collect();
    for &flagged in &ocr_flagged_1based {
        if !selected_set.contains(&flagged) {
            report.error(
                "pdf",
                format!("pdf-inspector flagged unexpected page ordinal {flagged} as needing OCR"),
            );
            return;
        }
    }

    let ocr_reasons_by_page: HashMap<u32, &[String]> = extracted
        .ocr_reasons_by_page
        .iter()
        .map(|entry| (entry.page, entry.reasons.as_slice()))
        .collect();
    let mut companion = RichCompanion::new();
    let mut total_md_bytes: usize = 0;
    let mut document_retention = crate::pdf_gfm::PdfRetentionOutcome::default();
    let mut identification_pages = Vec::with_capacity(selected_1based.len());
    let mut any_ocr_needed = false;
    let mut any_digital = false;

    for &p1_u64 in &selected_1based {
        let p1 = p1_u64 as u32;
        let page_info = &analysis.pages[(p1 - 1) as usize];
        let page_md = returned_by_page[&p1];
        let engine_needs_ocr = page_md.needs_ocr || ocr_flagged_1based.contains(&p1);
        let md_trimmed_empty = page_md.markdown.trim().is_empty();

        // Verified blank page: absent/empty /Contents AND no annotation with /AP.
        if page_info.verified_blank && md_trimmed_empty {
            report.native_units.push(ContentUnit {
                unit_index: p1_u64,
                unit: NativeUnit::PhysicalPage,
                source_part: Some(format!("page {p1}")),
                label: page_info.label.clone(),
                marker_index: None,
                start_ms: None,
                end_ms: None,
                status: Some(ContentUnitStatus::Blank),
                text: Some(String::new()),
                rows: Vec::new(),
                provenance: vec![ExtractionProvenance {
                    reader: "pdf-inspector".into(),
                    stage: "pure-rust-pdf-extract".into(),
                    source: FactSource::NativeStructure,
                    origin: ContentOrigin::Native,
                    ocr: None,
                }],
                completeness: Completeness::Exact,
            });
            identification_pages.push(PdfPageSignal {
                page_number: p1 as usize,
                text_layer: "blank",
                native_chars: 0,
                needs_ocr: false,
                ocr_status: "not_needed",
            });
            continue;
        }

        // Detect broken /ToUnicode CMaps or unmapped CID glyphs (U+FFFD, U+FFFE, Private Use Area)
        // that look like a present text layer but carry corrupted prose.
        // Severe (>= 60%) escalates to `ocr_needed` (`text: null`), whereas moderate (5%..<60%
        // or >= 5 unmapped glyphs below 60%) retains readable digital text with `Partial` status
        // and a `pdf_unmapped_glyphs` warning instead of being short-circuited solely by
        // `pdf-inspector`'s `suspected_garbled_text` heuristic.
        let (unmapped_count, non_ws_count) = count_unmapped_pdf_glyphs(&page_md.markdown);
        let severe_unmapped = non_ws_count >= 8
            && unmapped_count.saturating_mul(100) >= non_ws_count.saturating_mul(60);
        let moderate_unmapped = !severe_unmapped
            && non_ws_count >= 8
            && (unmapped_count >= 5
                || unmapped_count.saturating_mul(100) >= non_ws_count.saturating_mul(5));
        let only_suspected_garbled = page_md.ocr_reason.as_deref()
            == Some(pdf_inspector::OCR_REASON_SUSPECTED_GARBLED_TEXT)
            && ocr_reasons_by_page.get(&p1).is_none_or(|reasons| {
                reasons
                    .iter()
                    .all(|r| r == pdf_inspector::OCR_REASON_SUSPECTED_GARBLED_TEXT)
            });
        let suppress_engine_ocr_for_moderate_pua =
            engine_needs_ocr && !md_trimmed_empty && moderate_unmapped && only_suspected_garbled;

        // Selected OCR-needed or undecodable page when blankness is NOT verified.
        if (engine_needs_ocr && !suppress_engine_ocr_for_moderate_pua)
            || md_trimmed_empty
            || severe_unmapped
        {
            any_ocr_needed = true;
            let reason = if severe_unmapped {
                "unmapped_glyphs_broken_tounicode"
            } else {
                page_md
                    .ocr_reason
                    .as_deref()
                    .unwrap_or("scanned_or_no_extractable_text")
            };
            report.native_units.push(ContentUnit {
                unit_index: p1_u64,
                unit: NativeUnit::PhysicalPage,
                source_part: Some(format!("page {p1}")),
                label: page_info.label.clone(),
                marker_index: None,
                start_ms: None,
                end_ms: None,
                status: Some(ContentUnitStatus::OcrNeeded),
                text: None,
                rows: Vec::new(),
                provenance: Vec::new(),
                completeness: Completeness::Partial,
            });
            report.structured_diagnostics.push(Diagnostic {
                stage: DiagnosticStage::Ocr,
                severity: DiagnosticSeverity::Warning,
                code: "needs_ocr".into(),
                message: format!(
                    "PDF page {p1} requires OCR ({reason}); use `glassbox parse` or external OCR"
                ),
                unit_index: Some(p1_u64),
            });
            identification_pages.push(PdfPageSignal {
                page_number: p1 as usize,
                text_layer: "absent",
                native_chars: 0,
                needs_ocr: true,
                ocr_status: "ocr_needed",
            });
            continue;
        }
        if moderate_unmapped {
            report.structured_diagnostics.push(Diagnostic {
                stage: DiagnosticStage::Extraction,
                severity: DiagnosticSeverity::Warning,
                code: "pdf_unmapped_glyphs".into(),
                message: format!(
                    "PDF page {p1} contains {unmapped_count}/{non_ws_count} unmapped or private-use glyphs; verify or OCR this page"
                ),
                unit_index: Some(p1_u64),
            });
        }

        // Enforce unified PDF Markdown retention limits (cumulative bytes, per-page GFM events,
        // and container nesting depth) in one bounded pass that closes all open markup cleanly.
        let remaining_bytes = retention_limits
            .max_extracted_bytes
            .saturating_sub(total_md_bytes);
        let (fragment, page_retention) = crate::pdf_gfm::parse_pdf_markdown_to_fragment_with_limits(
            p1 as usize,
            &page_md.markdown,
            retention_limits.max_gfm_events,
            retention_limits.max_gfm_depth,
            remaining_bytes,
        );
        total_md_bytes = total_md_bytes.saturating_add(page_retention.admitted_bytes);
        document_retention.merge(page_retention);
        let unit_partial = page_retention.is_truncated() || moderate_unmapped;

        // Derive plain text for legacy `report.text` (canonical extraction re-budgets from
        // `rich_companion` via `selection::apply_content_limits_with_companion` so plain text
        // and Markdown both come from the exact same retained structure).
        let preview_budgeted = budget_unit_fragment(
            &fragment,
            &[],
            SourceBudget::new(options.max_chars, options.max_tokens),
        );
        let native_chars = preview_budgeted.plain_text.chars().count();
        if !preview_budgeted.plain_text.is_empty() {
            if !report.text.content.is_empty() {
                report.append_text("\n\n", options.max_chars);
            }
            report.append_text(&preview_budgeted.plain_text, options.max_chars);
        }

        companion.insert_fragment(fragment);
        any_digital = true;

        report.native_units.push(ContentUnit {
            unit_index: p1_u64,
            unit: NativeUnit::PhysicalPage,
            source_part: Some(format!("page {p1}")),
            label: page_info.label.clone(),
            marker_index: None,
            start_ms: None,
            end_ms: None,
            status: None,
            text: Some(preview_budgeted.plain_text),
            rows: Vec::new(),
            provenance: vec![ExtractionProvenance {
                reader: "pdf-inspector".into(),
                stage: "pure-rust-pdf-extract".into(),
                source: FactSource::NativeStructure,
                origin: ContentOrigin::Native,
                ocr: None,
            }],
            completeness: if unit_partial {
                Completeness::Partial
            } else {
                Completeness::Exact
            },
        });

        identification_pages.push(PdfPageSignal {
            page_number: p1 as usize,
            text_layer: "present",
            native_chars,
            needs_ocr: false,
            ocr_status: "not_needed",
        });
    }

    let retention_truncated = document_retention.is_truncated();
    if retention_truncated {
        let terminal = if document_retention.byte_limit_reached
            && !document_retention.event_limit_reached
            && !document_retention.depth_truncated
        {
            TerminalOutcome::ResourceCap {
                code: "pdf_text_byte_cap",
                message: format!(
                    "PDF extracted text cap exceeded ({} bytes)",
                    retention_limits.max_extracted_bytes
                ),
            }
        } else {
            TerminalOutcome::ResourceCap {
                code: "pdf_gfm_retention_limit",
                message: format!(
                    "PDF Markdown retention safety limit exceeded ({}); retained closed partial markup",
                    document_retention.reason_summary()
                ),
            }
        };
        report
            .structured_diagnostics
            .push(terminal.to_diagnostic(None));
        report.terminal_outcome = Some(terminal);
        report.text.truncated = true;
    }

    if !companion.is_empty() {
        report.rich_companion = Some(companion);
    }

    report.pdf = Some(PdfAnalysis {
        digital_signal: match (any_digital, any_ocr_needed) {
            (true, false) => "digital",
            (false, true) => "scanned",
            (true, true) => "mixed",
            (false, false) => "blank",
        },
        identification_pages,
        preview_complete: !retention_truncated && !any_ocr_needed,
        basis: "lopdf+pdf-inspector",
        metadata: summary,
        geometry,
        text_complete: !retention_truncated && !any_ocr_needed,
    });
}

const MAX_CATALOG_VISITED_NODES: usize = 16_384;
const MAX_PDF_OUTLINE_ITEMS: u64 = 4_096;
const MAX_PDF_FORM_FIELDS: u64 = 4_096;
const MAX_PDF_EMBEDDED_FILES: usize = 256;
const MAX_PDF_ANNOTS_PER_PAGE: usize = 1_024;
const MAX_PDF_TOTAL_ANNOTS: u64 = 16_384;
const MAX_PDF_ANNOT_SUBTYPE_BYTES: usize = 64;
const MAX_PDF_XMP_BYTES: usize = 256 * 1024;

/// Isolated traversal budget for best-effort PDF catalog signal walkers.
///
/// Keeps `/AcroForm`, `/EmbeddedFiles`, and `/Outlines` traversal strictly separate from
/// `walk_page_tree`'s `MAX_STRUCTURAL_VISITED_NODES` budget so catalog truncation never
/// causes a valid `/Pages` tree to fail with `PdfAdapterError::SafetyLimit`.
struct CatalogWalkBudget {
    visited_nodes: usize,
    cap_exceeded: bool,
}

impl CatalogWalkBudget {
    /// Creates a fresh zero-utilization catalog walk budget.
    fn new() -> Self {
        Self {
            visited_nodes: 0,
            cap_exceeded: false,
        }
    }

    /// Consumes one catalog traversal step; returns `false` and records `cap_exceeded`
    /// once [`MAX_CATALOG_VISITED_NODES`] is reached.
    fn try_step(&mut self) -> bool {
        if self.visited_nodes >= MAX_CATALOG_VISITED_NODES {
            self.cap_exceeded = true;
            return false;
        }
        self.visited_nodes = self.visited_nodes.saturating_add(1);
        true
    }
}

/// Outcome of bounded single-pass PDF stream decompression.
#[derive(Debug, PartialEq, Eq)]
enum BoundedStreamOutcome<'a> {
    /// Decoded stream payload within the caller's byte cap (borrowed when unfiltered).
    Decoded(std::borrow::Cow<'a, [u8]>),
    /// Decoded or raw stream length exceeded `max_bytes`; decoding stopped without materializing more.
    CapExceeded,
    /// Unsupported filter chain, non-trivial predictor, or malformed compressed data.
    UnsupportedOrInvalid,
}

/// Returns `true` when `/DecodeParms` specifies a PNG/TIFF `/Predictor > 1`.
fn stream_has_nontrivial_predictor(dict: &Dictionary) -> bool {
    let Ok(dp) = dict.get(b"DecodeParms") else {
        return false;
    };
    let check_dict = |d: &Dictionary| {
        d.get(b"Predictor")
            .ok()
            .and_then(|o| o.as_i64().ok())
            .is_some_and(|p| p > 1)
    };
    match dp {
        Object::Dictionary(d) => check_dict(d),
        Object::Array(arr) => arr
            .iter()
            .any(|item| item.as_dict().ok().is_some_and(check_dict)),
        _ => false,
    }
}

/// Decompresses an unfiltered or single-pass `/FlateDecode` PDF stream up to `max_bytes`.
///
/// Accepts a `lopdf::Stream` and strict decoded byte ceiling `max_bytes`. Never calls
/// `lopdf::Stream::decompressed_content()` and never clones `stream.content` above `max_bytes`.
/// Returns [`BoundedStreamOutcome::CapExceeded`] as soon as output would exceed `max_bytes`,
/// or [`BoundedStreamOutcome::UnsupportedOrInvalid`] for multi-stage/non-Flate filters or invalid zlib data.
fn decompress_pdf_stream_bounded(
    stream: &lopdf::Stream,
    max_bytes: usize,
) -> BoundedStreamOutcome<'_> {
    let filter_kind = match stream.dict.get(b"Filter") {
        Err(_) => None,
        Ok(Object::Name(name)) => Some(name.as_slice()),
        Ok(Object::Array(arr)) if arr.is_empty() => None,
        Ok(Object::Array(arr)) if arr.len() == 1 => match arr[0].as_name() {
            Ok(name) => Some(name),
            Err(_) => return BoundedStreamOutcome::UnsupportedOrInvalid,
        },
        Ok(_) => return BoundedStreamOutcome::UnsupportedOrInvalid,
    };

    let Some(filter_name) = filter_kind else {
        if stream.content.len() > max_bytes {
            return BoundedStreamOutcome::CapExceeded;
        }
        return BoundedStreamOutcome::Decoded(std::borrow::Cow::Borrowed(
            stream.content.as_slice(),
        ));
    };

    if (filter_name != b"FlateDecode" && filter_name != b"Fl")
        || stream_has_nontrivial_predictor(&stream.dict)
    {
        return BoundedStreamOutcome::UnsupportedOrInvalid;
    }

    let mut decoder = ZlibDecoder::new(stream.content.as_slice());
    let mut out = Vec::with_capacity(stream.content.len().min(max_bytes).min(8192));
    let mut buf = [0u8; 8192];
    loop {
        match decoder.read(&mut buf) {
            Ok(0) => return BoundedStreamOutcome::Decoded(std::borrow::Cow::Owned(out)),
            Ok(n) => {
                if out.len().saturating_add(n) > max_bytes {
                    return BoundedStreamOutcome::CapExceeded;
                }
                out.extend_from_slice(&buf[..n]);
            }
            Err(_) => return BoundedStreamOutcome::UnsupportedOrInvalid,
        }
    }
}

/// Inspects content-free catalog signals (tagged PDF, AcroForm/XFA/signatures, outlines,
/// embedded attachment names, active-content JS/OpenAction flags, and XMP fallback).
///
/// Uses an isolated [`CatalogWalkBudget`] (`MAX_CATALOG_VISITED_NODES`) and bounded XMP
/// decompression (`MAX_PDF_XMP_BYTES`). Returns `true` when any catalog traversal or XMP
/// byte cap was exceeded so the caller can emit `metadata_cap_exceeded` without failing
/// `/Pages` traversal.
fn populate_pdf_catalog_signals(
    doc: &Document,
    catalog: &Dictionary,
    pdf_signals: &mut PdfDocumentSignals,
    embedded_files: &mut Vec<String>,
    info_fields: &mut Vec<(EmbeddedMetadataField, String, Completeness)>,
) -> bool {
    let mut budget = CatalogWalkBudget::new();

    // 1. Tagged PDF (/StructTreeRoot or /MarkInfo /Marked == true).
    let has_struct_tree = catalog.get(b"StructTreeRoot").is_ok();
    let marked = catalog
        .get(b"MarkInfo")
        .ok()
        .and_then(|o| doc.dereference(o).ok())
        .and_then(|(_, o)| o.as_dict().ok())
        .and_then(|d| d.get(b"Marked").ok())
        .and_then(|o| o.as_bool().ok())
        .unwrap_or(false);
    if has_struct_tree || marked {
        pdf_signals.tagged = Some(true);
    }

    // 2. AcroForm / XFA / Digital Signatures (zero field values read).
    if let Ok(af_obj) = catalog.get(b"AcroForm")
        && let Ok((_, resolved)) = doc.dereference(af_obj)
        && let Ok(af_dict) = resolved.as_dict()
    {
        pdf_signals.has_forms = Some(true);
        if af_dict.get(b"XFA").is_ok() {
            pdf_signals.has_xfa = Some(true);
        }
        if let Ok(sig_flags) = af_dict
            .get(b"SigFlags")
            .and_then(|o| doc.dereference(o))
            .and_then(|(_, o)| o.as_i64())
            && (sig_flags & 1) != 0
        {
            pdf_signals.has_signatures = Some(true);
        }
        if let Ok(fields_obj) = af_dict.get(b"Fields")
            && let Ok((_, resolved_fields)) = doc.dereference(fields_obj)
            && let Ok(fields_arr) = resolved_fields.as_array()
        {
            let mut field_count = 0u64;
            let mut has_sig_field = false;
            let mut seen_fields = HashSet::new();
            walk_pdf_form_fields(
                doc,
                fields_arr,
                0,
                &mut seen_fields,
                &mut budget,
                &mut field_count,
                &mut has_sig_field,
            );
            if field_count > 0 {
                pdf_signals.form_fields = Some(field_count);
            }
            if has_sig_field {
                pdf_signals.has_signatures = Some(true);
            }
        }
    }

    // 3. Active-content security signals (/OpenAction, /AA, /Names /JavaScript).
    if let Ok(oa_obj) = catalog.get(b"OpenAction") {
        pdf_signals.has_open_action = Some(true);
        if action_contains_javascript(doc, oa_obj) {
            pdf_signals.has_javascript = Some(true);
        }
    }
    if let Ok(aa_obj) = catalog.get(b"AA")
        && let Ok((_, resolved)) = doc.dereference(aa_obj)
        && let Ok(aa_dict) = resolved.as_dict()
    {
        for (_, val) in aa_dict.iter() {
            if !budget.try_step() {
                break;
            }
            if action_contains_javascript(doc, val) {
                pdf_signals.has_javascript = Some(true);
                break;
            }
        }
    }

    // 4. /Names dictionary: /JavaScript presence and /EmbeddedFiles attachment names.
    if let Ok(names_obj) = catalog.get(b"Names")
        && let Ok((_, resolved)) = doc.dereference(names_obj)
        && let Ok(names_dict) = resolved.as_dict()
    {
        if names_dict.get(b"JavaScript").is_ok() {
            pdf_signals.has_javascript = Some(true);
        }
        if let Ok(ef_obj) = names_dict.get(b"EmbeddedFiles")
            && let Ok((ef_id, resolved_ef)) = doc.dereference(ef_obj)
            && let Ok(ef_dict) = resolved_ef.as_dict()
        {
            let mut seen = HashSet::new();
            if let Some(id) = ef_id {
                seen.insert(id);
            }
            walk_embedded_files_tree(doc, ef_dict, 0, &mut seen, &mut budget, embedded_files);
        }
    }

    // 5. /Outlines (bookmarks) item count (zero bookmark text read).
    if let Ok(outlines_obj) = catalog.get(b"Outlines")
        && let Ok((oid, resolved)) = doc.dereference(outlines_obj)
        && let Ok(outlines_dict) = resolved.as_dict()
    {
        let mut seen = HashSet::new();
        if let Some(id) = oid {
            seen.insert(id);
        }
        let mut count = 0u64;
        if let Ok(first_obj) = outlines_dict.get(b"First") {
            walk_pdf_outline_chain(doc, first_obj, 0, &mut seen, &mut budget, &mut count);
        }
        if count > 0 {
            pdf_signals.outlines = Some(count);
        }
    }

    // 6. XMP /Metadata stream fallback for missing /Info description properties (PDF 2.0).
    if let Ok(meta_obj) = catalog.get(b"Metadata")
        && let Ok((_, resolved)) = doc.dereference(meta_obj)
        && let Ok(stream) = resolved.as_stream()
    {
        match decompress_pdf_stream_bounded(stream, MAX_PDF_XMP_BYTES) {
            BoundedStreamOutcome::Decoded(decoded) => {
                if let Ok(xmp_text) = std::str::from_utf8(&decoded) {
                    merge_pdf_xmp_fallback(xmp_text, info_fields);
                }
            }
            BoundedStreamOutcome::CapExceeded => {
                budget.cap_exceeded = true;
            }
            BoundedStreamOutcome::UnsupportedOrInvalid => {}
        }
    }

    budget.cap_exceeded
}

fn action_contains_javascript(doc: &Document, obj: &Object) -> bool {
    let Ok((_, resolved)) = doc.dereference(obj) else {
        return false;
    };
    let Ok(dict) = resolved.as_dict() else {
        return false;
    };
    if dict.get(b"JS").is_ok() {
        return true;
    }
    dict.get(b"S")
        .ok()
        .and_then(|s| doc.dereference(s).ok())
        .and_then(|(_, o)| o.as_name().ok())
        .is_some_and(|name| name == b"JavaScript")
}

/// Walks `/AcroForm /Fields` entries under the isolated [`CatalogWalkBudget`] without reading values.
fn walk_pdf_form_fields(
    doc: &Document,
    fields: &[Object],
    depth: usize,
    seen: &mut HashSet<ObjectId>,
    budget: &mut CatalogWalkBudget,
    count: &mut u64,
    has_sig: &mut bool,
) {
    if depth > 32 || *count >= MAX_PDF_FORM_FIELDS {
        return;
    }
    for item in fields {
        if *count >= MAX_PDF_FORM_FIELDS || !budget.try_step() {
            break;
        }
        let Ok((oid, resolved)) = doc.dereference(item) else {
            continue;
        };
        if let Some(id) = oid
            && !seen.insert(id)
        {
            continue;
        }
        let Ok(dict) = resolved.as_dict() else {
            continue;
        };
        if dict
            .get(b"FT")
            .ok()
            .and_then(|o| doc.dereference(o).ok())
            .and_then(|(_, o)| o.as_name().ok())
            .is_some_and(|ft| ft == b"Sig")
        {
            *has_sig = true;
        }
        if let Ok(kids_obj) = dict.get(b"Kids")
            && let Ok((_, resolved_kids)) = doc.dereference(kids_obj)
            && let Ok(kids) = resolved_kids.as_array()
            && !kids.is_empty()
        {
            let before = *count;
            walk_pdf_form_fields(doc, kids, depth + 1, seen, budget, count, has_sig);
            // If Kids were only widget annotations without child /T names, count this field once.
            if *count == before {
                *count += 1;
            }
        } else {
            *count += 1;
        }
    }
}

/// Walks `/Names /EmbeddedFiles` name-tree nodes and `/Names` pairs under [`CatalogWalkBudget`].
fn walk_embedded_files_tree(
    doc: &Document,
    dict: &Dictionary,
    depth: usize,
    seen: &mut HashSet<ObjectId>,
    budget: &mut CatalogWalkBudget,
    out: &mut Vec<String>,
) {
    if depth > 32 || out.len() >= MAX_PDF_EMBEDDED_FILES || !budget.try_step() {
        return;
    }
    if let Ok(names_obj) = dict.get(b"Names")
        && let Ok((_, resolved)) = doc.dereference(names_obj)
        && let Ok(arr) = resolved.as_array()
    {
        for pair in arr.as_chunks::<2>().0 {
            if out.len() >= MAX_PDF_EMBEDDED_FILES || !budget.try_step() {
                return;
            }
            let spec_name = doc
                .dereference(&pair[1])
                .ok()
                .and_then(|(_, o)| o.as_dict().ok())
                .and_then(|d| {
                    d.get(b"UF")
                        .ok()
                        .or_else(|| d.get(b"F").ok())
                        .and_then(|v| doc.dereference(v).ok())
                        .and_then(|(_, v)| lopdf::decode_text_string(v).ok())
                });
            let key_name = doc
                .dereference(&pair[0])
                .ok()
                .and_then(|(_, v)| lopdf::decode_text_string(v).ok());
            if let Some(raw) = spec_name.or(key_name) {
                let cleaned = raw.trim();
                if !cleaned.is_empty() {
                    out.push(crate::opml::truncate_chars(cleaned, 256));
                }
            }
        }
    }
    if let Ok(kids_obj) = dict.get(b"Kids")
        && let Ok((_, resolved)) = doc.dereference(kids_obj)
        && let Ok(kids) = resolved.as_array()
    {
        for kid in kids {
            if out.len() >= MAX_PDF_EMBEDDED_FILES || !budget.try_step() {
                break;
            }
            let Ok((oid, kid_obj)) = doc.dereference(kid) else {
                continue;
            };
            if let Some(id) = oid
                && !seen.insert(id)
            {
                continue;
            }
            if let Ok(kid_dict) = kid_obj.as_dict() {
                walk_embedded_files_tree(doc, kid_dict, depth + 1, seen, budget, out);
            }
        }
    }
}

/// Counts `/Outlines` bookmark items under [`CatalogWalkBudget`] without reading bookmark text.
fn walk_pdf_outline_chain(
    doc: &Document,
    first: &Object,
    depth: usize,
    seen: &mut HashSet<ObjectId>,
    budget: &mut CatalogWalkBudget,
    count: &mut u64,
) {
    if depth > 32 || *count >= MAX_PDF_OUTLINE_ITEMS {
        return;
    }
    let mut current: Option<Object> = Some(first.clone());
    while let Some(obj) = current {
        if *count >= MAX_PDF_OUTLINE_ITEMS || !budget.try_step() {
            break;
        }
        let Ok((oid, resolved)) = doc.dereference(&obj) else {
            break;
        };
        if let Some(id) = oid
            && !seen.insert(id)
        {
            break;
        }
        let Ok(dict) = resolved.as_dict() else {
            break;
        };
        *count += 1;
        if let Ok(child) = dict.get(b"First") {
            walk_pdf_outline_chain(doc, child, depth + 1, seen, budget, count);
        }
        current = dict.get(b"Next").ok().cloned();
    }
}

/// Collects bounded annotation `/Subtype` names for one page without exceeding the
/// document-wide [`MAX_PDF_TOTAL_ANNOTS`] dereference budget or [`MAX_PDF_ANNOT_SUBTYPE_BYTES`].
fn collect_page_annot_subtypes(
    doc: &Document,
    page_dict: &Dictionary,
    annot_budget: &mut usize,
) -> Vec<String> {
    if *annot_budget >= MAX_PDF_TOTAL_ANNOTS as usize {
        return Vec::new();
    }
    let Ok(annots_obj) = page_dict.get(b"Annots") else {
        return Vec::new();
    };
    let Ok((_, resolved)) = doc.dereference(annots_obj) else {
        return Vec::new();
    };
    let Ok(arr) = resolved.as_array() else {
        return Vec::new();
    };
    let mut subtypes = Vec::new();
    for item in arr.iter().take(MAX_PDF_ANNOTS_PER_PAGE) {
        if *annot_budget >= MAX_PDF_TOTAL_ANNOTS as usize {
            break;
        }
        *annot_budget = annot_budget.saturating_add(1);
        let subtype = doc
            .dereference(item)
            .ok()
            .and_then(|(_, o)| o.as_dict().ok())
            .and_then(|d| d.get(b"Subtype").ok())
            .and_then(|s| doc.dereference(s).ok())
            .and_then(|(_, s)| s.as_name().ok())
            .filter(|n| !n.is_empty() && n.len() <= MAX_PDF_ANNOT_SUBTYPE_BYTES)
            .and_then(|n| std::str::from_utf8(n).ok())
            .map(str::to_owned)
            .unwrap_or_else(|| "Unknown".to_owned());
        subtypes.push(subtype);
    }
    subtypes
}

fn collect_pdf_annotation_counts(pages: &[StructuralPage], pdf_signals: &mut PdfDocumentSignals) {
    let mut total = 0u64;
    for page in pages {
        for subtype in &page.annot_subtypes {
            if total >= MAX_PDF_TOTAL_ANNOTS {
                return;
            }
            *pdf_signals.annotations.entry(subtype.clone()).or_insert(0) += 1;
            total += 1;
        }
    }
}

/// Extracts fallback allowlisted metadata from an embedded XMP XML stream for fields
/// not already present in the PDF `/Info` dictionary.
fn merge_pdf_xmp_fallback(
    xmp: &str,
    info_fields: &mut Vec<(EmbeddedMetadataField, String, Completeness)>,
) {
    let has_field = |target: EmbeddedMetadataField,
                     fields: &[(EmbeddedMetadataField, String, Completeness)]| {
        fields.iter().any(|(f, _, _)| *f == target)
    };
    let mapping: &[(&str, EmbeddedMetadataField)] = &[
        ("dc:title", EmbeddedMetadataField::Title),
        ("dc:creator", EmbeddedMetadataField::Author),
        ("dc:description", EmbeddedMetadataField::Subject),
        ("pdf:Keywords", EmbeddedMetadataField::Keywords),
        ("dc:subject", EmbeddedMetadataField::Keywords),
        ("dc:language", EmbeddedMetadataField::Language),
        ("xmp:CreatorTool", EmbeddedMetadataField::Creator),
        ("pdf:Producer", EmbeddedMetadataField::Producer),
        ("xmp:CreateDate", EmbeddedMetadataField::CreatedAt),
        ("xmp:ModifyDate", EmbeddedMetadataField::ModifiedAt),
    ];
    for &(tag, field) in mapping {
        if has_field(field, info_fields) {
            continue;
        }
        if let Some(val) = extract_xmp_xml_value(xmp, tag) {
            let clipped = crate::opml::truncate_chars(&val, MAX_INFO_VALUE_CHARS);
            if !clipped.is_empty() {
                info_fields.push((field, clipped, Completeness::Exact));
            }
        }
    }
}

pub(crate) fn extract_xmp_xml_value(xml: &str, tag: &str) -> Option<String> {
    let open_needle = format!("<{tag}");
    let close_needle = format!("</{tag}>");
    if let Some(open_start) = xml.find(&open_needle)
        && let Some(rel_end) = xml[open_start..].find('>')
    {
        let content_start = open_start + rel_end + 1;
        if let Some(rel_close) = xml[content_start..].find(&close_needle) {
            let inner = &xml[content_start..content_start + rel_close];
            let raw = if let Some(li_start) = inner.find("<rdf:li") {
                let after = &inner[li_start..];
                let open_end = after.find('>')? + 1;
                let close_start = after[open_end..].find("</rdf:li>")? + open_end;
                &after[open_end..close_start]
            } else {
                inner
            };
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    // Fallback for XMP attribute form (e.g. `xmp:CreatorTool="Adobe InDesign"`).
    let attr_needle = format!("{tag}=\"");
    if let Some(start) = xml.find(&attr_needle) {
        let val_start = start + attr_needle.len();
        if let Some(end) = xml[val_start..].find('"') {
            let trimmed = xml[val_start..val_start + end].trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

/// Counts replacement (`U+FFFD`, `U+FFFE`) and Private Use Area (`U+E000..=U+F8FF`) characters
/// relative to total non-whitespace characters on an extracted PDF page.
fn count_unmapped_pdf_glyphs(text: &str) -> (usize, usize) {
    let mut unmapped = 0usize;
    let mut non_ws = 0usize;
    for ch in text.chars() {
        if ch.is_whitespace() {
            continue;
        }
        non_ws += 1;
        if ch == '\u{FFFD}' || ch == '\u{FFFE}' || ('\u{E000}'..='\u{F8FF}').contains(&ch) {
            unmapped += 1;
        }
    }
    (unmapped, non_ws)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use std::io::Write;

    /// Builds a minimal valid PDF with customizable pages, labels, and optional /Info.
    fn build_synthetic_pdf(
        page_bodies: &[Option<&str>],
        page_annots_with_ap: &[bool],
        page_labels_nums: Option<&str>,
    ) -> Vec<u8> {
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.7\n");
        let mut offsets: Vec<usize> = Vec::new();

        // Obj 1: Catalog
        offsets.push(pdf.len());
        let labels_entry = page_labels_nums
            .map(|nums| format!(" /PageLabels << /Nums [{nums}] >>"))
            .unwrap_or_default();
        pdf.extend_from_slice(
            format!("1 0 obj\n<< /Type /Catalog /Pages 2 0 R{labels_entry} >>\nendobj\n")
                .as_bytes(),
        );

        // Obj 3: Helvetica Font
        // Obj 4: Info
        // Pages start at obj 5
        let first_page_obj = 5usize;
        let mut kids = Vec::new();
        let mut next_obj = first_page_obj;
        let mut page_obj_ids = Vec::new();
        let mut content_obj_ids: Vec<Option<usize>> = Vec::new();
        let mut annot_obj_ids: Vec<Option<usize>> = Vec::new();

        for (i, body) in page_bodies.iter().enumerate() {
            let p_id = next_obj;
            next_obj += 1;
            page_obj_ids.push(p_id);
            kids.push(format!("{p_id} 0 R"));
            if body.is_some() {
                content_obj_ids.push(Some(next_obj));
                next_obj += 1;
            } else {
                content_obj_ids.push(None);
            }
            if *page_annots_with_ap.get(i).unwrap_or(&false) {
                annot_obj_ids.push(Some(next_obj));
                next_obj += 1;
            } else {
                annot_obj_ids.push(None);
            }
        }

        // Obj 2: Pages
        offsets.push(pdf.len());
        pdf.extend_from_slice(
            format!(
                "2 0 obj\n<< /Type /Pages /Kids [{}] /Count {} /MediaBox [0 0 612 792] >>\nendobj\n",
                kids.join(" "),
                page_bodies.len()
            )
            .as_bytes(),
        );

        // Obj 3: Font
        offsets.push(pdf.len());
        pdf.extend_from_slice(
            b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        );

        // Obj 4: Info
        offsets.push(pdf.len());
        pdf.extend_from_slice(
            b"4 0 obj\n<< /Title (Synthetic Test Doc) /Author (Frank) /CreationDate (D:20261213083000Z) >>\nendobj\n",
        );

        for i in 0..page_bodies.len() {
            let p_id = page_obj_ids[i];
            let contents_str = content_obj_ids[i]
                .map(|cid| format!(" /Contents {cid} 0 R"))
                .unwrap_or_default();
            let annots_str = annot_obj_ids[i]
                .map(|aid| format!(" /Annots [{aid} 0 R]"))
                .unwrap_or_default();
            offsets.push(pdf.len());
            pdf.extend_from_slice(
                format!(
                    "{p_id} 0 obj\n<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 3 0 R >> >>{contents_str}{annots_str} >>\nendobj\n"
                )
                .as_bytes(),
            );
            if let (Some(cid), Some(body)) = (content_obj_ids[i], page_bodies[i]) {
                offsets.push(pdf.len());
                pdf.extend_from_slice(
                    format!(
                        "{cid} 0 obj\n<< /Length {} >>\nstream\n{body}\nendstream\nendobj\n",
                        body.len()
                    )
                    .as_bytes(),
                );
            }
            if let Some(aid) = annot_obj_ids[i] {
                offsets.push(pdf.len());
                pdf.extend_from_slice(
                    format!(
                        "{aid} 0 obj\n<< /Type /Annot /Subtype /Stamp /Rect [10 10 100 50] /AP << /N << >> >> >>\nendobj\n"
                    )
                    .as_bytes(),
                );
            }
        }

        let xref_pos = pdf.len();
        let total = offsets.len() + 1;
        pdf.extend_from_slice(format!("xref\n0 {total}\n0000000000 65535 f \n").as_bytes());
        for off in offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {total} /Root 1 0 R /Info 4 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
            )
            .as_bytes(),
        );
        pdf
    }

    #[test]
    fn byte_budget_releases_on_drop_and_rejects_oversized_request() {
        let budget = PdfByteBudget::new(1024);
        {
            let guard = budget.reserve(600).unwrap();
            assert_eq!(budget.in_use(), 600);
            assert_eq!(budget.peak_in_use(), 600);
            assert!(budget.reserve(1025).is_err());
            drop(guard);
        }
        assert_eq!(budget.in_use(), 0);
        assert_eq!(budget.peak_in_use(), 600);
    }

    #[test]
    fn preflight_rejects_objstm_decompression_bomb_before_lopdf() {
        // Compress 17 MiB of zeros into a tiny Flate stream declared as /Type /ObjStm.
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::best());
        let chunk = vec![b' '; 1 << 20];
        for _ in 0..17 {
            encoder.write_all(&chunk).unwrap();
        }
        let compressed = encoder.finish().unwrap();
        let mut pdf = Vec::new();
        pdf.extend_from_slice(
            b"%PDF-1.5\n1 0 obj\n<< /Type /ObjStm /N 1 /First 5 /Filter /FlateDecode /Length ",
        );
        pdf.extend_from_slice(compressed.len().to_string().as_bytes());
        pdf.extend_from_slice(b" >>\nstream\n");
        pdf.extend_from_slice(&compressed);
        pdf.extend_from_slice(b"\nendstream\nendobj\n%%EOF\n");

        let err = preflight_pdf_bounds(&pdf).unwrap_err();
        assert!(
            matches!(err, PdfAdapterError::SafetyLimit(_)),
            "expected SafetyLimit for /ObjStm bomb, got {err:?}"
        );
    }

    #[test]
    fn structural_pass_reads_info_geometry_page_labels_and_distinguishes_blank_vs_annotated() {
        let pdf = build_synthetic_pdf(
            &[
                Some("BT /F1 12 Tf 72 720 Td (Hello pure Rust PDF) Tj ET"),
                None, // verified blank (no /Contents, no /Annots)
                None, // NOT verified blank (has annotation with /AP)
            ],
            &[false, false, true],
            Some("0 << /S /r >> 2 << /S /D /P (Ch-) >>"),
        );

        let mut meta = DocumentMetadata::default();
        metadata_from_bytes(&pdf, &mut meta, None).unwrap();
        assert_eq!(meta.encryption, EncryptionStatus::NotEncrypted);
        assert_eq!(meta.text_layer, TextLayerStatus::Unknown);
        assert_eq!(meta.ocr_recommended, OcrRecommendation::Unknown);
        assert_eq!(meta.native_page_signals.len(), 3);
        assert_eq!(meta.native_page_signals[0].width_points, Some(612.0));
        assert_eq!(meta.native_page_signals[0].height_points, Some(792.0));

        let analysis = analyze_pdf_structure(&pdf).unwrap();
        assert_eq!(analysis.pages.len(), 3);
        assert!(!analysis.pages[0].verified_blank);
        assert!(analysis.pages[1].verified_blank);
        assert!(!analysis.pages[2].verified_blank);
        assert_eq!(analysis.pages[0].label.as_deref(), Some("i"));
        assert_eq!(analysis.pages[1].label.as_deref(), Some("ii"));
        assert_eq!(analysis.pages[2].label.as_deref(), Some("Ch-1"));
    }

    #[test]
    fn pdf_extraction_emits_digital_blank_and_ocr_needed_slots_with_exact_correspondence() {
        let pdf = build_synthetic_pdf(
            &[
                Some("BT /F1 12 Tf 72 720 Td (Digital page one content) Tj ET"),
                None, // verified blank
                None, // suspect annotation with /AP -> OCR needed
            ],
            &[false, false, true],
            Some("0 << /S /r >>"),
        );

        let mut report = InspectReport::default();
        let options = InspectOptions {
            native_selection: Some(NativeSelection::All),
            ..InspectOptions::default()
        };
        inspect_bytes(&pdf, &mut report, &options);
        assert!(
            report.errors.is_empty(),
            "unexpected errors: {:?}",
            report.errors
        );
        assert_eq!(report.native_units.len(), 3);

        // Page 1: digital
        assert_eq!(report.native_units[0].unit_index, 1);
        assert_eq!(report.native_units[0].label.as_deref(), Some("i"));
        assert_eq!(report.native_units[0].status, None);
        assert_eq!(report.native_units[0].completeness, Completeness::Exact);
        assert!(
            report.native_units[0]
                .text
                .as_deref()
                .unwrap_or("")
                .contains("Digital page one content")
        );

        // Page 2: verified blank
        assert_eq!(report.native_units[1].unit_index, 2);
        assert_eq!(report.native_units[1].label.as_deref(), Some("ii"));
        assert_eq!(
            report.native_units[1].status,
            Some(ContentUnitStatus::Blank)
        );
        assert_eq!(report.native_units[1].text.as_deref(), Some(""));
        assert_eq!(report.native_units[1].completeness, Completeness::Exact);

        // Page 3: suspect annotation -> OCR needed
        assert_eq!(report.native_units[2].unit_index, 3);
        assert_eq!(report.native_units[2].label.as_deref(), Some("iii"));
        assert_eq!(
            report.native_units[2].status,
            Some(ContentUnitStatus::OcrNeeded)
        );
        assert_eq!(report.native_units[2].text, None);
        assert!(report.native_units[2].provenance.is_empty());
        assert_eq!(report.native_units[2].completeness, Completeness::Partial);
        assert!(report.structured_diagnostics.iter().any(|d| {
            d.stage == DiagnosticStage::Ocr
                && d.severity == DiagnosticSeverity::Warning
                && d.code == "needs_ocr"
                && d.unit_index == Some(3)
        }));
    }

    #[test]
    fn valid_pdf_thumbnail_request_returns_pdf_thumbnail_unsupported_without_writing_path() {
        let pdf = build_synthetic_pdf(
            &[Some("BT /F1 12 Tf 72 720 Td (Thumbnail test) Tj ET")],
            &[false],
            None,
        );
        let nonexistent =
            std::path::PathBuf::from("/nonexistent-dir-must-not-be-touched/thumb.png");
        let thumb_opts = crate::reports::ThumbnailOptions {
            path: nonexistent.clone(),
            max_edge: 320,
        };
        let mut meta = DocumentMetadata::default();
        metadata_from_bytes(&pdf, &mut meta, Some(&thumb_opts)).unwrap();
        assert_eq!(meta.status, crate::reports::OperationStatus::Partial);
        assert!(meta.artifacts.is_empty());
        assert!(meta.diagnostics.iter().any(|d| {
            d.stage == DiagnosticStage::Thumbnail
                && d.severity == DiagnosticSeverity::Warning
                && d.code == "pdf_thumbnail_unsupported"
                && d.message.contains("glassbox screenshot")
        }));
    }

    #[test]
    fn native_and_byte_pdf_paths_hold_single_1x_reservation_and_release_on_all_outcomes() {
        let pdf = build_synthetic_pdf(
            &[Some(
                "BT /F1 12 Tf 72 720 Td (Single reservation check) Tj ET",
            )],
            &[false],
            None,
        );
        let pdf_len = pdf.len() as u64;
        // Ceiling strictly between 1x and 2x proves a second nested reservation would block/fail.
        let tight_limit = pdf_len + 64;
        assert!(tight_limit < pdf_len * 2);

        // 1. Native file inspection holds at most 1x reservation across staging + analysis.
        let scratch_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tests")
            .join(format!(
                "pdf-budget-1x-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        std::fs::create_dir_all(&scratch_dir).unwrap();
        let pdf_path = scratch_dir.join("single.pdf");
        std::fs::write(&pdf_path, &pdf).unwrap();

        let file_budget = PdfByteBudget::new(tight_limit);
        let mut file = std::fs::File::open(&pdf_path).unwrap();
        let mut meta = DocumentMetadata::default();
        metadata_from_file_with_budget(&mut file, pdf_len, &mut meta, None, &file_budget).unwrap();
        assert_eq!(file_budget.in_use(), 0);
        assert!(file_budget.peak_in_use() >= pdf_len);
        assert!(
            file_budget.peak_in_use() <= tight_limit,
            "peak {} exceeded 1x tight limit {tight_limit}",
            file_budget.peak_in_use()
        );
        assert_eq!(
            meta.pdf.as_ref().and_then(|p| p.version.as_deref()),
            Some("1.7")
        );

        // Native extraction also holds at most 1x reservation.
        let extract_budget = PdfByteBudget::new(tight_limit);
        let mut report = InspectReport::default();
        let options = InspectOptions {
            native_selection: Some(NativeSelection::All),
            ..InspectOptions::default()
        };
        inspect_from_file_with_budget(&mut file, pdf_len, &mut report, &options, &extract_budget);
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        assert_eq!(extract_budget.in_use(), 0);
        assert!(extract_budget.peak_in_use() >= pdf_len);
        assert!(extract_budget.peak_in_use() <= tight_limit);

        // 2. Byte inspection and extraction hold exact 1x reservation.
        let byte_budget = PdfByteBudget::new(pdf_len);
        let mut byte_meta = DocumentMetadata::default();
        metadata_from_bytes_with_budget(&pdf, &mut byte_meta, None, &byte_budget).unwrap();
        assert_eq!(byte_budget.in_use(), 0);
        assert_eq!(byte_budget.peak_in_use(), pdf_len);

        let mut byte_report = InspectReport::default();
        inspect_bytes_with_budget(&pdf, &mut byte_report, &options, &byte_budget);
        assert!(byte_report.errors.is_empty(), "{:?}", byte_report.errors);
        assert_eq!(byte_budget.in_use(), 0);
        assert_eq!(byte_budget.peak_in_use(), pdf_len);

        // 3. Parse error releases reservation cleanly.
        let bad_pdf = b"%PDF-1.7\nnot valid xref or catalog\n";
        let bad_path = scratch_dir.join("bad.pdf");
        std::fs::write(&bad_path, bad_pdf).unwrap();
        let err_budget = PdfByteBudget::new(1024);
        let mut bad_file = std::fs::File::open(&bad_path).unwrap();
        assert!(
            metadata_from_file_with_budget(
                &mut bad_file,
                bad_pdf.len() as u64,
                &mut DocumentMetadata::default(),
                None,
                &err_budget,
            )
            .is_err()
        );
        assert_eq!(err_budget.in_use(), 0);
        assert!(
            metadata_from_bytes_with_budget(
                bad_pdf,
                &mut DocumentMetadata::default(),
                None,
                &err_budget,
            )
            .is_err()
        );
        assert_eq!(err_budget.in_use(), 0);

        // 4. Safety-limit error releases reservation cleanly (oversized input AND /ObjStm bomb).
        let tiny_budget = PdfByteBudget::new(pdf_len - 1);
        assert!(
            metadata_from_bytes_with_budget(
                &pdf,
                &mut DocumentMetadata::default(),
                None,
                &tiny_budget,
            )
            .is_err()
        );
        assert_eq!(tiny_budget.in_use(), 0);

        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::best());
        let chunk = vec![b' '; 1 << 20];
        for _ in 0..17 {
            encoder.write_all(&chunk).unwrap();
        }
        let compressed = encoder.finish().unwrap();
        let mut bomb = Vec::new();
        bomb.extend_from_slice(
            b"%PDF-1.5\n1 0 obj\n<< /Type /ObjStm /N 1 /First 5 /Filter /FlateDecode /Length ",
        );
        bomb.extend_from_slice(compressed.len().to_string().as_bytes());
        bomb.extend_from_slice(b" >>\nstream\n");
        bomb.extend_from_slice(&compressed);
        bomb.extend_from_slice(b"\nendstream\nendobj\n%%EOF\n");
        let bomb_budget = PdfByteBudget::new(bomb.len() as u64 + 64);
        assert!(
            metadata_from_bytes_with_budget(
                &bomb,
                &mut DocumentMetadata::default(),
                None,
                &bomb_budget,
            )
            .is_err()
        );
        assert_eq!(bomb_budget.in_use(), 0);

        std::fs::remove_dir_all(&scratch_dir).ok();
    }

    #[test]
    fn byte_budget_tracks_concurrent_reservations_and_recovers_from_panic_drop() {
        let budget = std::sync::Arc::new(PdfByteBudget::new(1000));

        // Overlapping reservations sum accurately and release on drop.
        {
            let g1 = budget.reserve(400).unwrap();
            let g2 = budget.reserve(450).unwrap();
            assert_eq!(budget.in_use(), 850);
            assert_eq!(budget.peak_in_use(), 850);
            drop(g1);
            assert_eq!(budget.in_use(), 450);
            drop(g2);
        }
        assert_eq!(budget.in_use(), 0);

        // A panicking holder drops its RAII guard and wakes a blocked concurrent waiter.
        let waiter_budget = std::sync::Arc::clone(&budget);
        let holder = budget.reserve(700).unwrap();
        assert_eq!(budget.in_use(), 700);
        let waiter = std::thread::spawn(move || {
            let guard = waiter_budget.reserve(600).unwrap();
            assert_eq!(waiter_budget.in_use(), 600);
            drop(guard);
        });
        // Give the waiter thread a moment to enter the condvar wait, then unwind the holder.
        std::thread::sleep(std::time::Duration::from_millis(20));
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _active = holder;
            panic!("simulated cancellation unwind");
        }));
        assert!(panic_res.is_err());
        waiter.join().unwrap();
        assert_eq!(budget.in_use(), 0);
    }

    #[test]
    fn effective_pdf_version_compares_numeric_major_minor_and_handles_overrides() {
        assert_eq!(parse_pdf_version("1.4"), Some((1, 4)));
        assert_eq!(parse_pdf_version("1.10"), Some((1, 10)));
        assert_eq!(parse_pdf_version("2.0"), Some((2, 0)));
        assert!(parse_pdf_version("1.10").unwrap() > parse_pdf_version("1.7").unwrap());
        for invalid in ["", "1", "1.", ".7", "1.7.0", "1.a", "foo"] {
            assert_eq!(parse_pdf_version(invalid), None, "accepted {invalid:?}");
        }

        let build_with_versions = |header: &str, catalog_version: Option<&str>| -> Vec<u8> {
            let mut pdf = format!("%PDF-{header}\n").into_bytes();
            let mut offsets = Vec::new();
            let ver_entry = catalog_version
                .map(|v| format!(" /Version /{v}"))
                .unwrap_or_default();
            offsets.push(pdf.len());
            pdf.extend_from_slice(
                format!("1 0 obj\n<< /Type /Catalog /Pages 2 0 R{ver_entry} >>\nendobj\n")
                    .as_bytes(),
            );
            offsets.push(pdf.len());
            pdf.extend_from_slice(
                b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 600 800] >>\nendobj\n",
            );
            offsets.push(pdf.len());
            pdf.extend_from_slice(b"3 0 obj\n<< /Type /Page /Parent 2 0 R >>\nendobj\n");
            let xref = pdf.len();
            pdf.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
            for off in offsets {
                pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
            }
            pdf.extend_from_slice(
                format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n")
                    .as_bytes(),
            );
            pdf
        };

        // 1.10 > 1.7 numerically (would fail under lexicographic comparison).
        let override_1_10 = build_with_versions("1.7", Some("1.10"));
        assert_eq!(
            analyze_pdf_structure(&override_1_10)
                .unwrap()
                .version
                .as_deref(),
            Some("1.10")
        );

        // Lower catalog /Version does not downgrade header version.
        let lower_cat = build_with_versions("1.7", Some("1.4"));
        assert_eq!(
            analyze_pdf_structure(&lower_cat)
                .unwrap()
                .version
                .as_deref(),
            Some("1.7")
        );
    }

    #[test]
    fn unified_pdf_retention_propagates_depth_event_and_byte_limits_as_safety_limit() {
        let pdf = build_synthetic_pdf(
            &[Some(
                "BT /F1 12 Tf 72 720 Td (Hello structured PDF content for retention tests) Tj ET",
            )],
            &[false],
            None,
        );
        let extract_opts = crate::reports::ExtractOptions {
            selection: NativeSelection::All,
            ..crate::reports::ExtractOptions::default()
        };
        let legacy_opts = InspectOptions {
            native_selection: Some(NativeSelection::All),
            ..InspectOptions::default()
        };
        let base_meta =
            crate::inspect_bytes(&pdf, "retention.pdf", &crate::ByteInspectOptions::default());

        // 1. Within limits -> Complete, Exact, OmissionStatus::None, zero retention diagnostics.
        let mut ok_report = InspectReport::default();
        inspect_admitted_bytes_with_limits(
            &pdf,
            &mut ok_report,
            &legacy_opts,
            PdfRetentionLimits::default(),
        );
        let ok_out = crate::selection::assemble_output(base_meta.clone(), ok_report, &extract_opts);
        assert_eq!(
            ok_out.report.status,
            crate::reports::OperationStatus::Complete
        );
        assert_eq!(ok_out.report.completeness, Completeness::Exact);
        assert_eq!(
            ok_out.report.selection.omitted,
            crate::reports::OmissionStatus::None
        );
        assert!(ok_out.report.diagnostics.is_empty());

        // 2. Depth limit hit (max_gfm_depth = 1 skips paragraph tag inside Root) -> SafetyLimit + Partial.
        let mut depth_report = InspectReport::default();
        inspect_admitted_bytes_with_limits(
            &pdf,
            &mut depth_report,
            &legacy_opts,
            PdfRetentionLimits {
                max_gfm_depth: 1,
                ..PdfRetentionLimits::default()
            },
        );
        let depth_out =
            crate::selection::assemble_output(base_meta.clone(), depth_report, &extract_opts);
        assert_eq!(
            depth_out.report.status,
            crate::reports::OperationStatus::Partial
        );
        assert_eq!(depth_out.report.completeness, Completeness::Partial);
        assert_eq!(
            depth_out.report.selection.omitted,
            crate::reports::OmissionStatus::SafetyLimit
        );
        assert_eq!(
            depth_out.report.content.units[0].completeness,
            Completeness::Partial
        );
        assert!(depth_out.report.diagnostics.iter().any(|d| {
            d.stage == DiagnosticStage::Extraction
                && d.severity == DiagnosticSeverity::Warning
                && d.code == "pdf_gfm_retention_limit"
                && d.message.contains("depth_limit")
        }));

        // 3. Event limit hit -> SafetyLimit + Partial + event_limit warning.
        let mut event_report = InspectReport::default();
        inspect_admitted_bytes_with_limits(
            &pdf,
            &mut event_report,
            &legacy_opts,
            PdfRetentionLimits {
                max_gfm_events: 1,
                ..PdfRetentionLimits::default()
            },
        );
        let event_out =
            crate::selection::assemble_output(base_meta.clone(), event_report, &extract_opts);
        assert_eq!(
            event_out.report.status,
            crate::reports::OperationStatus::Partial
        );
        assert_eq!(event_out.report.completeness, Completeness::Partial);
        assert_eq!(
            event_out.report.selection.omitted,
            crate::reports::OmissionStatus::SafetyLimit
        );
        assert!(event_out.report.diagnostics.iter().any(|d| {
            d.stage == DiagnosticStage::Extraction
                && d.severity == DiagnosticSeverity::Warning
                && d.code == "pdf_gfm_retention_limit"
                && d.message.contains("event_limit")
        }));

        // 4. Byte limit hit -> SafetyLimit + Partial + pdf_text_byte_cap warning.
        let mut byte_report = InspectReport::default();
        inspect_admitted_bytes_with_limits(
            &pdf,
            &mut byte_report,
            &legacy_opts,
            PdfRetentionLimits {
                max_extracted_bytes: 8,
                ..PdfRetentionLimits::default()
            },
        );
        let byte_out = crate::selection::assemble_output(base_meta, byte_report, &extract_opts);
        assert_eq!(
            byte_out.report.status,
            crate::reports::OperationStatus::Partial
        );
        assert_eq!(byte_out.report.completeness, Completeness::Partial);
        assert_eq!(
            byte_out.report.selection.omitted,
            crate::reports::OmissionStatus::SafetyLimit
        );
        assert!(byte_out.report.diagnostics.iter().any(|d| {
            d.stage == DiagnosticStage::Extraction
                && d.severity == DiagnosticSeverity::Warning
                && d.code == "pdf_text_byte_cap"
        }));
    }

    #[test]
    fn strict_page_labels_omit_oversized_invalid_duplicate_and_control_labels_never_clip() {
        // 1. Oversized prefix (> 64 chars) on page 2: page 1 stays verified "i", page 2 is None (NEVER clipped!).
        let long_prefix = "A".repeat(70);
        let oversized_nums = format!("0 << /S /r >> 1 << /P ({long_prefix}) /S /D >>");
        let oversized_pdf = build_synthetic_pdf(
            &[
                Some("BT /F1 12 Tf 72 720 Td (Page one) Tj ET"),
                Some("BT /F1 12 Tf 72 720 Td (Page two) Tj ET"),
            ],
            &[false, false],
            Some(&oversized_nums),
        );
        let analysis = analyze_pdf_structure(&oversized_pdf).unwrap();
        assert!(analysis.page_labels_malformed);
        assert_eq!(analysis.pages[0].label.as_deref(), Some("i"));
        assert_eq!(
            analysis.pages[1].label, None,
            "oversized page label must be omitted, never clipped"
        );

        // 2. Oversized alpha repeat (/S /A /St 2000 -> repeat > 64) omits label cleanly.
        let alpha_overflow = build_synthetic_pdf(
            &[Some("BT /F1 12 Tf 72 720 Td (Alpha) Tj ET")],
            &[false],
            Some("0 << /S /A /St 2000 >>"),
        );
        let alpha_analysis = analyze_pdf_structure(&alpha_overflow).unwrap();
        assert!(alpha_analysis.page_labels_malformed);
        assert_eq!(alpha_analysis.pages[0].label, None);

        // 3. Invalid style (/S /Z) on segment 2: page 1 verified "i", page 2 omitted (tombstone, does NOT inherit "ii"!).
        let bad_style = build_synthetic_pdf(
            &[
                Some("BT /F1 12 Tf 72 720 Td (One) Tj ET"),
                Some("BT /F1 12 Tf 72 720 Td (Two) Tj ET"),
            ],
            &[false, false],
            Some("0 << /S /r >> 1 << /S /Z /P (Bad-) >>"),
        );
        let bad_style_analysis = analyze_pdf_structure(&bad_style).unwrap();
        assert!(bad_style_analysis.page_labels_malformed);
        assert_eq!(bad_style_analysis.pages[0].label.as_deref(), Some("i"));
        assert_eq!(bad_style_analysis.pages[1].label, None);

        // 4. Duplicate start_0 keys are ambiguous -> omitted + malformed warning.
        let dup_keys = build_synthetic_pdf(
            &[Some("BT /F1 12 Tf 72 720 Td (Dup) Tj ET")],
            &[false],
            Some("0 << /S /r >> 0 << /S /D >>"),
        );
        let dup_analysis = analyze_pdf_structure(&dup_keys).unwrap();
        assert!(dup_analysis.page_labels_malformed);
        assert_eq!(dup_analysis.pages[0].label, None);

        // 5. Control character in prefix across PDFDocEncoding, UTF-8 BOM, and UTF-16BE BOM -> omitted + malformed warning.
        for hex_prefix in [
            "<4261640A4C6162656C2D>",
            "<426164004C6162656C2D>",
            "<EFBBBF420A4C>",
            "<FEFF0042000A004C>",
        ] {
            let ctrl_prefix = build_synthetic_pdf(
                &[Some("BT /F1 12 Tf 72 720 Td (Ctrl) Tj ET")],
                &[false],
                Some(&format!("0 << /P {hex_prefix} /S /D >>")),
            );
            let ctrl_analysis = analyze_pdf_structure(&ctrl_prefix).unwrap();
            assert!(
                ctrl_analysis.page_labels_malformed,
                "expected malformed warning for {hex_prefix}"
            );
            assert_eq!(ctrl_analysis.pages[0].label, None, "{hex_prefix}");
        }

        // 6. Out-of-range Roman (> 3999) -> omitted + malformed warning.
        let bad_roman = build_synthetic_pdf(
            &[Some("BT /F1 12 Tf 72 720 Td (Roman) Tj ET")],
            &[false],
            Some("0 << /S /R /St 4000 >>"),
        );
        let roman_analysis = analyze_pdf_structure(&bad_roman).unwrap();
        assert!(roman_analysis.page_labels_malformed);
        assert_eq!(roman_analysis.pages[0].label, None);
    }

    #[test]
    fn strict_page_label_encoding_rejects_incomplete_utf16be_invalid_utf8_and_undefined_pdfdoc_bytes()
     {
        // Reject odd-length UTF-16BE payloads (never zero-pad trailing byte).
        for odd_utf16 in [
            b"\xFE\xFF\x00".as_slice(),
            b"\xFE\xFF\x00A\x00".as_slice(),
            b"\xFE\xFF\x00A\x00p\x00p\x2D".as_slice(),
        ] {
            let obj = Object::String(odd_utf16.to_vec(), lopdf::StringFormat::Hexadecimal);
            assert_eq!(
                decode_verified_page_label_prefix(&obj),
                None,
                "odd-length UTF-16BE payload must be rejected: {odd_utf16:02X?}"
            );
        }

        // Reject lone/unpaired UTF-16BE surrogates.
        for bad_surrogate in [
            b"\xFE\xFF\xD8\x00".as_slice(),
            b"\xFE\xFF\x00A\xDC\x00".as_slice(),
            b"\xFE\xFF\xDC\x00\xD8\x00".as_slice(),
        ] {
            let obj = Object::String(bad_surrogate.to_vec(), lopdf::StringFormat::Hexadecimal);
            assert_eq!(
                decode_verified_page_label_prefix(&obj),
                None,
                "invalid UTF-16BE surrogate must be rejected: {bad_surrogate:02X?}"
            );
        }

        // Reject invalid UTF-8 BOM payloads.
        for bad_utf8 in [
            b"\xEF\xBB\xBF\xFF".as_slice(),
            b"\xEF\xBB\xBFApp-\xC3\x28".as_slice(),
            b"\xEF\xBB\xBF\xE2\x82".as_slice(),
        ] {
            let obj = Object::String(bad_utf8.to_vec(), lopdf::StringFormat::Hexadecimal);
            assert_eq!(
                decode_verified_page_label_prefix(&obj),
                None,
                "invalid UTF-8 BOM payload must be rejected: {bad_utf8:02X?}"
            );
        }

        // Reject undefined PDFDocEncoding bytes (0x00..=0x17, 0x7F, 0x9F, 0xAD).
        for bad_byte in (0x00u8..=0x17).chain([0x7F, 0x9F, 0xAD]) {
            let raw = vec![b'A', bad_byte, b'-'];
            let obj = Object::String(raw, lopdf::StringFormat::Hexadecimal);
            assert_eq!(
                decode_verified_page_label_prefix(&obj),
                None,
                "undefined PDFDocEncoding byte 0x{bad_byte:02X} must be rejected"
            );
        }

        // Accept valid complete UTF-16BE, valid UTF-8 BOM, and valid PDFDocEncoding high bytes.
        let valid_utf16 = Object::String(
            b"\xFE\xFF\x00A\x00p\x00p\x00-".to_vec(),
            lopdf::StringFormat::Hexadecimal,
        );
        assert_eq!(
            decode_verified_page_label_prefix(&valid_utf16).as_deref(),
            Some("App-")
        );

        let valid_utf8 = Object::String(
            "\u{FEFF}Sec-§".as_bytes().to_vec(),
            lopdf::StringFormat::Hexadecimal,
        );
        assert_eq!(
            decode_verified_page_label_prefix(&valid_utf8).as_deref(),
            Some("Sec-§")
        );

        // 0xA0 -> Euro (€), 0xE9 -> é in PDFDocEncoding.
        let valid_pdfdoc = Object::String(
            vec![0xA0, b'-', 0xE9, b'-'],
            lopdf::StringFormat::Hexadecimal,
        );
        assert_eq!(
            decode_verified_page_label_prefix(&valid_pdfdoc).as_deref(),
            Some("€-é-")
        );

        // End-to-end structural check: malformed encoding omits label, keeps ordinal, sets malformed flag.
        let malformed_pdf = build_synthetic_pdf(
            &[
                Some("BT /F1 12 Tf 72 720 Td (One) Tj ET"),
                Some("BT /F1 12 Tf 72 720 Td (Two) Tj ET"),
                Some("BT /F1 12 Tf 72 720 Td (Three) Tj ET"),
                Some("BT /F1 12 Tf 72 720 Td (Four) Tj ET"),
            ],
            &[false, false, false, false],
            Some(
                "0 << /P <FEFF004100700070002D> /S /D >> \
                 1 << /P <FEFF004100> /S /D >> \
                 2 << /P <419F2D> /S /D >> \
                 3 << /P <A02DE92D> /S /D >>",
            ),
        );
        let analysis = analyze_pdf_structure(&malformed_pdf).unwrap();
        assert!(analysis.page_labels_malformed);
        assert_eq!(analysis.pages.len(), 4);
        assert_eq!(analysis.pages[0].label.as_deref(), Some("App-1"));
        assert_eq!(analysis.pages[1].label, None);
        assert_eq!(analysis.pages[2].label, None);
        assert_eq!(analysis.pages[3].label.as_deref(), Some("€-é-1"));
    }

    #[test]
    fn iwork_preview_bytes_preserves_retention_outcome_even_when_clipped_to_empty() {
        let pdf = build_synthetic_pdf(
            &[Some(
                "BT /F1 12 Tf 72 720 Td (Digital iWork embedded preview line) Tj ET",
            )],
            &[false],
            None,
        );

        // 1. Intact extraction fits limits cleanly.
        let intact = extract_iwork_preview_bytes(&pdf, 4000).unwrap();
        match intact {
            IworkPdfPreviewOutcome::Usable {
                text,
                retention,
                budget_truncated,
            } => {
                assert!(text.contains("Digital iWork embedded preview line"));
                assert!(!retention.is_truncated());
                assert!(!budget_truncated);
            }
            IworkPdfPreviewOutcome::NeedsOcr => panic!("expected usable preview"),
        }

        // 2. Depth cap removing every retained fragment stays Usable (NEVER NeedsOcr!).
        let depth_empty = extract_iwork_preview_bytes_with_limits(
            &pdf,
            4000,
            PdfRetentionLimits {
                max_gfm_depth: 1,
                ..PdfRetentionLimits::default()
            },
        )
        .unwrap();
        match depth_empty {
            IworkPdfPreviewOutcome::Usable {
                text,
                retention,
                budget_truncated,
            } => {
                assert!(
                    text.is_empty(),
                    "expected empty retained text, got {text:?}"
                );
                assert!(retention.depth_truncated);
                assert!(retention.is_truncated());
                assert!(!budget_truncated);
            }
            IworkPdfPreviewOutcome::NeedsOcr => {
                panic!("depth-clipped preview must not fall back to NeedsOcr")
            }
        }

        // 3. Event cap removing every retained fragment stays Usable (NEVER NeedsOcr!).
        let event_empty = extract_iwork_preview_bytes_with_limits(
            &pdf,
            4000,
            PdfRetentionLimits {
                max_gfm_events: 1,
                ..PdfRetentionLimits::default()
            },
        )
        .unwrap();
        match event_empty {
            IworkPdfPreviewOutcome::Usable {
                text,
                retention,
                budget_truncated,
            } => {
                assert!(
                    text.is_empty(),
                    "expected empty retained text, got {text:?}"
                );
                assert!(retention.event_limit_reached);
                assert!(retention.is_truncated());
                assert!(!budget_truncated);
            }
            IworkPdfPreviewOutcome::NeedsOcr => {
                panic!("event-clipped preview must not fall back to NeedsOcr")
            }
        }

        // 4. Byte cap retaining partial text flags byte_limit_reached.
        let byte_partial = extract_iwork_preview_bytes_with_limits(
            &pdf,
            4000,
            PdfRetentionLimits {
                max_extracted_bytes: 12,
                ..PdfRetentionLimits::default()
            },
        )
        .unwrap();
        match byte_partial {
            IworkPdfPreviewOutcome::Usable {
                text,
                retention,
                budget_truncated,
            } => {
                assert!(!text.is_empty());
                assert!(text.len() <= 12);
                assert!(retention.byte_limit_reached);
                assert!(retention.is_truncated());
                assert!(!budget_truncated);
            }
            IworkPdfPreviewOutcome::NeedsOcr => {
                panic!("byte-clipped preview must not fall back to NeedsOcr")
            }
        }

        // 5. Caller character budget clipping every fragment to empty stays Usable (NEVER NeedsOcr!).
        let budget_empty = extract_iwork_preview_bytes(&pdf, 0).unwrap();
        match budget_empty {
            IworkPdfPreviewOutcome::Usable {
                text,
                retention,
                budget_truncated,
            } => {
                assert!(text.is_empty());
                assert!(!retention.is_truncated());
                assert!(budget_truncated);
            }
            IworkPdfPreviewOutcome::NeedsOcr => {
                panic!("budget-clipped preview must not fall back to NeedsOcr")
            }
        }
    }

    #[test]
    fn dict_is_top_level_image_xobject_matches_images_and_rejects_spoofing() {
        // Standard RGB Image XObject, soft-mask Image without /Type, and equivalent #XX PDF names.
        assert!(dict_is_top_level_image_xobject(
            b"<< /Type /XObject /Subtype /Image /Width 2880 /Height 1620 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length 12345 >>"
        ));
        assert!(dict_is_top_level_image_xobject(
            b"<< /Subtype /Image /Width 2880 /Height 1620 /ColorSpace [/Indexed /DeviceRGB 255 <001122>] /DecodeParms << /Predictor 15 /Columns 2880 >> /Filter /FlateDecode /Length 987 0 R >>"
        ));
        assert!(dict_is_top_level_image_xobject(
            b"<< /Typ#65 /XObj#65ct /Sub#74ype /Im#61ge /Wi#64th 2880 /He#69ght 1620 /Filter /Flate#44ecode /Length 123 >>"
        ));
        assert!(dict_mentions_flate(b"<< /Filter /Flate#44ecode >>"));
        assert!(dict_mentions_flate(b"<< /Filter [/Fl#61teDecode] >>"));
        assert!(dict_mentions_flate(b"<< /Filter /F#6C >>"));

        // Nested dictionary, value-position, Form, missing dimensions, and ObjStm/XRef spoofs must fail closed.
        assert!(!dict_is_top_level_image_xobject(
            b"<< /Filter /FlateDecode /Length 100 /Meta << /Subtype /Image /Width 10 /Height 10 >> >>"
        ));
        assert!(!dict_is_top_level_image_xobject(
            b"<< /Filter /FlateDecode /Foo /Subtype /Image /Width 10 /Height 10 >>"
        ));
        assert!(!dict_is_top_level_image_xobject(
            b"<< /Type /XObject /Subtype /Form /Width 100 /Height 100 /Filter /FlateDecode /Length 50 >>"
        ));
        assert!(!dict_is_top_level_image_xobject(
            b"<< /Type /XObject /Subtype /Image /Filter /FlateDecode /Length 50 >>"
        ));
        assert!(!dict_is_top_level_image_xobject(
            b"<< /Type /Obj#53tm /N 1 /First 5 /Subtype /Image /Width 1 /Height 1 /Filter /FlateDecode /Length 50 >>"
        ));
        assert!(!dict_is_top_level_image_xobject(
            b"<< /Type /XRef /W [1 2 1] /Subtype /Image /Width 1 /Height 1 /Filter /FlateDecode /Length 50 >>"
        ));
        assert!(!dict_is_top_level_image_xobject(
            b"<< /Subtype /Image /Width 1 /Height 1 /First 5 /Filter /FlateDecode /Length 50 >>"
        ));
        assert!(dict_has_type_name(
            b"<< /Type /Obj#53tm /N 1 /First 5 >>",
            b"ObjStm"
        ));

        // Malformed delimiter/unterminated/invalid-scalar tokenizer inputs must terminate immediately and fail closed.
        for malformed in [
            b"<< /Subtype /Image /Width 10] /Height 10 >>".as_slice(),
            b"<< /Subtype /Image /Width ] /Height 10 >>",
            b"<< /Subtype /Image /Width ) /Height 10 >>",
            b"<< /Subtype /Image /Width > /Height 10 >>",
            b"<< /Subtype /Image /Width { /Height 10 >>",
            b"<< /Subtype /Image /Width } /Height 10 >>",
            b"<< /Subtype /Image /Width 10(extra) /Height 10 >>",
            b"<< /Subtype /Image /Width 10[1] /Height 10 >>",
            b"<< /Subtype /Image /Width 1 2 3 4 /Height 10 >>",
            b"<< /Subtype /Image /Width (unterminated /Height 10 >>",
            b"<< /Subtype /Image /Width (trailing\\>>",
            b"<< /Subtype /Image /Width <AABB /Height 10 >>",
            b"<< /Subtype /Image /Width [1 2 /Height 10 >>",
            b"<< /Subtype /Image /Width << /A 1 /Height 10 >>",
            b"<< /Subtype /Image /Width /Height 10 >>",
            b"<< /Subtype /Image /Width 10 /Height 10 /Extra foo >>",
            b"<< /Subtype /Image /Width 10 /Height 10 /Extra 12abc >>",
            b"<< /Subtype /Image /Width 10 /Height 10 /Extra 1 2 >>",
            b"<< /Subtype /Image /Width 10 /Height 10 /Extra 0 0 R >>",
            b"<< /Subtype /Image /Width true /Height 10 >>",
            b"<< /Subtype /Image /Width 0 /Height 10 >>",
        ] {
            assert!(
                !dict_is_top_level_image_xobject(malformed),
                "malformed dict must not earn image exemption: {:?}",
                String::from_utf8_lossy(malformed)
            );
        }

        // ISO 32000-1 NUL whitespace, comments before `stream`, signed `+` dimensions, and `endobj` / `>>` inside literal strings must match cleanly.
        assert!(dict_is_top_level_image_xobject(
            b"<<\x00/Type\x00/XObject\x00/Subtype\x00/Image\x00/Width\x00+2880\x00/Height\x00+1620\x00/Filter\x00/FlateDecode\x00/Length\x00123\x00>>"
        ));
        let with_comment_and_string_delims =
            b"10 0 obj\n<< /Type /XObject /Subtype /Image /Note (endobj a >> b << c) /Width +2880 /Height +1620 /Filter /FlateDecode /Length 12 >> % trailing comment\0\n";
        let extracted = extract_preceding_dict(with_comment_and_string_delims).unwrap();
        assert!(dict_is_top_level_image_xobject(extracted));
    }

    #[test]
    fn preflight_and_structure_skip_image_xobjects_but_block_disguised_bombs() {
        // Compress one 16 MiB zero chunk (~16 KiB compressed) so 18 copies expand to 288 MiB (> 256 MiB).
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::best());
        let chunk = vec![0u8; 1 << 20];
        for _ in 0..16 {
            encoder.write_all(&chunk).unwrap();
        }
        let compressed_16mib = encoder.finish().unwrap();

        let finalize_pdf = |objects: Vec<Vec<u8>>| -> Vec<u8> {
            let mut out = b"%PDF-1.7\n".to_vec();
            let mut offsets = Vec::with_capacity(objects.len());
            for (idx, body) in objects.into_iter().enumerate() {
                offsets.push(out.len());
                out.extend_from_slice(format!("{} 0 obj\n", idx + 1).as_bytes());
                out.extend_from_slice(&body);
                out.extend_from_slice(b"\nendobj\n");
            }
            let xref = out.len();
            out.extend_from_slice(
                format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len() + 1).as_bytes(),
            );
            for off in &offsets {
                out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
            }
            out.extend_from_slice(
                format!(
                    "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                    offsets.len() + 1
                )
                .as_bytes(),
            );
            out
        };

        let make_image_bomb_obj = |payload: &[u8]| -> Vec<u8> {
            let mut body = format!(
                "<< /Type /XObject /Subtype /Image /Width 2880 /Height 1620 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length {} >>\nstream\n",
                payload.len()
            )
            .into_bytes();
            body.extend_from_slice(payload);
            body.extend_from_slice(b"\nendstream");
            body
        };

        // 1. Obfuscated /Type /Obj#53tm bomb masquerading as /Subtype /Image is rejected in preflight.
        let mut enc17 = ZlibEncoder::new(Vec::new(), Compression::best());
        for _ in 0..17 {
            enc17.write_all(&chunk).unwrap();
        }
        let compressed_17mib = enc17.finish().unwrap();
        let mut objstm_spoof = format!(
            "%PDF-1.5\n1 0 obj\n<< /Type /Obj#53tm /N 1 /First 5 /Subtype /Image /Width 2880 /Height 1620 /Filter /Flate#44ecode /Length {} >>\nstream\n",
            compressed_17mib.len()
        )
        .into_bytes();
        objstm_spoof.extend_from_slice(&compressed_17mib);
        objstm_spoof.extend_from_slice(b"\nendstream\nendobj\n%%EOF\n");
        assert!(matches!(
            preflight_pdf_bounds(&objstm_spoof),
            Err(PdfAdapterError::SafetyLimit(_))
        ));

        // 2. Non-image Flate streams (including escaped /Flate#44ecode) totaling 288 MiB fail in preflight.
        let mut non_image_bomb = b"%PDF-1.7\n".to_vec();
        for idx in 1..=18 {
            non_image_bomb.extend_from_slice(
                format!(
                    "{idx} 0 obj\n<< /Filter /Flate#44ecode /Length {} >>\nstream\n",
                    compressed_16mib.len()
                )
                .as_bytes(),
            );
            non_image_bomb.extend_from_slice(&compressed_16mib);
            non_image_bomb.extend_from_slice(b"\nendstream\nendobj\n");
        }
        non_image_bomb.extend_from_slice(b"%%EOF\n");
        let err = preflight_pdf_bounds(&non_image_bomb).unwrap_err();
        assert!(
            matches!(err, PdfAdapterError::SafetyLimit(ref m) if m.contains("PDF decoded stream byte cap exceeded")),
            "expected decoded stream cap error, got {err:?}"
        );

        // 3. Disguised /Contents streams labeled /Subtype /Image totaling 288 MiB are caught post-load.
        let content_refs: String = (4..=21)
            .map(|id| format!("{id} 0 R"))
            .collect::<Vec<_>>()
            .join(" ");
        let mut contents_objs = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 612 792] >>".to_vec(),
            format!("<< /Type /Page /Parent 2 0 R /Contents [{content_refs}] >>").into_bytes(),
        ];
        for _ in 4..=21 {
            contents_objs.push(make_image_bomb_obj(&compressed_16mib));
        }
        let disguised_contents = finalize_pdf(contents_objs);
        assert_eq!(preflight_pdf_bounds(&disguised_contents).unwrap(), 0);
        assert!(matches!(
            analyze_pdf_structure(&disguised_contents),
            Err(PdfAdapterError::SafetyLimit(ref m)) if m.contains("PDF decoded stream byte cap exceeded")
        ));

        // 4. Disguised /ToUnicode bombs on a DIVERGENT /Parent node (outside /Catalog -> /Pages -> /Kids)
        // are caught post-load because whole-document role verification checks every indirect object.
        let mut parent_objs = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 612 792] >>".to_vec(),
            // Page /Parent points to object 4 instead of 2!
            b"<< /Type /Page /Parent 4 0 R >>".to_vec(),
            // Divergent parent carries 18 fonts whose /ToUnicode streams spoof /Subtype /Image.
            {
                let font_entries: String = (5..=22)
                    .map(|fid| {
                        format!(
                            "/F{fid} << /Type /Font /Subtype /Type1 /ToUnicode {} 0 R >>",
                            fid + 18
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                format!("<< /Type /Pages /Resources << /Font << {font_entries} >> >> >>")
                    .into_bytes()
            },
        ];
        // Filler objects 5..=22 so ToUnicode streams sit at 23..=40.
        for _ in 5..=22 {
            parent_objs.push(b"<< >>".to_vec());
        }
        for _ in 23..=40 {
            parent_objs.push(make_image_bomb_obj(&compressed_16mib));
        }
        let divergent_parent_pdf = finalize_pdf(parent_objs);
        assert!(matches!(
            analyze_pdf_structure(&divergent_parent_pdf),
            Err(PdfAdapterError::SafetyLimit(ref m)) if m.contains("PDF decoded stream byte cap exceeded")
        ));

        // 5. Disguised /ToUnicode bombs nested inside a 70-level-deep Form XObject chain (> MAX_PAGE_TREE_DEPTH)
        // are STILL caught post-load with zero recursion depth cutoff.
        let mut deep_form_objs = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 612 792] >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /Resources << /XObject << /Fm0 4 0 R >> >> >>".to_vec(),
        ];
        let form_depth = MAX_PAGE_TREE_DEPTH + 6; // 70 nested Forms
        let first_bomb_id = 4 + form_depth;
        for level in 0..form_depth {
            let obj_id = 4 + level;
            if level + 1 < form_depth {
                let next_id = obj_id + 1;
                deep_form_objs.push(
                    format!(
                        "<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << /XObject << /Fm {next_id} 0 R >> >> /Length 0 >>\nstream\n\nendstream"
                    )
                    .into_bytes(),
                );
            } else {
                let font_entries: String = (0..18)
                    .map(|k| {
                        format!(
                            "/F{k} << /Type /Font /Subtype /Type1 /ToUnicode {} 0 R >>",
                            first_bomb_id + k
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                deep_form_objs.push(
                    format!(
                        "<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << /Font << {font_entries} >> >> /Length 0 >>\nstream\n\nendstream"
                    )
                    .into_bytes(),
                );
            }
        }
        for _ in 0..18 {
            deep_form_objs.push(make_image_bomb_obj(&compressed_16mib));
        }
        let deep_form_pdf = finalize_pdf(deep_form_objs);
        assert!(matches!(
            analyze_pdf_structure(&deep_form_pdf),
            Err(PdfAdapterError::SafetyLimit(ref m)) if m.contains("PDF decoded stream byte cap exceeded")
        ));

        // 6. Aliased dictionary referenced from BOTH /Resources /XObject AND /Resources /Font disqualifies exemption.
        let alias_entries: String = (5..=22)
            .map(|id| format!("/X{id} {id} 0 R"))
            .collect::<Vec<_>>()
            .join(" ");
        let mut aliased_objs = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 612 792] >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /Resources << /XObject 4 0 R /Font 4 0 R >> >>".to_vec(),
            format!("<< {alias_entries} >>").into_bytes(),
        ];
        for _ in 5..=22 {
            aliased_objs.push(make_image_bomb_obj(&compressed_16mib));
        }
        let aliased_pdf = finalize_pdf(aliased_objs);
        assert!(matches!(
            analyze_pdf_structure(&aliased_pdf),
            Err(PdfAdapterError::SafetyLimit(ref m)) if m.contains("PDF decoded stream byte cap exceeded")
        ));

        // 7. Disguised /Metadata stream with unverified filter (/LZWDecode) fails closed.
        let meta_objs = vec![
            b"<< /Type /Catalog /Pages 2 0 R /Metadata 4 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 612 792] >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R >>".to_vec(),
            b"<< /Type /XObject /Subtype /Image /Width 10 /Height 10 /Filter /LZWDecode /Length 4 >>\nstream\n1234\nendstream".to_vec(),
        ];
        let unverified_filter_pdf = finalize_pdf(meta_objs);
        assert!(matches!(
            analyze_pdf_structure(&unverified_filter_pdf),
            Err(PdfAdapterError::SafetyLimit(_))
        ));

        // 8. Repeated /Contents references amplifying one 16 MiB stream 18x (288 MiB > 256 MiB) fail safely.
        let repeated_refs = std::iter::repeat_n("4 0 R", 18)
            .collect::<Vec<_>>()
            .join(" ");
        let mut repeated_stream = format!(
            "<< /Filter /FlateDecode /Length {} >>\nstream\n",
            compressed_16mib.len()
        )
        .into_bytes();
        repeated_stream.extend_from_slice(&compressed_16mib);
        repeated_stream.extend_from_slice(b"\nendstream");
        let repeated_contents_pdf = finalize_pdf(vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 612 792] >>".to_vec(),
            format!("<< /Type /Page /Parent 2 0 R /Contents [{repeated_refs}] >>").into_bytes(),
            repeated_stream,
        ]);
        assert!(matches!(
            analyze_pdf_structure(&repeated_contents_pdf),
            Err(PdfAdapterError::SafetyLimit(ref m)) if m.contains("repeated /Contents")
        ));

        // 9. Oversized PNG /DecodeParms predictor dimensions on a non-exempt stream fail safely before lopdf decode.
        let mut tiny_flate_enc = ZlibEncoder::new(Vec::new(), Compression::best());
        tiny_flate_enc.write_all(b"BT ET").unwrap();
        let tiny_flate = tiny_flate_enc.finish().unwrap();
        let mut predictor_bomb = format!(
            "<< /Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns 500000000 /Colors 4 /BitsPerComponent 8 >> /Length {} >>\nstream\n",
            tiny_flate.len()
        )
        .into_bytes();
        predictor_bomb.extend_from_slice(&tiny_flate);
        predictor_bomb.extend_from_slice(b"\nendstream");
        let predictor_bomb_pdf = finalize_pdf(vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 612 792] >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>".to_vec(),
            predictor_bomb,
        ]);
        assert!(matches!(
            analyze_pdf_structure(&predictor_bomb_pdf),
            Err(PdfAdapterError::SafetyLimit(ref m)) if m.contains("/DecodeParms")
        ));

        // 10. Indirect /Alternates array and indirect entry dicts referencing >256 MiB images stay exempt.
        let alt_array_entries: String = (6..=23)
            .map(|id| format!("{id} 0 R"))
            .collect::<Vec<_>>()
            .join(" ");
        let mut indirect_alt_objs = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 612 792] >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /Resources << /XObject << /Im1 4 0 R >> >> >>".to_vec(),
            b"<< /Type /XObject /Subtype /Image /Width 10 /Height 10 /ColorSpace /DeviceGray /BitsPerComponent 8 /Alternates 5 0 R /Length 100 >>\nstream\n0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000\nendstream".to_vec(),
            format!("[{alt_array_entries}]").into_bytes(),
        ];
        for idx in 0..18 {
            indirect_alt_objs.push(
                format!("<< /Image {} 0 R /DefaultForPrinting true >>", 24 + idx).into_bytes(),
            );
        }
        for _ in 0..18 {
            indirect_alt_objs.push(make_image_bomb_obj(&compressed_16mib));
        }
        let indirect_alt_pdf = finalize_pdf(indirect_alt_objs);
        assert!(
            analyze_pdf_structure(&indirect_alt_pdf).is_ok(),
            "exclusive indirect /Alternates arrays and entry dicts must stay exempt"
        );
    }

    #[test]
    fn decompress_pdf_stream_bounded_enforces_cap_and_filter_allowlist() {
        // Unfiltered within cap returns Borrowed without allocation.
        let ok_raw = lopdf::Stream::new(Dictionary::new(), b"<x:xmpmeta/>".to_vec());
        assert_eq!(
            decompress_pdf_stream_bounded(&ok_raw, 32),
            BoundedStreamOutcome::Decoded(std::borrow::Cow::Borrowed(b"<x:xmpmeta/>"))
        );

        // Unfiltered above cap stops with CapExceeded.
        let big_raw = lopdf::Stream::new(Dictionary::new(), vec![b'a'; 65]);
        assert_eq!(
            decompress_pdf_stream_bounded(&big_raw, 64),
            BoundedStreamOutcome::CapExceeded
        );

        // Single FlateDecode within cap decodes cleanly.
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(b"<dc:title>Bounded</dc:title>").unwrap();
        let flate_bytes = enc.finish().unwrap();
        let mut flate_dict = Dictionary::new();
        flate_dict.set("Filter", Object::Name(b"FlateDecode".to_vec()));
        let ok_flate = lopdf::Stream::new(flate_dict.clone(), flate_bytes);
        assert_eq!(
            decompress_pdf_stream_bounded(&ok_flate, 64),
            BoundedStreamOutcome::Decoded(std::borrow::Cow::Owned(
                b"<dc:title>Bounded</dc:title>".to_vec()
            ))
        );

        // Single FlateDecode expanding past cap stops with CapExceeded.
        let mut bomb_enc = ZlibEncoder::new(Vec::new(), Compression::best());
        bomb_enc.write_all(&vec![b'X'; 4096]).unwrap();
        let bomb_bytes = bomb_enc.finish().unwrap();
        let bomb_flate = lopdf::Stream::new(flate_dict, bomb_bytes);
        assert_eq!(
            decompress_pdf_stream_bounded(&bomb_flate, 128),
            BoundedStreamOutcome::CapExceeded
        );

        // Multi-stage or non-Flate filters are rejected without calling decompressed_content().
        let mut multi_dict = Dictionary::new();
        multi_dict.set(
            "Filter",
            Object::Array(vec![
                Object::Name(b"FlateDecode".to_vec()),
                Object::Name(b"FlateDecode".to_vec()),
            ]),
        );
        let multi_stream = lopdf::Stream::new(multi_dict, vec![1, 2, 3]);
        assert_eq!(
            decompress_pdf_stream_bounded(&multi_stream, 1024),
            BoundedStreamOutcome::UnsupportedOrInvalid
        );
    }

    #[test]
    fn catalog_budget_and_oversized_xmp_warn_without_failing_page_tree() {
        // Build a minimal 1-page PDF whose Flate-compressed /Metadata XMP stream exceeds MAX_PDF_XMP_BYTES.
        let mut xmp_enc = ZlibEncoder::new(Vec::new(), Compression::best());
        xmp_enc
            .write_all(&vec![b' '; MAX_PDF_XMP_BYTES + 1024])
            .unwrap();
        let xmp_compressed = xmp_enc.finish().unwrap();

        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.7\n");
        let mut offsets = Vec::new();
        let mut push_obj = |id: usize, body: &[u8]| {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
            pdf.extend_from_slice(body);
            pdf.extend_from_slice(b"\nendobj\n");
        };
        push_obj(1, b"<< /Type /Catalog /Pages 2 0 R /Metadata 4 0 R >>");
        push_obj(
            2,
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 612 792] >>",
        );
        push_obj(3, b"<< /Type /Page /Parent 2 0 R >>");
        let mut meta_obj = format!(
            "<< /Type /Metadata /Subtype /XML /Filter /FlateDecode /Length {} >>\nstream\n",
            xmp_compressed.len()
        )
        .into_bytes();
        meta_obj.extend_from_slice(&xmp_compressed);
        meta_obj.extend_from_slice(b"\nendstream");
        push_obj(4, &meta_obj);

        let xref_offset = pdf.len();
        pdf.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len() + 1).as_bytes(),
        );
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
                offsets.len() + 1
            )
            .as_bytes(),
        );

        let analysis = analyze_pdf_structure(&pdf).expect("page tree must succeed");
        assert_eq!(analysis.pages.len(), 1);
        assert!(analysis.catalog_cap_exceeded);

        let mut metadata = DocumentMetadata::default();
        metadata_from_admitted_bytes(&pdf, &mut metadata, None).expect("metadata must succeed");
        assert_eq!(metadata.status, crate::reports::OperationStatus::Partial);
        assert!(
            metadata
                .diagnostics
                .iter()
                .any(|d| d.code == "metadata_cap_exceeded")
        );
    }

    #[test]
    fn collect_page_annot_subtypes_caps_subtype_length_and_budget() {
        let doc = Document::with_version("1.7");
        let long_name = vec![b'A'; MAX_PDF_ANNOT_SUBTYPE_BYTES + 16];
        let mut annot_long = Dictionary::new();
        annot_long.set("Subtype", Object::Name(long_name));
        let mut annot_ok = Dictionary::new();
        annot_ok.set("Subtype", Object::Name(b"Link".to_vec()));
        let mut page = Dictionary::new();
        page.set(
            "Annots",
            Object::Array(vec![
                Object::Dictionary(annot_long),
                Object::Dictionary(annot_ok),
            ]),
        );

        let mut budget = 0usize;
        let subtypes = collect_page_annot_subtypes(&doc, &page, &mut budget);
        assert_eq!(subtypes, vec!["Unknown".to_owned(), "Link".to_owned()]);
        assert_eq!(budget, 2);

        // Exhausted document-wide annotation budget returns empty immediately.
        let mut full_budget = MAX_PDF_TOTAL_ANNOTS as usize;
        let empty = collect_page_annot_subtypes(&doc, &page, &mut full_budget);
        assert!(empty.is_empty());
        assert_eq!(full_budget, MAX_PDF_TOTAL_ANNOTS as usize);
    }

    #[test]
    fn embedded_files_kids_cap_emits_warning_while_preserving_page_tree() {
        // Build a 2-page PDF whose /Names /EmbeddedFiles /Kids array contains
        // MAX_CATALOG_VISITED_NODES + 64 duplicate references to object 6 0 R.
        // Every /Kids element must be charged before dereference/dedup so the
        // CatalogWalkBudget cap triggers metadata_cap_exceeded while walk_page_tree
        // still returns all 2 pages intact.
        let kids_count = MAX_CATALOG_VISITED_NODES + 64;
        let mut kids_body = String::with_capacity(kids_count * 6 + 32);
        kids_body.push_str("<< /Kids [");
        for _ in 0..kids_count {
            kids_body.push_str("6 0 R ");
        }
        kids_body.push_str("] >>");

        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.7\n");
        let mut offsets = Vec::new();
        let mut push_obj = |id: usize, body: &[u8]| {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
            pdf.extend_from_slice(body);
            pdf.extend_from_slice(b"\nendobj\n");
        };
        push_obj(
            1,
            b"<< /Type /Catalog /Pages 2 0 R /Names << /EmbeddedFiles 5 0 R >> >>",
        );
        push_obj(
            2,
            b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 /MediaBox [0 0 612 792] >>",
        );
        push_obj(3, b"<< /Type /Page /Parent 2 0 R >>");
        push_obj(4, b"<< /Type /Page /Parent 2 0 R >>");
        push_obj(5, kids_body.as_bytes());
        push_obj(6, b"<< /Names [] >>");

        let xref_offset = pdf.len();
        pdf.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len() + 1).as_bytes(),
        );
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
                offsets.len() + 1
            )
            .as_bytes(),
        );

        let analysis =
            analyze_pdf_structure(&pdf).expect("walk_page_tree must succeed despite catalog cap");
        assert_eq!(analysis.pages.len(), 2, "all 2 pages must remain intact");
        assert!(
            analysis.catalog_cap_exceeded,
            "/EmbeddedFiles /Kids exceeding MAX_CATALOG_VISITED_NODES must trip catalog_cap_exceeded"
        );

        let mut metadata = DocumentMetadata::default();
        metadata_from_admitted_bytes(&pdf, &mut metadata, None)
            .expect("metadata inspection must succeed");
        assert_eq!(metadata.status, crate::reports::OperationStatus::Partial);
        assert!(
            metadata
                .diagnostics
                .iter()
                .any(|d| d.code == "metadata_cap_exceeded"),
            "expected metadata_cap_exceeded warning, got: {:?}",
            metadata.diagnostics
        );
    }
}
