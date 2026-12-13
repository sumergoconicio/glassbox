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
///   streams (`MAX_TOTAL_DECODED_STREAM_BYTES`), without retaining decompressed payloads.
pub(crate) fn preflight_pdf_bounds(bytes: &[u8]) -> Result<(), PdfAdapterError> {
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
        let prev_ok = kw_pos == 0
            || matches!(
                bytes[kw_pos - 1],
                b'>' | b'\r' | b'\n' | b' ' | b'\t' | b'\x0C'
            );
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

        if is_flate && data_end > data_start {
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

    Ok(())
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

fn extract_preceding_dict(window: &[u8]) -> Option<&[u8]> {
    let trimmed_end = window
        .iter()
        .rposition(|b| !b.is_ascii_whitespace())
        .map(|i| i + 1)?;
    let trimmed = &window[..trimmed_end];
    if !trimmed.ends_with(b">>") {
        return None;
    }
    // Walk backwards matching nested `<<` and `>>`.
    let mut depth = 0i32;
    let mut i = trimmed.len();
    while i >= 2 {
        if &trimmed[i - 2..i] == b">>" {
            depth += 1;
            i -= 2;
        } else if &trimmed[i - 2..i] == b"<<" {
            depth -= 1;
            if depth == 0 {
                return Some(&trimmed[i - 2..]);
            }
            i -= 2;
        } else {
            i -= 1;
        }
    }
    None
}

fn dict_has_type_name(dict: &[u8], target_name: &[u8]) -> bool {
    let mut pos = 0usize;
    while let Some(rel) = find_subslice(&dict[pos..], b"/Type") {
        let mut cursor = pos + rel + 5;
        // Ensure `/Type` is not a prefix of another name like `/Type1`.
        if cursor < dict.len() && !dict[cursor].is_ascii_whitespace() && dict[cursor] != b'/' {
            pos = cursor;
            continue;
        }
        while cursor < dict.len() && dict[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if dict.get(cursor) == Some(&b'/') {
            let name_start = cursor + 1;
            let name_end = dict[name_start..]
                .iter()
                .position(|&b| {
                    b.is_ascii_whitespace()
                        || matches!(b, b'/' | b'<' | b'>' | b'[' | b']' | b'(' | b')')
                })
                .map(|o| name_start + o)
                .unwrap_or(dict.len());
            if &dict[name_start..name_end] == target_name {
                return true;
            }
        }
        pos = cursor;
    }
    false
}

fn dict_mentions_flate(dict: &[u8]) -> bool {
    find_subslice(dict, b"/FlateDecode").is_some()
        || find_subslice(dict, b"/Fl ")
            .or_else(|| find_subslice(dict, b"/Fl/"))
            .or_else(|| find_subslice(dict, b"/Fl]"))
            .or_else(|| find_subslice(dict, b"/Fl>"))
            .is_some()
}

fn parse_direct_dict_usize(dict: &[u8], key: &[u8]) -> Option<usize> {
    let mut pos = 0usize;
    while let Some(rel) = find_subslice(&dict[pos..], key) {
        let mut cursor = pos + rel + key.len();
        if cursor < dict.len() && !dict[cursor].is_ascii_whitespace() {
            pos = cursor;
            continue;
        }
        while cursor < dict.len() && dict[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if let Some((value, next)) = read_ascii_usize(dict, cursor) {
            // Make sure it's NOT an indirect reference (`N G R`)!
            let mut ws = next;
            while ws < dict.len() && dict[ws].is_ascii_whitespace() {
                ws += 1;
            }
            if let Some((_, after_gen)) = read_ascii_usize(dict, ws) {
                let mut ws2 = after_gen;
                while ws2 < dict.len() && dict[ws2].is_ascii_whitespace() {
                    ws2 += 1;
                }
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
}

/// Result of the bounded `lopdf` structural pass over admitted PDF bytes.
#[derive(Debug)]
struct StructuralAnalysis {
    version: Option<String>,
    encryption: EncryptionStatus,
    pdf_signals: PdfDocumentSignals,
    info_fields: Vec<(EmbeddedMetadataField, String, Completeness)>,
    info_clipped: bool,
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
    preflight_pdf_bounds(bytes)?;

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
            },
            info_fields: Vec::new(),
            info_clipped: false,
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
            },
        )
    } else {
        (
            EncryptionStatus::NotEncrypted,
            PdfDocumentSignals::default(),
        )
    };

    // For empty-password encrypted PDFs, lopdf decrypted streams after our raw preflight;
    // verify cumulative in-memory stream sizes stay within the decoded stream cap.
    if encryption == EncryptionStatus::EncryptedAccessible {
        let mut total_stream_bytes: usize = 0;
        for obj in doc.objects.values() {
            if let Ok(stream) = obj.as_stream() {
                total_stream_bytes = total_stream_bytes.saturating_add(stream.content.len());
                if total_stream_bytes > MAX_TOTAL_DECODED_STREAM_BYTES {
                    return Err(PdfAdapterError::SafetyLimit(format!(
                        "PDF decrypted stream byte cap exceeded ({MAX_TOTAL_DECODED_STREAM_BYTES} bytes)"
                    )));
                }
            }
        }
    }

    let catalog = resolve_catalog(&doc)?;
    let version = effective_pdf_version(&doc, catalog);
    pdf_signals.version = version.clone();
    let (info_fields, info_clipped) = extract_allowlisted_info(&doc);

    let mut visited_nodes: usize = 0;
    let mut pages = walk_page_tree(&doc, catalog, &mut visited_nodes)?;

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
    let mut pages = Vec::new();
    walk_pages_node(
        doc,
        root_dict,
        InheritedPageProps::default(),
        0,
        &mut ancestors,
        visited_nodes,
        &mut pages,
    )?;
    Ok(pages)
}

fn walk_pages_node(
    doc: &Document,
    dict: &Dictionary,
    inherited: InheritedPageProps,
    depth: usize,
    ancestors: &mut HashSet<ObjectId>,
    visited_nodes: &mut usize,
    pages: &mut Vec<StructuralPage>,
) -> Result<(), PdfAdapterError> {
    if depth > MAX_PAGE_TREE_DEPTH {
        return Err(PdfAdapterError::SafetyLimit(format!(
            "PDF /Pages tree depth exceeded cap exceeded ({MAX_PAGE_TREE_DEPTH})"
        )));
    }
    *visited_nodes = visited_nodes.saturating_add(1);
    if *visited_nodes > MAX_STRUCTURAL_VISITED_NODES {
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
                && !ancestors.insert(id)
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
            walk_pages_node(
                doc,
                kid_dict,
                props,
                depth + 1,
                ancestors,
                visited_nodes,
                pages,
            )?;
            if let Some(id) = kid_id {
                ancestors.remove(&id);
            }
        }
        return Ok(());
    }

    if node_type != Some(b"Page") && node_type.is_some() {
        return Err(PdfAdapterError::Parse(
            "unexpected object type inside PDF /Pages tree".into(),
        ));
    }

    if pages.len() >= MAX_PAGES {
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
    let page_number = (pages.len() + 1) as u32;
    pages.push(StructuralPage {
        page_number,
        width_points,
        height_points,
        rotation_quarter_turns: rot_quarters.or(Some(0)),
        verified_blank,
        label: None,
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

        // Selected OCR-needed or undecodable page when blankness is NOT verified.
        if engine_needs_ocr || md_trimmed_empty {
            any_ocr_needed = true;
            let reason = page_md
                .ocr_reason
                .as_deref()
                .unwrap_or("scanned_or_no_extractable_text");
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
        let unit_partial = page_retention.is_truncated();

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
}
