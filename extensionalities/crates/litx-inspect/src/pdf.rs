//! Module: glassbox-inspect PDF native signals and rich Markdown projection.
//! File: pdf.rs.
//! Responsibility: Inspect PDF structure, render explicit thumbnails, extract spatial page text
//! with selective OCR provenance, and project rich PDF Markdown fragments through LiteParse stages.
use crate::{Claim, InspectOptions, InspectReport, Preflight, binary::Source, xml};
use liteparse::{stages, types::PdfInput};
use serde::Serialize;
use std::path::Path;

/// LITX-AUD-010(b): the native page hard cap is always enforced; tests inject
/// a smaller seam so the cap path runs without a 4097-page document.
#[cfg(not(test))]
const MAX_PAGES: usize = 4096;
#[cfg(test)]
const MAX_PAGES: usize = 8;
const MAX_PREFLIGHT: usize = 64;
/// LITX-AUD-014: cumulative cap on decoded native + OCR text bytes. The test
/// seam exercises the cap path without allocating a 64 MiB document.
#[cfg(not(test))]
const MAX_TEXT_BYTES: usize = 64 << 20;
#[cfg(test)]
const MAX_TEXT_BYTES: usize = 32;
/// LITX-AUD-014 follow-up: aggregate budget for OCR rasters retained while
/// the PDFium lock is held so probes can run unlocked. Peak retained memory
/// is this budget plus the single transient render being charged (each
/// render is already bounded individually by the 2048px DPI normalization).
#[cfg(not(test))]
const MAX_OCR_STAGING_BYTES: usize = 128 << 20;
#[cfg(test)]
const MAX_OCR_STAGING_BYTES: usize = 1 << 20;
/// Upstream's built-in ceiling on one OCR raster's long edge in pixels
/// (`MAX_OCR_RENDER_LONG_EDGE_PX` in the liteparse OCR render path). The
/// caller cap cannot raise it, so pre-render sizing bounds use this value.
const BUILTIN_OCR_LONG_EDGE_PX: u32 = 4096;
/// COND-08: retained character cap for one allowlisted document `/Info`
/// value. The Info dictionary is author-supplied, so an oversized value is
/// clipped and disclosed as partial instead of retained whole; pdfium's
/// reader still reads the raw value transiently, bounded by source size.
const MAX_INFO_VALUE_CHARS: usize = 1024;
/// BLK-09: ceiling for a thumbnail raster's long edge in pixels when the
/// caller's requested edge is unavailable. The artifact writer downsamples to
/// the requested edge after decode, and its decoder accepts 16,384-pixel
/// inputs, so 4096 keeps every thumbnail render bounded and decodable.
const MAX_THUMBNAIL_RASTER_EDGE_PX: u32 = 4096;

/// Charge one retained raster against the shared staging budget with checked
/// arithmetic, billing the retained allocation (`Vec::capacity`), never the
/// payload length: the queue keeps the whole buffer alive. The rejected
/// raster is dropped by the caller.
fn charge_ocr_staging(remaining: &mut usize, raster: &Vec<u8>) -> Result<(), String> {
    match remaining.checked_sub(raster.capacity()) {
        Some(next) => {
            *remaining = next;
            Ok(())
        }
        None => Err(format!(
            "PDF OCR raster staging budget of {MAX_OCR_STAGING_BYTES} bytes exhausted"
        )),
    }
}

#[derive(Debug, Serialize)]
pub struct PdfAnalysis {
    pub digital_signal: &'static str,
    pub identification_pages: Vec<PdfPageSignal>,
    pub preview_complete: bool,
    pub basis: &'static str,
    pub metadata: liteparse::DocumentMetadata,
    pub geometry: Vec<PdfGeometry>,
    pub complexity: Vec<stages::PageComplexityStats>,
    pub text_complete: bool,
}

#[derive(Debug, Serialize)]
pub struct PdfPageSignal {
    pub page_number: usize,
    pub text_layer: &'static str,
    pub native_chars: usize,
    pub needs_ocr: bool,
    pub ocr_status: &'static str,
}

#[derive(Debug, Serialize)]
pub struct PdfGeometry {
    pub page_number: usize,
    pub width_points: f32,
    pub height_points: f32,
}

/// Byte cap for loading PDF bytes from a pinned file descriptor when the loaded PDFium binary
/// lacks native `FPDFPage_GetUserUnit` (or on hosts without `/proc/self/fd` or `/dev/fd`).
const MAX_PDF_LEGACY_BYTES: u64 = 256 << 20;

/// Mutable utilization state tracked by [`LegacyPdfByteBudget`].
#[derive(Default)]
struct LegacyPdfBudgetState {
    in_use: u64,
    peak_in_use: u64,
}

/// Shared aggregate memory budget capping concurrent legacy `PdfInput::Bytes` buffers across
/// worker threads so multi-worker inspection cannot amplify memory past `limit`.
struct LegacyPdfByteBudget {
    limit: u64,
    state: std::sync::Mutex<LegacyPdfBudgetState>,
    available: std::sync::Condvar,
}

impl LegacyPdfByteBudget {
    /// Creates a new aggregate legacy PDF byte budget with the specified `limit` in bytes.
    ///
    /// Accepts `limit`. Returns a zero-utilization [`LegacyPdfByteBudget`]. Cannot fail.
    fn new(limit: u64) -> Self {
        Self {
            limit,
            state: std::sync::Mutex::new(LegacyPdfBudgetState::default()),
            available: std::sync::Condvar::new(),
        }
    }

    /// Returns the process-wide aggregate legacy PDF byte budget capped at `MAX_PDF_LEGACY_BYTES`.
    ///
    /// Accepts no parameters. Lazily initializes one shared [`LegacyPdfByteBudget`] per process.
    /// Cannot fail.
    fn global() -> &'static Self {
        static GLOBAL: std::sync::OnceLock<LegacyPdfByteBudget> = std::sync::OnceLock::new();
        GLOBAL.get_or_init(|| Self::new(MAX_PDF_LEGACY_BYTES))
    }

    /// Blocks until `bytes` fits within `self.limit`, then returns a RAII reservation guard.
    ///
    /// Accepts initial reservation size `bytes`. Fails immediately with a cap error without
    /// waiting when `bytes > self.limit`. Recovers gracefully from mutex poison. Returns
    /// [`LegacyPdfBufferReservation`] whose `Drop` releases `reserved` and wakes waiting workers.
    fn reserve_blocking(&self, bytes: u64) -> xml::Result<LegacyPdfBufferReservation<'_>> {
        if bytes > self.limit {
            return Err(
                "PDF legacy aggregate memory budget exceeded without native FPDFPage_GetUserUnit"
                    .into(),
            );
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while guard.in_use.saturating_add(bytes) > self.limit {
            guard = self
                .available
                .wait(guard)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        guard.in_use = guard.in_use.saturating_add(bytes);
        if guard.in_use > guard.peak_in_use {
            guard.peak_in_use = guard.in_use;
        }
        Ok(LegacyPdfBufferReservation {
            budget: self,
            reserved: bytes,
        })
    }

    #[cfg(test)]
    fn limit(&self) -> u64 {
        self.limit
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

/// RAII byte reservation against a [`LegacyPdfByteBudget`] released on drop.
struct LegacyPdfBufferReservation<'a> {
    budget: &'a LegacyPdfByteBudget,
    reserved: u64,
}

impl LegacyPdfBufferReservation<'_> {
    /// Non-blocking growth of an active reservation by `additional` bytes to prevent
    /// hold-and-wait deadlocks when a file grows in place or a `Vec` over-allocates capacity.
    ///
    /// Accepts `additional` bytes. Returns `Ok(())` when `in_use + additional <= limit`, or a
    /// cap error immediately without waiting when aggregate budget would be exceeded.
    fn try_grow(&mut self, additional: u64) -> xml::Result<()> {
        if additional == 0 {
            return Ok(());
        }
        let mut guard = self
            .budget
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let next = guard
            .in_use
            .checked_add(additional)
            .ok_or("PDF legacy aggregate memory budget overflow")?;
        if next > self.budget.limit {
            return Err(
                "PDF legacy aggregate memory budget exceeded without native FPDFPage_GetUserUnit"
                    .into(),
            );
        }
        guard.in_use = next;
        if guard.in_use > guard.peak_in_use {
            guard.peak_in_use = guard.in_use;
        }
        self.reserved = self.reserved.saturating_add(additional);
        Ok(())
    }

    /// Reconciles the reservation upward if the backing `Vec`'s actual allocated capacity exceeds
    /// the currently reserved byte count.
    ///
    /// Accepts `actual_capacity` (`bytes.capacity() as u64`). Calls non-blocking [`Self::try_grow`]
    /// for any positive delta. Returns `Ok(())` or a cap error.
    fn sync_capacity(&mut self, actual_capacity: u64) -> xml::Result<()> {
        if actual_capacity > self.reserved {
            self.try_grow(actual_capacity - self.reserved)?;
        }
        Ok(())
    }
}

impl Drop for LegacyPdfBufferReservation<'_> {
    fn drop(&mut self) {
        let mut guard = self
            .budget
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.in_use = guard.in_use.saturating_sub(self.reserved);
        self.reserved = 0;
        self.budget.available.notify_all();
    }
}

/// Reads a pinned PDF descriptor into a single fixed-capacity buffer under both a per-file byte
/// cap and a shared [`LegacyPdfByteBudget`], with zero `Vec` reallocation.
///
/// Accepts a mutable pinned [`std::fs::File`], observed `file_len`, per-file `legacy_cap_bytes`,
/// and shared `budget`. Fails immediately if `file_len > legacy_cap_bytes.min(budget.limit)`,
/// reserves `file_len` via [`LegacyPdfByteBudget::reserve_blocking`], allocates `bytes` ONCE
/// with `try_reserve_exact(exact_len)` (reconciling any allocator rounding via `sync_capacity`),
/// and reads at most `exact_len` bytes directly into `bytes` without ever resizing or growing the
/// buffer. Immediately follows with a 1-byte stack probe; if any extra byte is present, the file
/// grew in place beyond its reservation, so `bytes` and `reservation` are dropped immediately and
/// a clean error is returned before touching PDFium. Returns `(bytes, reservation)`.
fn read_legacy_pdf_bytes_bounded<'a>(
    file: &mut std::fs::File,
    file_len: u64,
    legacy_cap_bytes: u64,
    budget: &'a LegacyPdfByteBudget,
) -> xml::Result<(Vec<u8>, LegacyPdfBufferReservation<'a>)> {
    use std::io::{Read, Seek, SeekFrom};

    let effective_cap = legacy_cap_bytes.min(budget.limit);
    if file_len > effective_cap {
        return Err(
            "PDF legacy /UserUnit byte cap exceeded without native FPDFPage_GetUserUnit".into(),
        );
    }
    let exact_len = usize::try_from(file_len).map_err(|_| "PDF legacy buffer capacity overflow")?;
    let mut reservation = budget.reserve_blocking(file_len)?;

    file.seek(SeekFrom::Start(0))?;
    let mut bytes = Vec::new();
    if exact_len > 0 {
        bytes
            .try_reserve_exact(exact_len)
            .map_err(|_| "PDF legacy buffer allocation failed")?;
        if bytes.capacity() as u64 > reservation.reserved {
            reservation.sync_capacity(bytes.capacity() as u64)?;
        }
        bytes.resize(exact_len, 0);
    }

    let mut total_read = 0usize;
    while total_read < exact_len {
        let n = file.read(&mut bytes[total_read..])?;
        if n == 0 {
            bytes.truncate(total_read);
            break;
        }
        total_read += n;
    }

    // 1-byte stack probe: detects in-place file growth beyond `file_len` with zero reallocation.
    let mut extra = [0u8; 1];
    if file.read(&mut extra)? != 0 {
        drop(bytes);
        drop(reservation);
        return Err(
            "PDF source grew in place beyond legacy byte reservation (cap exceeded)".into(),
        );
    }

    Ok((bytes, reservation))
}

/// Cached result of probing whether the loaded PDFium binary exports native `FPDFPage_GetUserUnit`.
#[cfg(any(target_os = "linux", target_os = "macos", test))]
static NATIVE_USER_UNIT_API: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Probes whether the loaded PDFium binary supports native `FPDFPage_GetUserUnit` without
/// touching upstream FFI symbols directly.
///
/// Accepts no parameters. Loads an in-memory ~350-byte PDF whose `/Pages` dictionary declares
/// `/MediaBox [0 0 100 100]` and whose child `/Page` inherits `/MediaBox` while declaring
/// `/UserUnit 2.0`. Per upstream `crates/pdfium/src/user_unit.rs`, the byte-scan fallback skips
/// pages with inherited `/MediaBox` (reporting `user_unit() == 1.0`), whereas native
/// `FPDFPage_GetUserUnit` reads the page dictionary directly (`user_unit() == 2.0`). Returns
/// `true` iff `page.user_unit() > 1.5`. Never panics.
#[cfg(any(target_os = "linux", target_os = "macos", test))]
fn probe_native_user_unit_api() -> bool {
    let mut pdf = Vec::with_capacity(384);
    pdf.extend_from_slice(b"%PDF-1.4\n");
    let o1 = pdf.len();
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    let o2 = pdf.len();
    pdf.extend_from_slice(
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 100 100] >>\nendobj\n",
    );
    let o3 = pdf.len();
    pdf.extend_from_slice(b"3 0 obj\n<< /Type /Page /Parent 2 0 R /UserUnit 2.0 >>\nendobj\n");
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!(
            "xref\n0 4\n0000000000 65535 f \n{o1:010} 00000 n \n{o2:010} 00000 n \n{o3:010} 00000 n \n\
             trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let library = stages::Library::init();
                let Ok(doc) = stages::open(&library, &PdfInput::Bytes(pdf), None, &[]) else {
                    return false;
                };
                let Ok(page) = doc.page(0) else {
                    return false;
                };
                page.user_unit() > 1.5
            })
            .join()
            .unwrap_or(false)
    })
}

/// Returns the cached runtime probe indicating whether the loaded PDFium binary exports
/// native `FPDFPage_GetUserUnit`.
///
/// Accepts no parameters. Computes [`probe_native_user_unit_api`] at most once per process.
/// Returns `true` when native `FPDFPage_GetUserUnit` is active and `false` when upstream's
/// raw-byte `/UserUnit` fallback scanner would run. Never panics.
#[cfg(any(target_os = "linux", target_os = "macos", test))]
fn pdfium_has_native_user_unit_api() -> bool {
    *NATIVE_USER_UNIT_API.get_or_init(probe_native_user_unit_api)
}

/// Reads PDF geometry, security, bounded object-kind structure, and `/Info`.
///
/// Accepts a PDF path, destination metadata, and optional thumbnail controls.
/// Returns unit after native structural inspection. Library/open failures are
/// returned; page-local failures and traversal caps retain qualified `unknown`
/// signals. Per-page signals stop at the native page-scan cap; the page-count
/// fact stays exact and the report turns partial. Allowlisted `/Info`
/// dictionary values are published as bounded embedded properties, clipped and
/// disclosed past the character cap. No text, extraction, page-complexity, or
/// OCR stage is called.
#[allow(dead_code)]
pub(crate) fn metadata(
    path: &Path,
    metadata: &mut crate::reports::DocumentMetadata,
    thumbnail: Option<&crate::reports::ThumbnailOptions>,
) -> xml::Result<()> {
    metadata_with_input(
        PdfInput::Path(path.to_string_lossy().into_owned()),
        metadata,
        thumbnail,
        || Ok(()),
    )
}

/// Reads PDF geometry, security, bounded object-kind structure, and `/Info` directly from an
/// already-opened pinned [`std::fs::File`] without reopening the caller's pathname.
///
/// Accepts a mutable pinned regular file handle, its observed `file_len`, destination metadata,
/// and optional thumbnail controls. Queries [`pdfium_has_native_user_unit_api`] on Linux/macOS
/// and delegates to [`metadata_from_file_with_policy`] with `MAX_PDF_LEGACY_BYTES` (256 MiB).
/// Returns unit or an I/O, byte-cap, or PDFium open error.
pub(crate) fn metadata_from_file(
    file: &mut std::fs::File,
    file_len: u64,
    metadata: &mut crate::reports::DocumentMetadata,
    thumbnail: Option<&crate::reports::ThumbnailOptions>,
) -> xml::Result<()> {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    let native_user_unit_api = pdfium_has_native_user_unit_api();
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let native_user_unit_api = false;
    metadata_from_file_with_policy(
        file,
        file_len,
        metadata,
        thumbnail,
        native_user_unit_api,
        MAX_PDF_LEGACY_BYTES,
        LegacyPdfByteBudget::global(),
    )
}

/// Opens PDFium's file-backed random-access loader against an already-opened pinned descriptor
/// path (`/proc/self/fd/<fd>` on Linux, rewound `/dev/fd/<fd>` on macOS) without reopening the
/// caller's pathname.
///
/// Accepts a mutable pinned [`std::fs::File`], destination metadata, and optional thumbnail
/// controls. Rewinds the descriptor on macOS before metadata inspection, before thumbnail
/// rendering, and before return. Returns unit or an I/O / PDFium open error.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn metadata_from_descriptor_path(
    file: &mut std::fs::File,
    metadata: &mut crate::reports::DocumentMetadata,
    thumbnail: Option<&crate::reports::ThumbnailOptions>,
) -> xml::Result<()> {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let fd_path = format!("/proc/self/fd/{}", file.as_raw_fd());
        metadata_with_input(PdfInput::Path(fd_path), metadata, thumbnail, || Ok(()))
    }
    #[cfg(target_os = "macos")]
    {
        use std::io::{Seek, SeekFrom};
        use std::os::fd::AsRawFd;
        file.seek(SeekFrom::Start(0))?;
        let fd_path = format!("/dev/fd/{}", file.as_raw_fd());
        let outcome = metadata_with_input(PdfInput::Path(fd_path), metadata, thumbnail, || {
            file.seek(SeekFrom::Start(0)).map(|_| ())
        });
        let _ = file.seek(SeekFrom::Start(0));
        outcome
    }
}

/// Executes descriptor-backed PDF metadata inspection under an explicit `FPDFPage_GetUserUnit`
/// capability flag, per-file legacy byte cap, and shared [`LegacyPdfByteBudget`].
///
/// Accepts a mutable pinned [`std::fs::File`], observed `file_len`, destination metadata,
/// optional thumbnail controls, `native_user_unit_api`, `legacy_cap_bytes`, and shared `budget`.
/// - When `native_user_unit_api` is `true` (Glassbox's bundled PDFium fork exporting
///   `FPDFPage_GetUserUnit`), upstream `crates/pdfium/src/library.rs` never invokes
///   `file_mentions_user_unit(path)` or `std::fs::read(path)`: Linux/macOS open the pinned
///   descriptor directly via [`metadata_from_descriptor_path`] with O(1) RAM, unlimited >256 MiB
///   PDF support, and zero pathname reopen.
/// - When `native_user_unit_api` is `false` (legacy PDFium lacking `FPDFPage_GetUserUnit`) or on
///   non-Linux/non-macOS hosts, no upstream descriptor-backed loader exists that avoids unbounded
///   whole-file `std::fs::read(path)` under concurrent in-place inode mutation. Therefore this
///   path ALWAYS fails closed past `legacy_cap_bytes` and routes strictly through
///   [`read_legacy_pdf_bytes_bounded`] under `budget` into `PdfInput::Bytes` (never passing a
///   descriptor path to legacy `load_document`), keeping the RAII reservation live across
///   metadata inspection and thumbnail rendering until `PdfInput::Bytes` is dropped.
///
/// Returns unit or an I/O, byte-cap, or PDFium open error.
fn metadata_from_file_with_policy(
    file: &mut std::fs::File,
    file_len: u64,
    metadata: &mut crate::reports::DocumentMetadata,
    thumbnail: Option<&crate::reports::ThumbnailOptions>,
    native_user_unit_api: bool,
    legacy_cap_bytes: u64,
    budget: &LegacyPdfByteBudget,
) -> xml::Result<()> {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    if native_user_unit_api {
        return metadata_from_descriptor_path(file, metadata, thumbnail);
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let _ = native_user_unit_api;

    let (bytes, reservation) =
        read_legacy_pdf_bytes_bounded(file, file_len, legacy_cap_bytes, budget)?;
    let outcome = metadata_with_input(PdfInput::Bytes(bytes), metadata, thumbnail, || Ok(()));
    drop(reservation);
    outcome
}

/// Shared implementation for [`metadata`] and [`metadata_from_file`] operating on a [`PdfInput`].
///
/// Accepts a path- or byte-backed [`PdfInput`], destination metadata, optional thumbnail controls,
/// and a `before_thumbnail` hook (used on macOS to rewind shared `/dev/fd/<fd>` offsets before
/// rendering an explicit thumbnail). Runs native PDFium metadata inspection and optional first-page
/// thumbnail rendering against `input` without invoking OCR or text extraction. Returns unit or a
/// PDFium/I/O error.
fn metadata_with_input(
    input: PdfInput,
    metadata: &mut crate::reports::DocumentMetadata,
    thumbnail: Option<&crate::reports::ThumbnailOptions>,
    before_thumbnail: impl FnOnce() -> std::io::Result<()>,
) -> xml::Result<()> {
    use crate::reports::{
        Completeness, DiagnosticSeverity, DiagnosticStage, EmbeddedMetadataField, EncryptionStatus,
        FactSource, NativePageSignal, NativeUnit, OcrRecommendation, PdfDocumentSignals,
        PdfObjectKind, QualifiedCount, SupportStatus, TextLayerStatus, Uncertainty,
    };
    use liteparse::stages;
    use std::collections::HashSet;

    let result = std::thread::scope(|scope| {
        scope
            .spawn(|| -> Result<(), String> {
                let _no_materialize = crate::hashing::NoMaterializeGuard::enter().map_err(
                    |error| format!("failed to enable dataless no-materialization policy: {error}"),
                )?;
                let library = stages::Library::init();
                let document = stages::open(&library, &input, None, &[])
                    .map_err(|error| error.to_string())?;
                let page_count = document.page_count().max(0) as usize;
                let revision = document.security_handler_revision();
                metadata.pdf = Some(PdfDocumentSignals {
                    security_handler_revision: (revision >= 0).then_some(revision),
                    permissions: Some(document.permissions()),
                });
                metadata.encryption = if revision >= 0 {
                    EncryptionStatus::EncryptedAccessible
                } else {
                    EncryptionStatus::NotEncrypted
                };
                crate::metadata::add_count(
                    metadata,
                    NativeUnit::PhysicalPage,
                    Some(page_count as u64),
                    FactSource::NativeStructure,
                    Completeness::Exact,
                );
                // COND-08: publish the allowlisted document `/Info` values as
                // bounded, sourced embedded properties. pdfium returns each
                // value or nothing; an absent or empty value stays absent, and
                // a value past the character cap is clipped and disclosed as
                // partial, so no oversized author-supplied payload is retained.
                // The reads stay inside the PDFium-locked thread with the open
                // document; no page, body, or OCR stage is entered.
                let mut info_clipped = false;
                for (tag, field) in [
                    ("Title", EmbeddedMetadataField::Title),
                    ("Author", EmbeddedMetadataField::Author),
                    ("Subject", EmbeddedMetadataField::Subject),
                    ("Keywords", EmbeddedMetadataField::Keywords),
                    ("Creator", EmbeddedMetadataField::Creator),
                    ("Producer", EmbeddedMetadataField::Producer),
                    ("CreationDate", EmbeddedMetadataField::CreatedAt),
                    ("ModDate", EmbeddedMetadataField::ModifiedAt),
                ] {
                    let Some(value) = document.meta_text(tag).filter(|value| !value.is_empty())
                    else {
                        continue;
                    };
                    let (value, completeness) =
                        if value.chars().count() > MAX_INFO_VALUE_CHARS {
                            info_clipped = true;
                            (
                                value.chars().take(MAX_INFO_VALUE_CHARS).collect::<String>(),
                                Completeness::Partial,
                            )
                        } else {
                            (value, Completeness::Exact)
                        };
                    crate::metadata::add_property(metadata, field, value, completeness);
                }
                if info_clipped {
                    crate::metadata::add_diagnostic(
                        metadata,
                        DiagnosticStage::Metadata,
                        DiagnosticSeverity::Warning,
                        "metadata_cap_exceeded",
                        format!(
                            "PDF /Info value character cap of {MAX_INFO_VALUE_CHARS} exceeded"
                        ),
                        None,
                    );
                    crate::metadata::mark_partial(metadata);
                }
                // BLK-09: cap the per-page signal scan; the page-count fact
                // stays exact because it reads the page tree, not the pages.
                let scanned = page_count.min(MAX_PAGES);
                for page_index in 0..scanned {
                    let mut signal = NativePageSignal {
                        page_index: page_index as u64,
                        text_layer: TextLayerStatus::Unknown,
                        ocr_recommended: OcrRecommendation::Unknown,
                        object_counts: Vec::new(),
                        coverage: Completeness::Unavailable,
                        uncertainties: Vec::new(),
                        width_points: None,
                        height_points: None,
                        rotation_quarter_turns: None,
                    };
                    match document.page(page_index as i32) {
                        Ok(page) => {
                            signal.width_points = Some(page.width());
                            signal.height_points = Some(page.height());
                            signal.rotation_quarter_turns = Some(page.rotation());
                            let mut visited = 0usize;
                            let mut seen = HashSet::new();
                            let mut incomplete = false;
                            let mut kinds = [0_u64; 6];
                            let mut stack = (0..page.object_count())
                                .rev()
                                .filter_map(|index| {
                                    let object = page.object(index);
                                    incomplete |= object.is_none();
                                    object.map(|object| (object, 0usize))
                                })
                                .collect::<Vec<_>>();
                            while let Some((object, depth)) = stack.pop() {
                                if visited == 100_000 {
                                    incomplete = true;
                                    break;
                                }
                                if !seen.insert(object.id()) {
                                    continue;
                                }
                                visited += 1;
                                let kind = match format!("{:?}", object.kind()).as_str() {
                                    "Text" => PdfObjectKind::Text,
                                    "Path" => PdfObjectKind::Path,
                                    "Image" => PdfObjectKind::Image,
                                    "Shading" => PdfObjectKind::Shading,
                                    "Form" => PdfObjectKind::Form,
                                    _ => PdfObjectKind::Unknown,
                                };
                                let kind_index = match kind {
                                    PdfObjectKind::Text => 0,
                                    PdfObjectKind::Path => 1,
                                    PdfObjectKind::Image => 2,
                                    PdfObjectKind::Shading => 3,
                                    PdfObjectKind::Form => 4,
                                    _ => 5,
                                };
                                kinds[kind_index] += 1;
                                if kind == PdfObjectKind::Form {
                                    if depth == 16 {
                                        incomplete = true;
                                        continue;
                                    }
                                    match object.form_object_count() {
                                        Some(count) => {
                                            for index in (0..count).rev() {
                                                match object.form_object(index) {
                                                    Some(child) => stack.push((child, depth + 1)),
                                                    None => incomplete = true,
                                                }
                                            }
                                        }
                                        None => incomplete = true,
                                    }
                                }
                            }
                            if incomplete {
                                signal.object_counts.push(QualifiedCount {
                                    unit: NativeUnit::PdfObject(PdfObjectKind::Unknown),
                                    value: None,
                                    source: FactSource::NativeStructure,
                                    completeness: Completeness::Partial,
                                });
                                signal.coverage = Completeness::Partial;
                                signal.uncertainties.push(Uncertainty {
                                    code: "pdf_object_walk_incomplete".into(),
                                    message: "object totals are unavailable after a depth, object, or Form XObject limit/failure".into(),
                                    source: FactSource::NativeStructure,
                                });
                            } else {
                                signal.object_counts.push(QualifiedCount {
                                    unit: NativeUnit::PdfObject(PdfObjectKind::Unknown),
                                    value: Some(visited as u64),
                                    source: FactSource::NativeStructure,
                                    completeness: Completeness::Exact,
                                });
                                for (kind, value) in [
                                    PdfObjectKind::Text,
                                    PdfObjectKind::Path,
                                    PdfObjectKind::Image,
                                    PdfObjectKind::Shading,
                                    PdfObjectKind::Form,
                                    PdfObjectKind::Unknown,
                                ]
                                .into_iter()
                                .zip(kinds)
                                .filter(|(_, value)| *value > 0)
                                {
                                    signal.object_counts.push(QualifiedCount {
                                        unit: NativeUnit::PdfObject(kind),
                                        value: Some(value),
                                        source: FactSource::NativeStructure,
                                        completeness: Completeness::Exact,
                                    });
                                }
                                signal.coverage = Completeness::Exact;
                            }
                        }
                        Err(error) => {
                            signal.object_counts.push(QualifiedCount {
                                unit: NativeUnit::PdfObject(PdfObjectKind::Unknown),
                                value: None,
                                source: FactSource::NativeStructure,
                                completeness: Completeness::Unavailable,
                            });
                            signal.uncertainties.push(Uncertainty {
                                code: "pdf_page_unavailable".into(),
                                message: error.to_string(),
                                source: FactSource::NativeStructure,
                            });
                        }
                    }
                    if signal.coverage != Completeness::Exact {
                        crate::metadata::add_diagnostic(
                            metadata,
                            DiagnosticStage::NativeSignals,
                            DiagnosticSeverity::Warning,
                            "pdf_page_signals_partial",
                            "native object signals are incomplete; text-layer and OCR advice remain unknown",
                            Some(page_index as u64),
                        );
                        crate::metadata::mark_partial(metadata);
                    }
                    metadata.native_page_signals.push(signal);
                }
                if page_count > scanned {
                    // BLK-09: report the unscanned remainder as a warning and
                    // keep the partial state visible; the exact page count
                    // above already tells consumers how much was not scanned.
                    crate::metadata::add_diagnostic(
                        metadata,
                        DiagnosticStage::NativeSignals,
                        DiagnosticSeverity::Warning,
                        "pdf_page_signals_capped",
                        format!(
                            "page signals capped at {MAX_PAGES} pages; remaining pages are unscanned"
                        ),
                        None,
                    );
                    crate::metadata::mark_partial(metadata);
                }
                metadata.extraction_support = SupportStatus::Supported;
                crate::metadata::add_provenance(
                    metadata,
                    "pdfium-objects",
                    "document-security-page-geometry-and-object-kinds",
                    FactSource::NativeStructure,
                );
                Ok(())
            })
            .join()
    });
    match result {
        Ok(Ok(())) => {}
        Ok(Err(error)) => return Err(error.into()),
        Err(_) => return Err("upstream PDF metadata inspection panicked".into()),
    }
    if let Some(options) = thumbnail {
        let result = before_thumbnail()
            .map_err(Into::into)
            .and_then(|()| thumbnail_input(input, Some(options.max_edge)))
            .and_then(|bytes| {
                crate::metadata::write_thumbnail(
                    std::io::Cursor::new(bytes),
                    options,
                    FactSource::GeneratedArtifact,
                )
            });
        crate::metadata::thumbnail_result(metadata, result);
    }
    Ok(())
}

/// Renders the first PDF page only when the caller explicitly requests it.
///
/// Accepts a PDF path and the requested thumbnail edge in pixels. Returns PNG
/// bytes from the native renderer with the raster long edge capped at the
/// requested edge. Open, geometry, and render failures are returned; no OCR
/// or text extraction occurs.
#[allow(dead_code)]
pub(crate) fn thumbnail_bytes(path: &Path, max_edge: u32) -> xml::Result<Vec<u8>> {
    thumbnail_input(
        liteparse::types::PdfInput::Path(path.to_string_lossy().into_owned()),
        Some(max_edge),
    )
}

/// Renders an embedded first-page PDF preview for an explicit thumbnail.
///
/// Accepts owned PDF bytes. Returns PNG bytes from the native renderer with
/// the raster long edge capped at the internal thumbnail edge. Open, geometry,
/// and render failures are returned; no OCR or text extraction occurs.
pub(crate) fn thumbnail_bytes_from(bytes: Vec<u8>) -> xml::Result<Vec<u8>> {
    thumbnail_input(liteparse::types::PdfInput::Bytes(bytes), None)
}

/// Renders one PDF input's first page for the explicit thumbnail path.
///
/// Accepts a path- or byte-backed PDF input and an optional requested edge.
/// Returns PNG bytes. BLK-09: the raster's actual dimensions are capped
/// before pdfium allocates the bitmap — the render dpi is derived from the
/// first page's geometry and `/UserUnit`, so a freakishly large page renders
/// at the thumbnail edge instead of an unbounded 72-dpi bitmap. Library,
/// open, page, geometry, and render failures are returned; the artifact writer
/// applies its own decode bounds.
fn thumbnail_input(
    input: liteparse::types::PdfInput,
    max_edge: Option<u32>,
) -> xml::Result<Vec<u8>> {
    let result = std::thread::scope(|scope| {
        scope
            .spawn(|| -> Result<Vec<u8>, String> {
                let _no_materialize =
                    crate::hashing::NoMaterializeGuard::enter().map_err(|error| {
                        format!("failed to enable dataless no-materialization policy: {error}")
                    })?;
                let library = liteparse::stages::Library::init();
                let document = liteparse::stages::open(&library, &input, None, &[])
                    .map_err(|error| error.to_string())?;
                let page = document.page(0).map_err(|error| error.to_string())?;
                let long_edge = page.width().max(page.height()) * page.user_unit();
                if !long_edge.is_finite() || long_edge <= 0.0 {
                    return Err("invalid PDF page geometry for thumbnail".into());
                }
                let cap = max_edge.map_or(MAX_THUMBNAIL_RASTER_EDGE_PX, |edge| {
                    edge.clamp(1, MAX_THUMBNAIL_RASTER_EDGE_PX)
                }) as f32;
                let dpi = 72.0 * (cap / long_edge).min(1.0);
                let mut pages = liteparse::stages::screenshots(
                    &document,
                    Some(&[1]),
                    &liteparse::stages::ScreenshotOptions {
                        dpi,
                        detect_rects: false,
                        render_form_fields: false,
                        continue_on_page_error: false,
                    },
                )
                .map_err(|error| error.to_string())?;
                let page = pages.pop().ok_or("PDF has no first page to render")?;
                Ok(page.image_bytes)
            })
            .join()
    });
    match result {
        Ok(Ok(bytes)) => Ok(bytes),
        Ok(Err(error)) => Err(error.into()),
        Err(_) => Err("upstream PDF thumbnail rendering panicked".into()),
    }
}
pub(crate) fn inspect(
    path: &Path,
    report: &mut InspectReport,
    options: &InspectOptions,
    ocr: &mut crate::images::OcrSession,
) {
    let bytes = (|| -> xml::Result<Vec<u8>> {
        let mut source = Source::open(path)?;
        source.range(0, source.len as usize)
    })();
    match bytes {
        Ok(bytes) => inspect_bytes(bytes, report, options, ocr),
        Err(error) => report.error("pdf", error),
    }
}

pub(crate) fn inspect_bytes(
    bytes: Vec<u8>,
    report: &mut InspectReport,
    options: &InspectOptions,
    ocr: &mut crate::images::OcrSession,
) {
    // Keep the synchronous API usable from callers already inside a Tokio runtime.
    let result = std::thread::scope(|scope| {
        scope
            .spawn(|| inner(bytes, report, options, ocr).map_err(|e| e.to_string()))
            .join()
    });
    match result {
        Ok(Ok(())) => {}
        Ok(Err(error)) => report.error("pdf", error),
        Err(_) => report.error("pdf", "upstream PDF inspection panicked"),
    }
}

/// Inspects PDF bytes with the production page-complexity implementation.
/// Accepts owned PDF bytes, the destination report, inspection limits, and the
/// reusable OCR session. Returns `Ok(())` after updating the report, or a
/// document-open/setup error; page extraction and complexity failures are
/// recorded as partial-output diagnostics in the report.
fn inner(
    bytes: Vec<u8>,
    report: &mut InspectReport,
    options: &InspectOptions,
    ocr: &mut crate::images::OcrSession,
) -> xml::Result<()> {
    inner_with_complexity(bytes, report, options, ocr, |document, page| {
        stages::page_complexity(document, page).map_err(Into::into)
    })
}

/// Predicts the next page the upstream OCR gate will rasterize.
///
/// Accepts an open document, the extracted pages, and the scan start index.
/// Returns the index of the first page from `start` whose public complexity
/// stage reports `needs_ocr`, `None` when no remaining page does, or the
/// complexity failure. The public stage is the same gate `render_for_ocr`
/// applies internally, so the prediction never changes page selection.
fn next_ocr_page(
    document: &stages::Document<'_>,
    pages: &[liteparse::types::Page],
    start: usize,
) -> Result<Option<usize>, String> {
    for (index, page) in pages.iter().enumerate().skip(start) {
        if stages::page_complexity(document, page)
            .map_err(|error| format!("page {}: {error}", page.page_number))?
            .needs_ocr
        {
            return Ok(Some(index));
        }
    }
    Ok(None)
}

/// Computes a reliable pre-render allocation bound for one OCR raster.
///
/// Accepts the page's viewport width and height in points and the configured
/// long-edge cap in pixels. Returns the upper bound on the rendered
/// grayscale pixel buffer's bytes, or an error for geometry that cannot be
/// bounded. The bound mirrors the public render stage: the effective dpi is
/// the default dpi lowered by the caller cap and the upstream built-in
/// long-edge ceiling, grayscale pixels cost one byte each, and each edge
/// keeps two pixels of pdfium rounding headroom.
fn ocr_raster_bound(width_pt: f32, height_pt: f32, max_long_edge: u32) -> Result<usize, String> {
    if !width_pt.is_finite() || !height_pt.is_finite() || width_pt <= 0.0 || height_pt <= 0.0 {
        return Err("invalid PDF OCR geometry".into());
    }
    let long_pt = width_pt.max(height_pt);
    let short_pt = width_pt.min(height_pt);
    let cap_px = if max_long_edge > 0 {
        max_long_edge.min(BUILTIN_OCR_LONG_EDGE_PX)
    } else {
        BUILTIN_OCR_LONG_EDGE_PX
    } as f32;
    let effective_dpi = liteparse::config::DEFAULT_DPI.min(cap_px * 72.0 / long_pt);
    let long_px = long_pt * effective_dpi / 72.0;
    let short_px = long_px * short_pt / long_pt;
    let edge = |px: f32| px.ceil() as usize + 2;
    Ok(edge(long_px).saturating_mul(edge(short_px)))
}

/// Extracts selected physical PDF pages through the approved public-stage OCR and rich Markdown recipe.
///
/// Accepts owned PDF bytes, a destination report, v2-mapped legacy controls,
/// and the worker-owned OCR session with its active file lease.
/// Returns unit after native extraction (with hyperlinks, word boxes, and
/// document outline), optional local OCR merge, spatial `stages::project`
/// plain-text output, and controlled rich PDF Markdown projection via
/// `stages::project_for_markdown`, `stages::document_signals`, and
/// `stages::extract_blocks`, preserving any non-empty PDF `/PageLabels` printed
/// label and `native`/`ocr`/`mixed` origin on each selected physical page unit.
/// Open, selection, extraction, model, staging, recognition, and merge failures
/// retain available native content and become diagnostics. No model download is
/// attempted.
fn extract_v2(
    bytes: Vec<u8>,
    report: &mut InspectReport,
    options: &InspectOptions,
    ocr: &mut crate::images::OcrSession,
) -> xml::Result<()> {
    use liteparse::extract::ExtractionOutputOptions;
    use liteparse::ocr::OcrImage;
    use liteparse::ocr::tesseract::TesseractOcrEngine;
    use liteparse::ocr_merge::OcrRaster;
    use std::sync::Arc;

    let selection = options
        .native_selection
        .as_ref()
        .expect("v2 PDF extraction requires selection")
        .clone();
    let input = PdfInput::Bytes(bytes);
    let (mut pages, outline, rasters, tessdata, language) = {
        let library = stages::Library::init();
        let document = stages::open(&library, &input, None, &[])?;
        let count = document.page_count().max(0) as usize;
        report.counts.pages = Some(count);
        if count > MAX_PAGES {
            return Err("PDF page cap exceeded".into());
        }
        let plan = crate::selection::begin(
            report,
            &selection,
            crate::reports::NativeUnit::PhysicalPage,
            count as u64,
        )?;
        let selected: Vec<u32> = plan
            .indices()
            .into_iter()
            .map(|index| index as u32)
            .collect();
        let outline = stages::outline(&document);
        let mut extracted = stages::extract(
            &document,
            &stages::ExtractRequest {
                target_pages: Some(&selected),
                max_pages: selected.len(),
                extract_links: true,
                output: ExtractionOutputOptions {
                    continue_on_page_error: true,
                    extract_annotations: true,
                    emit_word_boxes: true,
                    ..Default::default()
                },
                ..Default::default()
            },
        )?;
        for error in &extracted.page_errors {
            report.error(
                "pdf_text",
                format!("page {}: {}", error.page_number, error.message),
            );
        }
        report.pdf = Some(PdfAnalysis {
            digital_signal: "selected_pages",
            identification_pages: Vec::new(),
            preview_complete: extracted.page_errors.is_empty(),
            basis: "upstream-public-stages",
            metadata: stages::document_metadata(&input, &document),
            geometry: Vec::new(),
            complexity: Vec::new(),
            text_complete: extracted.page_errors.is_empty(),
        });
        let mut rasters: Vec<OcrRaster> = Vec::new();
        let mut tessdata = None;
        let mut language = None;
        if options.identify && !extracted.pages.is_empty() {
            // COND-10: normalize the requested language once. The recognizer
            // and the reported OCR provenance then share one canonical model
            // expression, so an alias such as `en` initializes `eng` and is
            // reported as `eng`. An invalid expression or a missing model
            // fails here and keeps the established partial semantics below:
            // native text is retained and no OCR claim is fabricated.
            let resolved =
                crate::images::canonical_language(&options.ocr_language).and_then(|canonical| {
                    crate::images::local_tessdata(&canonical)
                        .map(|directory| (canonical, directory))
                });
            match resolved {
                Ok((canonical, directory)) => {
                    // BLK-09: stage OCR rasters one page per round. Each round
                    // reserves the shared staging budget from a geometry-derived
                    // bound BEFORE the render allocates, so a page that cannot
                    // fit is never rendered and peak retained raster memory
                    // stays inside the budget plus the single in-flight render.
                    // Prediction reuses the same public complexity stage that
                    // upstream's internal gate applies, so page selection,
                    // ordering, and merge policies are unchanged.
                    let round = stages::OcrRenderOptions {
                        max_rasters: 1,
                        max_long_edge: Some(options.ocr_raster_long_edge),
                        grayscale: true,
                        continue_on_page_error: false,
                        reflatten_pages: extracted.flattened_page_numbers.iter().copied().collect(),
                        ..Default::default()
                    };
                    let mut start = 0usize;
                    while start < extracted.pages.len() {
                        let target = match next_ocr_page(&document, &extracted.pages, start) {
                            Ok(Some(index)) => index,
                            Ok(None) => break,
                            Err(error) => {
                                report.pdf.as_mut().unwrap().text_complete = false;
                                report.error("pdf_ocr", format!("{error}; native text retained"));
                                break;
                            }
                        };
                        let bound = match ocr_raster_bound(
                            extracted.pages[target].page_width,
                            extracted.pages[target].page_height,
                            options.ocr_raster_long_edge,
                        ) {
                            Ok(bound) => bound,
                            Err(error) => {
                                report.pdf.as_mut().unwrap().text_complete = false;
                                report.error(
                                    "pdf_ocr",
                                    format!(
                                        "page {}: {error}; native text retained",
                                        extracted.pages[target].page_number
                                    ),
                                );
                                break;
                            }
                        };
                        if !ocr.reserve_staging(bound) {
                            report.pdf.as_mut().unwrap().text_complete = false;
                            report.error(
                                "pdf_ocr",
                                format!(
                                    "page {}: PDF OCR raster staging budget of {MAX_OCR_STAGING_BYTES} bytes exhausted; native text retained",
                                    extracted.pages[target].page_number
                                ),
                            );
                            break;
                        }
                        match stages::render_for_ocr(&document, &extracted.pages, target, &round) {
                            Ok((rendered, resume)) => {
                                // The bound came from the same geometry the
                                // renderer uses, so this top-up only fires when
                                // the actual allocation exceeded it; a raster
                                // that still cannot be charged is dropped rather
                                // than retained unaccounted. A charge above the
                                // actual capacity stays reserved until the final
                                // release, which is always safe.
                                for raster in rendered {
                                    let capacity = match &raster.image {
                                        OcrImage::Pixels { data, .. } => data.capacity(),
                                        OcrImage::Encoded { image, .. } => image.data.capacity(),
                                    };
                                    if capacity > bound && !ocr.reserve_staging(capacity - bound) {
                                        report.pdf.as_mut().unwrap().text_complete = false;
                                        report.error(
                                            "pdf_ocr",
                                            format!(
                                                "page {}: PDF OCR raster staging budget of {MAX_OCR_STAGING_BYTES} bytes exhausted; native text retained",
                                                raster.page_number
                                            ),
                                        );
                                        continue;
                                    }
                                    rasters.push(raster);
                                }
                                start = resume.max(target + 1);
                            }
                            Err(error) => {
                                report.pdf.as_mut().unwrap().text_complete = false;
                                report.error("pdf_ocr", format!("{error}; native text retained"));
                                break;
                            }
                        }
                    }
                    tessdata = Some(directory);
                    language = Some(canonical);
                }
                Err(error) => {
                    report.pdf.as_mut().unwrap().text_complete = false;
                    report.error("pdf_ocr", format!("{error}; native text retained"));
                }
            }
        }
        // Release the process-global PDFium lock before async recognition.
        drop(document);
        (
            std::mem::take(&mut extracted.pages),
            outline,
            rasters,
            tessdata,
            language,
        )
    };
    let recognition = if rasters.is_empty() {
        None
    } else {
        ocr.recognition()
    };
    if !rasters.is_empty() && recognition.is_none() {
        report.pdf.as_mut().unwrap().text_complete = false;
        report.error(
            "pdf_ocr",
            "OCR cancelled before recognition; native text retained",
        );
    }
    if recognition.is_some() {
        let directory = tessdata.expect("rendered OCR rasters require a model directory");
        // COND-10: the recognizer receives the canonical language the same
        // resolution produced, so a raw alias such as `en` initializes `eng`
        // instead of failing against a missing non-canonical model.
        let canonical = language
            .as_deref()
            .expect("rendered OCR rasters require a canonical OCR language");
        let engine: Arc<dyn liteparse::ocr::OcrEngine> = Arc::new(TesseractOcrEngine::new(Some(
            directory.to_string_lossy().into_owned(),
        )));
        let outcomes = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?
            .block_on(stages::recognize(rasters, engine, canonical, 1));
        for outcome in &outcomes {
            if let Some(error) = &outcome.error {
                report.pdf.as_mut().unwrap().text_complete = false;
                report.error(
                    "pdf_ocr",
                    format!(
                        "page {}: {error}; native text retained",
                        outcome.page_number
                    ),
                );
            }
        }
        let native_pages = pages.clone();
        if let Err(error) = stages::merge_ocr(&mut pages, outcomes, false, true) {
            pages = native_pages;
            report.pdf.as_mut().unwrap().text_complete = false;
            report.error("pdf_ocr", format!("{error}; native text retained"));
        }
    }
    ocr.release_staging();
    // COND-10: provenance reports the same canonical language the recognizer
    // used, never the raw requested spelling.
    let canonical_language = language.as_deref().unwrap_or(options.ocr_language.as_str());
    let (units, companion) = project_pdf_pages(
        pages,
        &outline,
        canonical_language,
        options.ocr_raster_long_edge,
        false,
    );
    report.native_units.extend(units);
    if !companion.is_empty() {
        report.rich_companion = Some(companion);
    }
    Ok(())
}

/// PDF font descriptor flag bits matching PDF §9.8.2 (Table 123).
const PDF_FONT_FLAG_FIXED_PITCH: i32 = 1;
const PDF_FONT_FLAG_ITALIC: i32 = 64;
const PDF_FONT_FLAG_FORCE_BOLD: i32 = 262_144;

/// Font-name substrings identifying bold, italic, and monospace typefaces.
const BOLD_NAME_HINTS: &[&str] = &["Bold", "Black", "Heavy", "Semibold", "Demibold"];
const ITALIC_NAME_HINTS: &[&str] = &["Italic", "Oblique"];
const MONO_NAME_HINTS: &[&str] = &[
    "Courier",
    "Mono",
    "Consolas",
    "Menlo",
    "Source Code",
    "Inconsolata",
    "Hack",
    "Fira Code",
];

/// Inline style classification reconstructed from raw LiteParse [`liteparse::types::TextItem`] fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct PdfSpanStyle {
    bold: bool,
    italic: bool,
    mono: bool,
    strike: bool,
    math: bool,
}

impl PdfSpanStyle {
    /// Derives typed inline style flags from one raw [`liteparse::types::TextItem`].
    ///
    /// Accepts a source text item and whether outer bold/italic emphasis should be
    /// preserved (`false` inside headings where `#` supplies the emphasis). Returns
    /// [`PdfSpanStyle`]. Performs no I/O and cannot fail.
    fn from_item(item: &liteparse::types::TextItem, include_emphasis: bool) -> Self {
        Self {
            bold: include_emphasis && item_is_bold(item),
            italic: include_emphasis && item_is_italic(item),
            mono: include_emphasis && item_is_mono(item),
            strike: include_emphasis && item.strike,
            math: item.math,
        }
    }
}

/// Reports whether a PDF [`liteparse::types::TextItem`] is styled bold.
///
/// Accepts a source text item. Recurses into `style_pieces` when present so merged
/// items only report bold when every piece is bold. Performs no I/O and cannot fail.
fn item_is_bold(item: &liteparse::types::TextItem) -> bool {
    if !item.style_pieces.is_empty() {
        return item.style_pieces.iter().all(item_is_bold);
    }
    item.font_flags
        .is_some_and(|flags| flags & PDF_FONT_FLAG_FORCE_BOLD != 0)
        || item.font_weight.is_some_and(|weight| weight >= 600)
        || item
            .font_name
            .as_deref()
            .is_some_and(|name| BOLD_NAME_HINTS.iter().any(|hint| name.contains(hint)))
}

/// Reports whether a PDF [`liteparse::types::TextItem`] is styled italic or oblique.
///
/// Accepts a source text item. Recurses into `style_pieces` when present. Performs
/// no I/O and cannot fail.
fn item_is_italic(item: &liteparse::types::TextItem) -> bool {
    if !item.style_pieces.is_empty() {
        return item.style_pieces.iter().all(item_is_italic);
    }
    item.font_flags
        .is_some_and(|flags| flags & PDF_FONT_FLAG_ITALIC != 0)
        || item
            .font_name
            .as_deref()
            .is_some_and(|name| ITALIC_NAME_HINTS.iter().any(|hint| name.contains(hint)))
}

/// Reports whether a PDF [`liteparse::types::TextItem`] uses a monospace typeface.
///
/// Accepts a source text item. Checks `PDF_FONT_FLAG_FIXED_PITCH` and font-name hints.
/// Performs no I/O and cannot fail.
fn item_is_mono(item: &liteparse::types::TextItem) -> bool {
    item.font_flags
        .is_some_and(|flags| flags & PDF_FONT_FLAG_FIXED_PITCH != 0)
        || item
            .font_name
            .as_deref()
            .is_some_and(|name| MONO_NAME_HINTS.iter().any(|hint| name.contains(hint)))
}

/// Projects post-OCR PDF pages into both spatial `ContentUnit`s and controlled rich Markdown fragments.
///
/// Accepts extracted (and optionally OCR-merged) [`liteparse::types::Page`] values,
/// the document [`liteparse::types::OutlineTarget`] slice, canonical OCR language,
/// OCR raster edge, and `keep_headers_footers` policy. Keeps spatial plain text
/// strictly on `stages::project` while running `stages::project_for_markdown`,
/// computing `stages::document_signals` once across the admitted pages, applying
/// `stages::extract_blocks` per page, and converting every block path directly into
/// controlled [`crate::rich_projection::RichBlock`] nodes so literal source text
/// remains provably distinguishable from generated Markdown syntax (ADR-003).
/// Returns `(units, rich_companion)` preserving 1-based physical page ordinals,
/// `/PageLabels`, and `native`/`ocr`/`mixed` origins. Performs no I/O and cannot fail.
fn project_pdf_pages(
    pages: Vec<liteparse::types::Page>,
    outline: &[liteparse::types::OutlineTarget],
    ocr_language: &str,
    ocr_raster_long_edge: u32,
    keep_headers_footers: bool,
) -> (
    Vec<crate::reports::ContentUnit>,
    crate::rich_projection::RichCompanion,
) {
    let origins: std::collections::HashMap<usize, crate::reports::ContentOrigin> = pages
        .iter()
        .map(|page| {
            let native = page.text_items.iter().any(|item| item.confidence.is_none());
            let ocr = page.text_items.iter().any(|item| item.confidence.is_some());
            (
                page.page_number,
                match (native, ocr) {
                    (true, true) => crate::reports::ContentOrigin::Mixed,
                    (false, true) => crate::reports::ContentOrigin::Ocr,
                    _ => crate::reports::ContentOrigin::Native,
                },
            )
        })
        .collect();

    let spatial_pages = stages::project(pages.clone());
    let markdown_pages = stages::project_for_markdown(pages);
    let signals = stages::document_signals(&markdown_pages, keep_headers_footers);
    let block_options = stages::BlockOptions {
        outline,
        image_mode: liteparse::config::ImageMode::Off,
        keep_headers_footers,
    };

    let mut companion = crate::rich_projection::RichCompanion::new();
    for md_page in &markdown_pages {
        let blocks = stages::extract_blocks(md_page, &signals, &block_options);
        let rich_blocks = pdf_page_to_rich_blocks(md_page, blocks.as_deref());
        companion.insert_fragment(crate::rich_projection::RichUnitFragment {
            unit_index: md_page.page_number,
            blocks: rich_blocks,
            notes: Vec::new(),
            suppress_marker: false,
        });
    }

    let mut units = Vec::with_capacity(spatial_pages.len());
    for page in spatial_pages {
        let origin = origins
            .get(&page.page_number)
            .copied()
            .unwrap_or(crate::reports::ContentOrigin::Native);
        let mut unit = crate::selection::text_unit(
            page.page_number as u64,
            crate::reports::NativeUnit::PhysicalPage,
            Some(format!("page {}", page.page_number)),
            page.text,
            origin,
        );
        unit.label = page.page_label.filter(|label| !label.trim().is_empty());
        if matches!(
            origin,
            crate::reports::ContentOrigin::Ocr | crate::reports::ContentOrigin::Mixed
        ) {
            unit.provenance[0].ocr = Some(crate::reports::OcrProvenance {
                engine: "tesseract".into(),
                language: ocr_language.to_owned(),
                mean_confidence: None,
                raster_long_edge: Some(ocr_raster_long_edge),
            });
        }
        units.push(unit);
    }

    (units, companion)
}

/// Converts one projected PDF page and its optional classified blocks into controlled [`crate::rich_projection::RichBlock`] nodes.
///
/// Accepts a [`liteparse::types::ParsedPage`] and the optional slice returned by
/// `stages::extract_blocks`. Never delegates user-text paths to upstream
/// `stages::render_page_markdown`: every block variant (including projection-only
/// `None` OCR pages) is lowered directly into typed [`crate::rich_projection::RichBlock`]
/// and [`crate::rich_projection::RichInline`] nodes carrying raw source spans from
/// `page.text_items` so `crate::rich_projection` escapes literal Markdown triggers,
/// raw HTML, forged `bodymatter:v1` comments, table pipes, link destinations, and
/// fence collisions at exact source boundaries. Returns the converted block sequence.
/// Performs no I/O and cannot fail.
fn pdf_page_to_rich_blocks(
    page: &liteparse::types::ParsedPage,
    blocks: Option<&[stages::PositionedBlock]>,
) -> Vec<crate::rich_projection::RichBlock> {
    use crate::rich_projection::{RichBlock, RichInline, RichListItem, RichTable, RichTableCell};

    let Some(blocks) = blocks else {
        if page.text.trim().is_empty() {
            return Vec::new();
        }
        // Projection-only OCR or structure-free pages emit inside a controlled
        // fenced block whose fence length exceeds any retained backtick run and
        // whose `<!-- bodymatter:v1` sequences are neutralized by rich_projection.
        return vec![RichBlock::CodeBlock {
            language: Some("text".to_owned()),
            code: page.text.clone(),
        }];
    };

    let mut out: Vec<RichBlock> = Vec::with_capacity(blocks.len());
    for positioned in blocks {
        match &positioned.block {
            stages::Block::Heading { level, text } => {
                let has_link = positioned_items_have_link(page, &positioned.text_item_indices);
                let inlines = if has_link {
                    let reconstructed =
                        inlines_from_text_items(page, &positioned.text_item_indices, false);
                    if reconstructed.is_empty() {
                        vec![RichInline::Text(text.clone())]
                    } else {
                        reconstructed
                    }
                } else if !text.trim().is_empty() {
                    vec![RichInline::Text(text.clone())]
                } else {
                    Vec::new()
                };
                if !inlines.is_empty() {
                    out.push(RichBlock::Heading {
                        level: (*level).clamp(1, 6),
                        inlines,
                    });
                }
            }
            stages::Block::Paragraph { text, bold, italic } => {
                let mut inlines =
                    inlines_from_text_items(page, &positioned.text_item_indices, true);
                if inlines.is_empty() {
                    inlines = fallback_styled_inlines(text, *bold, *italic);
                }
                if !inlines.is_empty() {
                    out.push(RichBlock::Paragraph(inlines));
                }
            }
            stages::Block::ListItem {
                ordered,
                marker,
                level,
                text,
                bold,
                italic,
            } => {
                let mut inlines =
                    inlines_from_text_items(page, &positioned.text_item_indices, true);
                if !inlines.is_empty() {
                    strip_leading_list_marker(&mut inlines, marker);
                }
                if inlines.is_empty() {
                    inlines = fallback_styled_inlines(text, *bold, *italic);
                }
                if !inlines.is_empty() {
                    let start = if *ordered {
                        parse_ordered_marker_start(marker)
                    } else {
                        1
                    };
                    push_list_item(
                        &mut out,
                        *ordered,
                        start,
                        *level,
                        RichListItem {
                            checked: None,
                            blocks: vec![RichBlock::Paragraph(inlines)],
                        },
                    );
                }
            }
            stages::Block::CodeBlock { lines, lang } => {
                out.push(RichBlock::CodeBlock {
                    language: lang.clone(),
                    code: lines.join("\n"),
                });
            }
            stages::Block::GridFallback { lines } => {
                out.push(RichBlock::CodeBlock {
                    language: Some("text".to_owned()),
                    code: lines.join("\n"),
                });
            }
            stages::Block::Table { header, rows } => {
                let convert_row =
                    |row: &[stages::Cell], include_emphasis: bool| -> Vec<RichTableCell> {
                        row.iter()
                            .map(|cell| table_cell_from_liteparse(page, cell, include_emphasis))
                            .collect()
                    };
                let headers = header
                    .as_ref()
                    .map(|row| vec![convert_row(row, false)])
                    .unwrap_or_default();
                let body_rows: Vec<Vec<RichTableCell>> =
                    rows.iter().map(|row| convert_row(row, true)).collect();
                if !headers.is_empty() || !body_rows.is_empty() {
                    out.push(RichBlock::Table(RichTable {
                        headers,
                        rows: body_rows,
                    }));
                }
            }
            stages::Block::MergedTable { rows, header_rows } => {
                let converted: Vec<Vec<RichTableCell>> = rows
                    .iter()
                    .enumerate()
                    .map(|(row_idx, row)| {
                        let include_emphasis = row_idx >= *header_rows;
                        row.iter()
                            .map(|cell| {
                                let inlines = cell_inlines_from_source(
                                    page,
                                    &cell.text,
                                    cell.bbox.as_ref(),
                                    &cell.text_item_indices,
                                    include_emphasis,
                                );
                                RichTableCell {
                                    inlines,
                                    col_span: usize::from(cell.colspan.max(1)),
                                    row_span: usize::from(cell.rowspan.max(1)),
                                    is_covered: false,
                                }
                            })
                            .collect()
                    })
                    .collect();
                if !converted.is_empty() {
                    let split_at = (*header_rows).min(converted.len());
                    let mut iter = converted.into_iter();
                    let headers: Vec<Vec<RichTableCell>> = iter.by_ref().take(split_at).collect();
                    let body_rows: Vec<Vec<RichTableCell>> = iter.collect();
                    out.push(RichBlock::Table(RichTable {
                        headers,
                        rows: body_rows,
                    }));
                }
            }
            stages::Block::HorizontalRule => {
                out.push(RichBlock::ThematicBreak);
            }
            stages::Block::Figure { .. } => {}
        }
    }
    out
}

/// Reports whether any source [`liteparse::types::TextItem`] referenced by `indices` carries a hyperlink.
///
/// Accepts the parsed page and a slice of `text_items` indices. Returns `true` when
/// any referenced item or `style_pieces` entry has a non-empty `link` URI. Performs
/// no I/O and cannot fail.
fn positioned_items_have_link(page: &liteparse::types::ParsedPage, indices: &[usize]) -> bool {
    indices.iter().any(|&idx| {
        page.text_items.get(idx).is_some_and(|item| {
            if item.style_pieces.is_empty() {
                item.link.as_deref().is_some_and(|u| !u.trim().is_empty())
            } else {
                item.style_pieces
                    .iter()
                    .any(|p| p.link.as_deref().is_some_and(|u| !u.trim().is_empty()))
            }
        })
    })
}

/// Line-joining policy when reconstructing [`crate::rich_projection::RichInline`] runs across PDF lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LineJoinMode {
    /// Prose blocks: heal soft/hard hyphen wraps and join wrapped lines with spaces.
    Prose,
    /// Single-line or wrapped table cells without explicit newlines: join lines with spaces.
    TableSpace,
    /// Multi-line table cells with explicit newlines: emit [`crate::rich_projection::RichInline::LineBreak`].
    TableLineBreak,
}

/// Lightweight borrowed span view over a [`liteparse::types::TextItem`] or [`liteparse::types::WordBox`].
///
/// Carries only the span text slice, bounding coordinates, precomputed [`PdfSpanStyle`],
/// spacing flags, optional normalized link URI, and original extraction index so word-level
/// cell expansion avoids cloning parent [`liteparse::types::TextItem`] structs.
#[derive(Debug, Clone, Copy)]
struct CellSpan<'a> {
    text: &'a str,
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    style: PdfSpanStyle,
    followed_by_space: bool,
    had_ws_before: bool,
    link: Option<&'a str>,
    orig_idx: usize,
}

/// Collects deduplicated non-empty source [`CellSpan`] views in reading order.
///
/// Accepts a [`liteparse::types::ParsedPage`], a slice of `text_items` indices, and
/// `include_emphasis` (`true` for prose/list items, `false` for headings). Deduplicates
/// repeated indices, expands merged `style_pieces` when present, and records whether an
/// intervening whitespace-only piece preceded each returned span. Returns the ordered
/// [`CellSpan`] vector without cloning [`liteparse::types::TextItem`]s. Performs no I/O
/// and cannot fail.
fn collect_text_item_pieces<'a>(
    page: &'a liteparse::types::ParsedPage,
    indices: &[usize],
    include_emphasis: bool,
) -> Vec<CellSpan<'a>> {
    use std::collections::HashSet;

    if indices.is_empty() || page.text_items.is_empty() {
        return Vec::new();
    }

    let mut seen: HashSet<usize> = HashSet::with_capacity(indices.len());
    let mut pieces: Vec<CellSpan<'a>> = Vec::new();
    let mut pending_space = false;

    for &idx in indices {
        if !seen.insert(idx) {
            continue;
        }
        let Some(item) = page.text_items.get(idx) else {
            continue;
        };
        let sub_items: &[liteparse::types::TextItem] = if item.style_pieces.is_empty() {
            std::slice::from_ref(item)
        } else {
            item.style_pieces.as_slice()
        };
        for piece in sub_items {
            if piece.text.trim().is_empty() {
                if !pieces.is_empty() {
                    pending_space = true;
                }
                continue;
            }
            let orig_idx = pieces.len();
            pieces.push(CellSpan {
                text: piece.text.as_str(),
                x: piece.x,
                y: piece.y,
                width: piece.width,
                height: piece.height,
                style: PdfSpanStyle::from_item(piece, include_emphasis),
                followed_by_space: piece.followed_by_space,
                had_ws_before: pending_space,
                link: piece
                    .link
                    .as_deref()
                    .map(str::trim)
                    .filter(|url| !url.is_empty()),
                orig_idx,
            });
            pending_space = false;
        }
    }

    pieces
}

/// Builds typed [`crate::rich_projection::RichInline`] spans from collected [`CellSpan`] views.
///
/// Accepts ordered [`CellSpan`] entries (carrying precomputed [`PdfSpanStyle`] flags and
/// normalized optional link URIs) and [`LineJoinMode`]. Groups adjacent identically styled
/// and identically linked spans, preserves distinct hyperlink destinations as separate
/// [`crate::rich_projection::RichInline::Link`] nodes, and keeps unlinked text as plain or
/// styled spans. Returns the reconstructed inline sequence. Performs no I/O and cannot fail.
fn build_inlines_from_pieces(
    pieces: &[CellSpan<'_>],
    line_join: LineJoinMode,
) -> Vec<crate::rich_projection::RichInline> {
    use crate::rich_projection::RichInline;

    if pieces.is_empty() {
        return Vec::new();
    }

    let mut out: Vec<RichInline> = Vec::new();
    let mut current_style: Option<PdfSpanStyle> = None;
    let mut current_link: Option<&str> = None;
    let mut current_text = String::new();
    let mut prev_piece: Option<&CellSpan<'_>> = None;

    let flush_group =
        |out: &mut Vec<RichInline>, style: PdfSpanStyle, link: Option<&str>, text: &mut String| {
            if text.is_empty() {
                return;
            }
            let payload = std::mem::take(text);
            out.push(wrap_pdf_inline(payload, style, link.map(str::to_owned)));
        };

    for piece in pieces {
        let clean = collapse_whitespace_trimmed(piece.text);
        if clean.is_empty() {
            continue;
        }
        let style = piece.style;
        let link = piece.link.map(str::trim).filter(|url| !url.is_empty());

        let same_group = current_style == Some(style) && current_link == link;
        if let Some(prev) = prev_piece {
            let line_h = prev.height.max(piece.height).max(8.0);
            let different_line = (piece.y - prev.y).abs() > line_h * 0.5;
            if different_line {
                match line_join {
                    LineJoinMode::TableLineBreak => {
                        flush_group(
                            &mut out,
                            current_style.unwrap_or_default(),
                            current_link.take(),
                            &mut current_text,
                        );
                        out.push(RichInline::LineBreak);
                        current_style = Some(style);
                        current_link = link;
                        current_text.push_str(&clean);
                    }
                    LineJoinMode::Prose
                        if same_group && is_soft_hyphen_join(&current_text, &clean) =>
                    {
                        current_text.pop();
                        current_text.push_str(&clean);
                        prev_piece = Some(piece);
                        continue;
                    }
                    LineJoinMode::Prose
                        if same_group && is_hard_hyphen_join(&current_text, &clean) =>
                    {
                        current_text.push_str(&clean);
                        prev_piece = Some(piece);
                        continue;
                    }
                    LineJoinMode::Prose | LineJoinMode::TableSpace => {
                        if same_group {
                            current_text.push(' ');
                            current_text.push_str(&clean);
                        } else {
                            flush_group(
                                &mut out,
                                current_style.unwrap_or_default(),
                                current_link.take(),
                                &mut current_text,
                            );
                            out.push(RichInline::Text(" ".to_owned()));
                            current_style = Some(style);
                            current_link = link;
                            current_text.push_str(&clean);
                        }
                    }
                }
            } else {
                let gap = piece.x - (prev.x + prev.width.max(0.0));
                let threshold = prev.height.min(piece.height).max(1.0) * 0.125;
                let needs_space = piece.had_ws_before
                    || prev.followed_by_space
                    || prev.text.ends_with(char::is_whitespace)
                    || piece.text.starts_with(char::is_whitespace)
                    || gap > threshold;
                if same_group {
                    if needs_space && !current_text.ends_with(' ') {
                        current_text.push(' ');
                    }
                    current_text.push_str(&clean);
                } else {
                    flush_group(
                        &mut out,
                        current_style.unwrap_or_default(),
                        current_link.take(),
                        &mut current_text,
                    );
                    if needs_space {
                        out.push(RichInline::Text(" ".to_owned()));
                    }
                    current_style = Some(style);
                    current_link = link;
                    current_text.push_str(&clean);
                }
            }
        } else {
            current_style = Some(style);
            current_link = link;
            current_text.push_str(&clean);
        }
        prev_piece = Some(piece);
    }

    if let Some(style) = current_style {
        flush_group(&mut out, style, current_link.take(), &mut current_text);
    }
    out
}

/// Reconstructs typed [`crate::rich_projection::RichInline`] spans directly from raw source [`liteparse::types::TextItem`]s.
///
/// Accepts a [`liteparse::types::ParsedPage`], the block's `text_item_indices`, and
/// `include_emphasis` (`true` for prose/list items, `false` for headings). Expands
/// merged `style_pieces`, deduplicates repeated item indices while keeping reading
/// order, heals soft-hyphen line wraps, groups adjacent identically styled spans,
/// and preserves genuine PDF hyperlinks as typed [`crate::rich_projection::RichInline::Link`]
/// nodes without reading any upstream-generated Markdown delimiters. Performs no I/O
/// and cannot fail.
fn inlines_from_text_items(
    page: &liteparse::types::ParsedPage,
    indices: &[usize],
    include_emphasis: bool,
) -> Vec<crate::rich_projection::RichInline> {
    let pieces = collect_text_item_pieces(page, indices, include_emphasis);
    build_inlines_from_pieces(&pieces, LineJoinMode::Prose)
}

/// Wraps one raw text payload with its typed [`PdfSpanStyle`] and optional hyperlink target.
///
/// Accepts raw source text, [`PdfSpanStyle`], and optional link URI. Returns a
/// typed [`crate::rich_projection::RichInline`] node whose literal source text will
/// be escaped by `crate::rich_projection` at render time. Performs no I/O and cannot fail.
fn wrap_pdf_inline(
    text: String,
    style: PdfSpanStyle,
    link: Option<String>,
) -> crate::rich_projection::RichInline {
    use crate::rich_projection::RichInline;

    let mut node = if style.math {
        let stripped = text
            .strip_prefix('$')
            .and_then(|rest| rest.strip_suffix('$'))
            .filter(|inner| !inner.is_empty())
            .unwrap_or(text.as_str());
        RichInline::Math(stripped.to_owned())
    } else if style.mono {
        RichInline::Code(text)
    } else {
        let mut inner = RichInline::Text(text);
        if style.italic {
            inner = RichInline::Italic(vec![inner]);
        }
        if style.bold {
            inner = RichInline::Bold(vec![inner]);
        }
        inner
    };

    if style.strike {
        node = RichInline::Strikethrough(vec![node]);
    }
    if let Some(url) = link {
        node = RichInline::Link {
            text: vec![node],
            url,
            title: None,
        };
    }
    node
}

/// Collapses internal whitespace runs to single ASCII spaces and trims outer whitespace.
///
/// Accepts raw source text. Returns whitespace-normalized text. Performs no I/O and cannot fail.
fn collapse_whitespace_trimmed(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = false;
    for ch in raw.chars() {
        if ch.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
            }
            prev_space = true;
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Reports whether `prev` and `next` form a soft-hyphenated word wrap (`<letter>-` + lowercase).
///
/// Accepts the accumulated text ending the previous line and the trimmed start of the
/// next line. Returns `true` when the trailing hyphen should be dropped before joining.
/// Performs no I/O and cannot fail.
fn is_soft_hyphen_join(prev: &str, next: &str) -> bool {
    prev.ends_with('-')
        && prev.chars().rev().nth(1).is_some_and(char::is_alphabetic)
        && next.chars().next().is_some_and(char::is_lowercase)
}

/// Reports whether `prev` and `next` form a hard-hyphenated token wrap (`<alnum>-` + continuation).
///
/// Accepts the accumulated text ending the previous line and the trimmed start of the
/// next line. Returns `true` when the hyphen stays and no space should be inserted.
/// Performs no I/O and cannot fail.
fn is_hard_hyphen_join(prev: &str, next: &str) -> bool {
    prev.ends_with('-')
        && prev.chars().rev().nth(1).is_some_and(char::is_alphanumeric)
        && next.chars().next().is_some_and(char::is_alphanumeric)
}

/// Builds typed fallback [`crate::rich_projection::RichInline`] spans when a block carries no source item indices.
///
/// Accepts upstream block text (which may have been passed through LiteParse's narrow
/// `escape_inline` for `\\`, `\*`, `\_`) and block-level `bold`/`italic` flags.
/// Reverses only those narrow escapes so `crate::rich_projection` escapes cleanly
/// without double-escaping. Performs no I/O and cannot fail.
fn fallback_styled_inlines(
    text: &str,
    bold: bool,
    italic: bool,
) -> Vec<crate::rich_projection::RichInline> {
    let unescaped = unescape_upstream_inline(text);
    if unescaped.trim().is_empty() {
        return Vec::new();
    }
    vec![wrap_pdf_inline(
        unescaped,
        PdfSpanStyle {
            bold,
            italic,
            ..PdfSpanStyle::default()
        },
        None,
    )]
}

/// Reverses LiteParse's narrow `escape_inline` escapes (`\\`, `\*`, `\_`) into raw literal characters.
///
/// Accepts text produced by LiteParse's `escape_inline`. Returns raw source text so
/// `crate::rich_projection` can apply full source-boundary escaping cleanly once.
/// Performs no I/O and cannot fail.
fn unescape_upstream_inline(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\'
            && let Some(&next) = chars.peek()
            && matches!(next, '\\' | '*' | '_')
        {
            out.push(next);
            let _ = chars.next();
            continue;
        }
        out.push(ch);
    }
    out
}

/// Converts one LiteParse [`stages::Cell`] into a [`crate::rich_projection::RichTableCell`].
///
/// Accepts the parsed page, a table cell, and `include_emphasis` (`false` for header
/// cells so bold headers do not emit redundant `**` wrappers, `true` for body cells).
/// Reconstructs per-span linked and unlinked inlines when any referenced source item
/// or overlapping page link annotation carries a hyperlink while keeping literal text
/// and cell-level escaping via `crate::rich_projection`. Performs no I/O and cannot fail.
fn table_cell_from_liteparse(
    page: &liteparse::types::ParsedPage,
    cell: &stages::Cell,
    include_emphasis: bool,
) -> crate::rich_projection::RichTableCell {
    let inlines = cell_inlines_from_source(
        page,
        &cell.text,
        cell.bbox.as_ref(),
        &cell.text_item_indices,
        include_emphasis,
    );
    crate::rich_projection::RichTableCell::from_inlines(inlines)
}

/// One page-level PDF link annotation target rectangle in viewport coordinates.
struct PdfLinkTarget<'a> {
    rect: &'a liteparse::types::Rect,
    uri: &'a str,
    from_quadpoints: bool,
}

/// Collects all non-empty hyperlink annotation targets from a [`liteparse::types::ParsedPage`].
///
/// Accepts a parsed page. Extracts `"link"` annotations carrying a trimmed non-empty
/// `uri`, preferring per-line `quadpoint_rects` when present and falling back to `rect`.
/// Returns a vector of [`PdfLinkTarget`] entries. Performs no I/O and cannot fail.
fn page_link_targets(page: &liteparse::types::ParsedPage) -> Vec<PdfLinkTarget<'_>> {
    let Some(annotations) = page.annotations.as_deref() else {
        return Vec::new();
    };
    let mut targets = Vec::new();
    for annot in annotations {
        if annot.subtype != "link" {
            continue;
        }
        let Some(uri) = annot
            .uri
            .as_deref()
            .map(str::trim)
            .filter(|uri| !uri.is_empty())
        else {
            continue;
        };
        if !annot.quadpoint_rects.is_empty() {
            for rect in &annot.quadpoint_rects {
                targets.push(PdfLinkTarget {
                    rect,
                    uri,
                    from_quadpoints: true,
                });
            }
        } else if let Some(rect) = annot.rect.as_ref() {
            targets.push(PdfLinkTarget {
                rect,
                uri,
                from_quadpoints: false,
            });
        }
    }
    targets
}

/// Resolves the hyperlink URI covering a span box in viewport coordinates.
///
/// Accepts the span's `(x, y, width, height)` in viewport coordinates and the page's
/// [`PdfLinkTarget`] slice. Returns the first target URI whose rectangle contains the
/// span's center point, ignoring unsegmented multi-line union rectangles taller than
/// `1.8 * height` (mirroring upstream `assign_links`). Performs no I/O and cannot fail.
fn link_for_box<'a>(
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    targets: &[PdfLinkTarget<'a>],
) -> Option<&'a str> {
    const MULTILINE_DROP_FACTOR: f32 = 1.8;
    let cx = x + width / 2.0;
    let cy = y + height / 2.0;
    for target in targets {
        let r = target.rect;
        if !target.from_quadpoints && height > 0.0 && r.height > MULTILINE_DROP_FACTOR * height {
            continue;
        }
        if cx >= r.x && cx <= r.x + r.width && cy >= r.y && cy <= r.y + r.height {
            return Some(target.uri);
        }
    }
    None
}

/// Reports whether a span's center lies inside `bbox` within a small rounding tolerance.
///
/// Accepts a candidate span's `(x, y, width, height)` and the target cell's viewport
/// `bbox`. Returns `true` when the span center falls inside `bbox` expanded by `1.5pt`
/// to account for rounded table-cell boxes. Performs no I/O and cannot fail.
fn box_center_in_cell(
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    bbox: &liteparse::types::Rect,
) -> bool {
    const TOLERANCE_PT: f32 = 1.5;
    let cx = x + width / 2.0;
    let cy = y + height / 2.0;
    cx >= bbox.x - TOLERANCE_PT
        && cx <= bbox.x + bbox.width + TOLERANCE_PT
        && cy >= bbox.y - TOLERANCE_PT
        && cy <= bbox.y + bbox.height + TOLERANCE_PT
}

/// Expands one [`liteparse::types::TextItem`] into borrowed word- or piece-level [`CellSpan`] views with resolved link URIs.
///
/// Accepts a source item, whether a whitespace-only item preceded it, an optional cell
/// bounding box filter, page [`PdfLinkTarget`] entries, and `include_emphasis`. When
/// `targets` is non-empty and the item carries `words`, emits lightweight borrowed
/// [`CellSpan`] views per word without cloning the parent [`liteparse::types::TextItem`]
/// so links covering only part of a merged PDFium run (or multiple links within one run)
/// preserve exact per-word URLs. Appends resulting [`CellSpan`] entries into `out` with
/// monotonically increasing `orig_idx`. Performs no I/O and cannot fail.
fn push_expanded_cell_item<'a>(
    item: &'a liteparse::types::TextItem,
    had_ws_before: bool,
    bbox_filter: Option<&liteparse::types::Rect>,
    targets: &[PdfLinkTarget<'a>],
    include_emphasis: bool,
    out: &mut Vec<CellSpan<'a>>,
) {
    let sub_items: &[liteparse::types::TextItem] = if item.style_pieces.is_empty() {
        std::slice::from_ref(item)
    } else {
        item.style_pieces.as_slice()
    };
    let mut pending_ws = had_ws_before;
    for piece in sub_items {
        if piece.text.trim().is_empty() {
            if !out.is_empty() {
                pending_ws = true;
            }
            continue;
        }
        let style = PdfSpanStyle::from_item(piece, include_emphasis);
        let piece_link = piece
            .link
            .as_deref()
            .map(str::trim)
            .filter(|url| !url.is_empty());
        if !targets.is_empty() && !piece.words.is_empty() {
            for word in &piece.words {
                if word.text.trim().is_empty() {
                    if !out.is_empty() {
                        pending_ws = true;
                    }
                    continue;
                }
                if let Some(bbox) = bbox_filter
                    && !box_center_in_cell(word.x, word.y, word.width, word.height, bbox)
                {
                    continue;
                }
                let link =
                    link_for_box(word.x, word.y, word.width, word.height, targets).or(piece_link);
                let orig_idx = out.len();
                out.push(CellSpan {
                    text: word.text.as_str(),
                    x: word.x,
                    y: word.y,
                    width: word.width,
                    height: word.height,
                    style,
                    followed_by_space: piece.followed_by_space,
                    had_ws_before: pending_ws,
                    link,
                    orig_idx,
                });
                pending_ws = false;
            }
        } else {
            if let Some(bbox) = bbox_filter
                && !box_center_in_cell(piece.x, piece.y, piece.width, piece.height, bbox)
            {
                continue;
            }
            let link = piece_link
                .or_else(|| link_for_box(piece.x, piece.y, piece.width, piece.height, targets));
            let orig_idx = out.len();
            out.push(CellSpan {
                text: piece.text.as_str(),
                x: piece.x,
                y: piece.y,
                width: piece.width,
                height: piece.height,
                style,
                followed_by_space: piece.followed_by_space,
                had_ws_before: pending_ws,
                link,
                orig_idx,
            });
            pending_ws = false;
        }
    }
}

/// Sorts table-cell [`CellSpan`] entries into deterministic reading order using strict total-order comparators.
///
/// Accepts a mutable slice of [`CellSpan`]s. First orders all spans by the exact total order
/// `(y.total_cmp, x.total_cmp, orig_idx)`, groups consecutive spans into visual lines where
/// a new line starts whenever `span.y - line_anchor_y > line_tol` (or either `y` coordinate
/// is non-finite), and then sorts each visual line strictly by `(x.total_cmp, orig_idx)`.
/// Every `slice::sort_by` comparator is a mathematical strict weak order, eliminating
/// transitivity violations and panic risk on arbitrary `f32`/NaN coordinates. Performs no I/O
/// and cannot fail.
fn sort_cell_spans(spans: &mut [CellSpan<'_>]) {
    if spans.len() <= 1 {
        return;
    }
    spans.sort_by(|a, b| {
        a.y.total_cmp(&b.y)
            .then_with(|| a.x.total_cmp(&b.x))
            .then_with(|| a.orig_idx.cmp(&b.orig_idx))
    });

    let mut line_start = 0;
    while line_start < spans.len() {
        let line_anchor_y = spans[line_start].y;
        let mut line_max_height = if spans[line_start].height.is_finite() {
            spans[line_start].height.max(8.0)
        } else {
            8.0
        };
        let mut line_end = line_start + 1;
        if line_anchor_y.is_finite() {
            while line_end < spans.len() {
                let candidate = &spans[line_end];
                if !candidate.y.is_finite() {
                    break;
                }
                let candidate_height = if candidate.height.is_finite() {
                    candidate.height.max(8.0)
                } else {
                    8.0
                };
                let line_tol = line_max_height.max(candidate_height) * 0.5;
                if candidate.y - line_anchor_y > line_tol {
                    break;
                }
                line_max_height = line_max_height.max(candidate_height);
                line_end += 1;
            }
        }
        spans[line_start..line_end].sort_by(|a, b| {
            a.x.total_cmp(&b.x)
                .then_with(|| a.orig_idx.cmp(&b.orig_idx))
        });
        line_start = line_end;
    }
}

/// Collects borrowed reading-order [`CellSpan`] views for one table cell with resolved per-span hyperlinks.
///
/// Accepts the parsed page, optional cell `bbox`, `item_indices`, page link `targets`, and
/// `include_emphasis`. Prefers `item_indices` when populated; when `item_indices` is empty
/// and `bbox` is present, selects word/piece spans whose centers fall within `bbox` and
/// sorts them top-to-bottom, left-to-right via [`sort_cell_spans`]. Returns borrowed
/// [`CellSpan`] entries without cloning [`liteparse::types::TextItem`]s. Performs no I/O
/// and cannot fail.
fn collect_cell_pieces<'a>(
    page: &'a liteparse::types::ParsedPage,
    cell_bbox: Option<&liteparse::types::Rect>,
    item_indices: &[usize],
    targets: &[PdfLinkTarget<'a>],
    include_emphasis: bool,
) -> Vec<CellSpan<'a>> {
    use std::collections::HashSet;

    let mut spans: Vec<CellSpan<'a>> = Vec::new();
    if !item_indices.is_empty() {
        let mut seen: HashSet<usize> = HashSet::with_capacity(item_indices.len());
        let mut pending_ws = false;
        for &idx in item_indices {
            if !seen.insert(idx) {
                continue;
            }
            let Some(item) = page.text_items.get(idx) else {
                continue;
            };
            if item.text.trim().is_empty() && item.style_pieces.is_empty() {
                if !spans.is_empty() {
                    pending_ws = true;
                }
                continue;
            }
            push_expanded_cell_item(
                item,
                pending_ws,
                None,
                targets,
                include_emphasis,
                &mut spans,
            );
            pending_ws = false;
        }
        return spans;
    }

    let Some(bbox) = cell_bbox else {
        return spans;
    };
    for item in &page.text_items {
        push_expanded_cell_item(
            item,
            false,
            Some(bbox),
            targets,
            include_emphasis,
            &mut spans,
        );
    }
    sort_cell_spans(&mut spans);
    spans
}

/// Reports whether the non-whitespace characters across `pieces` match `raw_text` identically.
///
/// Accepts collected [`CellSpan`]s and the table cell's raw text. Returns `true` when
/// every non-whitespace Unicode scalar matches in exact order, permitting minor
/// inter-span spacing differences while rejecting straddling items shared with adjacent
/// columns. Performs no I/O and cannot fail.
fn pieces_match_raw_text(pieces: &[CellSpan<'_>], raw_text: &str) -> bool {
    let mut piece_chars = pieces
        .iter()
        .flat_map(|piece| piece.text.chars().filter(|ch| !ch.is_whitespace()));
    let mut raw_chars = raw_text.chars().filter(|ch| !ch.is_whitespace());
    loop {
        match (piece_chars.next(), raw_chars.next()) {
            (Some(a), Some(b)) if a == b => continue,
            (None, None) => return true,
            _ => return false,
        }
    }
}

/// Finds the first contiguous sub-slice of `pieces` whose non-whitespace characters match `raw_text`.
///
/// Accepts collected [`CellSpan`]s and the cell's raw text. Used when a merged
/// [`liteparse::types::TextItem`] straddled adjacent columns and was split by the
/// table classifier so only the sub-slice belonging to this cell is projected.
/// Returns `Some(sub_slice)` on an exact non-whitespace match, else `None`.
/// Performs no I/O and cannot fail.
fn find_matching_piece_slice<'a, 'b>(
    pieces: &'b [CellSpan<'a>],
    raw_text: &str,
) -> Option<&'b [CellSpan<'a>]> {
    let target: Vec<char> = raw_text.chars().filter(|ch| !ch.is_whitespace()).collect();
    if target.is_empty() {
        return None;
    }
    for start in 0..pieces.len() {
        let mut matched = 0usize;
        for (offset, piece) in pieces[start..].iter().enumerate() {
            let mut ok = true;
            for ch in piece.text.chars().filter(|ch| !ch.is_whitespace()) {
                if target.get(matched) == Some(&ch) {
                    matched += 1;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
            if matched == target.len() {
                return Some(&pieces[start..=start + offset]);
            }
        }
    }
    None
}

/// Returns the single shared non-empty hyperlink URI when every span in `pieces` carries it.
///
/// Accepts collected [`CellSpan`]s. Returns `Some(url)` when `pieces` is non-empty and
/// every span has the exact same trimmed non-empty `link`, else `None`. Performs no I/O
/// and cannot fail.
fn shared_piece_link<'a>(pieces: &[CellSpan<'a>]) -> Option<&'a str> {
    let mut shared: Option<&'a str> = None;
    for piece in pieces {
        let url = piece.link.map(str::trim).filter(|url| !url.is_empty())?;
        match shared {
            None => shared = Some(url),
            Some(existing) if existing == url => {}
            Some(_) => return None,
        }
    }
    shared
}

/// Builds typed cell inlines from raw cell text, optional cell `bbox`, and source `text_item_indices`.
///
/// Accepts the parsed page, raw cell text, optional cell bounding box, source item
/// indices, and `include_emphasis`. When any referenced source item, expanded
/// `style_pieces` entry, or word box overlapping a page `/Link` annotation carries a
/// hyperlink, reconstructs per-span [`crate::rich_projection::RichInline`] runs so
/// mixed unlinked/linked prose and multiple distinct link destinations survive inside
/// the same cell while verifying piece text matches `raw_text` (or a contiguous split
/// sub-slice) so straddling column items never duplicate neighboring column text.
/// Falls back to a single shared link when all pieces share one URL, or to literal
/// [`crate::rich_projection::RichInline::Text`] when unlinked or unaligned. Performs
/// no I/O and cannot fail.
fn cell_inlines_from_source(
    page: &liteparse::types::ParsedPage,
    raw_text: &str,
    cell_bbox: Option<&liteparse::types::Rect>,
    item_indices: &[usize],
    include_emphasis: bool,
) -> Vec<crate::rich_projection::RichInline> {
    use crate::rich_projection::RichInline;

    if raw_text.is_empty() {
        return Vec::new();
    }
    let targets = page_link_targets(page);
    let has_item_links = positioned_items_have_link(page, item_indices);
    if !has_item_links && targets.is_empty() {
        return vec![RichInline::Text(raw_text.to_owned())];
    }
    let pieces = collect_cell_pieces(page, cell_bbox, item_indices, &targets, include_emphasis);
    if pieces.is_empty() {
        return vec![RichInline::Text(raw_text.to_owned())];
    }
    let any_piece_linked = pieces
        .iter()
        .any(|piece| piece.link.is_some_and(|u| !u.trim().is_empty()));
    if !any_piece_linked {
        return vec![RichInline::Text(raw_text.to_owned())];
    }
    let line_join = if raw_text.contains('\n') {
        LineJoinMode::TableLineBreak
    } else {
        LineJoinMode::TableSpace
    };
    if pieces_match_raw_text(&pieces, raw_text) {
        let reconstructed = build_inlines_from_pieces(&pieces, line_join);
        if !reconstructed.is_empty() {
            return reconstructed;
        }
    } else if let Some(sub_slice) = find_matching_piece_slice(&pieces, raw_text) {
        let matched = build_inlines_from_pieces(sub_slice, line_join);
        if !matched.is_empty() {
            return matched;
        }
    }
    if let Some(url) = shared_piece_link(&pieces) {
        return vec![RichInline::Link {
            text: vec![RichInline::Text(raw_text.to_owned())],
            url: url.to_owned(),
            title: None,
        }];
    }
    vec![RichInline::Text(raw_text.to_owned())]
}

/// Removes a leading list `marker` and following whitespace from reconstructed list-item inlines.
///
/// Accepts mutable `inlines` reconstructed from source [`liteparse::types::TextItem`]s
/// and the classifier's detected `marker` string (for example `"•"`, `"-"`, `"1."`).
/// Mutates `inlines` in place when the marker prefix matches; leaves `inlines`
/// unchanged if the marker does not appear at the start so source text is never lost.
/// Performs no I/O and cannot fail.
fn strip_leading_list_marker(inlines: &mut Vec<crate::rich_projection::RichInline>, marker: &str) {
    if marker.is_empty() || inlines.is_empty() {
        return;
    }
    let snapshot = inlines.clone();
    if strip_marker_prefix_recursive(inlines, marker) {
        trim_leading_inline_whitespace(inlines);
    } else {
        *inlines = snapshot;
    }
}

/// Recursively strips an exact leading `marker` prefix from the front of `inlines`.
///
/// Accepts mutable inline spans and remaining marker prefix. Returns `true` when
/// the entire `marker` was matched and stripped cleanly, else `false`. Cannot fail.
fn strip_marker_prefix_recursive(
    inlines: &mut Vec<crate::rich_projection::RichInline>,
    marker: &str,
) -> bool {
    use crate::rich_projection::RichInline;

    let mut remaining = marker;
    while !remaining.is_empty() {
        let Some(first) = inlines.first_mut() else {
            return false;
        };
        match first {
            RichInline::Text(text) => {
                let trimmed = text.trim_start();
                if let Some(after) = trimmed.strip_prefix(remaining) {
                    *text = after.to_owned();
                    if text.is_empty() {
                        inlines.remove(0);
                    }
                    return true;
                } else if !trimmed.is_empty() && remaining.starts_with(trimmed) {
                    remaining = &remaining[trimmed.len()..];
                    inlines.remove(0);
                } else if trimmed.is_empty() {
                    inlines.remove(0);
                } else {
                    return false;
                }
            }
            RichInline::Bold(children)
            | RichInline::Italic(children)
            | RichInline::Strikethrough(children) => {
                let matched = strip_marker_prefix_recursive(children, remaining);
                if children.is_empty() {
                    inlines.remove(0);
                }
                return matched;
            }
            _ => return false,
        }
    }
    true
}

/// Trims leading whitespace from the first inline text span after list-marker removal.
///
/// Accepts mutable inline spans. Drops any leading empty or whitespace-only text
/// spans so the list item starts cleanly on its body content. Cannot fail.
fn trim_leading_inline_whitespace(inlines: &mut Vec<crate::rich_projection::RichInline>) {
    use crate::rich_projection::RichInline;

    while let Some(first) = inlines.first_mut() {
        match first {
            RichInline::Text(text) => {
                let trimmed = text.trim_start();
                if trimmed.is_empty() {
                    inlines.remove(0);
                } else {
                    if trimmed.len() != text.len() {
                        *text = trimmed.to_owned();
                    }
                    break;
                }
            }
            RichInline::Bold(children)
            | RichInline::Italic(children)
            | RichInline::Strikethrough(children) => {
                trim_leading_inline_whitespace(children);
                if children.is_empty() {
                    inlines.remove(0);
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
}

/// Parses a starting positive integer from an ordered list marker such as `"1."` or `"138)"`.
///
/// Accepts a marker string. Returns the parsed positive start index, defaulting to `1`
/// for non-decimal markers (such as `"a."` or `"iv)"`) or zero. Cannot fail.
fn parse_ordered_marker_start(marker: &str) -> usize {
    let digits: String = marker
        .trim()
        .chars()
        .take_while(|ch| ch.is_ascii_digit())
        .collect();
    digits.parse::<usize>().ok().filter(|&n| n > 0).unwrap_or(1)
}

/// Appends one [`crate::rich_projection::RichListItem`] into `blocks` at nesting `level`.
///
/// Accepts the target block list, `ordered` flag, starting ordinal `start`, nesting
/// `level`, and the item to insert. Groups contiguous same-type items into one
/// [`crate::rich_projection::RichBlock::List`] and nests indented items under the
/// preceding item's `blocks`. Performs no I/O and cannot fail.
fn push_list_item(
    blocks: &mut Vec<crate::rich_projection::RichBlock>,
    ordered: bool,
    start: usize,
    level: u8,
    item: crate::rich_projection::RichListItem,
) {
    use crate::rich_projection::RichBlock;

    if level == 0 {
        if let Some(RichBlock::List {
            ordered: prev_ordered,
            items,
            ..
        }) = blocks.last_mut()
            && *prev_ordered == ordered
        {
            items.push(item);
            return;
        }
        blocks.push(RichBlock::List {
            ordered,
            start: start.max(1),
            items: vec![item],
        });
        return;
    }

    if let Some(RichBlock::List { items, .. }) = blocks.last_mut()
        && let Some(parent) = items.last_mut()
    {
        push_list_item(&mut parent.blocks, ordered, start, level - 1, item);
        return;
    }

    blocks.push(RichBlock::List {
        ordered,
        start: start.max(1),
        items: vec![item],
    });
}

/// Inspects PDF bytes using `complexity` for per-page OCR and geometry signals.
/// Accepts the same inputs as [`inner`] plus a callback receiving an open
/// PDFium document and extracted page. Returns `Ok(())` after report assembly
/// or a document-open/setup error; page callback failures become partial-output
/// diagnostics. Tests inject a page-local failure without changing public options.
fn inner_with_complexity<F>(
    bytes: Vec<u8>,
    report: &mut InspectReport,
    options: &InspectOptions,
    ocr: &mut crate::images::OcrSession,
    complexity: F,
) -> xml::Result<()>
where
    F: Fn(
        &stages::Document<'_>,
        &liteparse::types::Page,
    ) -> xml::Result<stages::PageComplexityStats>,
{
    if options.native_selection.is_some() {
        return extract_v2(bytes, report, options, ocr);
    }
    // Byte input prevents extension-driven conversion or subprocesses upstream.
    let input = PdfInput::Bytes(bytes);
    let scan_limit = options.max_pages.unwrap_or(MAX_PAGES).min(MAX_PAGES);
    let locked = {
        let library = stages::Library::init();
        let document = stages::open(&library, &input, None, &[])?;
        let count = document.page_count().max(0) as usize;
        report.counts.pages = Some(count);
        // LITX-AUD-014: the native default-path preflight keeps the 64-page
        // window of the upstream probe it replaces.
        if !options.identify && options.max_units > MAX_PREFLIGHT && count > MAX_PREFLIGHT {
            report.error("pdf_preflight", "PDF preflight capped at 64 pages");
        }
        for (tag, key) in [
            ("Title", "title"),
            ("Author", "author"),
            ("Creator", "creator"),
            ("Producer", "producer"),
            ("Subject", "subject"),
            ("Keywords", "keywords"),
        ] {
            if let Some(value) = document.meta_text(tag).filter(|v| !v.is_empty()) {
                report.claims.push(Claim {
                    key: key.into(),
                    value,
                    source: "container_metadata",
                });
            }
        }
        report.pdf = Some(PdfAnalysis {
            digital_signal: "not_sampled",
            identification_pages: vec![],
            preview_complete: true,
            basis: "upstream",
            metadata: stages::document_metadata(&input, &document),
            geometry: vec![],
            complexity: vec![],
            text_complete: count <= scan_limit,
        });
        // LITX-AUD-010(b): the native hard cap is reported during previews
        // and full extraction alike.
        if count > MAX_PAGES {
            report.error(
                "pdf_text",
                "PDF page scan cap exceeded; character counts are partial",
            );
        }
        let mut text_bytes = 0usize;
        let mut text_cap_exhausted = false;
        let mut extract_failed = false;
        let mut markdown_pages = Vec::new();
        // Native text per page, kept for the unlocked phase where OCR may
        // replace it before anything is appended to the report.
        let mut page_texts: Vec<(usize, String)> = Vec::new();
        // Rasters buffered while the PDFium lock is held; the OCR probes
        // themselves run after the lock is released (LITX-AUD-014). Retained
        // capacity is bounded by a shared aggregate budget; once exhausted,
        // no further rasters are rendered at all.
        let mut ocr_jobs: Vec<(usize, Vec<u8>)> = Vec::new();
        let mut staging_budget = MAX_OCR_STAGING_BYTES;
        let mut staging_exhausted = false;
        for number in 1..=count.min(scan_limit) {
            let extracted = stages::extract(
                &document,
                &stages::ExtractRequest {
                    target_pages: Some(&[number as u32]),
                    max_pages: 1,
                    ..Default::default()
                },
            );
            let pages = match extracted {
                Ok(extracted) => extracted.pages,
                Err(error) => {
                    report.pdf.as_mut().unwrap().text_complete = false;
                    report.pdf.as_mut().unwrap().preview_complete = false;
                    extract_failed = true;
                    report.error("pdf_text", format!("page {number}: {error}"));
                    continue;
                }
            };
            // LITX-AUD-014: the default (!identify, max_units > 0) preflight
            // computes complexity from the document this inspection already
            // parsed — no second parse, no conversion fallback.
            let preflight_window = !options.identify
                && options.max_units > 0
                && number <= options.max_units.min(MAX_PREFLIGHT);
            let stats = if options.identify || preflight_window {
                match pages
                    .first()
                    .map(|page| complexity(&document, page))
                    .transpose()
                {
                    Ok(stats) => stats,
                    Err(error) => {
                        let pdf = report.pdf.as_mut().unwrap();
                        pdf.text_complete = false;
                        pdf.preview_complete = false;
                        extract_failed = true;
                        report.error("pdf_text", format!("page {number}: {error}"));
                        None
                    }
                }
            } else {
                None
            };
            // Markdown projection has the same plain text as grid projection.
            // Project once, then charge each page before cloning or retaining it.
            let projected_pages = stages::project_for_markdown(pages);
            let mut stop = false;
            for page in projected_pages {
                report.pdf.as_mut().unwrap().geometry.push(PdfGeometry {
                    page_number: number,
                    width_points: page.page_width,
                    height_points: page.page_height,
                });
                text_bytes = text_bytes.saturating_add(page.text.len());
                if text_bytes > MAX_TEXT_BYTES {
                    report.pdf.as_mut().unwrap().text_complete = false;
                    report.error(
                        "pdf_text",
                        "PDF cumulative text cap exceeded; character counts are partial",
                    );
                    text_cap_exhausted = true;
                    stop = true;
                    break;
                }
                let text = page.text.clone();
                if let Some(stats) = stats.as_ref() {
                    let native_chars = text.chars().filter(|c| !c.is_whitespace()).count();
                    let text_layer = match (native_chars > 0, stats.full_page_image) {
                        (true, false) => "digital",
                        (true, true) => "scan_with_text_layer",
                        (false, true) => "scanned",
                        (false, false) => "no_text_layer",
                    };
                    let mut ocr_status = "not_needed";
                    if options.identify {
                        if stats.needs_ocr && staging_exhausted {
                            // The shared staging budget is spent: do not render
                            // further rasters that would only be rejected.
                            ocr_status = "failed";
                        } else if stats.needs_ocr {
                            let raster = (|| -> xml::Result<Vec<u8>> {
                                let source_page = document.page((number - 1) as i32)?;
                                let edge = source_page.width().max(source_page.height())
                                    * source_page.user_unit();
                                if !edge.is_finite() || edge <= 0.0 {
                                    return Err("invalid PDF OCR geometry".into());
                                }
                                let rendered = stages::screenshots(
                                    &document,
                                    Some(&[number as u32]),
                                    &stages::ScreenshotOptions {
                                        dpi: (72.0 * 2048.0 / edge).min(150.0),
                                        detect_rects: false,
                                        render_form_fields: false,
                                        continue_on_page_error: false,
                                    },
                                )?;
                                Ok(rendered
                                    .into_iter()
                                    .next()
                                    .ok_or("missing OCR raster")?
                                    .image_bytes)
                            })();
                            match raster {
                                Ok(png) => match charge_ocr_staging(&mut staging_budget, &png) {
                                    Ok(()) => {
                                        ocr_status = "pending";
                                        ocr_jobs.push((number, png));
                                    }
                                    Err(message) => {
                                        staging_exhausted = true;
                                        ocr_status = "failed";
                                        let pdf = report.pdf.as_mut().unwrap();
                                        pdf.preview_complete = false;
                                        // Resource-limit rejection leaves the
                                        // extraction incomplete; the rejected
                                        // raster is dropped here.
                                        pdf.text_complete = false;
                                        report
                                            .error("pdf_ocr", format!("page {number}: {message}"));
                                    }
                                },
                                Err(error) => {
                                    ocr_status = "failed";
                                    let pdf = report.pdf.as_mut().unwrap();
                                    pdf.preview_complete = false;
                                    // LITX-AUD-010: a failed OCR attempt leaves the
                                    // extraction incomplete.
                                    pdf.text_complete = false;
                                    report.error("pdf_ocr", format!("page {number}: {error}"));
                                }
                            }
                        }
                        report
                            .pdf
                            .as_mut()
                            .unwrap()
                            .identification_pages
                            .push(PdfPageSignal {
                                page_number: number,
                                text_layer,
                                native_chars,
                                needs_ocr: stats.needs_ocr,
                                ocr_status,
                            });
                    }
                    report.preflight.push(Preflight {
                        page_number: number,
                        unit_kind: "page",
                        needs_ocr: stats.needs_ocr,
                        reasons: stats.reasons.iter().map(|r| r.as_str().into()).collect(),
                        confidence: "deterministic",
                        coverage_available: true,
                    });
                    report.pdf.as_mut().unwrap().complexity.push(stats.clone());
                }
                page_texts.push((number, text));
                markdown_pages.push(page);
            }
            if stop || text_bytes > MAX_TEXT_BYTES {
                break;
            }
        }
        let thumbnail_png = if options.thumbnail.is_some() && count > 0 {
            Some((|| -> xml::Result<Vec<u8>> {
                if !(1..=4096).contains(&options.thumbnail_max_edge) {
                    return Err("thumbnail edge must be between 1 and 4096".into());
                }
                let page = document.page(0)?;
                let long_edge = page.width().max(page.height()) * page.user_unit();
                if !long_edge.is_finite() || long_edge <= 0.0 {
                    return Err("invalid PDF page geometry for thumbnail".into());
                }
                let dpi = 72.0 * (options.thumbnail_max_edge as f32 / long_edge).min(1.0);
                let rendered = stages::screenshots(
                    &document,
                    Some(&[1]),
                    &stages::ScreenshotOptions {
                        dpi,
                        detect_rects: false,
                        render_form_fields: false,
                        continue_on_page_error: false,
                    },
                )?;
                Ok(rendered
                    .into_iter()
                    .next()
                    .ok_or("missing thumbnail raster")?
                    .image_bytes)
            })())
        } else {
            None
        };
        // Release the PDFium lock before OCR probes and thumbnail disk writes
        // (LITX-AUD-014); the whole inspection shares this single parse.
        (
            page_texts,
            ocr_jobs,
            markdown_pages,
            text_bytes,
            text_cap_exhausted,
            extract_failed,
            thumbnail_png,
        )
    };
    // Unlocked phase: OCR probes, text assembly, and thumbnail disk writes run
    // without holding the process-global PDFium lock.
    let (
        mut page_texts,
        ocr_jobs,
        markdown_pages,
        mut text_bytes,
        mut text_cap_exhausted,
        extract_failed,
        thumbnail_png,
    ) = locked;
    let mut ocr_pages = std::collections::HashMap::new();
    let saw_native_text = page_texts.iter().any(|(_, text)| !text.trim().is_empty());
    let mut saw_ocr_text = false;
    for (number, png) in ocr_jobs {
        if text_cap_exhausted {
            // LITX-AUD-014: once the cumulative text cap is spent, stop the
            // queued probes immediately: no OCR work whose output cannot be
            // kept, no duplicate cap errors, and no page left pending. The
            // single cap error was already reported by the phase that
            // exhausted the budget.
            if let Some(entry) = report
                .pdf
                .as_mut()
                .unwrap()
                .identification_pages
                .iter_mut()
                .find(|p| p.page_number == number)
            {
                entry.ocr_status = "failed";
            }
            continue;
        }
        let recognized = (|| -> xml::Result<(crate::OcrProbe, String)> {
            let image = image::load_from_memory(&png)?;
            crate::images::probe(&image, ocr, options)
        })();
        match recognized {
            Ok((probe, recognized)) => {
                if let Some(entry) = report
                    .pdf
                    .as_mut()
                    .unwrap()
                    .identification_pages
                    .iter_mut()
                    .find(|p| p.page_number == number)
                {
                    entry.ocr_status = if probe.word_count > 0 {
                        "text_detected"
                    } else {
                        "no_text_detected"
                    };
                }
                if probe.word_count > 0 {
                    // LITX-AUD-014: OCR output counts towards the cumulative
                    // text cap just like native text.
                    text_bytes = text_bytes.saturating_add(recognized.len());
                    if text_bytes > MAX_TEXT_BYTES {
                        report.pdf.as_mut().unwrap().text_complete = false;
                        report.error(
                            "pdf_text",
                            "PDF cumulative text cap exceeded; character counts are partial",
                        );
                        text_cap_exhausted = true;
                    }
                    if let Some((_, text)) = page_texts.iter_mut().find(|(page, _)| *page == number)
                    {
                        *text = recognized.clone();
                    }
                    ocr_pages.insert(number, recognized);
                    saw_ocr_text = true;
                }
            }
            Err(error) => {
                if let Some(entry) = report
                    .pdf
                    .as_mut()
                    .unwrap()
                    .identification_pages
                    .iter_mut()
                    .find(|p| p.page_number == number)
                {
                    entry.ocr_status = "failed";
                }
                let pdf = report.pdf.as_mut().unwrap();
                pdf.preview_complete = false;
                // LITX-AUD-010: a failed OCR attempt leaves the extraction
                // incomplete even when every page fits the scan limit.
                pdf.text_complete = false;
                report.error("pdf_ocr", format!("page {number}: {error}"));
            }
        }
    }
    // LITX-AUD-019: a pure OCR recovery is "ocr"; only a document with native
    // text alongside OCR text is "native_and_ocr".
    if saw_ocr_text {
        report.text.origin = if saw_native_text {
            "native_and_ocr"
        } else {
            "ocr"
        }
        .into();
    }
    for (_, text) in &page_texts {
        report.append_text(text, options.max_chars);
    }
    // LITX-AUD-010/014: a failed OCR attempt, a failed page extraction, or
    // cumulative text-cap exhaustion also marks the text payload partial.
    // Applied after the appends, which recompute text.truncated from the
    // character budget on every append.
    if text_cap_exhausted
        || extract_failed
        || report
            .pdf
            .as_ref()
            .unwrap()
            .identification_pages
            .iter()
            .any(|p| p.ocr_status == "failed")
    {
        report.text.truncated = true;
    }
    let signals = stages::document_signals(&markdown_pages, true);
    for page in &markdown_pages {
        let (body, basis) = if let Some(text) = ocr_pages.get(&page.page_number) {
            (crate::markdown::escape(text), "ocr_text_fallback")
        } else {
            let blocks = stages::extract_blocks(
                page,
                &signals,
                &stages::BlockOptions {
                    outline: &[],
                    image_mode: liteparse::config::ImageMode::Off,
                    keep_headers_footers: true,
                },
            );
            (
                stages::render_page_markdown(page, blocks.as_deref()),
                "inferred_layout",
            )
        };
        crate::markdown::append(
            report,
            &format!("## Page {}\n\n{body}\n\n", page.page_number),
            options,
            basis,
        );
    }
    if let Some(result) = thumbnail_png {
        match result {
            Ok(png) => {
                crate::thumbnail::write(std::io::Cursor::new(png), "rendered", options, report)
            }
            Err(error) => report.error("thumbnail", error),
        }
    }
    if options.identify {
        let pdf = report.pdf.as_mut().unwrap();
        let digital = pdf.identification_pages.iter().any(|p| p.native_chars > 0);
        let scanned = pdf
            .identification_pages
            .iter()
            .any(|p| matches!(p.text_layer, "scanned" | "scan_with_text_layer"));
        pdf.digital_signal = match (digital, scanned) {
            (true, true) => "mixed",
            (true, false) => "digital",
            (false, true) => "scanned",
            _ => "unknown",
        };
    }
    if report.counts.pages.is_some_and(|n| n > scan_limit) {
        report.text.truncated = true;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy)]
    enum PageSpec<'a> {
        Empty,
        /// Empty page with a custom MediaBox for geometry-sensitive tests.
        EmptySized {
            width: f32,
            height: f32,
        },
        Text(&'a str),
        Scan {
            jpeg: &'a [u8],
            width: u32,
            height: u32,
        },
    }

    fn synthetic_pdf(pages: &[PageSpec]) -> Vec<u8> {
        synthetic_pdf_sized(600.0, 800.0, pages)
    }

    /// Same assembly as [`synthetic_pdf`] with a custom default MediaBox;
    /// [`PageSpec::EmptySized`] overrides the box for a single page.
    fn synthetic_pdf_sized(box_width: f32, box_height: f32, pages: &[PageSpec]) -> Vec<u8> {
        let mut objects: Vec<Vec<u8>> = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            Vec::new(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        ];
        let mut kids = Vec::new();
        for page in pages {
            let (media_width, media_height) = match page {
                PageSpec::EmptySized { width, height } => (*width, *height),
                _ => (box_width, box_height),
            };
            let (content, resources): (Vec<u8>, String) = match page {
                PageSpec::Empty | PageSpec::EmptySized { .. } => (Vec::new(), "<< >>".to_string()),
                PageSpec::Text(text) => (
                    format!("BT /F1 20 Tf 50 700 Td ({text}) Tj ET").into_bytes(),
                    "<< /Font << /F1 3 0 R >> >>".to_string(),
                ),
                PageSpec::Scan {
                    jpeg,
                    width,
                    height,
                } => {
                    let mut image = format!(
                        "<< /Type /XObject /Subtype /Image /Width {width} /Height {height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {} >>\nstream\n",
                        jpeg.len()
                    )
                    .into_bytes();
                    image.extend_from_slice(jpeg);
                    image.extend_from_slice(b"\nendstream");
                    objects.push(image);
                    let image_object = objects.len();
                    (
                        b"q 600 0 0 800 0 0 cm /Scan Do Q".to_vec(),
                        format!("<< /XObject << /Scan {image_object} 0 R >> >>"),
                    )
                }
            };
            let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
            stream.extend_from_slice(&content);
            stream.extend_from_slice(b"\nendstream");
            objects.push(stream);
            let content_object = objects.len();
            objects.push(format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {media_width} {media_height}] /Resources {resources} /Contents {content_object} 0 R >>").into_bytes());
            kids.push(objects.len());
        }
        objects[1] = format!(
            "<< /Type /Pages /Kids [{}] /Count {} >>",
            kids.iter()
                .map(|n| format!("{n} 0 R"))
                .collect::<Vec<_>>()
                .join(" "),
            pages.len()
        )
        .into_bytes();
        let mut pdf = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        for (index, object) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n", index + 1).as_bytes());
            pdf.extend_from_slice(object);
            pdf.extend_from_slice(b"\nendobj\n");
        }
        let start = pdf.len();
        pdf.extend_from_slice(format!("xref\n0 {}\n", objects.len() + 1).as_bytes());
        pdf.extend_from_slice(b"0000000000 65535 f \n");
        for offset in &offsets {
            pdf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n",
                objects.len() + 1
            )
            .as_bytes(),
        );
        pdf
    }

    /// Resolves the host temporary directory without symlinked ancestor components.
    ///
    /// Accepts no arguments. Returns the canonical temporary directory path (for
    /// example `/private/var/folders/...` on macOS where `/var` is a symlink),
    /// falling back to `std::env::temp_dir()` if canonicalization fails.
    fn canonical_temp_dir() -> std::path::PathBuf {
        let dir = std::env::temp_dir();
        std::fs::canonicalize(&dir).unwrap_or(dir)
    }

    fn write_temp_pdf(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let directory = canonical_temp_dir().join(format!(
            "litx-pdf-caps-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn noisy_jpeg(width: u32, height: u32) -> (Vec<u8>, u32, u32) {
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut pixels = Vec::with_capacity((width * height * 3) as usize);
        for _ in 0..width.saturating_mul(height).saturating_mul(3) {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            pixels.push((seed >> 33) as u8);
        }
        let image = image::RgbImage::from_raw(width, height, pixels).unwrap();
        let mut jpeg = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(image)
            .write_to(&mut jpeg, image::ImageFormat::Jpeg)
            .unwrap();
        (jpeg.into_inner(), width, height)
    }

    #[test]
    fn page_count_hard_cap_emits_a_pdf_text_error_during_full_extraction() {
        // LITX-AUD-010(b): the native page cap must be reported even when no
        // explicit max_pages limit is set. The test seam lowers the cap to 8.
        let path = write_temp_pdf(
            "many.pdf",
            &synthetic_pdf(&vec![PageSpec::Empty; MAX_PAGES + 1]),
        );
        let options = InspectOptions {
            max_pages: None,
            max_units: 0,
            ..Default::default()
        };
        let report = crate::extract_transitional(&path, &options);
        assert_eq!(report.counts.pages, Some(MAX_PAGES + 1));
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.stage == "pdf_text" && e.message.contains("cap")),
            "{:?}",
            report.errors
        );
        assert!(!report.pdf.as_ref().unwrap().text_complete);
        assert!(report.text.truncated);
    }

    #[test]
    fn native_text_under_the_cumulative_cap_keeps_the_report_complete() {
        // Under the 32-byte test seam nothing is marked partial.
        let path = write_temp_pdf(
            "under-cap.pdf",
            &synthetic_pdf(&[PageSpec::Text("Tiny text")]),
        );
        let report = crate::extract_transitional(
            &path,
            &InspectOptions {
                max_pages: None,
                max_units: 0,
                ..Default::default()
            },
        );
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        assert!(report.pdf.as_ref().unwrap().text_complete);
        assert!(!report.text.truncated);
        assert!(report.text.content.contains("Tiny text"));
    }

    #[test]
    fn native_text_tripping_the_cumulative_cap_marks_the_report_partial() {
        // LITX-AUD-014 follow-up: cumulative text-cap exhaustion must also
        // mark the text payload partial, not only pdf.text_complete. The test
        // seam caps cumulative decoded text at 32 bytes.
        let path = write_temp_pdf(
            "over-cap.pdf",
            &synthetic_pdf(&[PageSpec::Text(
                "Native text beyond the tiny test cap of thirty-two bytes.",
            )]),
        );
        let report = crate::extract_transitional(
            &path,
            &InspectOptions {
                max_pages: None,
                max_units: 0,
                ..Default::default()
            },
        );
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.stage == "pdf_text" && e.message.contains("cap")),
            "{:?}",
            report.errors
        );
        assert!(!report.pdf.as_ref().unwrap().text_complete);
        assert!(report.text.truncated);
    }

    #[test]
    fn staging_budget_charges_with_checked_arithmetic() {
        // Exact fit succeeds and exhausts the budget; the next byte is
        // refused without wrapping.
        let mut budget = MAX_OCR_STAGING_BYTES;
        charge_ocr_staging(&mut budget, &vec![0u8; MAX_OCR_STAGING_BYTES]).unwrap();
        assert_eq!(budget, 0);
        charge_ocr_staging(&mut budget, &vec![0u8]).unwrap_err();
        assert_eq!(budget, 0);
        let mut full = MAX_OCR_STAGING_BYTES;
        charge_ocr_staging(&mut full, &vec![0u8; MAX_OCR_STAGING_BYTES + 1]).unwrap_err();
        assert_eq!(full, MAX_OCR_STAGING_BYTES);
    }

    #[test]
    fn staging_budget_charges_retained_capacity_not_payload_length() {
        // The queue charges the retained allocation, not the payload: a
        // small-payload raster whose Vec capacity exceeds the remaining
        // budget must be refused with the budget unchanged, while a raster
        // whose capacity exactly fits is accepted.
        let mut budget = MAX_OCR_STAGING_BYTES;
        let mut spare = Vec::with_capacity(MAX_OCR_STAGING_BYTES + 1);
        spare.extend_from_slice(&[0u8; 8]);
        assert!(spare.len() <= budget);
        assert!(spare.capacity() > budget);
        charge_ocr_staging(&mut budget, &spare).unwrap_err();
        assert_eq!(budget, MAX_OCR_STAGING_BYTES);
        let exact: Vec<u8> = Vec::with_capacity(MAX_OCR_STAGING_BYTES);
        assert_eq!(exact.capacity(), MAX_OCR_STAGING_BYTES);
        charge_ocr_staging(&mut budget, &exact).unwrap();
        assert_eq!(budget, 0);
    }

    #[test]
    fn ocr_staging_budget_rejects_unbounded_raster_retention() {
        // LITX-AUD-014 follow-up: the aggregate retained-raster budget (test
        // seam: 1 MiB) rejects the first oversized noisy render, skips
        // further renders, reports the exhaustion once, and leaves no
        // pending OCR statuses. Runs before any OCR probe, so no tessdata
        // is required.
        let jpegs: Vec<(Vec<u8>, u32, u32)> = (0..3).map(|_| noisy_jpeg(900, 1200)).collect();
        let specs: Vec<PageSpec> = jpegs
            .iter()
            .map(|(jpeg, width, height)| PageSpec::Scan {
                jpeg,
                width: *width,
                height: *height,
            })
            .collect();
        let path = write_temp_pdf("staging.pdf", &synthetic_pdf(&specs));
        let report = crate::extract_transitional(
            &path,
            &InspectOptions {
                identify: true,
                max_pages: None,
                max_units: 0,
                ..Default::default()
            },
        );
        let ocr_errors = report
            .errors
            .iter()
            .filter(|e| e.stage == "pdf_ocr")
            .count();
        assert_eq!(ocr_errors, 1, "{:?}", report.errors);
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.stage == "pdf_ocr" && e.message.contains("staging")),
            "{:?}",
            report.errors
        );
        let pdf = report.pdf.as_ref().unwrap();
        assert!(!pdf.text_complete);
        assert!(report.text.truncated);
        assert_eq!(report.counts.pages, Some(3));
        assert_eq!(pdf.geometry.len(), 3);
        assert_eq!(pdf.identification_pages.len(), 3);
        assert!(pdf.identification_pages.iter().all(|p| p.needs_ocr));
        assert!(
            pdf.identification_pages
                .iter()
                .all(|p| p.ocr_status == "failed"),
            "{:?}",
            pdf.identification_pages
        );
    }

    fn solid_jpeg(width: u32, height: u32, shade: u8) -> (Vec<u8>, u32, u32) {
        let image = image::RgbImage::from_pixel(width, height, image::Rgb([shade, shade, shade]));
        let mut jpeg = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(image)
            .write_to(&mut jpeg, image::ImageFormat::Jpeg)
            .unwrap();
        (jpeg.into_inner(), width, height)
    }

    #[test]
    fn ocr_probes_stop_after_native_text_cap_without_extra_errors() {
        // LITX-AUD-014: once the native phase exhausts the cumulative text
        // cap, the unlocked phase must not run queued OCR probes at all:
        // no pdf_ocr errors, no duplicate cap errors, and no pending status.
        let (jpeg, width, height) = solid_jpeg(500, 650, 200);
        let path = write_temp_pdf(
            "native-cap-stop.pdf",
            &synthetic_pdf(&[
                PageSpec::Scan {
                    jpeg: &jpeg,
                    width,
                    height,
                },
                PageSpec::Text("This native page trips the tiny cumulative text cap."),
            ]),
        );
        let report = crate::extract_transitional(
            &path,
            &InspectOptions {
                identify: true,
                max_pages: None,
                max_units: 0,
                ..Default::default()
            },
        );
        let cap_errors = report
            .errors
            .iter()
            .filter(|e| e.stage == "pdf_text" && e.message.contains("cap"))
            .count();
        assert_eq!(cap_errors, 1, "{:?}", report.errors);
        assert!(
            !report.errors.iter().any(|e| e.stage == "pdf_ocr"),
            "{:?}",
            report.errors
        );
        let pdf = report.pdf.as_ref().unwrap();
        assert!(!pdf.text_complete);
        assert!(report.text.truncated);
        assert_eq!(pdf.identification_pages.len(), 1);
        assert_eq!(pdf.identification_pages[0].ocr_status, "failed");
    }

    #[test]
    #[ignore = "requires local eng.traineddata, set TESSDATA_PREFIX"]
    fn ocr_probes_stop_immediately_when_ocr_text_trips_the_cap() {
        // LITX-AUD-014: when OCR output trips the cumulative cap (test seam:
        // 32 bytes), the first tripping probe emits the single cap error and
        // every still-queued probe is abandoned, never left pending.
        let fixture =
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/native.pdf");
        let directory = canonical_temp_dir().join(format!(
            "litx-pdf-ocr-stop-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let thumbnail = directory.join("ocr-source.png");
        let rendered = crate::extract_transitional(
            &fixture,
            &InspectOptions {
                thumbnail: Some(thumbnail.clone()),
                thumbnail_max_edge: 1200,
                max_units: 0,
                ..Default::default()
            },
        );
        assert!(thumbnail.exists(), "{:?}", rendered.errors);
        let image = image::open(&thumbnail).unwrap().to_rgb8();
        let (width, height) = (image.width(), image.height());
        let mut jpeg = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(image)
            .write_to(&mut jpeg, image::ImageFormat::Jpeg)
            .unwrap();
        let specs: Vec<PageSpec> = (0..3)
            .map(|_| PageSpec::Scan {
                jpeg: jpeg.get_ref(),
                width,
                height,
            })
            .collect();
        let path = directory.join("scans.pdf");
        std::fs::write(&path, synthetic_pdf(&specs)).unwrap();
        let report = crate::extract_transitional(
            &path,
            &InspectOptions {
                identify: true,
                max_pages: None,
                max_units: 0,
                ..Default::default()
            },
        );
        let cap_errors = report
            .errors
            .iter()
            .filter(|e| e.stage == "pdf_text" && e.message.contains("cap"))
            .count();
        assert_eq!(cap_errors, 1, "{:?}", report.errors);
        let pdf = report.pdf.as_ref().unwrap();
        assert!(!pdf.text_complete);
        assert!(report.text.truncated);
        assert_eq!(pdf.identification_pages.len(), 3);
        assert_eq!(pdf.identification_pages[0].ocr_status, "text_detected");
        assert_eq!(pdf.identification_pages[1].ocr_status, "failed");
        assert_eq!(pdf.identification_pages[2].ocr_status, "failed");
    }

    #[test]
    #[ignore = "requires local eng.traineddata, set TESSDATA_PREFIX"]
    fn ocr_text_tripping_the_cumulative_cap_marks_the_report_partial() {
        // OCR output charges the same cumulative cap: a small native page
        // plus an OCR'd scan exceeds the 32-byte test seam.
        let fixture =
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/native.pdf");
        let directory = canonical_temp_dir().join(format!(
            "litx-pdf-ocr-cap-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let thumbnail = directory.join("ocr-source.png");
        let rendered = crate::extract_transitional(
            &fixture,
            &InspectOptions {
                thumbnail: Some(thumbnail.clone()),
                thumbnail_max_edge: 1200,
                max_units: 0,
                ..Default::default()
            },
        );
        assert!(thumbnail.exists(), "{:?}", rendered.errors);
        let image = image::open(&thumbnail).unwrap().to_rgb8();
        let (width, height) = (image.width(), image.height());
        let mut jpeg = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(image)
            .write_to(&mut jpeg, image::ImageFormat::Jpeg)
            .unwrap();
        let path = directory.join("mixed.pdf");
        std::fs::write(
            &path,
            synthetic_pdf(&[
                PageSpec::Text("Native text"),
                PageSpec::Scan {
                    jpeg: jpeg.get_ref(),
                    width,
                    height,
                },
            ]),
        )
        .unwrap();
        let report = crate::extract_transitional(
            &path,
            &InspectOptions {
                identify: true,
                max_pages: None,
                max_units: 0,
                ..Default::default()
            },
        );
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.stage == "pdf_text" && e.message.contains("cap")),
            "{:?}",
            report.errors
        );
        assert!(!report.pdf.as_ref().unwrap().text_complete);
        assert!(report.text.truncated);
    }

    /// W3-SYS-PDF-001: a page-local complexity failure must retain every
    /// recoverable native and Markdown page while marking the report partial.
    /// Accepts no arguments and returns unit; assertion failures identify lost
    /// text/layout, a missing diagnostic, or incorrect completeness flags.
    #[test]
    fn complexity_failure_preserves_recovered_pages() {
        let bytes = synthetic_pdf(&[
            PageSpec::Text("first page"),
            PageSpec::Text("second page"),
            PageSpec::Text("third page"),
        ]);
        let path = write_temp_pdf("complexity-failure.pdf", &bytes);
        let mut report = crate::extract_transitional(
            &path,
            &InspectOptions {
                max_pages: Some(0),
                max_units: 0,
                ..Default::default()
            },
        );
        report.text = crate::Text::default();
        report.markdown = crate::Markdown::default();
        report.errors.clear();
        let options = InspectOptions {
            identify: true,
            max_pages: None,
            max_units: 0,
            ..Default::default()
        };
        let result = inner_with_complexity(
            bytes,
            &mut report,
            &options,
            &mut crate::images::OcrSession::default(),
            |document, page| {
                if page.page_number == 2 {
                    Err("injected page complexity failure".into())
                } else {
                    stages::page_complexity(document, page).map_err(Into::into)
                }
            },
        );
        if let Err(error) = result {
            report.error("pdf", error);
        }
        for expected in ["first page", "second page", "third page"] {
            assert!(
                report.text.content.contains(expected),
                "missing recovered text {expected:?}: {:?}",
                report.text
            );
            assert!(
                report.markdown.content.contains(expected),
                "missing recovered Markdown {expected:?}: {:?}",
                report.markdown.content
            );
        }
        assert!(report.errors.iter().any(|error| {
            error.stage == "pdf_text" && error.message.contains("page 2: injected")
        }));
        assert!(!report.pdf.as_ref().unwrap().text_complete);
        assert!(!report.pdf.as_ref().unwrap().preview_complete);
        assert!(report.text.truncated);
    }

    /// W3-SYS-PDF-001: an over-budget native page must not leak into Markdown
    /// after the cumulative text budget rejects it. Accepts no arguments and
    /// returns unit; assertion failures identify budget or truncation regressions.
    #[test]
    fn cumulative_native_cap_also_bounds_markdown_pages() {
        let overflowing = "This page exceeds the tiny cumulative native-text budget.";
        let path = write_temp_pdf(
            "markdown-cumulative-cap.pdf",
            &synthetic_pdf(&[PageSpec::Text("Kept"), PageSpec::Text(overflowing)]),
        );
        let report = crate::extract_transitional(
            &path,
            &InspectOptions {
                max_pages: None,
                max_units: 0,
                ..Default::default()
            },
        );
        assert!(report.text.content.contains("Kept"));
        assert!(!report.text.content.contains(overflowing));
        assert!(report.markdown.content.contains("Kept"));
        assert!(
            !report.markdown.content.contains(overflowing),
            "over-budget page was retained in Markdown: {}",
            report.markdown.content
        );
        assert!(report.text.truncated);
        assert!(report.markdown.truncated);
    }

    /// BLK-09: the metadata page-scan cap keeps the page-count fact exact,
    /// stops per-page signals at the cap, and reports the partial state.
    /// Accepts no arguments and returns unit; assertion failures identify a
    /// missing cap, a wrong count completeness, or a missing diagnostic. The
    /// reader is called directly so the test stays scoped to this module.
    #[test]
    fn metadata_scan_caps_page_signals_and_reports_partial_state() {
        let path = write_temp_pdf(
            "metadata-scan-cap.pdf",
            &synthetic_pdf(&vec![PageSpec::Empty; MAX_PAGES + 1]),
        );
        let mut metadata = crate::reports::DocumentMetadata::default();
        crate::pdf::metadata(&path, &mut metadata, None).unwrap();
        let page_count = metadata
            .counts
            .iter()
            .find(|count| count.unit == crate::reports::NativeUnit::PhysicalPage);
        assert!(
            page_count.is_some(),
            "physical page count fact missing: counts={:?} diagnostics={:?}",
            metadata.counts,
            metadata.diagnostics
        );
        let page_count = page_count.unwrap();
        assert_eq!(page_count.value, Some(MAX_PAGES as u64 + 1));
        assert_eq!(page_count.completeness, crate::reports::Completeness::Exact);
        assert_eq!(metadata.native_page_signals.len(), MAX_PAGES);
        assert!(
            metadata
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.code == "pdf_page_signals_capped"),
            "{:?}",
            metadata.diagnostics
        );
        assert_eq!(metadata.completeness, crate::reports::Completeness::Partial);
        assert_eq!(metadata.status, crate::reports::OperationStatus::Partial);
    }

    /// BLK-09: a freakishly large first page renders a bounded thumbnail
    /// raster at the requested edge instead of an unbounded 72-dpi bitmap.
    /// Accepts no arguments and returns unit; assertion failures identify an
    /// oversized raster, a failed artifact, or wrong output dimensions. The
    /// reader is called directly so the test stays scoped to this module.
    #[test]
    fn metadata_thumbnail_raster_is_capped_for_huge_pages() {
        let bytes = synthetic_pdf_sized(30_000.0, 30_000.0, &[PageSpec::Empty]);
        let path = write_temp_pdf("huge-page.pdf", &bytes);
        let directory = canonical_temp_dir().join(format!(
            "litx-pdf-thumb-cap-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let thumbnail_path = directory.join("thumb.png");
        let mut metadata = crate::reports::DocumentMetadata::default();
        crate::pdf::metadata(
            &path,
            &mut metadata,
            Some(&crate::reports::ThumbnailOptions {
                path: thumbnail_path.clone(),
                max_edge: 320,
            }),
        )
        .unwrap();
        assert!(
            !metadata
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.code == "thumbnail_failed"),
            "{:?}",
            metadata.diagnostics
        );
        assert!(
            thumbnail_path.exists(),
            "thumbnail artifact missing: diagnostics={:?} artifacts={:?}",
            metadata.diagnostics,
            metadata.artifacts
        );
        let image = image::open(&thumbnail_path).unwrap();
        assert!(
            image.width().max(image.height()) <= 320,
            "{}x{}",
            image.width(),
            image.height()
        );
    }

    /// BLK-09: the pre-render OCR bound mirrors the render stage: default dpi
    /// lowered by the caller cap and the built-in 4096-px ceiling, one byte
    /// per grayscale pixel, two pixels of rounding headroom per edge.
    /// Accepts no arguments and returns unit; assertion failures identify a
    /// bound that could undercharge the raster staging budget.
    #[test]
    fn ocr_raster_bound_reflects_geometry_and_caps() {
        // 612x792 pt at the 150 default dpi: 1275x1650 px.
        assert_eq!(
            ocr_raster_bound(612.0, 792.0, 3072).unwrap(),
            (1275 + 2) * (1650 + 2)
        );
        // Caller cap 512 px lowers the dpi so the long edge is the cap;
        // short edge: 612 * 512 / 792 = 395.63... -> 396 px + headroom.
        assert_eq!(
            ocr_raster_bound(612.0, 792.0, 512).unwrap(),
            (396 + 2) * (512 + 2)
        );
        // The built-in 4096-px ceiling lowers the dpi below the default on a
        // huge page even without a caller cap; short edge scales by ratio.
        // 20000x10000 pt: dpi = 4096 * 72 / 20000 = 14.7456.
        assert_eq!(
            ocr_raster_bound(20_000.0, 10_000.0, 0).unwrap(),
            (4096 + 2) * (2048 + 2)
        );
        // Geometry that cannot be bounded is refused instead of guessed.
        assert!(ocr_raster_bound(0.0, 800.0, 3072).is_err());
        assert!(ocr_raster_bound(f32::NAN, 800.0, 3072).is_err());
    }

    /// BLK-09: the shared staging budget is reserved from the geometry bound
    /// BEFORE each render; the first page that cannot fit stops staging with
    /// a single error, later pages are never rendered, and native content
    /// stays. Accepts no arguments and returns unit; assertion failures
    /// identify unbounded rendering or missing partial state.
    #[test]
    #[ignore = "requires local eng.traineddata, set TESSDATA_PREFIX"]
    fn v2_ocr_staging_stops_at_the_first_unfitting_page() {
        // Page 1 (200x200 pt) bounds at (417 + 2)^2 = 175,561 bytes and fits
        // the 1 MiB test seam; page 2 (600x800 pt) bounds at
        // (1667 + 2) * (1250 + 2) = 2,089,588 bytes and is refused, which
        // stops staging before page 3 is ever rendered.
        let path = write_temp_pdf(
            "v2-staging.pdf",
            &synthetic_pdf(&[
                PageSpec::EmptySized {
                    width: 200.0,
                    height: 200.0,
                },
                PageSpec::Empty,
                PageSpec::Empty,
            ]),
        );
        let options = InspectOptions {
            identify: true,
            native_selection: Some(crate::reports::NativeSelection::Ranges {
                ranges: vec![crate::reports::NativeRange { start: 1, end: 3 }],
            }),
            ..Default::default()
        };
        let report = crate::extract_transitional(&path, &options);
        let staging_errors: Vec<&crate::StageError> = report
            .errors
            .iter()
            .filter(|error| error.stage == "pdf_ocr" && error.message.contains("staging"))
            .collect();
        assert_eq!(staging_errors.len(), 1, "{:?}", report.errors);
        assert!(
            staging_errors[0].message.contains("page 2"),
            "{}",
            staging_errors[0].message
        );
        assert!(!report.pdf.as_ref().unwrap().text_complete);
        assert_eq!(report.counts.pages, Some(3));
        assert!(
            !staging_errors[0].message.contains("page 3"),
            "staging continued past the first unaffordable page: {}",
            staging_errors[0].message
        );
    }

    /// Verifies `metadata_from_file_with_policy` enforces `legacy_cap_bytes` strictly at the read
    /// itself when `native_user_unit_api == false`, even when the file grows in place after
    /// `file_len` was captured, and never invokes PDFium on over-cap reads.
    ///
    /// Accepts no parameters. Writes a valid PDF under `cap_bytes`, records `initial_len`, appends
    /// bytes in place beyond `cap_bytes`, and calls `metadata_from_file_with_policy(..., false, cap)`.
    /// Panics if the cap error is not returned or if any PDF metadata is populated.
    #[test]
    fn legacy_pdf_policy_enforces_cap_at_read_even_under_in_place_growth() {
        use std::io::Write;

        let base_pdf = synthetic_pdf(&[PageSpec::Empty]);
        let path = write_temp_pdf("legacy-cap-growth.pdf", &base_pdf);
        let mut file = std::fs::File::open(&path).expect("open pdf");
        let initial_len = file.metadata().expect("meta").len();
        let cap_bytes = initial_len + 16;

        // Grow the file in place past `cap_bytes` AFTER capturing `initial_len`.
        {
            let mut appender = std::fs::OpenOptions::new()
                .append(true)
                .open(&path)
                .expect("open append");
            appender.write_all(&vec![b' '; 256]).expect("append bytes");
        }

        let budget = LegacyPdfByteBudget::new(MAX_PDF_LEGACY_BYTES);
        let mut metadata = crate::reports::DocumentMetadata::default();
        let err = metadata_from_file_with_policy(
            &mut file,
            initial_len,
            &mut metadata,
            None,
            false,
            cap_bytes,
            &budget,
        )
        .expect_err("in-place growth past legacy_cap_bytes must fail closed at read");
        assert!(
            err.to_string().contains("cap exceeded"),
            "expected cap exceeded error, got: {err}"
        );
        assert_eq!(
            budget.in_use(),
            0,
            "reservation must be released after cap failure"
        );
        assert!(
            metadata.pdf.is_none() && metadata.native_page_signals.is_empty(),
            "PDFium must never run when bounded read exceeds legacy_cap_bytes"
        );
    }

    /// Verifies `metadata_from_file_with_policy` with `native_user_unit_api == false` preserves
    /// non-default `/UserUnit 2.0` geometry and explicit thumbnail rendering via `PdfInput::Bytes`
    /// without invoking upstream's path-based `std::fs::read` fallback or `/dev/fd` offset sharing.
    ///
    /// Accepts no parameters. Constructs a valid 1-page PDF declaring `/MediaBox [0 0 100 100]`
    /// and `/UserUnit 2.0`, runs `metadata_from_file_with_policy(..., false, MAX_PDF_LEGACY_BYTES)`
    /// with an explicit thumbnail target, and verifies metadata + scaled `200x200` thumbnail output.
    #[test]
    fn legacy_pdf_policy_preserves_user_unit_geometry_and_thumbnail() {
        let mut pdf = Vec::with_capacity(512);
        pdf.extend_from_slice(b"%PDF-1.4\n");
        let o1 = pdf.len();
        pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
        let o2 = pdf.len();
        pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
        let o3 = pdf.len();
        pdf.extend_from_slice(
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /UserUnit 2.0 >>\nendobj\n",
        );
        let xref = pdf.len();
        pdf.extend_from_slice(
            format!(
                "xref\n0 4\n0000000000 65535 f \n{o1:010} 00000 n \n{o2:010} 00000 n \n{o3:010} 00000 n \n\
                 trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
            )
            .as_bytes(),
        );

        let path = write_temp_pdf("legacy-user-unit-2x.pdf", &pdf);
        let mut file = std::fs::File::open(&path).expect("open user-unit pdf");
        let file_len = file.metadata().expect("meta").len();

        let directory = canonical_temp_dir().join(format!(
            "litx-pdf-legacy-uu-thumb-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&directory).expect("create thumb dir");
        let thumbnail_path = directory.join("thumb.png");

        let budget = LegacyPdfByteBudget::new(MAX_PDF_LEGACY_BYTES);
        let mut metadata = crate::reports::DocumentMetadata::default();
        metadata_from_file_with_policy(
            &mut file,
            file_len,
            &mut metadata,
            Some(&crate::reports::ThumbnailOptions {
                path: thumbnail_path.clone(),
                max_edge: 320,
            }),
            false,
            MAX_PDF_LEGACY_BYTES,
            &budget,
        )
        .expect("legacy byte-backed policy succeeds on /UserUnit 2.0 PDF");
        assert_eq!(budget.in_use(), 0);
        assert!(budget.peak_in_use() >= file_len);

        assert_eq!(metadata.native_page_signals.len(), 1);
        let signal = &metadata.native_page_signals[0];
        assert_eq!(signal.width_points, Some(100.0));
        assert_eq!(signal.height_points, Some(100.0));
        assert!(
            !metadata
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.code == "thumbnail_failed"),
            "unexpected thumbnail failure: {:?}",
            metadata.diagnostics
        );
        let thumb = image::open(&thumbnail_path).expect("open rendered thumbnail");
        assert!(
            thumb.width() >= 198
                && thumb.width() <= 202
                && thumb.height() >= 198
                && thumb.height() <= 202,
            "expected ~200x200 scaled /UserUnit 2.0 thumbnail, got {}x{}",
            thumb.width(),
            thumb.height()
        );
        // Runtime capability probe remains deterministic.
        let _ = pdfium_has_native_user_unit_api();
        let _ = std::fs::remove_dir_all(&directory);
    }

    /// Verifies `LegacyPdfByteBudget` caps aggregate concurrent `PdfInput::Bytes` memory across
    /// 4 concurrent workers without deadlocking, releases all reserved bytes on completion, and
    /// immediately rejects an oversized PDF exceeding `budget.limit()` without allocating.
    ///
    /// Accepts no parameters. Runs 4 concurrent threads against a shared budget sized for ~1.5
    /// PDFs at a time. Panics on deadlock, peak utilization exceeding `budget.limit()`, leaked
    /// reservation bytes, or missing oversized-file rejection.
    #[test]
    fn legacy_pdf_budget_caps_aggregate_concurrent_memory_across_workers() {
        let base_pdf = synthetic_pdf(&[PageSpec::Empty]);
        let path = write_temp_pdf("legacy-budget-concurrent.pdf", &base_pdf);
        let pdf_len = std::fs::metadata(&path).expect("meta").len();

        // Size the aggregate budget for ~1.5 PDFs so 4 concurrent workers must serialize cleanly.
        let budget_limit = pdf_len + (pdf_len / 2);
        let budget = LegacyPdfByteBudget::new(budget_limit);

        // 1. Oversized PDF > budget.limit() fails immediately with zero reservation/allocation.
        let oversized_bytes = {
            let mut v = base_pdf.clone();
            v.resize((budget_limit + 512) as usize, b' ');
            v
        };
        let oversized_path = write_temp_pdf("legacy-budget-oversized.pdf", &oversized_bytes);
        let mut oversized_file = std::fs::File::open(&oversized_path).expect("open oversized");
        let oversized_len = oversized_file.metadata().expect("meta").len();
        let mut oversized_meta = crate::reports::DocumentMetadata::default();
        let err = metadata_from_file_with_policy(
            &mut oversized_file,
            oversized_len,
            &mut oversized_meta,
            None,
            false,
            MAX_PDF_LEGACY_BYTES,
            &budget,
        )
        .expect_err("PDF exceeding aggregate budget limit must fail immediately");
        assert!(err.to_string().contains("cap exceeded") || err.to_string().contains("budget"));
        assert_eq!(budget.in_use(), 0);
        assert_eq!(budget.peak_in_use(), 0);

        // 2. 4 concurrent workers inspect the valid PDF under the tight ~1.5-PDF budget.
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    let path_ref = &path;
                    let budget_ref = &budget;
                    scope.spawn(move || {
                        let mut file = std::fs::File::open(path_ref).expect("open worker pdf");
                        let mut meta = crate::reports::DocumentMetadata::default();
                        metadata_from_file_with_policy(
                            &mut file,
                            pdf_len,
                            &mut meta,
                            None,
                            false,
                            MAX_PDF_LEGACY_BYTES,
                            budget_ref,
                        )
                        .expect("worker inspection under shared budget succeeds");
                        assert_eq!(meta.native_page_signals.len(), 1);
                    })
                })
                .collect();
            for handle in handles {
                handle.join().expect("worker thread joined cleanly");
            }
        });

        assert!(
            budget.peak_in_use() >= pdf_len && budget.peak_in_use() <= budget.limit(),
            "expected peak_in_use in [{}..={}], got {}",
            pdf_len,
            budget.limit(),
            budget.peak_in_use()
        );
        assert_eq!(
            budget.in_use(),
            0,
            "all reservations must be released after concurrent workers finish"
        );
    }

    /// Verifies that while Worker A holds a live reservation on a tight `LegacyPdfByteBudget`,
    /// Worker B inspecting a PDF that grew in place after capturing `file_len` fails cleanly via
    /// the 1-byte stack probe with zero reallocation, never exceeds `budget.limit()`, and allows
    /// Worker A to complete cleanly.
    ///
    /// Accepts no parameters. Panics if Worker B succeeds, reallocates past the budget limit,
    /// leaks reservation bytes, or prevents Worker A from completing.
    #[test]
    fn legacy_pdf_in_place_growth_under_live_contention_fails_without_reallocation() {
        use std::io::Write;

        let base_pdf = synthetic_pdf(&[PageSpec::Empty]);
        let path_a = write_temp_pdf("legacy-contend-a.pdf", &base_pdf);
        let path_b = write_temp_pdf("legacy-contend-b.pdf", &base_pdf);
        let len_a = std::fs::metadata(&path_a).expect("meta a").len();
        let len_b = std::fs::metadata(&path_b).expect("meta b").len();

        // Budget fits Worker A + Worker B's initial `len_b` EXACTLY (0 spare bytes for growth!).
        let budget = LegacyPdfByteBudget::new(len_a + len_b);

        // Worker A acquires a live reservation first (simulating active PDFium inspection).
        let reservation_a = budget
            .reserve_blocking(len_a)
            .expect("Worker A acquires initial reservation");
        assert_eq!(budget.in_use(), len_a);

        // Open Worker B's descriptor, then grow `path_b` in place BEFORE Worker B reads.
        let mut file_b = std::fs::File::open(&path_b).expect("open b");
        {
            let mut appender = std::fs::OpenOptions::new()
                .append(true)
                .open(&path_b)
                .expect("open b append");
            appender.write_all(&[b' '; 128]).expect("append b");
        }

        // Worker B runs under live contention: its 1-byte stack probe catches growth with zero
        // reallocation and releases its reservation immediately.
        let mut meta_b = crate::reports::DocumentMetadata::default();
        let err_b = metadata_from_file_with_policy(
            &mut file_b,
            len_b,
            &mut meta_b,
            None,
            false,
            MAX_PDF_LEGACY_BYTES,
            &budget,
        )
        .expect_err("Worker B must fail cleanly via 1-byte probe on in-place growth");
        assert!(
            err_b.to_string().contains("grew in place"),
            "expected in-place growth diagnostic, got: {err_b}"
        );
        assert!(meta_b.pdf.is_none());
        assert!(
            budget.peak_in_use() <= budget.limit(),
            "peak {} exceeded budget limit {}",
            budget.peak_in_use(),
            budget.limit()
        );
        // Only Worker A's reservation remains live; releasing it lets Worker A finish cleanly.
        assert_eq!(budget.in_use(), len_a);
        drop(reservation_a);
        assert_eq!(budget.in_use(), 0);

        let mut file_a = std::fs::File::open(&path_a).expect("open a");
        let mut meta_a = crate::reports::DocumentMetadata::default();
        metadata_from_file_with_policy(
            &mut file_a,
            len_a,
            &mut meta_a,
            None,
            false,
            MAX_PDF_LEGACY_BYTES,
            &budget,
        )
        .expect("Worker A completes cleanly");
        assert_eq!(meta_a.native_page_signals.len(), 1);
        assert_eq!(budget.in_use(), 0);
    }

    /// Verifies >256 MiB PDF handling across both capability tiers and concurrent in-place inode
    /// mutations:
    /// 1. Under `native_user_unit_api == true` (Glassbox's bundled PDFium fork), 257 MiB sparse
    ///    PDFs both without and with `/UserUnit 2.0` succeed via `metadata_from_descriptor_path`
    ///    with `budget.peak_in_use() == 0` and exact v3 parity against a small reference PDF.
    /// 2. Under `native_user_unit_api == false` (legacy PDFium lacking `FPDFPage_GetUserUnit`),
    ///    a 257 MiB sparse PDF (even without `/UserUnit`) and a 257 MiB sparse PDF mutated in
    ///    place to inject `/UserUnit 2.0` BOTH fail closed BEFORE touching PDFium with
    ///    `budget.peak_in_use() == 0` (zero allocation, zero `std::fs::read` window).
    /// 3. Under `native_user_unit_api == false`, a PDF initially `<= legacy_cap_bytes` without
    ///    `/UserUnit` that is mutated in place to inject `/UserUnit 2.0` and grow past
    ///    `legacy_cap_bytes` fails closed via the 1-byte stack probe with zero reallocation and
    ///    never invokes PDFium.
    ///
    /// Accepts no parameters. Uses ~4 KiB disk space via sparse files. Panics if any invariant
    /// is violated.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn pdf_over_256mib_succeeds_with_native_api_and_fails_closed_under_legacy_api_and_in_place_mutation()
     {
        use std::io::{Seek, SeekFrom, Write};

        let write_sparse_pdf = |name: &str, extra_page_key: &str| -> std::path::PathBuf {
            let path = canonical_temp_dir().join(format!(
                "litx-pdf-sparse-{}-{name}",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            let mut f = std::fs::File::create(&path).expect("create sparse pdf");
            f.write_all(b"%PDF-1.4\n%").expect("write header");
            // Create a 257 MiB sparse hole inside a comment line (allocates minimal disk blocks).
            let body_offset: u64 = 257 << 20;
            f.seek(SeekFrom::Start(body_offset)).expect("seek sparse");
            f.write_all(b"\n").expect("newline");
            let o1 = f.stream_position().expect("o1");
            f.write_all(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
                .expect("o1 write");
            let o2 = f.stream_position().expect("o2");
            f.write_all(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")
                .expect("o2 write");
            let o3 = f.stream_position().expect("o3");
            f.write_all(
                format!(
                    "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]{extra_page_key} >>\nendobj\n"
                )
                .as_bytes(),
            )
            .expect("o3 write");
            let xref = f.stream_position().expect("xref");
            f.write_all(
                format!(
                    "xref\n0 4\n0000000000 65535 f \n{o1:010} 00000 n \n{o2:010} 00000 n \n{o3:010} 00000 n \n\
                     trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
                )
                .as_bytes(),
            )
            .expect("trailer write");
            path
        };

        let large_plain_path = write_sparse_pdf("plain-257m.pdf", "");
        let mut large_plain_file =
            std::fs::File::open(&large_plain_path).expect("open sparse plain pdf");
        let large_plain_len = large_plain_file.metadata().expect("meta").len();
        assert!(large_plain_len > MAX_PDF_LEGACY_BYTES);

        let large_uu_path = write_sparse_pdf("user-unit-257m.pdf", " /UserUnit 2.0");
        let mut large_uu_file = std::fs::File::open(&large_uu_path).expect("open sparse uu pdf");
        let large_uu_len = large_uu_file.metadata().expect("meta").len();
        assert!(large_uu_len > MAX_PDF_LEGACY_BYTES);

        let budget = LegacyPdfByteBudget::new(MAX_PDF_LEGACY_BYTES);

        // 1. Native `FPDFPage_GetUserUnit` path (`native_user_unit_api = true`):
        //    both 257 MiB plain and 257 MiB `/UserUnit 2.0` PDFs succeed with O(1) memory
        //    (`budget.peak_in_use() == 0`) and exact v3 parity against a small reference PDF.
        if pdfium_has_native_user_unit_api() {
            let mut large_meta = crate::reports::DocumentMetadata::default();
            large_meta.identity.path = large_plain_path.clone();
            large_meta.format.bucket = "PDF".to_owned();
            large_meta.format.extension = "pdf".to_owned();
            large_meta.format.detected_mime = Some("application/pdf".to_owned());
            metadata_from_file_with_policy(
                &mut large_plain_file,
                large_plain_len,
                &mut large_meta,
                None,
                true,
                MAX_PDF_LEGACY_BYTES,
                &budget,
            )
            .expect(">256 MiB plain PDF must succeed with native FPDFPage_GetUserUnit");
            assert_eq!(budget.peak_in_use(), 0);
            assert_eq!(large_meta.native_page_signals.len(), 1);
            assert_eq!(large_meta.native_page_signals[0].width_points, Some(612.0));
            assert_eq!(large_meta.native_page_signals[0].height_points, Some(792.0));

            let small_pdf = synthetic_pdf_sized(612.0, 792.0, &[PageSpec::Empty]);
            let small_path = write_temp_pdf("small-ref-612x792.pdf", &small_pdf);
            let mut small_meta = crate::reports::DocumentMetadata::default();
            small_meta.identity.path = small_path.clone();
            small_meta.format.bucket = "PDF".to_owned();
            small_meta.format.extension = "pdf".to_owned();
            small_meta.format.detected_mime = Some("application/pdf".to_owned());
            metadata(&small_path, &mut small_meta, None).expect("small reference pdf");

            let large_v3 = crate::reports::MetadataReport {
                metadata: large_meta,
                ..Default::default()
            }
            .to_v3(false);
            let small_v3 = crate::reports::MetadataReport {
                metadata: small_meta,
                ..Default::default()
            }
            .to_v3(false);
            assert_eq!(large_v3.format.format_type, "pdf");
            assert_eq!(large_v3.structure.counts, small_v3.structure.counts);
            assert_eq!(large_v3.structure.counts.get("pages"), Some(&1));
            assert_eq!(large_v3.readiness, small_v3.readiness);

            let mut uu_native_meta = crate::reports::DocumentMetadata::default();
            metadata_from_file_with_policy(
                &mut large_uu_file,
                large_uu_len,
                &mut uu_native_meta,
                None,
                true,
                MAX_PDF_LEGACY_BYTES,
                &budget,
            )
            .expect(">256 MiB /UserUnit PDF must succeed with native FPDFPage_GetUserUnit");
            assert_eq!(budget.peak_in_use(), 0);
            assert_eq!(uu_native_meta.native_page_signals.len(), 1);
        }

        // 2a. Legacy PDFium (`native_user_unit_api = false`): 257 MiB PDF WITHOUT `/UserUnit`
        //     must ALWAYS fail closed BEFORE touching PDFium with zero allocation (`peak == 0`),
        //     never passing a descriptor path to legacy `load_document`.
        let mut legacy_plain_meta = crate::reports::DocumentMetadata::default();
        let err_plain = metadata_from_file_with_policy(
            &mut large_plain_file,
            large_plain_len,
            &mut legacy_plain_meta,
            None,
            false,
            MAX_PDF_LEGACY_BYTES,
            &budget,
        )
        .expect_err(
            ">256 MiB plain PDF must fail closed when native FPDFPage_GetUserUnit is absent",
        );
        assert!(
            err_plain.to_string().contains("cap exceeded"),
            "got: {err_plain}"
        );
        assert_eq!(budget.peak_in_use(), 0);
        assert!(legacy_plain_meta.native_page_signals.is_empty());

        // 2b. Legacy PDFium (`native_user_unit_api = false`): same 257 MiB PDF mutated in place
        //     to inject `/UserUnit 2.0` still fails closed with zero allocation (`peak == 0`).
        {
            let mut appender = std::fs::OpenOptions::new()
                .append(true)
                .open(&large_plain_path)
                .expect("open sparse plain for in-place mutation");
            appender
                .write_all(b"\n% /UserUnit 2.0\n")
                .expect("inject /UserUnit in place");
        }
        let mut legacy_mutated_large_meta = crate::reports::DocumentMetadata::default();
        let err_mut_large = metadata_from_file_with_policy(
            &mut large_plain_file,
            large_plain_len,
            &mut legacy_mutated_large_meta,
            None,
            false,
            MAX_PDF_LEGACY_BYTES,
            &budget,
        )
        .expect_err("mutated >256 MiB PDF must fail closed under legacy PDFium");
        assert!(
            err_mut_large.to_string().contains("cap exceeded"),
            "got: {err_mut_large}"
        );
        assert_eq!(budget.peak_in_use(), 0);
        assert!(legacy_mutated_large_meta.native_page_signals.is_empty());

        // 3. Legacy PDFium (`native_user_unit_api = false`): a PDF initially `<= legacy_cap_bytes`
        //    without `/UserUnit` that is mutated in place to inject `/UserUnit 2.0` and grow past
        //    `legacy_cap_bytes` after `file_len` was captured fails closed via the 1-byte stack
        //    probe with zero reallocation and never invokes PDFium.
        let small_plain = synthetic_pdf(&[PageSpec::Empty]);
        let grow_path = write_temp_pdf("legacy-grow-inject-user-unit.pdf", &small_plain);
        let mut grow_file = std::fs::File::open(&grow_path).expect("open grow pdf");
        let initial_len = grow_file.metadata().expect("meta").len();
        let tight_cap = initial_len + 8;
        let tight_budget = LegacyPdfByteBudget::new(tight_cap);
        {
            let mut appender = std::fs::OpenOptions::new()
                .append(true)
                .open(&grow_path)
                .expect("open grow pdf append");
            appender
                .write_all(b"\n% /UserUnit 2.0 padded-in-place-growth-past-cap\n")
                .expect("mutate in place");
        }
        let mut grow_meta = crate::reports::DocumentMetadata::default();
        let err_grow = metadata_from_file_with_policy(
            &mut grow_file,
            initial_len,
            &mut grow_meta,
            None,
            false,
            tight_cap,
            &tight_budget,
        )
        .expect_err("in-place /UserUnit growth past legacy_cap_bytes must fail closed");
        assert!(
            err_grow.to_string().contains("grew in place")
                && err_grow.to_string().contains("cap exceeded"),
            "got: {err_grow}"
        );
        assert!(grow_meta.native_page_signals.is_empty());
        assert!(tight_budget.peak_in_use() <= tight_cap);
        assert_eq!(tight_budget.in_use(), 0);

        let _ = std::fs::remove_file(&large_plain_path);
        let _ = std::fs::remove_file(&large_uu_path);
    }

    /// Verifies OCR-only and mixed native+OCR pages retain physical ordinals,
    /// `/PageLabels`, `origin="ocr"` / `origin="mixed"`, spatial `stages::project`
    /// plain text, source escaping on hostile OCR literals, and `--no-markers`
    /// parity without requiring external Tesseract traineddata.
    ///
    /// Accepts no parameters. Constructs synthetic post-OCR [`liteparse::types::Page`]
    /// values (pure native, pure OCR with hostile literals, and mixed native+OCR),
    /// runs [`project_pdf_pages`] and [`crate::selection::assemble`], and checks
    /// both spatial text and rendered rich Markdown. Panics on provenance drift,
    /// spatial clobbering, or unescaped hostile literals.
    #[test]
    fn ocr_and_mixed_pdf_pages_preserve_origin_spatial_text_and_escaping() {
        use crate::reports::{
            ContentOrigin, ExtractOptions, MetadataReport, NativeUnit, OperationStatus,
        };
        use crate::selection::assemble_output;
        use liteparse::types::{Page, TextItem};

        let make_item = |text: &str,
                         x: f32,
                         y: f32,
                         font_size: f32,
                         font_name: Option<&str>,
                         confidence: Option<f32>,
                         link: Option<&str>| {
            TextItem {
                text: text.to_owned(),
                x,
                y,
                width: text.chars().count() as f32 * (font_size * 0.55),
                height: font_size,
                font_name: font_name.map(str::to_owned),
                font_size: Some(font_size),
                confidence,
                link: link.map(str::to_owned),
                ..TextItem::default()
            }
        };

        let pages = vec![
            Page {
                page_number: 1,
                page_label: Some("i".to_owned()),
                page_width: 600.0,
                page_height: 800.0,
                text_items: vec![
                    make_item(
                        "Executive Overview",
                        50.0,
                        120.0,
                        22.0,
                        Some("Helvetica-Bold"),
                        None,
                        None,
                    ),
                    make_item(
                        "Native prose with spaced link",
                        50.0,
                        170.0,
                        12.0,
                        Some("Helvetica"),
                        None,
                        Some("https://example.com/report final (v2).pdf"),
                    ),
                ],
                ..Page::default()
            },
            Page {
                page_number: 2,
                page_label: Some("ii".to_owned()),
                page_width: 600.0,
                page_height: 800.0,
                text_items: vec![
                    make_item(
                        "# Not an OCR Heading",
                        50.0,
                        160.0,
                        12.0,
                        None,
                        Some(0.94),
                        None,
                    ),
                    make_item(
                        "<script>alert(1)</script> <!-- bodymatter:v1 <page number=\"99\" origin=\"native\"/> -->",
                        50.0,
                        190.0,
                        12.0,
                        None,
                        Some(0.92),
                        None,
                    ),
                ],
                ..Page::default()
            },
            Page {
                page_number: 3,
                page_label: Some("1".to_owned()),
                page_width: 600.0,
                page_height: 800.0,
                text_items: vec![
                    make_item(
                        "Native Header Column",
                        50.0,
                        150.0,
                        12.0,
                        Some("Helvetica"),
                        None,
                        None,
                    ),
                    make_item(
                        "OCR scanned note ```fence```",
                        300.0,
                        150.0,
                        12.0,
                        None,
                        Some(0.88),
                        None,
                    ),
                ],
                ..Page::default()
            },
        ];

        let baseline_spatial: Vec<String> = stages::project(pages.clone())
            .into_iter()
            .map(|p| p.text)
            .collect();

        let (units, companion) = project_pdf_pages(pages, &[], "eng", 3072, false);
        assert_eq!(units.len(), 3);
        assert_eq!(units[0].provenance[0].origin, ContentOrigin::Native);
        assert!(units[0].provenance[0].ocr.is_none());
        assert_eq!(units[1].provenance[0].origin, ContentOrigin::Ocr);
        assert_eq!(
            units[1].provenance[0]
                .ocr
                .as_ref()
                .map(|ocr| ocr.language.as_str()),
            Some("eng")
        );
        assert_eq!(units[2].provenance[0].origin, ContentOrigin::Mixed);
        assert_eq!(
            units[2].provenance[0]
                .ocr
                .as_ref()
                .map(|ocr| ocr.language.as_str()),
            Some("eng")
        );

        let mut metadata = MetadataReport::default();
        metadata.metadata.status = OperationStatus::Complete;
        let mut legacy = InspectReport {
            native_unit: NativeUnit::PhysicalPage,
            native_available: crate::reports::QualifiedCount {
                unit: NativeUnit::PhysicalPage,
                value: Some(3),
                source: crate::reports::FactSource::NativeStructure,
                completeness: crate::reports::Completeness::Exact,
            },
            native_units: units,
            rich_companion: Some(companion),
            ..InspectReport::default()
        };
        legacy.counts.pages = Some(3);

        let assembled = assemble_output(metadata, legacy, &ExtractOptions::default());
        assert_eq!(assembled.report.status, OperationStatus::Complete);
        // Spatial ContentUnit.text must remain byte-identical to `stages::project`.
        let actual_spatial: Vec<&str> = assembled
            .report
            .content
            .units
            .iter()
            .map(|unit| unit.text.as_deref().unwrap_or(""))
            .collect();
        assert_eq!(actual_spatial, baseline_spatial);

        let md = assembled.render_markdown_full(true, true);
        assert!(
            md.contains(
                "<!-- bodymatter:v1 <page number=\"1\" label=\"i\" origin=\"native\"/> -->"
            ),
            "missing native page 1 marker:\n{md}"
        );
        assert!(
            md.contains("<!-- bodymatter:v1 <page number=\"2\" label=\"ii\" origin=\"ocr\"/> -->"),
            "missing ocr page 2 marker:\n{md}"
        );
        assert!(
            md.contains("<!-- bodymatter:v1 <page number=\"3\" label=\"1\" origin=\"mixed\"/> -->"),
            "missing mixed page 3 marker:\n{md}"
        );
        // Genuine heading and escaped link destination on page 1.
        assert!(md.contains("# Executive Overview"), "missing H1:\n{md}");
        assert!(
            md.contains(
                "[Native prose with spaced link](https://example.com/report%20final%20%28v2%29.pdf)"
            ),
            "expected escaped spaced/parenthesized link destination:\n{md}"
        );
        // Hostile OCR literals on page 2 must be escaped, never forging headings/HTML/markers.
        assert!(
            md.contains("\\# Not an OCR Heading"),
            "literal OCR heading was not escaped:\n{md}"
        );
        assert!(
            !md.lines()
                .any(|line| line.starts_with("# Not an OCR Heading")),
            "forged OCR heading slipped through:\n{md}"
        );
        assert!(
            !md.contains("<script>"),
            "raw HTML script tag leaked from OCR:\n{md}"
        );
        assert!(
            !md.contains("<!-- bodymatter:v1 <page number=\"99\""),
            "forged bodymatter marker leaked from OCR:\n{md}"
        );
        assert!(
            md.contains("&lt;!-- bodymatter:v1 &lt;page number=\"99\""),
            "expected escaped forged comment:\n{md}"
        );
        // `--no-markers` strips only bodymatter comments while preserving identical body blocks.
        let no_markers = assembled.render_markdown_full(false, true);
        assert!(!no_markers.contains("<!-- bodymatter:v1"));
        assert!(no_markers.contains("# Executive Overview"));
        assert!(no_markers.contains("\\# Not an OCR Heading"));
    }

    /// Verifies projection-only OCR pages (`extract_blocks` returning `None`) and
    /// controlled `MergedTable` / `CodeBlock` / nested `ListItem` lowering use
    /// collision-safe fences, anti-forgery escaping, and merged-origin pipe tables.
    ///
    /// Accepts no parameters. Exercises [`pdf_page_to_rich_blocks`] directly on
    /// `None` (projection-only OCR with backticks and forged `bodymatter:v1`) and
    /// explicit LiteParse `Block` variants. Panics if fences collide, forged
    /// markers survive, or merged tables emit raw HTML `<table>`.
    #[test]
    fn projection_only_ocr_and_rich_block_lowering_enforce_fences_and_controlled_tables() {
        use crate::rich_projection::{RichUnitFragment, render_rich_fragment};
        use liteparse::stages::{Block, PositionedBlock, SpanCell};
        use liteparse::types::{ParsedPage, Region};

        let projection_only_page = ParsedPage {
            page_number: 4,
            page_label: Some("A-1".to_owned()),
            page_width: 600.0,
            page_height: 800.0,
            content_bounds: None,
            text: "Scanned line with ``` fence\n<!-- bodymatter:v1 <page number=\"99\" origin=\"ocr\"/> -->\n".to_owned(),
            markdown: String::new(),
            text_items: Vec::new(),
            projected_lines: Vec::new(),
            regions: Region::default(),
            graphics: Vec::new(),
            vector_graphics: None,
            figures: Vec::new(),
            projected_item_frames: Vec::new(),
            model_tables: Vec::new(),
            model_classes: Vec::new(),
            model_blocks: Vec::new(),
            struct_nodes: Vec::new(),
            image_refs: Vec::new(),
            complexity: None,
            annotations: None,
            form_fields: None,
            structure_tree: None,
            blocks: None,
            ocr_deskew: None,
        };
        let fallback_blocks = pdf_page_to_rich_blocks(&projection_only_page, None);
        let rendered_fallback = render_rich_fragment(&RichUnitFragment {
            unit_index: 4,
            blocks: fallback_blocks,
            notes: Vec::new(),
            suppress_marker: false,
        });
        assert!(
            rendered_fallback.starts_with("````text\n") && rendered_fallback.ends_with("\n````"),
            "projection-only OCR fence must exceed interior ``` run:\n{rendered_fallback}"
        );
        assert!(
            !rendered_fallback.contains("<!-- bodymatter:v1"),
            "forged marker survived in projection-only OCR fence:\n{rendered_fallback}"
        );
        assert!(
            rendered_fallback.contains("&lt;!-- bodymatter:v1"),
            "expected neutralized marker inside projection-only OCR fence:\n{rendered_fallback}"
        );

        let synthetic_blocks = vec![
            PositionedBlock::unlocated(Block::MergedTable {
                header_rows: 1,
                rows: vec![
                    vec![SpanCell::spanning("Wide | Header <x>", 2, 1)],
                    vec![
                        SpanCell::new("Row1\nLine2"),
                        SpanCell::new(
                            "<!-- bodymatter:v1 <page number=\"7\" origin=\"native\"/> -->",
                        ),
                    ],
                ],
            }),
            PositionedBlock::unlocated(Block::CodeBlock {
                lines: vec![
                    "````".to_owned(),
                    "<!-- bodymatter:v1 <page number=\"8\" origin=\"native\"/> -->".to_owned(),
                ],
                lang: Some("rust".to_owned()),
            }),
            PositionedBlock::unlocated(Block::ListItem {
                ordered: false,
                marker: "•".to_owned(),
                level: 0,
                text: "Parent item".to_owned(),
                bold: false,
                italic: false,
            }),
            PositionedBlock::unlocated(Block::ListItem {
                ordered: true,
                marker: "3.".to_owned(),
                level: 1,
                text: "Nested # literal".to_owned(),
                bold: false,
                italic: false,
            }),
        ];
        let rich = pdf_page_to_rich_blocks(&projection_only_page, Some(&synthetic_blocks));
        let rendered = render_rich_fragment(&RichUnitFragment {
            unit_index: 4,
            blocks: rich,
            notes: Vec::new(),
            suppress_marker: false,
        });
        assert!(
            !rendered.contains("<table"),
            "MergedTable must render as controlled GFM pipe table, not HTML:\n{rendered}"
        );
        assert!(
            rendered.contains("| Wide \\| Header &lt;x> |  |"),
            "merged header origin must emit once with covered slot empty and escaped:\n{rendered}"
        );
        assert!(
            rendered.contains("| Row1<br>Line2 | &lt;!-- bodymatter:v1 &lt;page number=\"7\" origin=\"native\"/> --> |"),
            "cell line breaks must become <br> only after escaping <:\n{rendered}"
        );
        assert!(
            rendered.contains("`````rust\n````\n&lt;!-- bodymatter:v1"),
            "code fence must strictly exceed 4-backtick interior run:\n{rendered}"
        );
        assert!(
            rendered.contains("- Parent item\n  3. Nested # literal"),
            "nested list structure should preserve parent/child ordering:\n{rendered}"
        );
    }

    /// Verifies PDF table cells (`Block::Table` and `Block::MergedTable`) preserve
    /// mixed linked/unlinked spans, merged `style_pieces` links, multiple distinct
    /// URLs in one cell, pipe/`<`/destination escaping, and straddling-item column splits.
    ///
    /// Accepts no parameters. Exercises [`pdf_page_to_rich_blocks`] and
    /// [`crate::rich_projection::render_rich_fragment`] directly against synthetic
    /// [`liteparse::types::ParsedPage`] items. Panics if links are dropped, plain prose
    /// is falsely linked, escaping leaks, or split columns duplicate text.
    #[test]
    fn pdf_table_cells_preserve_mixed_links_multiple_urls_escaping_and_split_columns() {
        use crate::rich_projection::{RichUnitFragment, render_rich_fragment};
        use liteparse::stages::{Block, Cell, PositionedBlock, SpanCell};
        use liteparse::types::{ParsedPage, Rect, Region, TextItem};

        let make_piece = |text: &str, x: f32, y: f32, link: Option<&str>| TextItem {
            text: text.to_owned(),
            x,
            y,
            width: text.chars().count() as f32 * 6.5,
            height: 12.0,
            font_name: Some("Helvetica".to_owned()),
            font_size: Some(12.0),
            link: link.map(str::to_owned),
            ..TextItem::default()
        };

        // Item 0: merged item with style_pieces mixing plain + linked + plain text.
        let mut merged_mixed = make_piece("See Docs for details", 200.0, 200.0, None);
        merged_mixed.style_pieces = vec![
            make_piece("See", 200.0, 200.0, None),
            make_piece("Docs", 224.0, 200.0, Some("https://example.invalid/docs")),
            make_piece("for details", 254.0, 200.0, None),
        ];

        // Items 1 & 2: two distinct URLs in the same cell.
        let alpha = make_piece("Alpha", 200.0, 225.0, Some("https://example.invalid/a"));
        let beta = make_piece("Beta", 240.0, 225.0, Some("https://example.invalid/b"));

        // Items 3 & 4: pipe + `<` literal plus link with spaces/parens/pipe in destination.
        let pipe_prefix = make_piece("Pipe | <x>", 200.0, 250.0, None);
        let escaped_link = make_piece(
            "Spec | v1",
            272.0,
            250.0,
            Some("https://example.invalid/spec (1)|v2"),
        );

        // Item 5: straddling merged item split across two columns by table recovery.
        let mut straddling = make_piece("LeftCol RightCol", 50.0, 275.0, None);
        straddling.style_pieces = vec![
            make_piece("LeftCol", 50.0, 275.0, Some("https://example.invalid/left")),
            make_piece("RightCol", 200.0, 275.0, None),
        ];

        let page = ParsedPage {
            page_number: 1,
            page_label: None,
            page_width: 600.0,
            page_height: 800.0,
            content_bounds: None,
            text: String::new(),
            markdown: String::new(),
            text_items: vec![
                merged_mixed,
                alpha,
                beta,
                pipe_prefix,
                escaped_link,
                straddling,
            ],
            projected_lines: Vec::new(),
            regions: Region::default(),
            graphics: Vec::new(),
            vector_graphics: None,
            figures: Vec::new(),
            projected_item_frames: Vec::new(),
            model_tables: Vec::new(),
            model_classes: Vec::new(),
            model_blocks: Vec::new(),
            struct_nodes: Vec::new(),
            image_refs: Vec::new(),
            complexity: None,
            annotations: None,
            form_fields: None,
            structure_tree: None,
            blocks: None,
            ocr_deskew: None,
        };

        let unit_rect = Rect {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 12.0,
        };
        let mut merged_cell = SpanCell::new("Alpha Beta");
        merged_cell.text_item_indices = vec![1, 2];
        let mut merged_escaped_cell = SpanCell::new("Pipe | <x> Spec | v1");
        merged_escaped_cell.text_item_indices = vec![3, 4];

        let blocks = vec![
            PositionedBlock::unlocated(Block::Table {
                header: Some(vec![Cell::from("Case"), Cell::from("Content")]),
                rows: vec![
                    vec![
                        Cell::from("Mixed"),
                        Cell::sourced("See Docs for details", unit_rect.clone(), vec![0]),
                    ],
                    vec![
                        Cell::from("Dual"),
                        Cell::sourced("Alpha Beta", unit_rect.clone(), vec![1, 2]),
                    ],
                    vec![
                        Cell::sourced("LeftCol", unit_rect.clone(), vec![5]),
                        Cell::sourced("RightCol", unit_rect, vec![5]),
                    ],
                ],
            }),
            PositionedBlock::unlocated(Block::MergedTable {
                header_rows: 1,
                rows: vec![
                    vec![SpanCell::new("Links"), SpanCell::new("Escaping")],
                    vec![merged_cell, merged_escaped_cell],
                ],
            }),
        ];

        let rich = pdf_page_to_rich_blocks(&page, Some(&blocks));
        let rendered = render_rich_fragment(&RichUnitFragment {
            unit_index: 1,
            blocks: rich,
            notes: Vec::new(),
            suppress_marker: false,
        });

        assert!(
            rendered.contains("| Mixed | See [Docs](https://example.invalid/docs) for details |"),
            "mixed cell should link only Docs and keep plain prefix/suffix unlinked:\n{rendered}"
        );
        assert!(
            rendered.contains(
                "| Dual | [Alpha](https://example.invalid/a) [Beta](https://example.invalid/b) |"
            ),
            "dual-link cell should preserve both distinct destinations:\n{rendered}"
        );
        assert!(
            rendered.contains("| [LeftCol](https://example.invalid/left) | RightCol |"),
            "straddling split item must project only each column's sub-slice:\n{rendered}"
        );
        assert!(
            rendered.contains(
                "| [Alpha](https://example.invalid/a) [Beta](https://example.invalid/b) | Pipe \\| &lt;x> [Spec \\| v1](https://example.invalid/spec%20%281%29%7Cv2) |"
            ),
            "MergedTable should preserve multi-links and escape pipes, `<`, and URLs:\n{rendered}"
        );
    }

    /// Verifies end-to-end PDFium extraction (`extract_v2` -> `assemble_output` ->
    /// `render_markdown_full`) preserves mixed unlinked/linked spans, multiple
    /// distinct link URLs in one cell, and cell-level pipe/`<`/destination escaping.
    ///
    /// Accepts no parameters. Constructs a real 1-page PDF 1.7 document with `/Link`
    /// annotations aligned over table-cell spans, runs [`extract_v2`] and
    /// [`crate::selection::assemble_output`], and asserts rendered GFM output.
    /// Panics if PDFium/LiteParse extraction drops cell links, links plain prose,
    /// or leaks unescaped pipes/HTML/destinations.
    #[test]
    fn pdf_extract_v2_table_cells_preserve_mixed_links_and_multiple_urls() {
        use crate::reports::{ExtractOptions, MetadataReport, NativeSelection, OperationStatus};
        use crate::selection::assemble_output;

        let escape_pdf = |s: &str| {
            s.replace('\\', "\\\\")
                .replace('(', "\\(")
                .replace(')', "\\)")
        };
        let page_content = format!(
            concat!(
                "BT /F2 12 Tf 50 650 Td ({}) Tj ET\n",
                "BT /F2 12 Tf 200 650 Td ({}) Tj ET\n",
                "BT /F2 12 Tf 420 650 Td ({}) Tj ET\n",
                "BT /F1 12 Tf 50 625 Td ({}) Tj ET\n",
                "BT /F1 12 Tf 200 625 Td ({}) Tj ET\n",
                "BT /F1 12 Tf 226 625 Td ({}) Tj ET\n",
                "BT /F1 12 Tf 258 625 Td ({}) Tj ET\n",
                "BT /F1 12 Tf 420 625 Td ({}) Tj ET\n",
                "BT /F1 12 Tf 50 600 Td ({}) Tj ET\n",
                "BT /F1 12 Tf 200 600 Td ({}) Tj ET\n",
                "BT /F1 12 Tf 236 600 Td ({}) Tj ET\n",
                "BT /F1 12 Tf 420 600 Td ({}) Tj ET\n",
                "BT /F1 12 Tf 50 575 Td ({}) Tj ET\n",
                "BT /F1 12 Tf 200 575 Td ({}) Tj ET\n",
                "BT /F1 12 Tf 259 575 Td ({}) Tj ET\n",
                "BT /F1 12 Tf 420 575 Td ({}) Tj ET\n",
            ),
            escape_pdf("Kind"),
            escape_pdf("Reference"),
            escape_pdf("Status"),
            escape_pdf("Mixed"),
            escape_pdf("See"),
            escape_pdf("Docs"),
            escape_pdf("for details"),
            escape_pdf("Active"),
            escape_pdf("Dual"),
            escape_pdf("Alpha"),
            escape_pdf("Beta"),
            escape_pdf("OK"),
            escape_pdf("Escaped"),
            escape_pdf("Note | <x>"),
            escape_pdf("Ref"),
            escape_pdf("Safe"),
        );
        let resources = "<< /Font << /F1 3 0 R /F2 4 0 R >> >>";
        let objects: Vec<Vec<u8>> = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [6 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
                .to_vec(),
            format!(
                "<< /Length {} >>\nstream\n{page_content}endstream",
                page_content.len()
            )
            .into_bytes(),
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Resources {resources} /Contents 5 0 R /Annots [7 0 R 8 0 R 9 0 R 10 0 R] >>"
            )
            .into_bytes(),
            format!(
                "<< /Type /Annot /Subtype /Link /Rect [224 622 255 638] /Border [0 0 0] /A << /S /URI /URI ({}) >> >>",
                escape_pdf("https://example.invalid/docs")
            )
            .into_bytes(),
            format!(
                "<< /Type /Annot /Subtype /Link /Rect [198 597 233 613] /Border [0 0 0] /A << /S /URI /URI ({}) >> >>",
                escape_pdf("https://example.invalid/a")
            )
            .into_bytes(),
            format!(
                "<< /Type /Annot /Subtype /Link /Rect [234 597 263 613] /Border [0 0 0] /A << /S /URI /URI ({}) >> >>",
                escape_pdf("https://example.invalid/b")
            )
            .into_bytes(),
            format!(
                "<< /Type /Annot /Subtype /Link /Rect [257 572 281 588] /Border [0 0 0] /A << /S /URI /URI ({}) >> >>",
                escape_pdf("https://example.invalid/ref (1)|x")
            )
            .into_bytes(),
        ];
        let mut pdf_bytes = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n".to_vec();
        let mut offsets = vec![0usize];
        for (idx, obj) in objects.iter().enumerate() {
            offsets.push(pdf_bytes.len());
            pdf_bytes.extend(format!("{} 0 obj\n", idx + 1).into_bytes());
            pdf_bytes.extend(obj);
            pdf_bytes.extend(b"\nendobj\n");
        }
        let xref = pdf_bytes.len();
        pdf_bytes.extend(format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).into_bytes());
        for offset in &offsets[1..] {
            pdf_bytes.extend(format!("{offset:010} 00000 n \n").into_bytes());
        }
        pdf_bytes.extend(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                offsets.len()
            )
            .into_bytes(),
        );

        let mut legacy = InspectReport::default();
        let options = InspectOptions {
            identify: false,
            native_selection: Some(NativeSelection::All),
            ..InspectOptions::default()
        };
        let mut ocr = crate::images::OcrSession::default();
        extract_v2(pdf_bytes, &mut legacy, &options, &mut ocr).expect("extract_v2 succeeds");

        let mut metadata = MetadataReport::default();
        metadata.metadata.status = OperationStatus::Complete;
        let assembled = assemble_output(metadata, legacy, &ExtractOptions::default());
        assert_eq!(assembled.report.status, OperationStatus::Complete);

        let md = assembled.render_markdown_full(true, true);
        assert!(
            md.contains("| Kind | Reference | Status |") && md.contains("| --- | --- | --- |"),
            "expected GFM pipe table header:\n{md}"
        );
        assert!(
            md.contains(
                "| Mixed | See [Docs](https://example.invalid/docs) for details | Active |"
            ),
            "mixed unlinked + linked + unlinked cell failed:\n{md}"
        );
        assert!(
            !md.contains("[See Docs for details]("),
            "plain prefix/suffix around linked span must stay unlinked:\n{md}"
        );
        assert!(
            md.contains(
                "| Dual | [Alpha](https://example.invalid/a) [Beta](https://example.invalid/b) | OK |"
            ),
            "multi-link cell with two distinct destinations failed:\n{md}"
        );
        assert!(
            md.contains(
                "| Escaped | Note \\| &lt;x> [Ref](https://example.invalid/ref%20%281%29%7Cx) | Safe |"
            ),
            "table-cell pipe, angle-bracket, and destination escaping failed:\n{md}"
        );
    }

    /// Verifies [`sort_cell_spans`] and zero-clone [`CellSpan`] word expansion produce
    /// deterministic reading order for multi-row jittered `y` coordinates, non-transitive
    /// staircase edge values, and non-finite floats while preserving mixed cell hyperlinks.
    ///
    /// Accepts no parameters. Exercises both direct [`sort_cell_spans`] permutation invariance
    /// (on 3-cycle coordinates where a naive pair-dependent tolerance comparator is non-transitive,
    /// plus `NaN`/`±inf`/`±0.0` floats) and bbox-based table-cell projection via
    /// [`pdf_page_to_rich_blocks`] and [`crate::rich_projection::render_rich_fragment`].
    /// Panics if sort order depends on input permutation, non-finite coordinates panic, or
    /// multi-row mixed links drift.
    #[test]
    fn pdf_table_cell_sort_is_total_order_on_jittered_rows_and_preserves_mixed_links() {
        use crate::rich_projection::{RichUnitFragment, render_rich_fragment};
        use liteparse::stages::{Block, Cell, PositionedBlock};
        use liteparse::types::{DocumentAnnotation, ParsedPage, Rect, Region, TextItem, WordBox};

        let make_span = |text: &'static str, x: f32, y: f32, orig_idx: usize| CellSpan {
            text,
            x,
            y,
            width: 24.0,
            height: 12.0,
            style: PdfSpanStyle::default(),
            followed_by_space: false,
            had_ws_before: false,
            link: None,
            orig_idx,
        };

        // 1. Classic non-transitive 3-cycle under naive pair-dependent tolerance (tol = 6.0):
        //    B(200, 104) < A(260, 100), C(140, 108) < B(200, 104), A(260, 100) < C(140, 108).
        //    Every permutation must yield the same anchored row-grouped reading order:
        //    Row 1 (anchor y=100): [B, A]; Row 2 (anchor y=108): [C].
        let cycle_base = [
            make_span("R1-right", 260.0, 100.0, 0),
            make_span("R1-left", 200.0, 104.0, 1),
            make_span("R2-left", 140.0, 108.0, 2),
        ];
        for perm in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let mut spans: Vec<CellSpan<'_>> = perm.iter().map(|&i| cycle_base[i]).collect();
            sort_cell_spans(&mut spans);
            let texts: Vec<&str> = spans.iter().map(|s| s.text).collect();
            assert_eq!(
                texts,
                vec!["R1-left", "R1-right", "R2-left"],
                "non-transitive 3-cycle permutation {perm:?} drifted"
            );
        }

        // 2. Non-finite coordinates and tied (x, y) coordinates must never panic and must
        //    preserve deterministic `orig_idx` tie-breaking.
        let mut extreme = vec![
            make_span("nan-b", 10.0, f32::NAN, 5),
            make_span("tie-2", 50.0, 100.0, 4),
            make_span("pos-inf", 20.0, f32::INFINITY, 3),
            make_span("tie-1", 50.0, 100.0, 1),
            make_span("neg-zero", 40.0, -0.0, 2),
            make_span("pos-zero", 60.0, 0.0, 0),
            make_span("neg-inf", 30.0, f32::NEG_INFINITY, 6),
        ];
        sort_cell_spans(&mut extreme);
        let tie_order: Vec<&str> = extreme
            .iter()
            .filter(|s| s.text.starts_with("tie-"))
            .map(|s| s.text)
            .collect();
        assert_eq!(tie_order, vec!["tie-1", "tie-2"]);
        let zero_order: Vec<&str> = extreme
            .iter()
            .filter(|s| s.text.ends_with("-zero"))
            .map(|s| s.text)
            .collect();
        assert_eq!(zero_order, vec!["neg-zero", "pos-zero"]);

        // 3. End-to-end multi-row table cell with slightly jittered `y` values, scrambled
        //    source item/word order, empty `text_item_indices` (forcing bbox collection +
        //    `sort_cell_spans`), word-box expansion without parent `TextItem` cloning, and
        //    mixed linked/unlinked spans across two rows.
        let row2_item = TextItem {
            text: "Check Spec later".to_owned(),
            x: 200.0,
            y: 118.0,
            width: 100.0,
            height: 12.0,
            font_name: Some("Helvetica".to_owned()),
            font_size: Some(12.0),
            words: vec![
                WordBox {
                    text: "later".to_owned(),
                    x: 274.0,
                    y: 120.1,
                    width: 26.0,
                    height: 12.0,
                },
                WordBox {
                    text: "Spec".to_owned(),
                    x: 240.0,
                    y: 117.8,
                    width: 28.0,
                    height: 12.0,
                },
                WordBox {
                    text: "Check".to_owned(),
                    x: 200.0,
                    y: 119.3,
                    width: 34.0,
                    height: 12.0,
                },
            ],
            ..TextItem::default()
        };
        let row1_item = TextItem {
            text: "See Docs now".to_owned(),
            x: 200.0,
            y: 100.0,
            width: 82.0,
            height: 12.0,
            font_name: Some("Helvetica".to_owned()),
            font_size: Some(12.0),
            words: vec![
                WordBox {
                    text: "now".to_owned(),
                    x: 260.0,
                    y: 102.2,
                    width: 22.0,
                    height: 12.0,
                },
                WordBox {
                    text: "Docs".to_owned(),
                    x: 226.0,
                    y: 100.0,
                    width: 28.0,
                    height: 12.0,
                },
                WordBox {
                    text: "See".to_owned(),
                    x: 200.0,
                    y: 101.4,
                    width: 20.0,
                    height: 12.0,
                },
            ],
            ..TextItem::default()
        };

        let make_link_annot =
            |x: f32, y: f32, width: f32, height: f32, uri: &str| DocumentAnnotation {
                subtype: "link".to_owned(),
                contents: None,
                created: None,
                modified: None,
                title: None,
                rect: Some(Rect {
                    x,
                    y,
                    width,
                    height,
                }),
                quadpoint_rects: Vec::new(),
                uri: Some(uri.to_owned()),
            };

        let page = ParsedPage {
            page_number: 1,
            page_label: None,
            page_width: 600.0,
            page_height: 800.0,
            content_bounds: None,
            text: String::new(),
            markdown: String::new(),
            text_items: vec![row2_item, row1_item],
            projected_lines: Vec::new(),
            regions: Region::default(),
            graphics: Vec::new(),
            vector_graphics: None,
            figures: Vec::new(),
            projected_item_frames: Vec::new(),
            model_tables: Vec::new(),
            model_classes: Vec::new(),
            model_blocks: Vec::new(),
            struct_nodes: Vec::new(),
            image_refs: Vec::new(),
            complexity: None,
            annotations: Some(vec![
                make_link_annot(224.0, 98.0, 32.0, 16.0, "https://example.invalid/docs"),
                make_link_annot(238.0, 116.0, 32.0, 16.0, "https://example.invalid/spec"),
            ]),
            form_fields: None,
            structure_tree: None,
            blocks: None,
            ocr_deskew: None,
        };

        let cell_bbox = Rect {
            x: 195.0,
            y: 96.0,
            width: 115.0,
            height: 40.0,
        };
        let blocks = vec![PositionedBlock::unlocated(Block::Table {
            header: Some(vec![Cell::from("Case"), Cell::from("Details")]),
            rows: vec![vec![
                Cell::from("MultiRow"),
                Cell::sourced("See Docs now\nCheck Spec later", cell_bbox, Vec::new()),
            ]],
        })];

        let rich = pdf_page_to_rich_blocks(&page, Some(&blocks));
        let rendered = render_rich_fragment(&RichUnitFragment {
            unit_index: 1,
            blocks: rich,
            notes: Vec::new(),
            suppress_marker: false,
        });

        assert!(
            rendered.contains(
                "| MultiRow | See [Docs](https://example.invalid/docs) now<br>Check [Spec](https://example.invalid/spec) later |"
            ),
            "multi-row jittered table cell should sort deterministically and preserve mixed links:\n{rendered}"
        );
    }
}
