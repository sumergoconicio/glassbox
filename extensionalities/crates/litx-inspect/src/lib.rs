//! Module: glassbox-inspect native file inspection library.
//! File: lib.rs.
//! Responsibility: Expose canonical v2 inspection/extraction and the explicitly transitional content API.
//!
//! Legacy claims retain their source; they are not verified identities.
use serde::Serialize;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::path::PathBuf;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Condvar, Mutex};

#[doc(hidden)]
pub mod anydoc_bridge;
#[doc(hidden)]
pub mod anydoc_render;
mod archive;
mod binary;
pub mod bodymatter;
mod cad;
mod comics;
pub mod csv_export;
mod dbf;
pub mod detect;
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
mod djvu;
mod email;
mod epub;
mod geospatial;
pub mod hashing;
mod images;
mod iwork;
mod iwork_native;
mod json_profile;
#[doc(hidden)]
pub mod legacy_office;
#[doc(hidden)]
pub mod legacy_sheet;
mod markdown;
mod markup;
mod media_and_archives;
pub mod metadata;
#[cfg(not(target_arch = "wasm32"))]
mod mobi;
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub mod models;
mod odf;
mod office;
#[doc(hidden)]
pub mod office_admission;
#[doc(hidden)]
pub mod office_plan;
mod opml;
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
mod parquet;
mod pdf;
mod pdf_gfm;
mod profile;
#[cfg(not(target_arch = "wasm32"))]
mod rar;
pub mod reports;
pub mod reports_v3;
#[doc(hidden)]
pub mod rich_projection;
pub mod selection;
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub mod shape;
mod spreadsheet;
mod subtitles;
mod tables;
mod tabular;
mod text;
mod thumbnail;
pub mod transcript_markdown;
mod web;
mod wordperfect;
mod xml;
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
mod xml_profile;
pub use djvu::{DjvuAnalysis, DjvuPageSignal};
pub use images::{ImageAnalysis, OcrProbe};
pub use iwork::DerivedPreview;
pub use json_profile::JsonProfile;
pub use markdown::Markdown;
pub use parquet::ParquetProfile;
pub use pdf::{PdfAnalysis, PdfGeometry};
pub use reports::ExtractionOutput;
pub use tables::{DocumentTable, TableCell};
pub use tabular::DatasetPreview;
pub use xml_profile::{XmlName, XmlPath, XmlProfile};

/// Explicitly linked libav bindings, never part of the default binary.
#[cfg(feature = "ffmpeg-link")]
pub use ffmpeg_next as linked_ffmpeg;

/// Observable counters for one owned file/OCR work budget.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkBudgetSnapshot {
    /// Maximum simultaneously owned file leases.
    pub limit: usize,
    /// Currently owned file leases.
    pub active: usize,
    /// Highest observed simultaneous file/OCR lease count.
    pub peak_active: usize,
    /// File operations admitted under this budget.
    pub files_started: u64,
    /// File leases released after completion or cancellation.
    pub files_finished: u64,
    /// Recognition operations entered inside a file lease.
    pub ocr_started: u64,
    /// Recognition operations released without unsafe FFI interruption.
    pub ocr_finished: u64,
    /// Whether admission has been permanently cancelled for this session.
    pub cancelled: bool,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
struct WorkBudgetState {
    active: usize,
    peak_active: usize,
    files_started: u64,
    files_finished: u64,
    ocr_started: u64,
    ocr_finished: u64,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
struct WorkBudgetInner {
    limit: usize,
    cancelled: AtomicBool,
    state: Mutex<WorkBudgetState>,
    available: Condvar,
}

/// One clonable concurrency budget shared by every file worker and OCR operation.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub struct SharedWorkBudget {
    inner: Arc<WorkBudgetInner>,
}

#[cfg(not(target_arch = "wasm32"))]
impl SharedWorkBudget {
    /// Creates a budget whose file and nested recognition work shares N slots.
    ///
    /// Accepts a positive total job count. Returns an owned shareable budget,
    /// or an error for zero before any thread, native library, or file is touched.
    pub fn new(limit: usize) -> Result<Self, String> {
        if limit == 0 {
            return Err("shared file/OCR job budget must be positive".into());
        }
        Ok(Self {
            inner: Arc::new(WorkBudgetInner {
                limit,
                cancelled: AtomicBool::new(false),
                state: Mutex::new(WorkBudgetState {
                    active: 0,
                    peak_active: 0,
                    files_started: 0,
                    files_finished: 0,
                    ocr_started: 0,
                    ocr_finished: 0,
                }),
                available: Condvar::new(),
            }),
        })
    }

    /// Acquires one file lease that also authorizes recognition within that file.
    ///
    /// Accepts no parameters. Returns a permit after a slot becomes available,
    /// or None after cancellation. Waiting is condvar-bounded and wakes on release
    /// or cancellation; no nested permit is acquired by OCR.
    pub fn acquire(&self) -> Option<WorkPermit> {
        let mut state = self
            .inner
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        while state.active >= self.inner.limit && !self.is_cancelled() {
            state = self
                .inner
                .available
                .wait(state)
                .unwrap_or_else(|error| error.into_inner());
        }
        if self.is_cancelled() {
            return None;
        }
        state.active += 1;
        state.peak_active = state.peak_active.max(state.active);
        state.files_started = state.files_started.saturating_add(1);
        Some(WorkPermit {
            budget: self.clone(),
            released: false,
        })
    }

    /// Stops new file/recognition admission and wakes every waiting file worker.
    ///
    /// Accepts no parameters. Returns unit after marking the shared session
    /// cancelled while holding the budget mutex so waiting threads cannot miss
    /// the wakeup. Active native work owns its lease until ordinary completion;
    /// no unsafe asynchronous FFI interruption is attempted.
    pub fn cancel(&self) {
        let _state = self
            .inner
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        self.inner.cancelled.store(true, Ordering::Release);
        self.inner.available.notify_all();
    }

    /// Reports whether this session has stopped admitting new work.
    ///
    /// Accepts no parameters. Returns true after cancellation. This atomic read
    /// performs no allocation, blocking, native calls, or failure states.
    pub fn is_cancelled(&self) -> bool {
        self.inner.cancelled.load(Ordering::Acquire)
    }

    /// Captures actual file/OCR ownership counters for resource verification.
    ///
    /// Accepts no parameters. Returns a consistent counter snapshot, recovering
    /// poisoned mutex state so instrumentation cannot panic a completed worker.
    pub fn snapshot(&self) -> WorkBudgetSnapshot {
        let state = self
            .inner
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        WorkBudgetSnapshot {
            limit: self.inner.limit,
            active: state.active,
            peak_active: state.peak_active,
            files_started: state.files_started,
            files_finished: state.files_finished,
            ocr_started: state.ocr_started,
            ocr_finished: state.ocr_finished,
            cancelled: self.is_cancelled(),
        }
    }
}

/// Owned file lease; recognition is a nested activity, not another acquired slot.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub struct WorkPermit {
    budget: SharedWorkBudget,
    released: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl WorkPermit {
    /// Enters local recognition while retaining the parent file's one slot.
    ///
    /// Accepts no parameters. Returns a nested recognition lease, or None when
    /// cancellation arrived before recognition began. An active recognition is
    /// never interrupted and releases its marker during ordinary Drop.
    pub fn recognition(&self) -> Option<OcrPermit> {
        if self.budget.is_cancelled() {
            return None;
        }
        let mut state = self
            .budget
            .inner
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        state.ocr_started = state.ocr_started.saturating_add(1);
        Some(OcrPermit {
            budget: self.budget.clone(),
            released: false,
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for WorkPermit {
    /// Releases the file slot and wakes one waiting worker.
    ///
    /// Accepts the owned permit implicitly. Returns unit after updating actual
    /// ownership counters. Poisoned instrumentation state is recovered; Drop
    /// cannot panic or leave the active count permanently charged.
    fn drop(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        let mut state = self
            .budget
            .inner
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        state.active = state.active.saturating_sub(1);
        state.files_finished = state.files_finished.saturating_add(1);
        drop(state);
        self.budget.inner.available.notify_one();
    }
}

/// Recognition marker held inside an existing [`WorkPermit`].
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub struct OcrPermit {
    budget: SharedWorkBudget,
    released: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for OcrPermit {
    /// Marks ordinary recognition completion without releasing the file lease.
    ///
    /// Accepts the owned marker implicitly. Returns unit after updating the
    /// recognition counter. No thread, model, or native context is destroyed
    /// early, and poisoned instrumentation cannot cause a Drop panic.
    fn drop(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        let mut state = self
            .budget
            .inner
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        state.ocr_finished = state.ocr_finished.saturating_add(1);
    }
}
/// Transitional body-producing options retained until legacy readers migrate to [`reports::InspectOptions`].
#[derive(Debug, Clone)]
pub struct InspectOptions {
    pub identify: bool,
    pub max_tokens: Option<usize>,
    pub max_pages: Option<usize>,
    pub max_chars: usize,
    pub max_units: usize,
    pub thumbnail: Option<PathBuf>,
    pub thumbnail_max_edge: u32,
    pub packet: bool,
    pub probe_ocr: bool,
    #[doc(hidden)]
    pub native_selection: Option<reports::NativeSelection>,
    #[doc(hidden)]
    pub ocr_raster_long_edge: u32,
    #[doc(hidden)]
    pub ocr_language: String,
}

impl Default for InspectOptions {
    /// Creates legacy preview controls without a native-selection override.
    ///
    /// Accepts no parameters. Returns the historical five-unit, 16000-character
    /// defaults and the approved OCR raster edge. No reader or OCR engine runs.
    fn default() -> Self {
        Self {
            identify: false,
            max_tokens: None,
            max_pages: Some(5),
            max_chars: 16_000,
            max_units: 5,
            thumbnail: None,
            thumbnail_max_edge: 320,
            packet: false,
            probe_ocr: false,
            native_selection: None,
            ocr_raster_long_edge: reports::DEFAULT_OCR_RASTER_LONG_EDGE,
            ocr_language: "eng".into(),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct Format {
    pub extension: String,
    pub detected_mime: Option<String>,
    pub detected_name: Option<String>,
    pub bucket: String,
    pub basis: String,
    pub disagreement: bool,
    pub detector: String,
}

#[derive(Debug, Serialize)]
pub struct Claim {
    pub key: String,
    pub value: String,
    pub source: &'static str,
}

#[derive(Debug, Default, Serialize)]
pub struct Counts {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spine_items: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tables: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pages: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sheets: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slides: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub paragraphs: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entries: Option<usize>,
    pub chars: usize,
    pub bytes: u64,
}

#[derive(Debug, Default, Serialize)]
pub struct Text {
    pub tokens: usize,
    pub token_basis: &'static str,
    pub content: String,
    pub truncated: bool,
    pub chars: usize,
    pub origin: String,
}

#[derive(Debug, Serialize)]
pub struct StageError {
    pub stage: &'static str,
    pub message: String,
}

#[derive(Debug, Serialize)]
pub struct Thumbnail {
    pub written_to: PathBuf,
    pub width: u32,
    pub height: u32,
    pub basis: &'static str,
}

#[derive(Debug, Serialize)]
pub struct ArchiveEntry {
    pub name: String,
    pub size: u64,
    pub compressed_size: u64,
    pub timestamp: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct Page {
    pub index: usize,
    pub source_part: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub dpi: Option<u16>,
    pub version: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct Preflight {
    pub page_number: usize,
    pub unit_kind: &'static str,
    pub needs_ocr: bool,
    pub reasons: Vec<String>,
    pub confidence: &'static str,
    pub coverage_available: bool,
}

#[derive(Debug, Serialize)]
pub struct Column {
    pub index: usize,
    pub header: Option<String>,
    pub inferred_type: String,
    pub non_empty_count: usize,
    pub distinct_count: usize,
    pub total_bytes: usize,
    pub max_bytes: usize,
    pub mean_bytes: f64,
    pub avg_prose_score: f64,
    pub is_prose_candidate: bool,
    pub sample_values: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct Sheet {
    #[serde(skip)]
    pub(crate) first_row: Option<Vec<String>>,
    #[serde(skip)]
    pub(crate) first_row_truncated: bool,
    pub preview_rows: Vec<Vec<String>>,
    pub preview_truncated: bool,
    pub headers_preview: Vec<Option<String>>,
    pub name: String,
    pub index: usize,
    pub used_range: Option<String>,
    pub rows: usize,
    pub cols: usize,
    pub cell_count: usize,
    pub non_empty_cells: usize,
    pub formula_count: usize,
    pub merged_ranges: Vec<String>,
    pub is_longest: bool,
    pub columns: Vec<Column>,
}

/// Transitional body-producing report; it is never projected into [`reports::MetadataReport`].
#[derive(Debug, Serialize)]
pub struct InspectReport {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub djvu: Option<DjvuAnalysis>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub derived_preview: Option<DerivedPreview>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dataset: Option<DatasetPreview>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parquet: Option<ParquetProfile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub json: Option<JsonProfile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub xml: Option<XmlProfile>,
    pub source_path: PathBuf,
    pub artifacts: Vec<Artifact>,
    pub markdown: Markdown,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pdf: Option<PdfAnalysis>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image: Option<ImageAnalysis>,
    pub pages: Vec<Page>,
    pub format: Format,
    pub claims: Vec<Claim>,
    pub counts: Counts,
    pub entries: Vec<ArchiveEntry>,
    pub sheets: Vec<Sheet>,
    pub tables: Vec<DocumentTable>,
    pub preflight: Vec<Preflight>,
    pub text: Text,
    pub thumbnail: Option<Thumbnail>,
    pub errors: Vec<StageError>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub packet: Option<serde_json::Value>,
    #[serde(skip)]
    pub(crate) native_headers: Vec<String>,
    #[serde(skip)]
    pub(crate) native_units: Vec<reports::ContentUnit>,
    #[serde(skip)]
    pub(crate) native_unit: reports::NativeUnit,
    #[serde(skip)]
    pub(crate) native_available: reports::QualifiedCount,
    #[serde(skip)]
    pub(crate) rich_companion: Option<rich_projection::RichCompanion>,
    #[serde(skip)]
    pub(crate) structured_diagnostics: Vec<reports::Diagnostic>,
    #[serde(skip)]
    pub(crate) terminal_outcome: Option<office_admission::TerminalOutcome>,
    #[serde(skip)]
    pub(crate) pre_budgeted: bool,
    #[serde(skip)]
    pub(crate) extraction_unsupported: bool,
}

#[derive(Debug, Serialize)]
pub struct Artifact {
    pub kind: &'static str,
    pub path: PathBuf,
}

/// Empty transitional report used by header-only structural readers.
///
/// Accepts no parameters. Returns a report with no content, counts, claims, or
/// artifacts. This constructor performs no I/O and has no failure states.
impl Default for InspectReport {
    fn default() -> Self {
        Self {
            djvu: None,
            derived_preview: None,
            dataset: None,
            parquet: None,
            json: None,
            xml: None,
            source_path: PathBuf::new(),
            artifacts: vec![],
            markdown: Markdown::default(),
            pdf: None,
            image: None,
            pages: vec![],
            format: Format {
                extension: String::new(),
                detected_mime: None,
                detected_name: None,
                bucket: "Other".into(),
                basis: "extension".into(),
                disagreement: false,
                detector: "extension".into(),
            },
            claims: vec![],
            counts: Counts::default(),
            entries: vec![],
            sheets: vec![],
            tables: vec![],
            preflight: vec![],
            text: Text {
                origin: "native".into(),
                token_basis: "whitespace_words",
                ..Text::default()
            },
            thumbnail: None,
            errors: vec![],
            packet: None,
            native_headers: Vec::new(),
            native_units: Vec::new(),
            native_unit: reports::NativeUnit::Unknown,
            native_available: reports::QualifiedCount::default(),
            rich_companion: None,
            structured_diagnostics: Vec::new(),
            terminal_outcome: None,
            pre_budgeted: false,
            extraction_unsupported: false,
        }
    }
}
impl InspectReport {
    pub(crate) fn append_text(&mut self, value: &str, cap: usize) {
        let chars = value.chars().count();
        self.append_counted(value, chars, 1, cap);
    }

    pub(crate) fn append_counted(
        &mut self,
        prefix: &str,
        chars: usize,
        repeats: usize,
        cap: usize,
    ) {
        self.counts.chars = self
            .counts
            .chars
            .saturating_add(chars.saturating_mul(repeats));
        if let Some(copies) = cap.saturating_sub(self.text.chars).checked_div(chars) {
            let copies = repeats.min(copies.saturating_add(1));
            for _ in 0..copies {
                let remaining = cap.saturating_sub(self.text.chars);
                let taken = chars.min(remaining);
                self.text.content.extend(prefix.chars().take(taken));
                self.text.chars += taken;
            }
        }
        self.text.truncated = self.counts.chars > self.text.chars;
    }
    pub(crate) fn error(&mut self, stage: &'static str, message: impl ToString) {
        self.errors.push(StageError {
            stage,
            message: message.to_string(),
        });
    }

    pub fn quick_look(&self) -> String {
        let mut out = format!(
            "{} ({})\n{} bytes, {} chars\n",
            self.format.bucket,
            self.format
                .detected_name
                .as_deref()
                .unwrap_or("extension hint"),
            self.counts.bytes,
            self.counts.chars
        );
        if let Some(pages) = self.counts.pages {
            out.push_str(&format!("{pages} pages\n"));
        }
        for claim in &self.claims {
            out.push_str(&format!(
                "{}: {} [{}]\n",
                claim.key, claim.value, claim.source
            ));
        }
        if let Some(image) = &self.image {
            out.push_str(&format!(
                "image: {}x{}, {} [{}]\n",
                image.width, image.height, image.classification, image.basis
            ));
            if let Some(probe) = &image.probe {
                out.push_str(&format!(
                    "OCR: {} words, mean confidence {:.2} [{}]\n",
                    probe.word_count, probe.mean_confidence, probe.basis
                ));
            }
        }
        out.push_str(&self.text.content);
        for error in &self.errors {
            out.push_str(&format!("\n[{}] {}", error.stage, error.message));
        }
        out
    }
}

/// Default byte-transport input length ceiling on `wasm32` (64 MiB).
pub const DEFAULT_BYTE_MAX_INPUT_BYTES: usize = pdf::DEFAULT_PDF_BYTES_WASM as usize;
/// Maximum byte-transport input length ceiling across native and browser overrides (256 MiB).
pub const MAX_BYTE_INPUT_BYTES: usize = pdf::MAX_PDF_BYTES_WASM_OVERRIDE as usize;

/// Options for byte-backed metadata-only inspection via [`inspect_bytes`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ByteInspectOptions {
    /// Controls full SHA-256 versus sampled fingerprinting above 128 MiB.
    pub hash_policy: hashing::HashPolicy,
    /// Optional per-call byte ceiling (defaults to 64 MiB on `wasm32`, 256 MiB on native; max 256 MiB).
    pub max_input_bytes: Option<usize>,
}

impl Default for ByteInspectOptions {
    /// Creates default byte inspection controls with sampled-above-threshold hashing.
    fn default() -> Self {
        Self {
            hash_policy: hashing::HashPolicy::SampledAboveThreshold,
            max_input_bytes: None,
        }
    }
}

/// Options for byte-backed content extraction via [`extract_bytes`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ByteExtractOptions {
    /// Requested native-unit selection (`All`, `FirstN`, or `Ranges`).
    pub selection: reports::NativeSelection,
    /// Optional whitespace-word token budget.
    pub max_tokens: Option<usize>,
    /// Maximum retained source characters across the extraction (defaults to 64 MiB).
    pub max_chars: usize,
    /// Maximum preview/dataset units retained (defaults to 5).
    pub max_units: usize,
    /// Controls full SHA-256 versus sampled fingerprinting above 128 MiB.
    pub hash_policy: hashing::HashPolicy,
    /// Optional per-call byte ceiling (defaults to 64 MiB on `wasm32`, 256 MiB on native; max 256 MiB).
    pub max_input_bytes: Option<usize>,
}

impl Default for ByteExtractOptions {
    /// Creates full-document byte extraction defaults matching [`reports::ExtractOptions::default`].
    fn default() -> Self {
        Self {
            selection: reports::NativeSelection::All,
            max_tokens: None,
            max_chars: 64 << 20,
            max_units: 5,
            hash_policy: hashing::HashPolicy::SampledAboveThreshold,
            max_input_bytes: None,
        }
    }
}

/// Validates a logical basename supplied to [`inspect_bytes`] or [`extract_bytes`].
///
/// Accepts `filename`. Rejects empty strings, `.`, `..`, ASCII/Windows path separators
/// (`/` or `\`), drive/stream separator `:`, any Unicode control character (including C0/C1
/// controls and NUL), Unicode line separators (`U+2028`, `U+2029`), and names exceeding 1024
/// UTF-8 bytes so logical basename semantics stay identical across Linux, macOS, Windows, and
/// WASM. Returns the validated basename slice or an explanatory error string. Performs no I/O.
pub fn validate_logical_filename(filename: &str) -> Result<&str, String> {
    if filename.is_empty() {
        return Err("logical filename must not be empty".into());
    }
    if filename.len() > 1024 {
        return Err("logical filename exceeds 1024-byte limit".into());
    }
    if filename == "." || filename == ".." {
        return Err("logical filename must be a basename, not `.` or `..`".into());
    }
    if filename.contains('/') || filename.contains('\\') {
        return Err("logical filename must not contain path separators".into());
    }
    if filename.contains(':') {
        return Err("logical filename must not contain drive or stream separator `:`".into());
    }
    if filename
        .chars()
        .any(|ch| ch.is_control() || matches!(ch, '\u{2028}' | '\u{2029}'))
    {
        return Err("logical filename must not contain control characters".into());
    }
    Ok(filename)
}

fn resolve_byte_input_limit(override_limit: Option<usize>) -> Result<usize, String> {
    #[cfg(target_arch = "wasm32")]
    let default_limit = DEFAULT_BYTE_MAX_INPUT_BYTES;
    #[cfg(not(target_arch = "wasm32"))]
    let default_limit = MAX_BYTE_INPUT_BYTES;

    match override_limit {
        None => Ok(default_limit),
        Some(0) => Err("max_input_bytes must be positive".into()),
        Some(n) if n > MAX_BYTE_INPUT_BYTES => Err(format!(
            "max_input_bytes ({n}) exceeds hard ceiling of {MAX_BYTE_INPUT_BYTES} bytes"
        )),
        Some(n) => Ok(n),
    }
}

fn byte_input_error_metadata(filename: &str, code: &str, message: &str) -> reports::MetadataReport {
    let mut report = reports::MetadataReport::default();
    report.metadata.identity.path = PathBuf::from(filename);
    report.metadata.status = reports::OperationStatus::Failed;
    report.metadata.completeness = reports::Completeness::Unavailable;
    report.metadata.diagnostics.push(reports::Diagnostic {
        stage: reports::DiagnosticStage::Input,
        severity: reports::DiagnosticSeverity::Error,
        code: code.to_owned(),
        message: message.to_owned(),
        unit_index: None,
    });
    report
}

/// Inspects identity, format, and structure from borrowed bytes without filesystem access or OCR.
///
/// Accepts raw `bytes`, a logical basename `filename`, and [`ByteInspectOptions`]. Validates
/// `filename` via [`validate_logical_filename`] and enforces input-length bounds before format
/// detection or structural readers run. Uses the validated basename for v3 `file.path` and
/// `file.name`, omits filesystem-only observations, and shares full/sampled digest policies.
/// Returns a finalized [`reports::MetadataReport`].
pub fn inspect_bytes(
    bytes: &[u8],
    filename: &str,
    options: &ByteInspectOptions,
) -> reports::MetadataReport {
    let valid_name = match validate_logical_filename(filename) {
        Ok(name) => name,
        Err(error) => {
            return finalize_public_inspection(byte_input_error_metadata(
                "",
                "invalid_filename",
                &error,
            ));
        }
    };
    let limit = match resolve_byte_input_limit(options.max_input_bytes) {
        Ok(limit) => limit,
        Err(error) => {
            return finalize_public_inspection(byte_input_error_metadata(
                valid_name,
                "invalid_options",
                &error,
            ));
        }
    };
    if bytes.len() > limit {
        return finalize_public_inspection(byte_input_error_metadata(
            valid_name,
            "input_too_large",
            &format!(
                "input length {} bytes exceeds admitted byte limit of {limit} bytes",
                bytes.len()
            ),
        ));
    }
    finalize_public_inspection(metadata::inspect_bytes_with_policy(
        bytes,
        valid_name,
        options.hash_policy,
    ))
}

/// Extracts requested native units from borrowed bytes without filesystem access or local OCR.
///
/// Accepts raw `bytes`, a logical basename `filename`, and [`ByteExtractOptions`]. Validates
/// `filename` and input length before entering metadata inspection and portable format readers
/// (PDF, DOCX/DOC, XLSX/XLSM/XLS/XLSB, PPTX/PPT, ODF, RTF, EPUB, iWork, raster, CSV/TSV, JSON,
/// plain text, and archives). Returns an owned [`reports::ExtractionOutput`] sharing the exact
/// v3 projection, `bodymatter:v1` Markdown renderer, and plain-text renderer as native paths.
pub fn extract_bytes(
    bytes: &[u8],
    filename: &str,
    options: &ByteExtractOptions,
) -> reports::ExtractionOutput {
    let extract_opts = reports::ExtractOptions {
        selection: options.selection.clone(),
        max_tokens: options.max_tokens,
        max_chars: options.max_chars,
        max_units: options.max_units,
        thumbnail: None,
        ocr: reports::OcrOptions {
            enabled: false,
            ..reports::OcrOptions::default()
        },
        budget: reports::SessionBudget::default(),
    };
    let valid_name = match validate_logical_filename(filename) {
        Ok(name) => name,
        Err(error) => {
            let meta = byte_input_error_metadata("", "invalid_filename", &error);
            let mut legacy = InspectReport::default();
            legacy.error("input", error);
            return reports::ExtractionOutput::from_report(selection::assemble(
                meta,
                legacy,
                &extract_opts,
            ));
        }
    };
    let limit = match resolve_byte_input_limit(options.max_input_bytes) {
        Ok(limit) => limit,
        Err(error) => {
            let meta = byte_input_error_metadata(valid_name, "invalid_options", &error);
            let mut legacy = InspectReport {
                source_path: PathBuf::from(valid_name),
                ..InspectReport::default()
            };
            legacy.error("input", error);
            return reports::ExtractionOutput::from_report(selection::assemble(
                meta,
                legacy,
                &extract_opts,
            ));
        }
    };
    if bytes.len() > limit {
        let message = format!(
            "input length {} bytes exceeds admitted byte limit of {limit} bytes",
            bytes.len()
        );
        let meta = byte_input_error_metadata(valid_name, "input_too_large", &message);
        let mut legacy = InspectReport {
            source_path: PathBuf::from(valid_name),
            ..InspectReport::default()
        };
        legacy.error("input", message);
        return reports::ExtractionOutput::from_report(selection::assemble(
            meta,
            legacy,
            &extract_opts,
        ));
    }

    let mut metadata = metadata::inspect_bytes_with_policy(bytes, valid_name, options.hash_policy);
    let prep_or_detect_failed = metadata.metadata.diagnostics.iter().any(|diagnostic| {
        diagnostic.severity == reports::DiagnosticSeverity::Error
            && matches!(
                diagnostic.stage,
                reports::DiagnosticStage::Input
                    | reports::DiagnosticStage::Hashing
                    | reports::DiagnosticStage::Detection
            )
    });
    let inspect_only_model_or_arrow =
        !prep_or_detect_failed && is_inspect_only_model_or_arrow_format(&metadata.metadata.format);
    let confirmed_encrypted = if !prep_or_detect_failed && !inspect_only_model_or_arrow {
        office_admission::check_encryption_readiness(metadata.metadata.encryption).err()
    } else {
        None
    };
    let unsupported_format = !prep_or_detect_failed
        && !inspect_only_model_or_arrow
        && confirmed_encrypted.is_none()
        && metadata.metadata.status != reports::OperationStatus::Failed
        && metadata.metadata.extraction_support == reports::SupportStatus::Unsupported;

    let mut legacy = if prep_or_detect_failed {
        let mut rejected = InspectReport {
            source_path: PathBuf::from(valid_name),
            ..InspectReport::default()
        };
        rejected.error("input", "input was rejected before extraction");
        rejected
    } else if inspect_only_model_or_arrow {
        metadata.metadata.extraction_support = reports::SupportStatus::IdentificationOnly;
        let mut stopped = InspectReport {
            source_path: PathBuf::from(valid_name),
            ..InspectReport::default()
        };
        selection::unsupported(&mut stopped);
        stopped
    } else if let Some(ref outcome) = confirmed_encrypted {
        let mut stopped = InspectReport {
            source_path: PathBuf::from(valid_name),
            ..InspectReport::default()
        };
        if matches!(
            metadata.metadata.extraction_support,
            reports::SupportStatus::IdentificationOnly | reports::SupportStatus::Unsupported
        ) {
            selection::unsupported(&mut stopped);
        } else {
            stopped.error("encryption", outcome.message());
        }
        stopped
    } else if unsupported_format {
        let mut stopped = InspectReport {
            source_path: PathBuf::from(valid_name),
            ..InspectReport::default()
        };
        selection::unsupported(&mut stopped);
        stopped
    } else {
        let legacy_options = InspectOptions {
            identify: false,
            max_tokens: options.max_tokens,
            max_pages: None,
            max_chars: options.max_chars,
            max_units: options.max_units,
            native_selection: Some(options.selection.clone()),
            ..InspectOptions::default()
        };
        extract_from_bytes_inner(
            bytes,
            valid_name,
            &metadata.metadata.format,
            metadata.metadata.encryption,
            &legacy_options,
        )
    };

    let reader_confirmed_encrypted = legacy
        .terminal_outcome
        .as_ref()
        .is_some_and(office_admission::TerminalOutcome::is_confirmed_encrypted);
    if metadata.metadata.extraction_support == reports::SupportStatus::IdentificationOnly {
        legacy.errors.clear();
        legacy.structured_diagnostics.clear();
        legacy.terminal_outcome = None;
        selection::unsupported(&mut legacy);
    } else if legacy.dataset.is_some() || legacy.json.is_some() || legacy.xml.is_some() {
        selection::dataset_fallback(&mut legacy, &options.selection);
    }
    let mut assembled = selection::assemble_output(metadata, legacy, &extract_opts);
    if reader_confirmed_encrypted {
        assembled.report.metadata.encryption = reports::EncryptionStatus::EncryptedInaccessible;
    }
    if let Some(outcome) = confirmed_encrypted
        && !matches!(
            assembled.report.metadata.extraction_support,
            reports::SupportStatus::IdentificationOnly | reports::SupportStatus::Unsupported
        )
    {
        assembled.report.status =
            outcome.operation_status(!assembled.report.content.units.is_empty());
        assembled
            .report
            .diagnostics
            .retain(|diagnostic| diagnostic.code != "encryption");
        assembled
            .report
            .diagnostics
            .push(outcome.to_diagnostic(None));
    }
    if inspect_only_model_or_arrow
        && assembled.report.status == reports::OperationStatus::Unsupported
    {
        assembled.report.diagnostics.push(reports::Diagnostic {
            stage: reports::DiagnosticStage::Extraction,
            severity: reports::DiagnosticSeverity::Info,
            code: "extract_unsupported_format".to_owned(),
            message:
                "format is metadata-only (identification_only); content extraction is unsupported"
                    .to_owned(),
            unit_index: None,
        });
    }
    assembled
}

/// Transport-neutral extraction dispatch over borrowed bytes (native and WASM).
fn extract_from_bytes_inner(
    bytes: &[u8],
    filename: &str,
    verified_format: &reports::FormatIdentity,
    encryption_status: reports::EncryptionStatus,
    options: &InspectOptions,
) -> InspectReport {
    let logical_path = PathBuf::from(filename);
    let extension = detect::extension_from_basename(filename);
    let mut report = InspectReport {
        source_path: logical_path,
        format: Format {
            extension: verified_format.extension.clone(),
            detected_mime: verified_format.detected_mime.clone(),
            detected_name: verified_format.detected_name.clone(),
            bucket: verified_format.bucket.clone(),
            basis: verified_format.basis.clone(),
            disagreement: verified_format.disagreement,
            detector: verified_format.detector.clone(),
        },
        ..InspectReport::default()
    };
    report.counts.bytes = bytes.len() as u64;

    if report.format.detected_mime.as_deref() == Some("application/pdf")
        || (report.format.basis == "extension" && extension == "pdf")
    {
        pdf::inspect_bytes(bytes, &mut report, options);
    } else if report.format.bucket == "Images" {
        let mime = report.format.detected_mime.as_deref().unwrap_or("");
        if metadata::is_supported_raster_format(
            mime,
            &report.format.extension,
            &report.format.basis,
        ) {
            images::inspect_bytes(bytes, &mut report, options);
        } else if options.native_selection.is_some() {
            selection::unsupported(&mut report);
        }
    } else if options.native_selection.is_some() && is_modern_xlsx_or_xlsm(&report.format) {
        if let Err(error) = spreadsheet::xlsx_from_reader(
            std::io::Cursor::new(bytes),
            bytes.len() as u64,
            &mut report,
            options,
        ) && !report.errors.iter().any(|e| e.stage == "selection")
        {
            report.error("office", error);
        }
    } else if options.native_selection.is_some() && is_modern_ods(&report.format) {
        if let Err(error) = spreadsheet::ods_from_reader(
            std::io::Cursor::new(bytes),
            bytes.len() as u64,
            &mut report,
            options,
        ) && !report.errors.iter().any(|e| e.stage == "selection")
        {
            report.error("office", error);
        }
    } else if options.native_selection.is_some()
        && let Some(anydoc_format) = anydoc_bridge::AssignedAnydocFormat::from_metadata(&report)
    {
        match office_admission::AdmittedSource::from_bytes(bytes, filename) {
            Ok(admitted) => extract_anydoc_into_report(
                admitted,
                anydoc_format,
                encryption_status,
                &mut report,
                options,
            ),
            Err(terminal) => {
                report
                    .structured_diagnostics
                    .push(terminal.to_diagnostic(None));
                report.terminal_outcome = Some(terminal);
            }
        }
    } else if report.format.detected_mime.as_deref().is_some_and(|mime| {
        mime == "application/zip"
            || mime == "application/epub+zip"
            || mime.starts_with("application/vnd.openxmlformats-officedocument.")
            || mime.starts_with("application/vnd.oasis.opendocument.")
            || mime.eq_ignore_ascii_case("application/vnd.ms-excel.sheet.macroEnabled.12")
            || mime.starts_with("application/vnd.apple.")
    }) || (report.format.basis == "extension"
        && matches!(
            report.format.extension.as_str(),
            "zip"
                | "cbz"
                | "epub"
                | "docx"
                | "xlsx"
                | "xlsm"
                | "pptx"
                | "odt"
                | "ods"
                | "odp"
                | "pages"
                | "numbers"
                | "key"
        ))
    {
        match archive::Archive::open_reader(
            std::io::Cursor::new(bytes),
            bytes.len() as u64,
            &mut report,
        ) {
            Ok(mut archive) => {
                let handled = office::inspect(&mut archive, &mut report, options)
                    || epub::inspect(&mut archive, &mut report, options)
                    || iwork::inspect(&mut archive, &mut report, options)
                    || comics::cbz(&mut archive, &mut report, options);
                if !handled {
                    office::identify(&mut report, "zip", "application/zip", "ZIP");
                }
                archive::summarize(&mut report, options);
            }
            Err(error) => report.error("archive", error),
        }
    } else if report.format.basis == "extension" && matches!(extension.as_str(), "csv" | "tsv")
        || matches!(
            report.format.detected_mime.as_deref(),
            Some("text/csv" | "text/tab-separated-values")
        )
    {
        tabular::csv_from_reader(std::io::Cursor::new(bytes), &mut report, options);
    } else if report.format.detected_mime.as_deref() == Some("application/json")
        || (report.format.basis == "extension" && extension == "json")
    {
        json_profile::inspect_bytes(bytes, &mut report, options);
    } else if report.format.detected_mime.as_deref() == Some("application/vnd.ms-outlook")
        || (report.format.basis == "extension" && extension == "msg")
    {
        email::extract_msg_bytes(bytes, &mut report, options);
    } else if report.format.detected_mime.as_deref() == Some("message/rfc822")
        || (report.format.basis == "extension" && extension == "eml")
    {
        email::extract_eml_bytes(bytes, &mut report, options);
    } else if matches!(
        report.format.detected_mime.as_deref(),
        Some("text/html" | "application/xhtml+xml")
    ) || ((report.format.basis == "extension"
        || matches!(
            report.format.detected_mime.as_deref(),
            Some("application/xml" | "text/xml")
        ))
        && matches!(extension.as_str(), "html" | "htm" | "xhtml" | "xht"))
    {
        web::extract_html_bytes(bytes, &mut report, options);
    } else if report.format.detected_mime.as_deref() == Some("multipart/related")
        || (report.format.basis == "extension" && matches!(extension.as_str(), "mhtml" | "mht"))
    {
        web::extract_mhtml_bytes(bytes, &mut report, options);
    } else if report.format.detected_mime.as_deref() == Some("text/x-opml")
        || ((report.format.basis == "extension"
            || matches!(
                report.format.detected_mime.as_deref(),
                Some("application/xml" | "text/xml")
            ))
            && extension == "opml")
    {
        opml::extract_opml_bytes(bytes, &mut report, options);
    } else if matches!(
        report.format.detected_mime.as_deref(),
        Some("text/vtt" | "application/x-subrip")
    ) || (report.format.basis == "extension"
        && matches!(extension.as_str(), "vtt" | "srt"))
    {
        subtitles::extract_subtitle_bytes(bytes, &extension, &mut report, options);
    } else if report.format.basis == "extension"
        && let Some(dialect) = markup::MarkupDialect::from_extension(&extension)
    {
        markup::extract_markup_bytes(bytes, dialect, &mut report, options);
    } else if report.format.basis == "extension"
        && matches!(report.format.bucket.as_str(), "Text" | "Source Code")
    {
        text::inspect_bytes(bytes, &mut report, options);
    }

    if report.sheets.iter().any(|s| s.preview_truncated) {
        report.text.truncated = true;
    }
    if let Some(dataset) = &report.dataset {
        report.text.truncated |= dataset.has_more || dataset.values_truncated;
    }
    if !report.pre_budgeted
        && let Some(budget) = options.token_budget()
        && truncate_words(&mut report.text.content, budget)
    {
        report.text.chars = report.text.content.chars().count();
        report.text.truncated = true;
    }
    report.text.tokens = report.text.content.split_whitespace().count();
    markdown::finish(&mut report, options);
    report
}

/// Inspects identity and structure without body extraction or OCR.
///
/// Accepts a source path and metadata-only options. Returns a
/// [`reports::MetadataReport`] using [`hashing::HashPolicy::SampledAboveThreshold`].
/// Input, hashing, structural, and artifact failures are qualified inside the
/// report rather than returned as Rust errors.
#[cfg(not(target_arch = "wasm32"))]
pub fn inspect(path: &Path, options: &reports::InspectOptions) -> reports::MetadataReport {
    inspect_with_policy(path, options, hashing::HashPolicy::SampledAboveThreshold)
}

/// Inspects identity and structure with an explicit [`hashing::HashPolicy`].
///
/// Accepts a source path, metadata-only options, and a hash policy controlling
/// full SHA-256 versus sampled fingerprinting. Returns a [`reports::MetadataReport`].
/// Budget, input, hashing, structural, and artifact failures are qualified in diagnostics.
#[cfg(not(target_arch = "wasm32"))]
pub fn inspect_with_policy(
    path: &Path,
    options: &reports::InspectOptions,
    policy: hashing::HashPolicy,
) -> reports::MetadataReport {
    match Inspector::with_budget(&options.budget) {
        Ok(inspector) => inspector.with_hash_policy(policy).inspect(path, options),
        Err(error) => finalize_public_inspection(unadmitted_metadata(path, &error)),
    }
}

/// Finalizes inspection-only support semantics and structured inert advice.
///
/// Accepts a metadata report from the dedicated no-body reader. Returns the
/// report with successful identification-only inspection distinguished from
/// unsupported extraction and with exact argument-vector advice where useful.
/// Missing Unicode path representation suppresses advice rather than lossy
/// reconstruction; no command is executed and no credentials are introduced.
fn finalize_public_inspection(mut report: reports::MetadataReport) -> reports::MetadataReport {
    if report.metadata.extraction_support == reports::SupportStatus::IdentificationOnly
        && report.metadata.status == reports::OperationStatus::Unsupported
        && report.metadata.completeness == reports::Completeness::Exact
    {
        report.metadata.status = reports::OperationStatus::Complete;
    }
    if !report.metadata.advice.is_empty() {
        return report;
    }
    let Some(path) = report.metadata.identity.path.to_str() else {
        return report;
    };
    let advice = match report.metadata.extraction_support {
        reports::SupportStatus::Supported
            if report.metadata.encryption != reports::EncryptionStatus::EncryptedInaccessible =>
        {
            Some(reports::Advice {
                operation: reports::AdviceOperation::Extract,
                arguments: vec!["extract".to_owned(), path.to_owned()],
                reason: "Native extraction is supported; encryption, OCR need, safety limits, and cost remain separate observations.".to_owned(),
                cost: reports::AdviceCost::Unknown,
            })
        }
        reports::SupportStatus::IdentificationOnly => Some(reports::Advice {
            operation: reports::AdviceOperation::Inspect,
            arguments: vec!["inspect".to_owned(), path.to_owned()],
            reason: "Identification is available, but content extraction is unsupported; retain this metadata-only operation.".to_owned(),
            cost: reports::AdviceCost::Unknown,
        }),
        _ => None,
    };
    report.metadata.advice.extend(advice);
    report
}

/// Extracts exactly the requested native units into a canonical report.
///
/// Accepts a source path and extraction controls. Returns separate metadata,
/// selected content, provenance, and coverage using
/// [`hashing::HashPolicy::SampledAboveThreshold`]. Input, parser, selection,
/// safety, and local OCR failures are qualified in report diagnostics.
#[cfg(not(target_arch = "wasm32"))]
pub fn extract(path: &Path, options: &reports::ExtractOptions) -> reports::ExtractReport {
    extract_with_policy(path, options, hashing::HashPolicy::SampledAboveThreshold)
}

/// Extracts requested native units into an owned [`reports::ExtractionOutput`]
/// carrying both the canonical report and any private rich Markdown companion.
///
/// Accepts a source path and extraction controls. Uses
/// [`hashing::HashPolicy::SampledAboveThreshold`]. Returns an owned
/// [`reports::ExtractionOutput`]; all operational failures remain qualified in
/// report diagnostics.
#[cfg(not(target_arch = "wasm32"))]
pub fn extract_output(path: &Path, options: &reports::ExtractOptions) -> reports::ExtractionOutput {
    extract_output_with_policy(path, options, hashing::HashPolicy::SampledAboveThreshold)
}

/// Extracts requested native units using an explicit [`hashing::HashPolicy`].
///
/// Accepts a source path, extraction controls, and a hash policy controlling
/// full SHA-256 versus sampled fingerprinting for the embedded metadata block.
/// Returns a canonical [`reports::ExtractReport`]; all operational failures remain
/// qualified in report diagnostics.
#[cfg(not(target_arch = "wasm32"))]
pub fn extract_with_policy(
    path: &Path,
    options: &reports::ExtractOptions,
    policy: hashing::HashPolicy,
) -> reports::ExtractReport {
    extract_output_with_policy(path, options, policy).into_report()
}

/// Extracts requested native units with explicit rich-companion ownership using an
/// explicit [`hashing::HashPolicy`].
///
/// Accepts a source path, extraction controls, and a hash policy controlling
/// full SHA-256 versus sampled fingerprinting for the embedded metadata block.
/// Returns an owned [`reports::ExtractionOutput`] whose private rich companion
/// is bound directly to the returned value's lifetime; all operational failures
/// remain qualified in report diagnostics.
#[cfg(not(target_arch = "wasm32"))]
pub fn extract_output_with_policy(
    path: &Path,
    options: &reports::ExtractOptions,
    policy: hashing::HashPolicy,
) -> reports::ExtractionOutput {
    match Inspector::with_budget(&options.budget) {
        Ok(inspector) => inspector
            .with_hash_policy(policy)
            .extract_output(path, options),
        Err(error) => unadmitted_extract_output(path, options, &error),
    }
}

/// Runs the transitional body-producing reader for explicit compatibility callers.
///
/// Accepts a source path and legacy content controls. Returns the legacy report
/// with bounded native content. Filesystem, parser, and renderer failures are
/// recorded in `report.errors`; canonical callers use `extract`.
#[cfg(not(target_arch = "wasm32"))]
pub fn extract_transitional(path: &Path, options: &InspectOptions) -> InspectReport {
    Inspector::default().extract_transitional(path, options)
}

/// Per-worker session with content-free inspection and explicitly owned native work.
///
/// Each operation owns one shared file lease and performs zero local OCR.
#[cfg(not(target_arch = "wasm32"))]
pub struct Inspector {
    ocr: images::OcrSession,
    hash_policy: hashing::HashPolicy,
}

#[cfg(not(target_arch = "wasm32"))]
impl Default for Inspector {
    /// Creates a sequential inspector with no loaded OCR model.
    fn default() -> Self {
        Self {
            ocr: images::OcrSession::default(),
            hash_policy: hashing::HashPolicy::SampledAboveThreshold,
        }
    }
}

/// Builds a failed metadata report without entering the file reader.
#[cfg(not(target_arch = "wasm32"))]
fn unadmitted_metadata(path: &Path, message: &str) -> reports::MetadataReport {
    let mut report = reports::MetadataReport::default();
    report.metadata.identity.path = path.to_path_buf();
    report.metadata.status = reports::OperationStatus::Failed;
    report.metadata.completeness = reports::Completeness::Partial;
    report.metadata.diagnostics.push(reports::Diagnostic {
        stage: reports::DiagnosticStage::Internal,
        severity: reports::DiagnosticSeverity::Error,
        code: "file_work_not_admitted".into(),
        message: message.to_owned(),
        unit_index: None,
    });
    report
}

/// Builds a failed extraction output without entering the file reader.
#[cfg(not(target_arch = "wasm32"))]
fn unadmitted_extract_output(
    path: &Path,
    options: &reports::ExtractOptions,
    message: &str,
) -> reports::ExtractionOutput {
    let metadata = unadmitted_metadata(path, message);
    let mut legacy = InspectReport {
        source_path: path.to_path_buf(),
        ..InspectReport::default()
    };
    legacy.error("work_budget", message);
    reports::ExtractionOutput::from_report(selection::assemble(metadata, legacy, options))
}

#[cfg(not(target_arch = "wasm32"))]
impl Inspector {
    /// Creates one worker session from public queue and job controls.
    ///
    /// Accepts a session budget. Returns an inspector sharing the declared
    /// positive file/OCR slots, or an error for zero before any file is opened.
    pub fn with_budget(budget: &reports::SessionBudget) -> Result<Self, String> {
        Ok(Self::with_shared_budget(SharedWorkBudget::new(
            budget.shared_job_slots,
        )?))
    }

    /// Creates one worker session attached to the batch's actual shared budget.
    ///
    /// Accepts a clone of the owned budget. Returns an inspector whose lazy OCR
    /// model and active file lease stay within this worker/session, defaulting to
    /// [`hashing::HashPolicy::SampledAboveThreshold`]. No model loads.
    pub fn with_shared_budget(budget: SharedWorkBudget) -> Self {
        Self {
            ocr: images::OcrSession::with_budget(budget),
            hash_policy: hashing::HashPolicy::SampledAboveThreshold,
        }
    }

    /// Configures whether this inspector streams full SHA-256 digests above the default size threshold.
    ///
    /// Accepts `full_hash` (`true` selects [`hashing::HashPolicy::Full`]; `false`
    /// selects [`hashing::HashPolicy::SampledAboveThreshold`]). Returns `self`
    /// for builder chaining without performing I/O or loading models.
    pub fn with_full_hash(mut self, full_hash: bool) -> Self {
        self.hash_policy = if full_hash {
            hashing::HashPolicy::Full
        } else {
            hashing::HashPolicy::SampledAboveThreshold
        };
        self
    }

    /// Configures an explicit [`hashing::HashPolicy`] on this inspector session.
    ///
    /// Accepts a hash policy. Returns `self` for builder chaining without
    /// performing I/O or changing the shared work budget.
    pub fn with_hash_policy(mut self, policy: hashing::HashPolicy) -> Self {
        self.hash_policy = policy;
        self
    }

    /// Returns the active [`hashing::HashPolicy`] configured on this inspector.
    ///
    /// Accepts `&self`. Returns the current hash policy. Performs no I/O.
    pub fn hash_policy(&self) -> hashing::HashPolicy {
        self.hash_policy
    }

    /// Inspects one file under the shared lease without body extraction or OCR.
    ///
    /// Accepts a source path and metadata options. Returns a typed metadata report
    /// honoring this inspector's configured [`hashing::HashPolicy`]; cancellation,
    /// input, hashing, and structural failures remain diagnostics.
    pub fn inspect(
        &mut self,
        path: &Path,
        options: &reports::InspectOptions,
    ) -> reports::MetadataReport {
        if !self.ocr.begin_file() {
            return finalize_public_inspection(unadmitted_metadata(
                path,
                "operation cancelled before file admission",
            ));
        }
        let report = if self.hash_policy == hashing::HashPolicy::SampledAboveThreshold {
            metadata::inspect(path, options)
        } else {
            metadata::inspect_with_policy(path, options, self.hash_policy)
        };
        self.ocr.end_file();
        finalize_public_inspection(report)
    }

    /// Inspects an already-admitted [`hashing::PinnedInspectSource`] under the shared lease
    /// without reopening its logical pathname or running body extraction/OCR.
    ///
    /// Accepts a validated [`hashing::PinnedInspectSource`] (from anchored regular-file
    /// admission or [`hashing::open_admitted_hf_snapshot_leaf`]) and metadata-only
    /// [`reports::InspectOptions`]. Hashes directly from the pinned file descriptor under this
    /// inspector's configured [`hashing::HashPolicy`], reuses that same handle through format
    /// detection and structural readers, and verifies post-read identity and any original
    /// Hugging Face snapshot link binding. Returns a finalized [`reports::MetadataReport`].
    pub fn inspect_pinned_source(
        &mut self,
        source: hashing::PinnedInspectSource,
        options: &reports::InspectOptions,
    ) -> reports::MetadataReport {
        if !self.ocr.begin_file() {
            return finalize_public_inspection(unadmitted_metadata(
                source.path(),
                "operation cancelled before file admission",
            ));
        }
        let report = metadata::inspect_pinned_source_with_policy(source, options, self.hash_policy);
        self.ocr.end_file();
        finalize_public_inspection(report)
    }

    /// Extracts native units through the canonical reader and owned OCR session,
    /// returning an owned [`reports::ExtractionOutput`] with explicit rich-companion
    /// ownership.
    ///
    /// Accepts a source path and extraction controls. Admits regular files once through
    /// no-follow opening and carries that single pinned descriptor across metadata hashing,
    /// format detection, and container extraction without reopening the pathname. Returns an
    /// owned [`reports::ExtractionOutput`] carrying both the canonical report and any private
    /// rich Markdown companion. Rejected inputs fail at the metadata stage and never reach
    /// native readers; operational failures remain diagnostics.
    pub fn extract_output(
        &mut self,
        path: &Path,
        options: &reports::ExtractOptions,
    ) -> reports::ExtractionOutput {
        if !self.ocr.begin_file() {
            return unadmitted_extract_output(
                path,
                options,
                "operation cancelled before file admission",
            );
        }
        let meta_options = reports::InspectOptions {
            thumbnail: options.thumbnail.clone(),
            ..reports::InspectOptions::default()
        };
        let (metadata, expected_observation, pinned_source) =
            match hashing::admit_regular_file(path) {
                Ok(pinned) => match pinned.to_inspect_source() {
                    Ok(inspect_source) => {
                        let expected = Some(pinned.identity_observation());
                        let metadata = metadata::inspect_pinned_source_with_policy(
                            inspect_source,
                            &meta_options,
                            self.hash_policy,
                        );
                        (metadata, expected, Some(pinned))
                    }
                    Err(_) => {
                        let (metadata, expected) = metadata::inspect_with_policy_and_observation(
                            path,
                            &meta_options,
                            self.hash_policy,
                        );
                        (metadata, expected, None)
                    }
                },
                Err(_) => {
                    let (metadata, expected) = metadata::inspect_with_policy_and_observation(
                        path,
                        &meta_options,
                        self.hash_policy,
                    );
                    (metadata, expected, None)
                }
            };
        let verified_format = metadata.metadata.format.clone();
        let encryption_status = metadata.metadata.encryption;
        self.extract_after_metadata(
            metadata,
            expected_observation,
            pinned_source,
            options,
            |path, pinned, legacy_options, ocr| {
                inspect_with_verified_pinned_session(
                    path,
                    pinned,
                    Some(&verified_format),
                    encryption_status,
                    legacy_options,
                    ocr,
                )
            },
        )
    }

    /// Extracts native units through the canonical reader and owned OCR session.
    ///
    /// Accepts a source path and extraction controls. Delegates to
    /// [`Self::extract_output`] and returns its canonical [`reports::ExtractReport`]
    /// for report-only Rust callers. Rejected inputs fail at the metadata stage and
    /// operational failures remain diagnostics.
    pub fn extract(
        &mut self,
        path: &Path,
        options: &reports::ExtractOptions,
    ) -> reports::ExtractReport {
        self.extract_output(path, options).into_report()
    }

    /// Extracts native units directly from an already-admitted [`office_admission::PinnedSource`]
    /// under the shared file lease without reopening its pathname, returning an owned
    /// [`reports::ExtractionOutput`] carrying any private rich Markdown companion.
    ///
    /// Accepts a validated [`office_admission::PinnedSource`] and [`reports::ExtractOptions`].
    /// Hashes and inspects metadata on a cloned rewound handle, carries the same pinned descriptor
    /// into [`Self::extract_after_metadata`], and always releases the active file lease before
    /// returning [`reports::ExtractionOutput`]. Cancellation and admission failures remain diagnostics.
    #[doc(hidden)]
    pub fn extract_pinned_source_output(
        &mut self,
        source: office_admission::PinnedSource,
        options: &reports::ExtractOptions,
    ) -> reports::ExtractionOutput {
        if !self.ocr.begin_file() {
            return unadmitted_extract_output(
                source.path(),
                options,
                "operation cancelled before file admission",
            );
        }
        let meta_options = reports::InspectOptions {
            thumbnail: options.thumbnail.clone(),
            ..reports::InspectOptions::default()
        };
        let pinned = source.into_pinned_file();
        let inspect_source = match pinned.to_inspect_source() {
            Ok(inspect_source) => inspect_source,
            Err(error) => {
                self.ocr.end_file();
                return unadmitted_extract_output(
                    pinned.path(),
                    options,
                    &format!("failed to clone pinned source handle: {error}"),
                );
            }
        };
        let expected_observation = Some(pinned.identity_observation());
        let metadata = metadata::inspect_pinned_source_with_policy(
            inspect_source,
            &meta_options,
            self.hash_policy,
        );
        let verified_format = metadata.metadata.format.clone();
        let encryption_status = metadata.metadata.encryption;
        self.extract_after_metadata(
            metadata,
            expected_observation,
            Some(pinned),
            options,
            |path, pinned, legacy_options, ocr| {
                inspect_with_verified_pinned_session(
                    path,
                    pinned,
                    Some(&verified_format),
                    encryption_status,
                    legacy_options,
                    ocr,
                )
            },
        )
    }

    /// Extracts native units directly from an already-admitted [`office_admission::PinnedSource`]
    /// under the shared file lease without reopening its pathname.
    ///
    /// Accepts a validated [`office_admission::PinnedSource`] and [`reports::ExtractOptions`].
    /// Delegates to [`Self::extract_pinned_source_output`] and returns its canonical
    /// [`reports::ExtractReport`]. Cancellation and admission failures remain diagnostics.
    #[doc(hidden)]
    pub fn extract_pinned_source(
        &mut self,
        source: office_admission::PinnedSource,
        options: &reports::ExtractOptions,
    ) -> reports::ExtractReport {
        self.extract_pinned_source_output(source, options)
            .into_report()
    }

    /// Completes extraction after metadata inspection, short-circuiting before `legacy_reader`
    /// whenever source preparation, hashing/rewind, or detection failed, when encryption is
    /// confirmed inaccessible, or when the format is inspect-only (AI models, Apache Arrow /
    /// Feather, or explicitly unsupported templates such as XLTX/XLTM/OTS).
    ///
    /// Accepts the metadata-stage [`reports::MetadataReport`], optional initial
    /// [`hashing::IdentityObservation`], optional admitted [`hashing::PinnedFile`],
    /// [`reports::ExtractOptions`], and `legacy_reader` (`inspect_with_verified_pinned_session`
    /// in production). Releases the active file lease before assembly and returns the finalized
    /// [`reports::ExtractionOutput`]. Never panics.
    fn extract_after_metadata(
        &mut self,
        mut metadata: reports::MetadataReport,
        expected_observation: Option<hashing::IdentityObservation>,
        pinned_source: Option<hashing::PinnedFile>,
        options: &reports::ExtractOptions,
        legacy_reader: impl FnOnce(
            &Path,
            Option<&hashing::PinnedFile>,
            &InspectOptions,
            &mut images::OcrSession,
        ) -> InspectReport,
    ) -> reports::ExtractionOutput {
        let validated_path = metadata.metadata.identity.path.clone();
        // A source-preparation, hashing/rewind, or detection failure already
        // failed the metadata stage; it must never reach legacy native readers,
        // whose own path opens would bypass the pinned-handle checks.
        let prep_or_detect_failed = metadata.metadata.diagnostics.iter().any(|diagnostic| {
            diagnostic.severity == reports::DiagnosticSeverity::Error
                && matches!(
                    diagnostic.stage,
                    reports::DiagnosticStage::Input
                        | reports::DiagnosticStage::Hashing
                        | reports::DiagnosticStage::Detection
                )
        });
        // Inspect-only AI models and Apache Arrow / Feather formats never enter
        // legacy content readers: stop early with empty content units and
        // `identification_only` readiness while preserving any metadata-stage failure.
        let inspect_only_model_or_arrow = !prep_or_detect_failed
            && is_inspect_only_model_or_arrow_format(&metadata.metadata.format);
        let confirmed_encrypted = if !prep_or_detect_failed && !inspect_only_model_or_arrow {
            office_admission::check_encryption_readiness(metadata.metadata.encryption).err()
        } else {
            None
        };
        let unsupported_format = !prep_or_detect_failed
            && !inspect_only_model_or_arrow
            && confirmed_encrypted.is_none()
            && metadata.metadata.status != reports::OperationStatus::Failed
            && metadata.metadata.extraction_support == reports::SupportStatus::Unsupported;
        let mut legacy = if prep_or_detect_failed {
            let mut rejected = InspectReport {
                source_path: validated_path.clone(),
                ..InspectReport::default()
            };
            rejected.error("input", "input was rejected before native extraction");
            rejected
        } else if inspect_only_model_or_arrow {
            metadata.metadata.extraction_support = reports::SupportStatus::IdentificationOnly;
            let mut stopped = InspectReport {
                source_path: validated_path.clone(),
                ..InspectReport::default()
            };
            selection::unsupported(&mut stopped);
            stopped
        } else if let Some(ref outcome) = confirmed_encrypted {
            let mut stopped = InspectReport {
                source_path: validated_path.clone(),
                ..InspectReport::default()
            };
            if matches!(
                metadata.metadata.extraction_support,
                reports::SupportStatus::IdentificationOnly | reports::SupportStatus::Unsupported
            ) {
                selection::unsupported(&mut stopped);
            } else {
                stopped.error("encryption", outcome.message());
            }
            stopped
        } else if unsupported_format {
            let mut stopped = InspectReport {
                source_path: validated_path.clone(),
                ..InspectReport::default()
            };
            selection::unsupported(&mut stopped);
            stopped
        } else {
            let legacy_options = InspectOptions {
                identify: options.ocr.enabled,
                max_tokens: options.max_tokens,
                max_pages: None,
                max_chars: options.max_chars,
                max_units: options.max_units,
                native_selection: Some(options.selection.clone()),
                ocr_raster_long_edge: options.ocr.raster_long_edge,
                ocr_language: options.ocr.language.clone(),
                ..InspectOptions::default()
            };
            legacy_reader(
                &validated_path,
                pinned_source.as_ref(),
                &legacy_options,
                &mut self.ocr,
            )
        };
        let reader_confirmed_encrypted = legacy
            .terminal_outcome
            .as_ref()
            .is_some_and(office_admission::TerminalOutcome::is_confirmed_encrypted);
        if !prep_or_detect_failed
            && let Some(ref expected) = expected_observation
            && !hashing::verify_unchanged_after_read(
                &validated_path,
                pinned_source.as_ref().map(hashing::PinnedFile::file),
                expected,
            )
        {
            metadata::record_source_changed_during_read(&mut metadata.metadata);
        }
        self.ocr.end_file();
        if metadata.metadata.extraction_support == reports::SupportStatus::IdentificationOnly {
            legacy.errors.clear();
            legacy.structured_diagnostics.clear();
            legacy.terminal_outcome = None;
            selection::unsupported(&mut legacy);
        } else if legacy.dataset.is_some() || legacy.json.is_some() || legacy.xml.is_some() {
            selection::dataset_fallback(&mut legacy, &options.selection);
        }
        let mut assembled = selection::assemble_output(metadata, legacy, options);
        if reader_confirmed_encrypted {
            assembled.report.metadata.encryption = reports::EncryptionStatus::EncryptedInaccessible;
        }
        if let Some(outcome) = confirmed_encrypted
            && !matches!(
                assembled.report.metadata.extraction_support,
                reports::SupportStatus::IdentificationOnly | reports::SupportStatus::Unsupported
            )
        {
            assembled.report.status =
                outcome.operation_status(!assembled.report.content.units.is_empty());
            assembled
                .report
                .diagnostics
                .retain(|diagnostic| diagnostic.code != "encryption");
            assembled
                .report
                .diagnostics
                .push(outcome.to_diagnostic(None));
        }
        if inspect_only_model_or_arrow
            && assembled.report.status == reports::OperationStatus::Unsupported
        {
            assembled.report.diagnostics.push(reports::Diagnostic {
                stage: reports::DiagnosticStage::Extraction,
                severity: reports::DiagnosticSeverity::Info,
                code: "extract_unsupported_format".to_owned(),
                message: "format is metadata-only (identification_only); content extraction is unsupported"
                    .to_owned(),
                unit_index: None,
            });
        }
        assembled
    }

    /// Extracts through the explicitly transitional legacy content adapter.
    ///
    /// Accepts a source path and legacy content controls. Returns the legacy
    /// body-producing report; cancellation, parser, filesystem, renderer, and
    /// OCR failures remain in `report.errors` for compatibility callers.
    pub fn extract_transitional(&mut self, path: &Path, options: &InspectOptions) -> InspectReport {
        if !self.ocr.begin_file() {
            let mut report = InspectReport {
                source_path: path.to_path_buf(),
                ..InspectReport::default()
            };
            report.error("work_budget", "operation cancelled before file admission");
            return report;
        }
        let report = inspect_with_session(path, options, &mut self.ocr);
        self.ocr.end_file();
        report
    }
}
/// Reports whether `format` belongs to an inspect-only AI model or Arrow/Feather format
/// that must short-circuit before entering legacy content readers during extraction.
///
/// Accepts a [`reports::FormatIdentity`] produced by the metadata stage. Returns
/// `true` for `"AI Models"`, byte-confirmed Apache Arrow IPC File / IPC Stream /
/// Feather v1 detections, or suffix-only (`basis != "bytes"`) Arrow/Feather tabular
/// extensions. Byte-confirmed non-Arrow tabular formats (such as a `PAR1` Parquet
/// file renamed to `.arrow`) return `false` so Parquet handling is preserved.
/// Performs no I/O and cannot fail.
fn is_inspect_only_model_or_arrow_format(format: &reports::FormatIdentity) -> bool {
    if format.bucket == "AI Models" {
        return true;
    }
    if format.basis == "bytes" {
        return matches!(
            format.detected_name.as_deref(),
            Some("Apache Arrow IPC File" | "Apache Arrow IPC Stream" | "Apache Feather v1")
        );
    }
    format.bucket == "Tabular Data"
        && matches!(
            format.extension.as_str(),
            "arrow" | "feather" | "arrows" | "ipc"
        )
}

/// Inspect one file while reusing the caller's lazy OCR session when supported.
///
/// Accepts a source path, inspection limits and output options, and a mutable
/// session. Delegates to [`inspect_with_pinned_session`] without a pre-admitted handle.
#[cfg(not(target_arch = "wasm32"))]
fn inspect_with_session(
    path: &Path,
    options: &InspectOptions,
    ocr: &mut images::OcrSession,
) -> InspectReport {
    inspect_with_pinned_session(path, None, options, ocr)
}

#[cfg(not(target_arch = "wasm32"))]
fn inspect_with_pinned_session(
    path: &Path,
    pinned: Option<&hashing::PinnedFile>,
    options: &InspectOptions,
    ocr: &mut images::OcrSession,
) -> InspectReport {
    inspect_with_verified_pinned_session(
        path,
        pinned,
        None,
        reports::EncryptionStatus::Unknown,
        options,
        ocr,
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn pinned_source_from_pinned_file(
    pinned: &hashing::PinnedFile,
) -> Result<office_admission::PinnedSource, office_admission::TerminalOutcome> {
    let cloned = pinned.try_clone_rewound().map_err(|_| {
        office_admission::TerminalOutcome::AdmissionRejected {
            code: "source_clone_failed",
            message: "failed to clone or rewind pinned descriptor".to_owned(),
        }
    })?;
    office_admission::PinnedSource::from_admitted(
        cloned,
        pinned.path().to_path_buf(),
        pinned.identity().clone(),
        pinned.len(),
    )
}

/// Reports whether a detected [`Format`] belongs to a modern OOXML workbook (`.xlsx` or `.xlsm`)
/// handled by the bounded native spreadsheet reader rather than `anydoc`.
///
/// Accepts `&Format`. Returns `true` for XLSX/XLSM MIME types or extension-only XLSX/XLSM files;
/// explicitly returns `false` for `.xls`, `.xlsb`, `.ods`, `.xltx`, `.xltm`, and `.ots`.
/// Performs no I/O and cannot fail.
fn is_modern_xlsx_or_xlsm(format: &Format) -> bool {
    if let Some(mime) = format.detected_mime.as_deref()
        && (mime.eq_ignore_ascii_case(
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ) || mime.eq_ignore_ascii_case("application/vnd.ms-excel.sheet.macroEnabled.12"))
    {
        return true;
    }
    format.basis == "extension" && matches!(format.extension.as_str(), "xlsx" | "xlsm")
}

/// Reports whether a detected [`Format`] belongs to an OpenDocument Spreadsheet (`.ods`) handled
/// by the bounded native ODF spreadsheet reader rather than `anydoc`.
///
/// Accepts `&Format`. Returns `true` for the ODS MIME type or extension-only `.ods` files;
/// explicitly returns `false` for `.ots`, `.xls`, and `.xlsb`. Performs no I/O and cannot fail.
fn is_modern_ods(format: &Format) -> bool {
    if let Some(mime) = format.detected_mime.as_deref()
        && mime.eq_ignore_ascii_case("application/vnd.oasis.opendocument.spreadsheet")
    {
        return true;
    }
    format.basis == "extension" && format.extension == "ods"
}

/// Runs the transport-neutral `anydoc` Office/ODF/RTF/EPUB/legacy-workbook pipeline and populates
/// `report` with units, private [`rich_projection::RichCompanion`], typed diagnostics, and any
/// ADR-004 terminal outcome.
///
/// Accepts an admitted [`office_admission::AdmittedSource`] (pinned native file descriptor or
/// borrowed byte slice), [`anydoc_bridge::AssignedAnydocFormat`], metadata-stage
/// [`reports::EncryptionStatus`], mutable [`InspectReport`], and [`InspectOptions`]. When an
/// admitted modern package emits empty non-`PageBreak` units without prior recovery or a
/// resource-cap stop (for example a PPTX slide whose `<p:sp>` omits `<p:txBody>`), executes at
/// most one bounded native recovery pass within the remaining character/token budget and replaces
/// only units where the native reader recovers actual content. Preserves original 1-based source
/// ordinals, marker indices, and diagnostic severity/codes/unit indices without reopening any
/// filesystem pathname. Never panics.
pub(crate) fn extract_anydoc_into_report(
    admitted_source: office_admission::AdmittedSource<'_>,
    format: anydoc_bridge::AssignedAnydocFormat,
    encryption_status: reports::EncryptionStatus,
    report: &mut InspectReport,
    options: &InspectOptions,
) {
    let selection = options
        .native_selection
        .clone()
        .unwrap_or(reports::NativeSelection::All);
    let request = anydoc_bridge::AdmittedAnydocExtractRequest {
        source: admitted_source,
        format,
        selection,
        max_chars: options.max_chars,
        max_tokens: options.max_tokens,
        encryption_status,
    };
    let mut outcome = anydoc_bridge::extract_anydoc_admitted(&request);

    maybe_recover_empty_modern_units(admitted_source, format, options, &mut outcome);

    report.pre_budgeted = true;
    report.native_unit = outcome.primary_unit;
    report.native_available = outcome.available;
    report.rich_companion = (!outcome.companion.is_empty()).then_some(outcome.companion);
    report.terminal_outcome = outcome.terminal;

    if let Some(total) = report
        .native_available
        .value
        .and_then(|v| usize::try_from(v).ok())
    {
        match format {
            anydoc_bridge::AssignedAnydocFormat::Pptx
            | anydoc_bridge::AssignedAnydocFormat::Odp => {
                report.counts.slides = Some(total);
            }
            anydoc_bridge::AssignedAnydocFormat::Epub => {
                report.counts.spine_items = Some(total);
            }
            anydoc_bridge::AssignedAnydocFormat::Xls
            | anydoc_bridge::AssignedAnydocFormat::Xlsb => {
                report.counts.sheets = Some(total);
            }
            anydoc_bridge::AssignedAnydocFormat::Docx
            | anydoc_bridge::AssignedAnydocFormat::Odt
            | anydoc_bridge::AssignedAnydocFormat::Doc
            | anydoc_bridge::AssignedAnydocFormat::Rtf => {
                let table_count = outcome
                    .units
                    .iter()
                    .filter(|u| u.unit == reports::NativeUnit::Table)
                    .count();
                if table_count > 0 {
                    report.counts.tables = Some(table_count);
                }
                report.counts.paragraphs = Some(total);
            }
            anydoc_bridge::AssignedAnydocFormat::Ppt => {}
        }
    }

    for unit in &outcome.units {
        if let Some(text) = &unit.text
            && !text.is_empty()
        {
            if !report.text.content.is_empty() {
                report.append_text("\n\n", options.max_chars);
            }
            report.append_text(text, options.max_chars);
        }
    }
    report.text.truncated |= outcome.truncated;
    report.native_units = outcome.units;
    report.structured_diagnostics = outcome.diagnostics;
}

/// Attempts at most one bounded native recovery pass when `anydoc` produced empty text for one or
/// more non-`PageBreak` units of an admitted modern package without hitting a cap or prior
/// recovery.
///
/// Accepts an admitted [`office_admission::AdmittedSource`], [`anydoc_bridge::AssignedAnydocFormat`],
/// [`InspectOptions`], and mutable [`anydoc_bridge::AnydocExtractOutcome`]. Uses the remaining
/// character and token budgets after already-retained units, replaces only units where the native
/// reader recovered real text (or removes units omitted by remaining-budget exhaustion), preserves
/// original 1-based ordinals, and records a `native_fallback` warning diagnostic whenever recovery
/// supplies content. Performs zero pathname reopens and never panics.
fn maybe_recover_empty_modern_units(
    admitted_source: office_admission::AdmittedSource<'_>,
    format: anydoc_bridge::AssignedAnydocFormat,
    options: &InspectOptions,
    outcome: &mut anydoc_bridge::AnydocExtractOutcome,
) {
    if !format.is_modern_recoverable()
        || outcome.recovery_used
        || outcome.terminal.is_some()
        || outcome.truncated
    {
        return;
    }
    let Some(planned_format) = format.to_planned_format() else {
        return;
    };
    let empty_ordinals: Vec<usize> = outcome
        .units
        .iter()
        .filter(|unit| {
            unit.unit != reports::NativeUnit::PageBreak
                && unit.rows.is_empty()
                && unit.text.as_deref().unwrap_or("").trim().is_empty()
        })
        .filter_map(|unit| usize::try_from(unit.unit_index).ok())
        .collect();
    if empty_ordinals.is_empty() {
        return;
    }
    let Ok(bytes) = admitted_source.read_admitted_bytes() else {
        return;
    };
    let plan = match planned_format {
        office_plan::PlannedOfficeFormat::Docx => office_plan::plan_docx(&bytes),
        office_plan::PlannedOfficeFormat::Pptx => office_plan::plan_pptx(&bytes),
        office_plan::PlannedOfficeFormat::Odt => office_plan::plan_odt(&bytes),
        office_plan::PlannedOfficeFormat::Odp => office_plan::plan_odp(&bytes),
        office_plan::PlannedOfficeFormat::Epub => office_plan::plan_epub(&bytes),
        _ => return,
    };
    let Ok(plan) = plan else {
        return;
    };

    let mut used_chars = 0usize;
    let mut used_tokens = 0usize;
    for unit in &outcome.units {
        if let Some(text) = &unit.text {
            used_chars = used_chars.saturating_add(text.chars().count());
            used_tokens = used_tokens.saturating_add(text.split_whitespace().count());
        }
    }
    let remaining_budget = office_plan::NativeRecoveryBudget {
        remaining_chars: options.max_chars.saturating_sub(used_chars),
        remaining_tokens: options
            .max_tokens
            .map(|cap| cap.saturating_sub(used_tokens)),
        per_unit_char_cap: rich_projection::MAX_UNIT_CHARS,
    };
    let empty_committed = std::collections::BTreeSet::new();
    let Ok(recovery) = office_plan::recover_modern_units_from_admitted(
        planned_format,
        admitted_source,
        &plan,
        &empty_ordinals,
        &empty_committed,
        remaining_budget,
        "empty_rich_unit",
        "anydoc yielded empty text for planned modern unit; recovered via native reader",
    ) else {
        return;
    };

    let mut recovered_by_index = std::collections::BTreeMap::new();
    for unit in recovery.recovered_units {
        let has_text = !unit.text.trim().is_empty()
            || unit
                .notes_text
                .as_deref()
                .is_some_and(|notes| !notes.trim().is_empty());
        if has_text {
            recovered_by_index.insert(unit.unit_index, unit);
        }
    }
    let budget_omitted: std::collections::BTreeSet<usize> = recovery
        .omissions
        .iter()
        .filter(|omission| omission.code == "recovery_budget_exhausted")
        .map(|omission| omission.unit_index)
        .collect();

    if recovered_by_index.is_empty() && !recovery.capped {
        return;
    }

    let recovered_count = recovered_by_index.len();
    let mut any_truncated = recovery.capped;
    let mut updated_units = Vec::with_capacity(outcome.units.len());
    for unit in std::mem::take(&mut outcome.units) {
        let idx = usize::try_from(unit.unit_index).unwrap_or(0);
        if let Some(recovered) = recovered_by_index.remove(&idx) {
            outcome.companion.fragments.remove(&idx);
            any_truncated |= recovered.truncated;
            let combined = match (recovered.text.is_empty(), recovered.notes_text) {
                (true, Some(notes)) => notes,
                (false, Some(notes)) if !notes.is_empty() => {
                    format!("{}\n\n{notes}", recovered.text)
                }
                _ => recovered.text,
            };
            updated_units.push(reports::ContentUnit {
                unit_index: recovered.unit_index as u64,
                unit: recovered.unit_kind,
                source_part: recovered.source_part.or(unit.source_part),
                label: recovered.label.or(unit.label),
                marker_index: recovered
                    .marker_index
                    .map(|m| m as u64)
                    .or(unit.marker_index),
                start_ms: None,
                end_ms: None,
                status: None,
                text: Some(combined),
                rows: Vec::new(),
                provenance: vec![reports::ExtractionProvenance {
                    reader: recovery.engine.to_owned(),
                    stage: anydoc_bridge::NATIVE_FALLBACK_ENGINE.to_owned(),
                    source: reports::FactSource::NativeStructure,
                    origin: reports::ContentOrigin::Native,
                    ocr: None,
                }],
                completeness: if recovered.truncated {
                    reports::Completeness::Partial
                } else {
                    reports::Completeness::Exact
                },
            });
        } else if budget_omitted.contains(&idx) {
            outcome.companion.fragments.remove(&idx);
            any_truncated = true;
            updated_units.push(reports::ContentUnit {
                text: Some(String::new()),
                completeness: reports::Completeness::Partial,
                ..unit
            });
        } else {
            updated_units.push(unit);
        }
    }
    outcome.units = updated_units;
    outcome.recovery_used = true;
    outcome.truncated |= any_truncated;
    if any_truncated {
        outcome.completeness = reports::Completeness::Partial;
    }
    let first_unit = empty_ordinals.first().copied().map(|idx| idx as u64);
    outcome.diagnostics.insert(
        0,
        reports::Diagnostic {
            stage: reports::DiagnosticStage::Extraction,
            severity: reports::DiagnosticSeverity::Warning,
            code: anydoc_bridge::NATIVE_FALLBACK_ENGINE.to_owned(),
            message: office_admission::sanitize_diagnostic_message(&format!(
                "engine={} ({}); trigger=empty_rich_unit: anydoc yielded empty text for planned modern unit; recovered_units={recovered_count}; remaining_omissions={}",
                anydoc_bridge::NATIVE_FALLBACK_ENGINE,
                recovery.engine,
                budget_omitted.len()
            )),
            unit_index: first_unit,
        },
    );
    if recovery.capped {
        outcome.terminal = Some(office_admission::TerminalOutcome::ResourceCap {
            code: "recovery_budget_cap",
            message: "remaining character or token budget capped native recovery".to_owned(),
        });
    }
}

/// Inspect one file while reusing an optional admitted [`hashing::PinnedFile`] descriptor,
/// optional structurally verified [`reports::FormatIdentity`] from metadata inspection, and the
/// caller's lazy OCR session.
///
/// Accepts the source path, optional pre-admitted [`hashing::PinnedFile`], optional metadata-stage
/// [`reports::FormatIdentity`], metadata-stage [`reports::EncryptionStatus`], inspection limits
/// and selection options, and mutable OCR session. Enforces strict dispatch ordering:
/// 1. PDFs and raster images ALWAYS route to LiteParse (`pdf.rs` / `images.rs`) first, never `anydoc`.
/// 2. Modern workbooks (`XLSX`, `XLSM`, `ODS`) route through pinned-descriptor native readers
///    (`spreadsheet::xlsx_from_file` / `spreadsheet::ods_from_file`), never `anydoc` and never
///    reopening pathnames.
/// 3. Canonical extractions (`options.native_selection.is_some()`) for assigned Office/ODF/RTF/
///    EPUB/legacy-workbook formats route through [`anydoc_bridge::extract_anydoc`] on a cloned
///    pinned descriptor without reopening pathnames.
/// 4. Remaining archive, media-metadata, tabular, structured, and text formats retain their
///    existing native/pinned readers.
///
/// Returns [`InspectReport`]; filesystem, parser, admission, and OCR failures stay in diagnostics.
/// Reads at most `max_bytes + 1` bytes from an already-admitted pinned descriptor (or validated path)
/// so native extraction shares byte-transport readers without reopening pathnames.
#[cfg(not(target_arch = "wasm32"))]
fn read_bounded_source_bytes(
    path: &Path,
    pinned: Option<&hashing::PinnedFile>,
    max_bytes: usize,
) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let cap = (max_bytes as u64).saturating_add(1);
    let mut buf = Vec::new();
    if let Some(pinned) = pinned {
        if pinned.len() > binary::MAX_PHYSICAL_BYTES {
            return Err("container physical byte cap exceeded".into());
        }
        let file = pinned
            .try_clone_rewound()
            .map_err(|e| format!("failed to clone pinned descriptor: {e}"))?;
        file.take(cap)
            .read_to_end(&mut buf)
            .map_err(|e| format!("failed to read pinned source: {e}"))?;
    } else {
        let mut source = binary::Source::open(path).map_err(|e| e.to_string())?;
        let to_read = (source.len as usize).min(max_bytes.saturating_add(1));
        buf = source.range(0, to_read).map_err(|e| e.to_string())?;
    }
    Ok(buf)
}

#[cfg(not(target_arch = "wasm32"))]
fn inspect_with_verified_pinned_session(
    path: &Path,
    pinned: Option<&hashing::PinnedFile>,
    verified_format: Option<&reports::FormatIdentity>,
    encryption_status: reports::EncryptionStatus,
    options: &InspectOptions,
    _ocr: &mut images::OcrSession,
) -> InspectReport {
    let extension = detect::extension(path);
    let mut report = InspectReport {
        djvu: None,
        derived_preview: None,
        dataset: None,
        parquet: None,
        json: None,
        xml: None,
        source_path: path.to_path_buf(),
        artifacts: vec![],
        markdown: Markdown::default(),
        pdf: None,
        image: None,
        pages: vec![],
        format: Format {
            extension: extension.clone(),
            detected_mime: None,
            detected_name: None,
            bucket: if extension == "txt" { "Text" } else { "Other" }.into(),
            basis: "extension".into(),
            disagreement: false,
            detector: "extension".into(),
        },
        claims: vec![],
        counts: Counts::default(),
        entries: vec![],
        sheets: vec![],
        tables: vec![],
        preflight: vec![],
        text: Text {
            origin: "native".into(),
            token_basis: "whitespace_words",
            ..Text::default()
        },
        thumbnail: None,
        errors: vec![],
        packet: None,
        native_headers: Vec::new(),
        native_units: Vec::new(),
        native_unit: reports::NativeUnit::Unknown,
        native_available: reports::QualifiedCount::default(),
        rich_companion: None,
        structured_diagnostics: Vec::new(),
        terminal_outcome: None,
        pre_budgeted: false,
        extraction_unsupported: false,
    };
    // Enforce the validated no-follow regular-file boundary before any reader
    // opens the path; when a pinned descriptor was already admitted upstream,
    // bind directly to its verified path and length without re-statting disk.
    let validated_path = if let Some(pinned) = pinned {
        report.counts.bytes = pinned.len();
        report.source_path = pinned.path().to_path_buf();
        Some(pinned.path().to_path_buf())
    } else {
        match crate::hashing::validate_regular_file(path) {
            Ok((absolute, bytes)) => {
                report.counts.bytes = bytes;
                report.source_path = absolute.clone();
                Some(absolute)
            }
            Err(error) => {
                report.error("input", error);
                None
            }
        }
    };
    if let Some(path) = validated_path.as_deref()
        && report.errors.is_empty()
    {
        let detect_result = if let Some(verified) = verified_format
            && (!verified.extension.is_empty()
                || verified.detected_mime.is_some()
                || verified.bucket != "Other")
        {
            report.format = Format {
                extension: verified.extension.clone(),
                detected_mime: verified.detected_mime.clone(),
                detected_name: verified.detected_name.clone(),
                bucket: verified.bucket.clone(),
                basis: verified.basis.clone(),
                disagreement: verified.disagreement,
                detector: verified.detector.clone(),
            };
            Ok(())
        } else if let Some(pinned) = pinned {
            pinned.try_clone_rewound().and_then(|mut file| {
                detect::detect_from_reader(&mut file, pinned.len(), &mut report)
            })
        } else {
            detect::detect(path, &mut report)
        };
        if let Err(error) = detect_result {
            report.error("detection", error);
        } else if report.format.detected_mime.as_deref() == Some("application/pdf")
            || (report.format.basis == "extension" && extension == "pdf")
        {
            // Priority 1: PDFs route to our pure-Rust adapter using the admitted pinned descriptor when available.
            if let Some(pinned) = pinned {
                match pinned.try_clone_rewound() {
                    Ok(mut file) => {
                        pdf::inspect_from_file(&mut file, pinned.len(), &mut report, options)
                    }
                    Err(error) => report.error("pdf", error),
                }
            } else {
                pdf::inspect(path, &mut report, options);
            }
        } else if report.format.bucket == "Images" {
            // Priority 2: Raster images use admitted descriptor reads and report OCR-needed without running OCR.
            let mime = report.format.detected_mime.as_deref().unwrap_or("");
            if metadata::is_supported_raster_format(
                mime,
                &report.format.extension,
                &report.format.basis,
            ) {
                if let Some(pinned) = pinned {
                    match pinned.try_clone_rewound() {
                        Ok(file) => {
                            images::inspect_from_file(file, pinned.len(), &mut report, options)
                        }
                        Err(error) => report.error("image", error),
                    }
                } else {
                    images::inspect(path, &mut report, options);
                }
            } else if options.native_selection.is_some() {
                selection::unsupported(&mut report);
            }
        } else if options.native_selection.is_some()
            && is_modern_xlsx_or_xlsm(&report.format)
            && let Some(pinned) = pinned
        {
            // Priority 3a: Modern XLSX/XLSM workbooks run on the admitted pinned descriptor,
            // never through anydoc and never reopening pathnames.
            match pinned.try_clone_rewound() {
                Ok(file) => {
                    if let Err(error) =
                        spreadsheet::xlsx_from_file(file, pinned.len(), &mut report, options)
                        && !report.errors.iter().any(|e| e.stage == "selection")
                    {
                        report.error("office", error);
                    }
                }
                Err(error) => report.error("archive", error),
            }
        } else if options.native_selection.is_some()
            && is_modern_ods(&report.format)
            && let Some(pinned) = pinned
        {
            // Priority 3b: Modern ODS workbooks run on the admitted pinned descriptor,
            // never through anydoc and never reopening pathnames.
            match pinned.try_clone_rewound() {
                Ok(file) => {
                    if let Err(error) =
                        spreadsheet::ods_from_file(file, pinned.len(), &mut report, options)
                        && !report.errors.iter().any(|e| e.stage == "selection")
                    {
                        report.error("office", error);
                    }
                }
                Err(error) => report.error("archive", error),
            }
        } else if options.native_selection.is_some()
            && let Some(anydoc_format) = anydoc_bridge::AssignedAnydocFormat::from_metadata(&report)
        {
            // Priority 4: Assigned Office/ODF/RTF/EPUB/legacy-workbook formats route through
            // `anydoc_bridge` over the already-admitted pinned descriptor.
            let pinned_source = match pinned {
                Some(pinned) => pinned_source_from_pinned_file(pinned),
                None => office_admission::PinnedSource::open(path),
            };
            match pinned_source {
                Ok(source) => extract_anydoc_into_report(
                    office_admission::AdmittedSource::from_pinned(&source),
                    anydoc_format,
                    encryption_status,
                    &mut report,
                    options,
                ),
                Err(terminal) => {
                    report
                        .structured_diagnostics
                        .push(terminal.to_diagnostic(None));
                    report.terminal_outcome = Some(terminal);
                }
            }
        } else if report.format.detected_mime.as_deref().is_some_and(|mime| {
            mime == "application/zip"
                || mime == "application/epub+zip"
                || mime.starts_with("application/vnd.openxmlformats-officedocument.")
                || mime.starts_with("application/vnd.oasis.opendocument.")
                || mime.eq_ignore_ascii_case("application/vnd.ms-excel.sheet.macroEnabled.12")
                || mime.starts_with("application/vnd.apple.")
        }) || (report.format.basis == "extension"
            && matches!(
                report.format.extension.as_str(),
                "zip"
                    | "cbz"
                    | "epub"
                    | "docx"
                    | "xlsx"
                    | "xlsm"
                    | "pptx"
                    | "odt"
                    | "ods"
                    | "odp"
                    | "pages"
                    | "numbers"
                    | "key"
            ))
        {
            let archive_result = if let Some(pinned) = pinned {
                match pinned.try_clone_rewound() {
                    Ok(file) => archive::Archive::open_file(file, pinned.len(), &mut report),
                    Err(error) => Err(archive::ArchiveError::Io(error)),
                }
            } else {
                archive::Archive::open(path, &mut report)
            };
            match archive_result {
                Ok(mut archive) => {
                    let handled = office::inspect(&mut archive, &mut report, options)
                        || epub::inspect(&mut archive, &mut report, options)
                        || iwork::inspect(&mut archive, &mut report, options)
                        || comics::cbz(&mut archive, &mut report, options);
                    if !handled {
                        office::identify(&mut report, "zip", "application/zip", "ZIP");
                    }
                    archive::summarize(&mut report, options);
                    // Only allowlisted embedded preview entries may be read.
                    // LITX-AUD-012: fall back only when no thumbnail exists.
                    if options.thumbnail.is_some() && report.thumbnail.is_none() {
                        for name in [
                            "docProps/thumbnail.jpeg",
                            "docProps/thumbnail.png",
                            "Thumbnails/thumbnail.png",
                        ] {
                            match archive.read(name) {
                                Ok(Some(bytes)) => {
                                    thumbnail::write(
                                        std::io::Cursor::new(bytes),
                                        "embedded",
                                        options,
                                        &mut report,
                                    );
                                    break;
                                }
                                Ok(None) => {}
                                Err(error) => report.error("thumbnail", error),
                            }
                        }
                    }
                }
                Err(error) => report.error("archive", error),
            }
        } else if report
            .format
            .detected_mime
            .as_deref()
            .is_some_and(|m| m.contains("mobipocket") || m == "application/vnd.amazon.ebook")
            || (report.format.basis == "extension"
                && matches!(extension.as_str(), "mobi" | "azw" | "azw3" | "prc"))
        {
            mobi::inspect(path, &mut report, options);
        } else if report
            .format
            .detected_mime
            .as_deref()
            .is_some_and(|m| m.contains("djvu"))
            || (report.format.basis == "extension" && matches!(extension.as_str(), "djvu" | "djv"))
        {
            djvu::inspect(path, &mut report, options);
        } else if report
            .format
            .detected_mime
            .as_deref()
            .is_some_and(|m| m == "application/vnd.rar" || m == "application/x-rar-compressed")
            || (report.format.basis == "extension" && matches!(extension.as_str(), "cbr" | "rar"))
        {
            if let Some(pinned) = pinned {
                match pinned.try_clone_rewound() {
                    Ok(file) => rar::inspect_from_file(file, pinned.len(), &mut report),
                    Err(error) => report.error("rar", error),
                }
            } else {
                rar::inspect(path, &mut report);
            }
        } else if report.format.detected_mime.as_deref() == Some("application/vnd.apache.parquet")
            || (report.format.basis == "extension" && extension == "parquet")
        {
            parquet::inspect(path, &mut report, options);
        } else if report.format.basis == "extension" && matches!(extension.as_str(), "csv" | "tsv")
            || matches!(
                report.format.detected_mime.as_deref(),
                Some("text/csv" | "text/tab-separated-values")
            )
        {
            tabular::csv(path, &mut report, options);
        } else if report.format.detected_mime.as_deref() == Some("application/json")
            || (report.format.basis == "extension" && extension == "json")
        {
            json_profile::inspect(path, &mut report, options);
        } else if matches!(
            report.format.detected_mime.as_deref(),
            Some("text/html" | "application/xhtml+xml")
        ) || ((report.format.basis == "extension"
            || matches!(
                report.format.detected_mime.as_deref(),
                Some("application/xml" | "text/xml")
            ))
            && matches!(extension.as_str(), "html" | "htm" | "xhtml" | "xht"))
        {
            match read_bounded_source_bytes(path, pinned, 16 << 20) {
                Ok(bytes) => web::extract_html_bytes(&bytes, &mut report, options),
                Err(error) => report.error("web", error),
            }
        } else if report.format.detected_mime.as_deref() == Some("multipart/related")
            || (report.format.basis == "extension" && matches!(extension.as_str(), "mhtml" | "mht"))
        {
            match read_bounded_source_bytes(path, pinned, 16 << 20) {
                Ok(bytes) => web::extract_mhtml_bytes(&bytes, &mut report, options),
                Err(error) => report.error("web", error),
            }
        } else if report.format.detected_mime.as_deref() == Some("text/x-opml")
            || ((report.format.basis == "extension"
                || matches!(
                    report.format.detected_mime.as_deref(),
                    Some("application/xml" | "text/xml")
                ))
                && extension == "opml")
        {
            match read_bounded_source_bytes(path, pinned, 16 << 20) {
                Ok(bytes) => opml::extract_opml_bytes(&bytes, &mut report, options),
                Err(error) => report.error("opml", error),
            }
        } else if matches!(
            report.format.detected_mime.as_deref(),
            Some("application/xml" | "text/xml")
        ) || (report.format.basis == "extension" && extension == "xml")
        {
            xml_profile::inspect(path, &mut report, options);
        } else if report.format.detected_mime.as_deref() == Some("application/vnd.ms-outlook")
            || ((report.format.basis == "extension"
                || report.format.detected_mime.as_deref() == Some("application/x-cfb"))
                && extension == "msg")
        {
            if let Some(pinned) = pinned {
                match pinned.try_clone_rewound() {
                    Ok(mut file) => {
                        email::extract_msg_reader(&mut file, pinned.len(), &mut report, options)
                    }
                    Err(error) => report.error(
                        "email",
                        format!("failed to clone pinned descriptor: {error}"),
                    ),
                }
            } else {
                match hashing::open_no_follow(path).and_then(|f| {
                    let meta = f.metadata()?;
                    Ok((f, meta.len()))
                }) {
                    Ok((mut file, file_len)) => {
                        email::extract_msg_reader(&mut file, file_len, &mut report, options)
                    }
                    Err(error) => report.error("email", error),
                }
            }
        } else if report.format.detected_mime.as_deref() == Some("message/rfc822")
            || (report.format.basis == "extension" && extension == "eml")
        {
            match read_bounded_source_bytes(path, pinned, 16 << 20) {
                Ok(bytes) => email::extract_eml_bytes(&bytes, &mut report, options),
                Err(error) => report.error("email", error),
            }
        } else if matches!(
            report.format.detected_mime.as_deref(),
            Some("text/vtt" | "application/x-subrip")
        ) || (report.format.basis == "extension"
            && matches!(extension.as_str(), "vtt" | "srt"))
        {
            match read_bounded_source_bytes(path, pinned, 16 << 20) {
                Ok(bytes) => {
                    subtitles::extract_subtitle_bytes(&bytes, &extension, &mut report, options)
                }
                Err(error) => report.error("subtitles", error),
            }
        } else if report.format.basis == "extension"
            && let Some(dialect) = markup::MarkupDialect::from_extension(&extension)
        {
            match read_bounded_source_bytes(path, pinned, 16 << 20) {
                Ok(bytes) => markup::extract_markup_bytes(&bytes, dialect, &mut report, options),
                Err(error) => report.error("markup", error),
            }
        } else if report.format.basis == "extension"
            && matches!(report.format.bucket.as_str(), "Text" | "Source Code")
        {
            text::inspect(path, &mut report, options);
        }
    }
    if options.probe_ocr && report.format.bucket != "Images" && report.image.is_none() {
        report.error(
            "probe_ocr",
            "OCR probing is supported for raster images only",
        );
    }
    if report.sheets.iter().any(|s| s.preview_truncated) {
        report.text.truncated = true;
    }
    // LITX-AUD-015: dataset preview limits are partial output too.
    if let Some(dataset) = &report.dataset {
        report.text.truncated |= dataset.has_more || dataset.values_truncated;
    }
    if !report.pre_budgeted
        && let Some(budget) = options.token_budget()
        && truncate_words(&mut report.text.content, budget)
    {
        report.text.chars = report.text.content.chars().count();
        report.text.truncated = true;
    }
    report.text.tokens = report.text.content.split_whitespace().count();
    markdown::finish(&mut report, options);
    if options.packet {
        report.packet = Some(serde_json::json!({
            "Format": report.format.bucket, "Language": office::language(&report),
            "counts": report.counts, "excerpt": report.text.content,
        }));
    }
    report
}

impl InspectOptions {
    /// Pages where pagination exists, otherwise slides, sections, or spine items.
    pub(crate) fn text_unit_limit(&self) -> usize {
        self.max_pages.unwrap_or(usize::MAX)
    }

    fn token_budget(&self) -> Option<usize> {
        // Only an explicit word-token budget truncates; page limits never
        // imply one (LITX-AUD-008).
        self.max_tokens
    }
}

fn truncate_words(value: &mut String, budget: usize) -> bool {
    let mut words = value.split_whitespace();
    let mut end = 0;
    for word in words.by_ref().take(budget) {
        end = word.as_ptr() as usize - value.as_ptr() as usize + word.len();
    }
    if words.next().is_some() {
        value.truncate(end);
        true
    } else {
        false
    }
}

#[cfg(test)]
mod session_tests {
    use super::*;

    /// Creates a unique ignored fixture directory for session boundary tests.
    ///
    /// Accepts a label. Returns a new target path. Creation failures panic; no
    /// prior evidence or user file is removed or overwritten.
    fn workdir(label: &str) -> std::path::PathBuf {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tests")
            .join(format!(
                "session-{label}-{}",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    /// Creates extraction controls with OCR disabled for deterministic tests.
    ///
    /// Accepts a native selection. Returns default extraction options with the
    /// requested selection and no model, file, or network access.
    fn options(selection: reports::NativeSelection) -> reports::ExtractOptions {
        reports::ExtractOptions {
            selection,
            ocr: reports::OcrOptions {
                enabled: false,
                ..reports::OcrOptions::default()
            },
            ..reports::ExtractOptions::default()
        }
    }

    /// Proves a symlinked input is rejected before any native reader runs.
    ///
    /// Accepts no parameters. Returns unit after extracting through a symbolic
    /// link to a two-line text fixture. Any emitted unit, reader-owned count,
    /// or non-failed status panics; fixture I/O can panic.
    #[cfg(unix)]
    #[test]
    fn rejected_symlink_never_reaches_native_extraction() {
        let directory = workdir("symlink");
        let target = directory.join("target.txt");
        let link = directory.join("link.txt");
        std::fs::write(&target, "zero\none\n").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let report = extract(&link, &options(reports::NativeSelection::All));
        assert!(report.content.units.is_empty(), "reader followed the link");
        assert_eq!(report.metadata.status, reports::OperationStatus::Failed);
        assert!(
            report.selection.available.value.is_none(),
            "reader-owned line count was fabricated for a rejected input"
        );
        assert!(
            report
                .metadata
                .diagnostics
                .iter()
                .any(
                    |diagnostic| diagnostic.stage == reports::DiagnosticStage::Input
                        && diagnostic.severity == reports::DiagnosticSeverity::Error,
                )
        );
        assert_eq!(
            report.selection.omitted,
            reports::OmissionStatus::PartialFailure
        );
    }

    /// Proves a directory input is rejected before any native reader runs.
    ///
    /// Accepts no parameters. Returns unit after extracting a directory path.
    /// Any emitted unit, reader-owned count, or non-failed status panics.
    #[test]
    fn rejected_directory_never_reaches_native_extraction() {
        let directory = workdir("directory");
        let report = extract(&directory, &options(reports::NativeSelection::All));
        assert!(report.content.units.is_empty());
        assert_eq!(report.metadata.status, reports::OperationStatus::Failed);
        assert!(
            report
                .metadata
                .diagnostics
                .iter()
                .any(
                    |diagnostic| diagnostic.stage == reports::DiagnosticStage::Input
                        && diagnostic.severity == reports::DiagnosticSeverity::Error,
                )
        );
    }

    /// Proves the transitional adapter rejects symlinked inputs before readers.
    ///
    /// Accepts no parameters. Returns unit after a legacy extraction through a
    /// symbolic link. Any body content, native unit, or missing input error
    /// panics; fixture I/O can panic.
    #[cfg(unix)]
    #[test]
    fn transitional_symlink_input_is_rejected_before_readers() {
        let directory = workdir("transitional-symlink");
        let target = directory.join("target.txt");
        let link = directory.join("link.txt");
        std::fs::write(&target, "zero\none\n").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let report = extract_transitional(&link, &InspectOptions::default());
        assert!(
            report
                .errors
                .iter()
                .any(|error| error.stage == "input" && error.message.contains("symbolic-link")),
            "{:?}",
            report.errors
        );
        assert!(report.text.content.is_empty());
        assert!(report.native_units.is_empty());
    }

    /// Explicit page limits must never imply a word-token budget; only an
    /// explicit `max_tokens` caps words (LITX-AUD-008).
    #[test]
    fn explicit_pages_without_max_tokens_means_no_token_budget() {
        let options = InspectOptions {
            identify: true,
            max_tokens: None,
            max_pages: Some(2),
            ..Default::default()
        };
        assert_eq!(options.token_budget(), None);
        let explicit = InspectOptions {
            max_tokens: Some(500),
            ..Default::default()
        };
        assert_eq!(explicit.token_budget(), Some(500));
    }

    #[test]
    fn logical_filename_validator_accepts_basenames_and_rejects_hostile_names() {
        assert_eq!(
            validate_logical_filename("report.pdf").unwrap(),
            "report.pdf"
        );
        assert_eq!(
            validate_logical_filename("my file (1).docx").unwrap(),
            "my file (1).docx"
        );
        for bad in [
            "",
            ".",
            "..",
            "dir/file.pdf",
            "dir\\file.pdf",
            "bad\x00name.pdf",
            "bad\nname.pdf",
            "bad\tname.pdf",
            "bad\u{2028}name.pdf",
        ] {
            assert!(
                validate_logical_filename(bad).is_err(),
                "must reject logical filename {bad:?}"
            );
        }
    }

    #[test]
    fn byte_api_inspects_and_extracts_plain_text_and_rejects_oversized_or_invalid_names() {
        let content = b"line one\nline two\n";
        let meta = inspect_bytes(content, "notes.txt", &ByteInspectOptions::default());
        let v3 = meta.to_v3(false);
        assert_eq!(v3.status, reports::OperationStatus::Complete);
        assert_eq!(v3.file.path, "notes.txt");
        assert_eq!(v3.file.name, "notes.txt");
        assert_eq!(v3.file.bytes, Some(content.len() as u64));
        assert!(v3.file.sha256.is_some());
        assert!(v3.file.file_id.is_none());

        let extracted = extract_bytes(content, "notes.txt", &ByteExtractOptions::default());
        assert_eq!(extracted.report.status, reports::OperationStatus::Complete);
        assert_eq!(extracted.report.content.units.len(), 2);
        let ev3 = extracted.to_v3(false);
        assert!(ev3.page_count.is_none());
        assert!(ev3.pages_needing_ocr.is_none());

        let bad_name = inspect_bytes(content, "../escape.txt", &ByteInspectOptions::default());
        assert_eq!(bad_name.metadata.status, reports::OperationStatus::Failed);
        assert!(
            bad_name
                .metadata
                .diagnostics
                .iter()
                .any(|d| d.code == "invalid_filename")
        );

        let oversized = inspect_bytes(
            content,
            "notes.txt",
            &ByteInspectOptions {
                max_input_bytes: Some(4),
                ..ByteInspectOptions::default()
            },
        );
        assert_eq!(oversized.metadata.status, reports::OperationStatus::Failed);
        assert!(
            oversized
                .metadata
                .diagnostics
                .iter()
                .any(|d| d.code == "input_too_large")
        );
    }

    /// Verifies `Inspector::extract` stops before invoking the legacy native reader
    /// (`inspect_with_session`) on source rewind, pre-hash swap, and detection errors.
    ///
    /// Accepts no parameters. Exercises `extract_after_metadata` with a counting legacy reader
    /// closure across `source_rewind_failed`, `source_changed_before_hash`, and `detection_failed`.
    /// Panics if the legacy reader is invoked or if status is not `OperationStatus::Failed`.
    #[test]
    fn extract_short_circuits_before_legacy_reader_on_rewind_and_detection_failures() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cases = [
            (
                reports::DiagnosticStage::Hashing,
                "source_rewind_failed",
                "failed to rewind pinned source handle after hashing",
            ),
            (
                reports::DiagnosticStage::Hashing,
                "source_changed_before_hash",
                "admitted source identity changed before hashing",
            ),
            (
                reports::DiagnosticStage::Detection,
                "detection_failed",
                "magic detection I/O failure on pinned handle",
            ),
        ];

        for (stage, code, message) in cases {
            let mut inspector = Inspector::default();
            assert!(inspector.ocr.begin_file());
            let mut meta = reports::MetadataReport::default();
            meta.metadata.identity.path = PathBuf::from("/tmp/nonexistent-short-circuit.pdf");
            meta.metadata.status = reports::OperationStatus::Failed;
            meta.metadata.diagnostics.push(reports::Diagnostic {
                stage,
                severity: reports::DiagnosticSeverity::Error,
                code: code.to_owned(),
                message: message.to_owned(),
                unit_index: None,
            });
            let calls = AtomicUsize::new(0);
            let extracted = inspector
                .extract_after_metadata(
                    meta,
                    None,
                    None,
                    &reports::ExtractOptions::default(),
                    |_path, _pinned, _opts, _ocr| {
                        calls.fetch_add(1, Ordering::SeqCst);
                        InspectReport::default()
                    },
                )
                .into_report();
            assert_eq!(
                calls.load(Ordering::SeqCst),
                0,
                "legacy reader must never run after {code}"
            );
            assert_eq!(
                extracted.status,
                reports::OperationStatus::Failed,
                "expected Failed status for {code}"
            );
            assert!(
                extracted
                    .metadata
                    .diagnostics
                    .iter()
                    .any(|d| d.code == code),
                "diagnostic {code} must be preserved on extract metadata report"
            );
        }
    }

    /// Verifies `extract_after_metadata` stops immediately with zero reader invocations on
    /// confirmed inaccessible encryption while preserving `encryption = EncryptedInaccessible`
    /// and releasing the shared work-budget lease.
    ///
    /// Accepts no parameters. Panics if the legacy reader runs or if lease cleanup fails.
    #[test]
    fn extract_short_circuits_before_reader_on_confirmed_encryption_and_releases_lease() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let budget = SharedWorkBudget::new(1).unwrap();
        let mut inspector = Inspector::with_shared_budget(budget.clone());
        assert!(inspector.ocr.begin_file());
        let mut meta = reports::MetadataReport::default();
        meta.metadata.identity.path = PathBuf::from("/tmp/locked.docx");
        meta.metadata.status = reports::OperationStatus::Complete;
        meta.metadata.extraction_support = reports::SupportStatus::Supported;
        meta.metadata.encryption = reports::EncryptionStatus::EncryptedInaccessible;

        let calls = AtomicUsize::new(0);
        let extracted = inspector
            .extract_after_metadata(
                meta,
                None,
                None,
                &reports::ExtractOptions::default(),
                |_path, _pinned, _opts, _ocr| {
                    calls.fetch_add(1, Ordering::SeqCst);
                    InspectReport::default()
                },
            )
            .into_report();
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "confirmed encrypted package must never enter reader"
        );
        assert_eq!(extracted.status, reports::OperationStatus::Failed);
        assert_eq!(
            extracted.metadata.encryption,
            reports::EncryptionStatus::EncryptedInaccessible
        );
        assert_eq!(
            extracted.metadata.extraction_support,
            reports::SupportStatus::Supported
        );
        assert_eq!(budget.snapshot().active, 0);
    }

    /// Helper building a minimal 3-page synthetic PDF:
    /// - page 1 (`i`): digital text
    /// - page 2 (`ii`): verified blank (no /Contents, no /Annots)
    /// - page 3 (`iii`): suspect annotation with /AP -> OCR needed
    fn synthetic_three_page_pdf() -> Vec<u8> {
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.7\n");
        let mut offsets = Vec::new();
        offsets.push(pdf.len());
        pdf.extend_from_slice(
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R /PageLabels << /Nums [0 << /S /r >>] >> >>\nendobj\n",
        );
        offsets.push(pdf.len());
        pdf.extend_from_slice(
            b"2 0 obj\n<< /Type /Pages /Kids [5 0 R 7 0 R 8 0 R] /Count 3 /MediaBox [0 0 612 792] >>\nendobj\n",
        );
        offsets.push(pdf.len());
        pdf.extend_from_slice(
            b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        );
        offsets.push(pdf.len());
        pdf.extend_from_slice(b"4 0 obj\n<< /Title (Mixed Contract PDF) >>\nendobj\n");
        offsets.push(pdf.len());
        pdf.extend_from_slice(
            b"5 0 obj\n<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 3 0 R >> >> /Contents 6 0 R >>\nendobj\n",
        );
        let body = b"BT /F1 12 Tf 72 720 Td (Page one digital body) Tj ET";
        offsets.push(pdf.len());
        pdf.extend_from_slice(
            format!("6 0 obj\n<< /Length {} >>\nstream\n", body.len()).as_bytes(),
        );
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");
        offsets.push(pdf.len());
        pdf.extend_from_slice(b"7 0 obj\n<< /Type /Page /Parent 2 0 R >>\nendobj\n");
        offsets.push(pdf.len());
        pdf.extend_from_slice(
            b"8 0 obj\n<< /Type /Page /Parent 2 0 R /Annots [9 0 R] >>\nendobj\n",
        );
        offsets.push(pdf.len());
        pdf.extend_from_slice(
            b"9 0 obj\n<< /Type /Annot /Subtype /Stamp /Rect [10 10 80 40] /AP << /N << >> >> >>\nendobj\n",
        );
        let xref = pdf.len();
        let total = offsets.len() + 1;
        pdf.extend_from_slice(format!("xref\n0 {total}\n0000000000 65535 f \n").as_bytes());
        for off in offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {total} /Root 1 0 R /Info 4 0 R >>\nstartxref\n{xref}\n%%EOF\n"
            )
            .as_bytes(),
        );
        pdf
    }

    #[test]
    fn byte_pdf_full_slice_all_scanned_and_out_of_range_follow_adr002_wire() {
        let pdf = synthetic_three_page_pdf();

        // 1. Full extraction: page 1 digital, page 2 blank, page 3 OCR-needed -> partial.
        let full = extract_bytes(&pdf, "mixed.pdf", &ByteExtractOptions::default());
        let full_v3 = full.to_v3(false);
        assert_eq!(full_v3.status, reports::OperationStatus::Partial);
        assert_eq!(full_v3.completeness, reports::Completeness::Partial);
        assert_eq!(full_v3.page_count, Some(3));
        assert_eq!(full_v3.pages_needing_ocr, Some(vec![3]));
        assert_eq!(full_v3.selection.returned_indices, vec![1, 2, 3]);
        assert_eq!(full_v3.content.units[0].status, None);
        assert_eq!(
            full_v3.content.units[1].status,
            Some(reports::ContentUnitStatus::Blank)
        );
        assert_eq!(full_v3.content.units[1].text.as_deref(), Some(""));
        assert_eq!(
            full_v3.content.units[2].status,
            Some(reports::ContentUnitStatus::OcrNeeded)
        );
        assert_eq!(full_v3.content.units[2].text, None);
        assert!(full_v3.content.units[2].provenance.is_empty());

        let md_markers = full.render_markdown_full(true, false);
        assert!(
            md_markers
                .contains(r#"<!-- bodymatter:v1 <page number="1" label="i" origin="native"/> -->"#)
        );
        assert!(
            md_markers.contains(
                r#"<!-- bodymatter:v1 <page number="2" label="ii" origin="native"/> -->"#
            )
        );
        assert!(md_markers.contains(
            r#"<!-- bodymatter:v1 <page number="3" label="iii" origin="native" completeness="partial" status="ocr_needed" placeholder="OCR needed."/> -->"#
        ));
        for line in md_markers
            .lines()
            .filter(|l| l.starts_with("<!-- bodymatter:v1"))
        {
            bodymatter::parse_strict_marker_line(line)
                .unwrap_or_else(|err| panic!("marker failed strict grammar: {line} ({err})"));
        }

        let md_no_markers = full.render_markdown_full(false, false);
        assert!(md_no_markers.contains("Page one digital body"));
        assert!(!md_no_markers.contains("bodymatter:v1"));
        assert!(!md_no_markers.contains("OCR needed."));

        let txt = selection::render_text(&full.report);
        assert!(txt.contains("Selection:"));
        assert!(txt.contains("[unit 3 PhysicalPage]"));
        assert!(!txt.contains("OCR needed."));
        assert!(!txt.contains("bodymatter:v1"));

        // 2. Clean subset (pages 1-2; scan at 3 outside slice) -> Complete, pages_needing_ocr = [].
        let clean_slice = extract_bytes(
            &pdf,
            "mixed.pdf",
            &ByteExtractOptions {
                selection: selection::parse_pages("1-2").unwrap(),
                ..ByteExtractOptions::default()
            },
        );
        let clean_v3 = clean_slice.to_v3(false);
        assert_eq!(clean_v3.status, reports::OperationStatus::Complete);
        assert_eq!(clean_v3.completeness, reports::Completeness::Partial);
        assert_eq!(clean_v3.page_count, Some(3));
        assert_eq!(clean_v3.pages_needing_ocr, Some(vec![]));
        let clean_json = serde_json::to_value(&clean_v3).unwrap();
        assert_eq!(clean_json["page_count"], 3);
        assert_eq!(clean_json["pages_needing_ocr"], serde_json::json!([]));

        // 3. All-scanned slice (page 3 only) -> Partial, partial completeness, pages_needing_ocr = [3].
        let scan_only = extract_bytes(
            &pdf,
            "mixed.pdf",
            &ByteExtractOptions {
                selection: selection::parse_pages("3-3").unwrap(),
                ..ByteExtractOptions::default()
            },
        );
        let scan_v3 = scan_only.to_v3(false);
        assert_eq!(scan_v3.status, reports::OperationStatus::Partial);
        assert_eq!(scan_v3.completeness, reports::Completeness::Partial);
        assert_eq!(scan_v3.page_count, Some(3));
        assert_eq!(scan_v3.pages_needing_ocr, Some(vec![3]));

        // 4. Out-of-range slice -> Failed, PDF-only top-level fields omitted.
        let oor = extract_bytes(
            &pdf,
            "mixed.pdf",
            &ByteExtractOptions {
                selection: selection::parse_pages("9-10").unwrap(),
                ..ByteExtractOptions::default()
            },
        );
        let oor_v3 = oor.to_v3(false);
        assert_eq!(oor_v3.status, reports::OperationStatus::Failed);
        assert_eq!(oor_v3.page_count, None);
        assert_eq!(oor_v3.pages_needing_ocr, None);
    }

    #[test]
    fn standalone_raster_and_image_only_iwork_return_unsupported_needs_ocr() {
        // Minimal 1x1 PNG generated via `image`.
        let mut png_bytes = Vec::new();
        {
            let img = image::RgbaImage::from_pixel(2, 2, image::Rgba([255, 255, 255, 255]));
            img.write_to(
                &mut std::io::Cursor::new(&mut png_bytes),
                image::ImageFormat::Png,
            )
            .unwrap();
        }
        let img_meta = inspect_bytes(&png_bytes, "scan.png", &ByteInspectOptions::default());
        let img_meta_v3 = img_meta.to_v3(false);
        assert_eq!(img_meta_v3.status, reports::OperationStatus::Complete);
        assert_eq!(
            img_meta_v3.structure.image,
            Some(reports::RasterDimensions {
                width_pixels: 2,
                height_pixels: 2,
            })
        );

        let img_ext = extract_bytes(&png_bytes, "scan.png", &ByteExtractOptions::default());
        let img_ext_v3 = img_ext.to_v3(false);
        assert_eq!(img_ext_v3.status, reports::OperationStatus::Unsupported);
        assert_eq!(img_ext_v3.completeness, reports::Completeness::Unavailable);
        assert_eq!(img_ext_v3.page_count, None);
        assert_eq!(img_ext_v3.pages_needing_ocr, None);
        assert!(img_ext_v3.diagnostics.iter().any(|d| {
            d.stage == reports::DiagnosticStage::Ocr
                && d.code == "needs_ocr"
                && d.message.contains("glassbox parse")
        }));

        // Image-only iWork archive (`QuickLook/Preview.png` only).
        let mut iwork_bytes = Vec::new();
        {
            let mut zip = zip::ZipWriter::new(std::io::Cursor::new(&mut iwork_bytes));
            let opts = zip::write::SimpleFileOptions::default();
            zip.start_file("Index/Document.iwa", opts).unwrap();
            std::io::Write::write_all(&mut zip, b"iwa").unwrap();
            zip.start_file("QuickLook/Preview.png", opts).unwrap();
            std::io::Write::write_all(&mut zip, &png_bytes).unwrap();
            zip.finish().unwrap();
        }
        let iwork_ext = extract_bytes(&iwork_bytes, "deck.pages", &ByteExtractOptions::default());
        let iwork_v3 = iwork_ext.to_v3(false);
        assert_eq!(iwork_v3.status, reports::OperationStatus::Unsupported);
        assert_eq!(iwork_v3.completeness, reports::Completeness::Unavailable);
        assert!(iwork_v3.diagnostics.iter().any(|d| {
            d.stage == reports::DiagnosticStage::Ocr
                && d.code == "needs_ocr"
                && d.message.contains("embedded preview")
        }));
    }

    #[test]
    fn iwork_b1_prefers_raster_thumbnail_and_leaves_destination_untouched_for_pdf_only() {
        let dir = workdir("iwork-b1");
        let pdf_bytes = synthetic_three_page_pdf();
        let mut png_bytes = Vec::new();
        {
            let img = image::RgbaImage::from_pixel(4, 4, image::Rgba([10, 20, 30, 255]));
            img.write_to(
                &mut std::io::Cursor::new(&mut png_bytes),
                image::ImageFormat::Png,
            )
            .unwrap();
        }

        // Case 1: PDF-only iWork package -> thumbnail warning `pdf_thumbnail_unsupported`, sentinel untouched.
        let mut pdf_only_zip = Vec::new();
        {
            let mut zip = zip::ZipWriter::new(std::io::Cursor::new(&mut pdf_only_zip));
            let opts = zip::write::SimpleFileOptions::default();
            zip.start_file("Index/Document.iwa", opts).unwrap();
            std::io::Write::write_all(&mut zip, b"iwa").unwrap();
            zip.start_file("QuickLook/Preview.pdf", opts).unwrap();
            std::io::Write::write_all(&mut zip, &pdf_bytes).unwrap();
            zip.finish().unwrap();
        }
        let pdf_only_path = dir.join("pdf_only.pages");
        std::fs::write(&pdf_only_path, &pdf_only_zip).unwrap();
        let sentinel_thumb = dir.join("existing_sentinel.png");
        std::fs::write(&sentinel_thumb, b"SENTINEL-UNTOUCHED").unwrap();

        let inspected_pdf_only = inspect(
            &pdf_only_path,
            &reports::InspectOptions {
                thumbnail: Some(reports::ThumbnailOptions {
                    path: sentinel_thumb.clone(),
                    max_edge: 128,
                }),
                ..reports::InspectOptions::default()
            },
        );
        assert_eq!(
            inspected_pdf_only.metadata.status,
            reports::OperationStatus::Partial
        );
        assert!(inspected_pdf_only.metadata.diagnostics.iter().any(|d| {
            d.stage == reports::DiagnosticStage::Thumbnail && d.code == "pdf_thumbnail_unsupported"
        }));
        assert_eq!(
            std::fs::read(&sentinel_thumb).unwrap(),
            b"SENTINEL-UNTOUCHED"
        );

        // Extraction still yields pure-Rust PDF preview text with outer DatasetPreview identity (no PDF top-level fields).
        let extracted_pdf_only = extract_bytes(
            &pdf_only_zip,
            "pdf_only.pages",
            &ByteExtractOptions::default(),
        );
        let ev3 = extracted_pdf_only.to_v3(false);
        assert_eq!(ev3.page_count, None);
        assert_eq!(ev3.pages_needing_ocr, None);
        assert_eq!(ev3.content.units.len(), 1);
        assert_eq!(
            ev3.content.units[0].unit,
            reports::NativeUnit::DatasetPreview
        );
        assert!(
            ev3.content.units[0]
                .text
                .as_deref()
                .unwrap_or("")
                .contains("Page one digital body")
        );

        // Case 2: Both QuickLook/Preview.pdf and QuickLook/Thumbnail.jpg -> prefers raster thumbnail!
        let mut both_zip = Vec::new();
        {
            let mut zip = zip::ZipWriter::new(std::io::Cursor::new(&mut both_zip));
            let opts = zip::write::SimpleFileOptions::default();
            zip.start_file("Index/Document.iwa", opts).unwrap();
            std::io::Write::write_all(&mut zip, b"iwa").unwrap();
            zip.start_file("QuickLook/Preview.pdf", opts).unwrap();
            std::io::Write::write_all(&mut zip, &pdf_bytes).unwrap();
            zip.start_file("QuickLook/Thumbnail.jpg", opts).unwrap();
            std::io::Write::write_all(&mut zip, &png_bytes).unwrap();
            zip.finish().unwrap();
        }
        let both_path = dir.join("both.pages");
        std::fs::write(&both_path, &both_zip).unwrap();
        let out_thumb = dir.join("written_thumb.png");
        let inspected_both = inspect(
            &both_path,
            &reports::InspectOptions {
                thumbnail: Some(reports::ThumbnailOptions {
                    path: out_thumb.clone(),
                    max_edge: 128,
                }),
                ..reports::InspectOptions::default()
            },
        );
        assert_eq!(
            inspected_both.metadata.status,
            reports::OperationStatus::Complete
        );
        assert!(out_thumb.is_file());
        assert_eq!(inspected_both.metadata.artifacts.len(), 1);
    }

    #[test]
    fn byte_api_covers_csv_and_json_parity_and_rejects_cyclic_pdf() {
        let csv_bytes = b"id,name\n1,Alice\n2,Bob\n";
        let csv_meta = inspect_bytes(csv_bytes, "data.csv", &ByteInspectOptions::default());
        assert_eq!(csv_meta.metadata.status, reports::OperationStatus::Complete);
        let csv_ext = extract_bytes(csv_bytes, "data.csv", &ByteExtractOptions::default());
        assert_eq!(csv_ext.report.content.headers, vec!["id", "name"]);
        assert_eq!(csv_ext.report.content.units.len(), 2);

        let json_bytes = br#"{"alpha": 1, "beta": "hello"}"#;
        let json_meta = inspect_bytes(json_bytes, "cfg.json", &ByteInspectOptions::default());
        assert_eq!(
            json_meta.metadata.status,
            reports::OperationStatus::Complete
        );
        let json_ext = extract_bytes(json_bytes, "cfg.json", &ByteExtractOptions::default());
        assert_eq!(json_ext.report.content.units.len(), 1);

        // Cyclic /Pages tree (2 0 R has /Kids [2 0 R]) must fail cleanly without stack overflow.
        let mut cyclic = Vec::new();
        cyclic.extend_from_slice(b"%PDF-1.4\n");
        let o1 = cyclic.len();
        cyclic.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
        let o2 = cyclic.len();
        cyclic.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [2 0 R] /Count 1 >>\nendobj\n");
        let xref = cyclic.len();
        cyclic.extend_from_slice(
            format!(
                "xref\n0 3\n0000000000 65535 f \n{o1:010} 00000 n \n{o2:010} 00000 n \n\
                 trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
            )
            .as_bytes(),
        );
        let cyclic_meta = inspect_bytes(&cyclic, "cyclic.pdf", &ByteInspectOptions::default());
        assert_eq!(
            cyclic_meta.metadata.status,
            reports::OperationStatus::Failed
        );
        let cyclic_ext = extract_bytes(&cyclic, "cyclic.pdf", &ByteExtractOptions::default());
        let cyclic_v3 = cyclic_ext.to_v3(false);
        assert_eq!(cyclic_v3.status, reports::OperationStatus::Failed);
        assert_eq!(cyclic_v3.page_count, None);
        assert_eq!(cyclic_v3.pages_needing_ocr, None);
    }
}
