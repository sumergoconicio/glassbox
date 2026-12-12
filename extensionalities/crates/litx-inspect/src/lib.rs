//! Module: glassbox-inspect native file inspection library.
//! File: lib.rs.
//! Responsibility: Expose canonical v2 inspection/extraction and the explicitly transitional content API.
//!
//! Legacy claims retain their source; they are not verified identities.
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

#[cfg(not(test))]
const SHARED_OCR_STAGING_BYTES: usize = 128 << 20;
#[cfg(test)]
const SHARED_OCR_STAGING_BYTES: usize = 1 << 20;
#[doc(hidden)]
pub mod anydoc_bridge;
#[doc(hidden)]
pub mod anydoc_render;
mod archive;
mod binary;
pub mod bodymatter;
mod comics;
pub mod detect;
mod djvu;
mod epub;
pub mod hashing;
mod images;
mod iwork;
mod json_profile;
#[doc(hidden)]
pub mod legacy_office;
#[doc(hidden)]
pub mod legacy_sheet;
mod markdown;
pub mod metadata;
mod mobi;
pub mod models;
mod odf;
mod office;
#[doc(hidden)]
pub mod office_admission;
#[doc(hidden)]
pub mod office_plan;
mod parquet;
mod pdf;
mod profile;
mod rar;
pub mod reports;
pub mod reports_v3;
#[doc(hidden)]
pub mod rich_projection;
pub mod selection;
pub mod shape;
mod spreadsheet;
mod tables;
mod tabular;
mod text;
mod thumbnail;
pub mod transcript_markdown;
mod xml;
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

#[derive(Debug)]
struct WorkBudgetState {
    active: usize,
    peak_active: usize,
    files_started: u64,
    files_finished: u64,
    ocr_started: u64,
    ocr_finished: u64,
    staging_remaining: usize,
}

#[derive(Debug)]
struct WorkBudgetInner {
    limit: usize,
    cancelled: AtomicBool,
    state: Mutex<WorkBudgetState>,
    available: Condvar,
}

/// One clonable concurrency budget shared by every file worker and OCR operation.
#[derive(Debug, Clone)]
pub struct SharedWorkBudget {
    inner: Arc<WorkBudgetInner>,
}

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
                    staging_remaining: SHARED_OCR_STAGING_BYTES,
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

    /// Reserves retained raw/encoded raster allocation capacity across all workers.
    ///
    /// Accepts the actual Vec capacity, not payload length. Returns a permit that
    /// releases bytes on Drop, or None without changing the remaining budget when
    /// capacity would exceed the shared 128 MiB production (small test) limit.
    pub(crate) fn reserve_staging(&self, capacity: usize) -> Option<OcrStagingPermit> {
        let mut state = self
            .inner
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        state.staging_remaining = state.staging_remaining.checked_sub(capacity)?;
        Some(OcrStagingPermit {
            budget: self.clone(),
            capacity,
            released: false,
        })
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
#[derive(Debug)]
pub struct WorkPermit {
    budget: SharedWorkBudget,
    released: bool,
}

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

/// Retained raster-capacity permit shared by every worker in one session.
#[derive(Debug)]
pub(crate) struct OcrStagingPermit {
    budget: SharedWorkBudget,
    capacity: usize,
    released: bool,
}

impl Drop for OcrStagingPermit {
    /// Returns retained raster capacity after recognition or report failure.
    ///
    /// Accepts the owned permit implicitly. Returns unit after restoring the exact
    /// Vec capacity. Poisoned counters recover without panicking during cleanup.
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
        state.staging_remaining = state
            .staging_remaining
            .saturating_add(self.capacity)
            .min(SHARED_OCR_STAGING_BYTES);
    }
}

/// Recognition marker held inside an existing [`WorkPermit`].
#[derive(Debug)]
pub struct OcrPermit {
    budget: SharedWorkBudget,
    released: bool,
}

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

/// Inspects identity and structure without body extraction or OCR.
///
/// Accepts a source path and metadata-only options. Returns a
/// [`reports::MetadataReport`] using [`hashing::HashPolicy::SampledAboveThreshold`].
/// Input, hashing, structural, and artifact failures are qualified inside the
/// report rather than returned as Rust errors.
pub fn inspect(path: &Path, options: &reports::InspectOptions) -> reports::MetadataReport {
    inspect_with_policy(path, options, hashing::HashPolicy::SampledAboveThreshold)
}

/// Inspects identity and structure with an explicit [`hashing::HashPolicy`].
///
/// Accepts a source path, metadata-only options, and a hash policy controlling
/// full SHA-256 versus sampled fingerprinting. Returns a [`reports::MetadataReport`].
/// Budget, input, hashing, structural, and artifact failures are qualified in diagnostics.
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
pub fn extract_output(path: &Path, options: &reports::ExtractOptions) -> reports::ExtractionOutput {
    extract_output_with_policy(path, options, hashing::HashPolicy::SampledAboveThreshold)
}

/// Extracts requested native units using an explicit [`hashing::HashPolicy`].
///
/// Accepts a source path, extraction controls, and a hash policy controlling
/// full SHA-256 versus sampled fingerprinting for the embedded metadata block.
/// Returns a canonical [`reports::ExtractReport`]; all operational failures remain
/// qualified in report diagnostics.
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
/// with bounded native/OCR content. Filesystem, parser, renderer, and OCR
/// failures are recorded in `report.errors`; canonical callers use `extract`.
pub fn extract_transitional(path: &Path, options: &InspectOptions) -> InspectReport {
    Inspector::default().extract_transitional(path, options)
}

/// Per-worker session with content-free inspection and explicitly owned native/OCR work.
///
/// Each operation owns one shared file lease. The lazy OCR session lives inside
/// that lease and never creates a second nested worker pool or cross-request model.
pub struct Inspector {
    ocr: images::OcrSession,
    hash_policy: hashing::HashPolicy,
}

impl Default for Inspector {
    /// Creates a sequential inspector with no loaded OCR model.
    ///
    /// Accepts no parameters. Returns an inspector owning one file/OCR slot and
    /// using [`hashing::HashPolicy::SampledAboveThreshold`]. No filesystem,
    /// PDFium, Tesseract, thread, or allocation-heavy work runs.
    fn default() -> Self {
        Self {
            ocr: images::OcrSession::default(),
            hash_policy: hashing::HashPolicy::SampledAboveThreshold,
        }
    }
}

/// Builds a failed metadata report without entering the file reader.
///
/// Accepts a source path and explanatory diagnostic. Returns a v2 failed report
/// with the path preserved. No source bytes, PDFium, OCR, or artifact I/O runs.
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
///
/// Accepts a source path, extraction controls, and an admission diagnostic.
/// Returns a canonical failed [`reports::ExtractionOutput`] with no fabricated
/// content or rich companion. Input, hashing, PDFium, OCR, and artifact stages
/// remain unentered after rejection.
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
fn inspect_with_session(
    path: &Path,
    options: &InspectOptions,
    ocr: &mut images::OcrSession,
) -> InspectReport {
    inspect_with_pinned_session(path, None, options, ocr)
}

/// Inspect one file while reusing an optional admitted [`hashing::PinnedFile`] descriptor
/// and the caller's lazy OCR session when supported.
///
/// Accepts a source path, an optional pre-admitted [`hashing::PinnedFile`], inspection limits
/// and output options, and a mutable OCR session. Delegates to
/// [`inspect_with_verified_pinned_session`] without pre-verified metadata format identity.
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

/// Builds a [`office_admission::PinnedSource`] by duplicating an already-admitted
/// [`hashing::PinnedFile`] descriptor without reopening any filesystem pathname.
///
/// Accepts `&hashing::PinnedFile`. Returns a verified [`office_admission::PinnedSource`] or a
/// content-free [`office_admission::TerminalOutcome`] on clone, identity, or physical-cap failure.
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

/// Runs the pinned `anydoc` Office/ODF/RTF/EPUB/legacy-workbook pipeline and populates `report`
/// with units, private [`rich_projection::RichCompanion`], typed diagnostics, and any ADR-004
/// terminal outcome.
///
/// Accepts the admitted [`office_admission::PinnedSource`], [`anydoc_bridge::AssignedAnydocFormat`],
/// metadata-stage [`reports::EncryptionStatus`], mutable [`InspectReport`], and [`InspectOptions`].
/// When an admitted modern package emits empty non-`PageBreak` units without prior recovery or a
/// resource-cap stop (for example a PPTX slide whose `<p:sp>` omits `<p:txBody>`), executes at
/// most one bounded native recovery pass within the remaining character/token budget and replaces
/// only units where the native reader recovers actual content. Preserves original 1-based source
/// ordinals, marker indices, and diagnostic severity/codes/unit indices without reopening any
/// filesystem pathname. Never panics.
fn extract_anydoc_into_report(
    pinned_source: &office_admission::PinnedSource,
    format: anydoc_bridge::AssignedAnydocFormat,
    encryption_status: reports::EncryptionStatus,
    report: &mut InspectReport,
    options: &InspectOptions,
) {
    let selection = options
        .native_selection
        .clone()
        .unwrap_or(reports::NativeSelection::All);
    let request = anydoc_bridge::AnydocExtractRequest {
        source: pinned_source,
        format,
        selection,
        max_chars: options.max_chars,
        max_tokens: options.max_tokens,
        encryption_status,
    };
    let mut outcome = anydoc_bridge::extract_anydoc(&request);

    maybe_recover_empty_modern_units(pinned_source, format, options, &mut outcome);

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
/// Accepts the admitted [`office_admission::PinnedSource`], [`anydoc_bridge::AssignedAnydocFormat`],
/// [`InspectOptions`], and mutable [`anydoc_bridge::AnydocExtractOutcome`]. Uses the remaining
/// character and token budgets after already-retained units, replaces only units where the native
/// reader recovered real text (or removes units omitted by remaining-budget exhaustion), preserves
/// original 1-based ordinals, and records a `native_fallback` warning diagnostic whenever recovery
/// supplies content. Performs zero pathname reopens and never panics.
fn maybe_recover_empty_modern_units(
    pinned_source: &office_admission::PinnedSource,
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
    let Ok(bytes) = pinned_source.read_admitted_bytes() else {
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
    let Ok(recovery) = office_plan::recover_modern_units(
        planned_format,
        pinned_source,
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
fn inspect_with_verified_pinned_session(
    path: &Path,
    pinned: Option<&hashing::PinnedFile>,
    verified_format: Option<&reports::FormatIdentity>,
    encryption_status: reports::EncryptionStatus,
    options: &InspectOptions,
    ocr: &mut images::OcrSession,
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
            // Priority 1: PDFs ALWAYS route to LiteParse, never to anydoc.
            pdf::inspect(path, &mut report, options, ocr);
        } else if report.format.bucket == "Images" {
            // Priority 2: Raster images ALWAYS route to native image/OCR readers, never to anydoc.
            let mime = report.format.detected_mime.as_deref().unwrap_or("");
            if metadata::is_supported_raster_format(
                mime,
                &report.format.extension,
                &report.format.basis,
            ) {
                images::inspect(path, &mut report, options, ocr);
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
                    &source,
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
                        || iwork::inspect(&mut archive, &mut report, options, ocr)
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
            Some("application/xml" | "text/xml")
        ) || (report.format.basis == "extension" && extension == "xml")
        {
            xml_profile::inspect(path, &mut report, options);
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
    #[ignore = "requires local eng.traineddata, set TESSDATA_PREFIX"]
    fn one_inspector_reuses_its_ocr_engine_between_files() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/image.png");
        let options = InspectOptions {
            probe_ocr: true,
            ..Default::default()
        };
        let mut inspector = Inspector::default();
        let first = inspector.extract_transitional(&path, &options);
        assert!(first.errors.is_empty(), "{:?}", first.errors);
        let handle = inspector.ocr.api.as_ref().unwrap().handle.clone();
        let second = inspector.extract_transitional(&path, &options);
        assert!(second.errors.is_empty(), "{:?}", second.errors);
        assert!(std::sync::Arc::ptr_eq(
            &handle,
            &inspector.ocr.api.as_ref().unwrap().handle
        ));
        assert_eq!(second.image.unwrap().probe.unwrap().word_count, 0);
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
}
