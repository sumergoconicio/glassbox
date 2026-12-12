//! Module: glassbox-inspect admitted Office/ODF/RTF/EPUB/legacy-workbook extraction orchestrator.
//! File: anydoc_bridge.rs.
//! Responsibility: Gate `anydoc::to_document` strictly to assigned formats over a single pinned
//! regular-file descriptor, enforce ADR-004 confirmed-encryption and ZIP-admission stops before
//! parsing, plan and preserve original 1-based ordinals under ADR-002, execute at most one
//! bounded native recovery on admitted modern packages, apply shared plain/rich source budgeting
//! under ADR-003, and expose a clean integration entry point for report population.

use crate::anydoc_render::{bounded_sheet_preview_to_fragment, convert_anydoc_unit_to_fragment};
use crate::archive::{Archive, ArchiveError, ArchiveErrorClass};
use crate::legacy_office::{self, EncryptionState, OLE_MAGIC};
use crate::legacy_sheet::{self, BoundedSheetPreview, LegacyWorkbookFormat};
use crate::office_admission::{
    PinnedSource, TerminalOutcome, check_encryption_readiness, sanitize_diagnostic_message,
};
use crate::office_plan::{
    self, CorrespondenceOutcome, CorrespondenceReport, CorrespondenceStrategy,
    NativeRecoveryBudget, PlanOmission, PlannedOfficeFormat, SourcePlan,
};
use crate::reports::{
    Completeness, ContentOrigin, ContentRow, ContentUnit, Diagnostic, DiagnosticSeverity,
    DiagnosticStage, EncryptionStatus, ExtractionProvenance, FactSource, FormatIdentity,
    NativeSelection, NativeUnit, QualifiedCount,
};
use crate::rich_projection::{
    DocumentBudgetState, MAX_UNIT_CHARS, RichBlock, RichCompanion, RichUnitFragment, SourceBudget,
    budget_companion, budget_unit_fragment_shared, render_plain_fragment,
};
use crate::selection::SelectionPlan;
use crate::{InspectOptions, InspectReport};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom};

/// Engine identifier recorded on primary `anydoc`-extracted units.
pub const ANYDOC_ENGINE: &str = "anydoc";

/// Diagnostic code and engine tag recorded whenever bounded modern native recovery runs.
pub const NATIVE_FALLBACK_ENGINE: &str = "native_fallback";

/// Maximum ODF manifest bytes read when checking `<manifest:encryption-data>`.
const MAX_ODF_MANIFEST_BYTES: u64 = 4 << 20;

/// Strict allowlist of document formats assigned to the `anydoc` extraction pipeline.
///
/// Explicitly excludes PDFs, raster images, modern spreadsheets (`.xlsx`, `.xlsm`, `.ods`),
/// and out-of-scope spreadsheet templates (`.xltx`, `.xltm`, `.ots`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AssignedAnydocFormat {
    /// OOXML WordprocessingML (`.docx`, `.docm`, `.dotx`, `.dotm`).
    Docx,
    /// OOXML PresentationML (`.pptx`, `.pptm`, `.ppsx`, `.ppsm`, `.potx`, `.potm`).
    Pptx,
    /// OpenDocument Text (`.odt`, `.ott`).
    Odt,
    /// OpenDocument Presentation (`.odp`, `.otp`).
    Odp,
    /// EPUB 2/3 publication (`.epub`).
    Epub,
    /// Legacy binary Word 97-2003 (`.doc`).
    Doc,
    /// Rich Text Format (`.rtf`).
    Rtf,
    /// Legacy binary PowerPoint 97-2003 (`.ppt`, `.pps`, `.pot`).
    Ppt,
    /// Legacy binary Excel 97-2003 workbook (`.xls`).
    Xls,
    /// Binary SpreadsheetML OPC workbook (`.xlsb`).
    Xlsb,
}

impl AssignedAnydocFormat {
    /// Resolves an assigned `anydoc` format from a transitional [`InspectReport`]'s detected
    /// format identity while explicitly excluding PDF, images, XLSX, XLSM, ODS, and unsupported
    /// spreadsheet templates (XLTX, XLTM, OTS).
    ///
    /// Accepts `&InspectReport`. Returns `Some(AssignedAnydocFormat)` only when verified MIME,
    /// content-type, or generic container + allowed suffix unambiguously match an assigned
    /// format, and `None` for excluded formats or genuine byte-level mismatches. Performs no I/O.
    pub fn from_metadata(report: &InspectReport) -> Option<Self> {
        Self::from_format_fields(
            report.format.detected_mime.as_deref(),
            report.format.detected_name.as_deref(),
            &report.format.extension,
            &report.format.basis,
            &report.format.bucket,
        )
    }

    /// Resolves an assigned `anydoc` format from a canonical v2/v3 [`FormatIdentity`].
    ///
    /// Accepts `&FormatIdentity`. Returns `Some(AssignedAnydocFormat)` for assigned formats and
    /// `None` for excluded or mismatched formats. Performs no I/O and cannot fail.
    pub fn from_format_identity(format: &FormatIdentity) -> Option<Self> {
        Self::from_format_fields(
            format.detected_mime.as_deref(),
            format.detected_name.as_deref(),
            &format.extension,
            &format.basis,
            &format.bucket,
        )
    }

    /// Internal shared resolver matching verified MIME/content-type/name/suffix fields.
    ///
    /// Accepts optional detected MIME, optional detected name, literal extension, detection basis,
    /// and display bucket. Enforces explicit exclusions for PDF, images, XLSX/XLSM/ODS, and
    /// XLTX/XLTM/OTS before checking exact Office/ODF/RTF/EPUB MIMEs and generic-container
    /// extension fallbacks. Performs no I/O and cannot fail.
    fn from_format_fields(
        detected_mime: Option<&str>,
        detected_name: Option<&str>,
        extension: &str,
        basis: &str,
        bucket: &str,
    ) -> Option<Self> {
        let ext = extension.trim_start_matches('.').to_ascii_lowercase();
        let mime = detected_mime.map(|m| m.trim().to_ascii_lowercase());
        let name = detected_name.map(|n| n.trim().to_ascii_lowercase());

        // Hard exclusions: PDF, raster/vector images, modern XML/ODF spreadsheets, and
        // out-of-scope spreadsheet templates are NEVER routed through anydoc.
        if matches!(bucket, "PDF" | "Images" | "Vector Graphics" | "AI Models") {
            return None;
        }
        if let Some(ref m) = mime
            && is_explicitly_excluded_mime(m)
        {
            return None;
        }
        if let Some(ref n) = name
            && is_explicitly_excluded_name(n)
        {
            return None;
        }

        // Exact verified MIME / OOXML content-type matches (bytes-first precedence).
        if let Some(ref m) = mime {
            if let Some(resolved) = format_from_exact_mime(m) {
                return Some(resolved);
            }
            // If byte detection established a specific non-generic MIME outside the allowlist
            // (for example `image/png` or `application/json` renamed to `.docx`), respect the
            // genuine mismatch and do NOT fall back to suffix matching.
            let is_generic_container = matches!(
                m.as_str(),
                "application/zip" | "application/x-cfb" | "application/octet-stream" | "text/plain"
            );
            if !is_generic_container && basis == "bytes" {
                return None;
            }
        }

        // Generic container (ZIP/CFB) or extension-basis fallback against the exact allowlist.
        match ext.as_str() {
            "docx" | "docm" | "dotx" | "dotm" => Some(Self::Docx),
            "pptx" | "pptm" | "ppsx" | "ppsm" | "potx" | "potm" => Some(Self::Pptx),
            "odt" | "ott" => Some(Self::Odt),
            "odp" | "otp" => Some(Self::Odp),
            "epub" => Some(Self::Epub),
            "doc" => Some(Self::Doc),
            "rtf" => Some(Self::Rtf),
            "ppt" | "pps" | "pot" => Some(Self::Ppt),
            "xls" => Some(Self::Xls),
            "xlsb" => Some(Self::Xlsb),
            // Explicitly excludes pdf, xlsx, xlsm, ods, xltx, xltm, ots, images, zip, etc.
            _ => None,
        }
    }

    /// Reports whether this format uses a ZIP container requiring [`PinnedSource::audit_zip`].
    ///
    /// Accepts `self`. Returns `true` for DOCX, PPTX, ODT, ODP, EPUB, and XLSB. Cannot fail.
    pub fn is_zip_package(self) -> bool {
        matches!(
            self,
            Self::Docx | Self::Pptx | Self::Odt | Self::Odp | Self::Epub | Self::Xlsb
        )
    }

    /// Reports whether this format is an admitted modern package eligible for at most one
    /// bounded native recovery under ADR-004.
    ///
    /// Accepts `self`. Returns `true` for DOCX, PPTX, ODT, ODP, and EPUB; `false` for all
    /// legacy binary/RTF formats and legacy workbooks. Cannot fail.
    pub fn is_modern_recoverable(self) -> bool {
        matches!(
            self,
            Self::Docx | Self::Pptx | Self::Odt | Self::Odp | Self::Epub
        )
    }

    /// Reports whether this format is an OLE2-wrapped OOXML candidate (`Docx`, `Pptx`, `Xlsb`)
    /// whose encrypted form starts with [`OLE_MAGIC`] (`EncryptedPackage`).
    ///
    /// Accepts `self`. Returns `bool`. Cannot fail.
    fn may_be_ole_encrypted_ooxml(self) -> bool {
        matches!(self, Self::Docx | Self::Pptx | Self::Xlsb)
    }

    /// Reports whether this format is a legacy binary workbook (`Xls` or `Xlsb`).
    ///
    /// Accepts `self`. Returns `bool`. Cannot fail.
    pub fn is_legacy_workbook(self) -> bool {
        matches!(self, Self::Xls | Self::Xlsb)
    }

    /// Maps this assigned format to its [`PlannedOfficeFormat`] when applicable.
    ///
    /// Accepts `self`. Returns `Some(PlannedOfficeFormat)` for document/deck/book formats and
    /// `None` for legacy workbooks (`Xls`, `Xlsb`). Cannot fail.
    pub fn to_planned_format(self) -> Option<PlannedOfficeFormat> {
        match self {
            Self::Docx => Some(PlannedOfficeFormat::Docx),
            Self::Pptx => Some(PlannedOfficeFormat::Pptx),
            Self::Odt => Some(PlannedOfficeFormat::Odt),
            Self::Odp => Some(PlannedOfficeFormat::Odp),
            Self::Epub => Some(PlannedOfficeFormat::Epub),
            Self::Doc => Some(PlannedOfficeFormat::Doc),
            Self::Rtf => Some(PlannedOfficeFormat::Rtf),
            Self::Ppt => Some(PlannedOfficeFormat::Ppt),
            Self::Xls | Self::Xlsb => None,
        }
    }
}

/// Reports whether a lowercase MIME/content-type string belongs to an explicitly excluded format.
///
/// Accepts a lowercase MIME string. Returns `true` for PDF, images, XLSX, XLSM, ODS, XLTX,
/// XLTM, and OTS. Cannot fail.
fn is_explicitly_excluded_mime(mime: &str) -> bool {
    mime == "application/pdf"
        || mime.starts_with("image/")
        || matches!(
            mime,
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                | "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"
                | "application/vnd.ms-excel.sheet.macroenabled.12"
                | "application/vnd.ms-excel.sheet.macroenabled.main+xml"
                | "application/vnd.oasis.opendocument.spreadsheet"
                | "application/vnd.openxmlformats-officedocument.spreadsheetml.template"
                | "application/vnd.openxmlformats-officedocument.spreadsheetml.template.main+xml"
                | "application/vnd.ms-excel.template.macroenabled.12"
                | "application/vnd.ms-excel.template.macroenabled.main+xml"
                | "application/vnd.oasis.opendocument.spreadsheet-template"
        )
}

/// Reports whether a lowercase detected format name belongs to an explicitly excluded workbook
/// or spreadsheet template format.
///
/// Accepts a lowercase detected name. Returns `true` for XLSX, XLSM, ODS, XLTX, XLTM, OTS,
/// and PDF. Cannot fail.
fn is_explicitly_excluded_name(name: &str) -> bool {
    matches!(
        name,
        "portable document format"
            | "pdf"
            | "excel workbook"
            | "excel macro-enabled workbook"
            | "opendocument spreadsheet"
            | "excel template"
            | "excel macro-enabled template"
            | "opendocument spreadsheet template"
    )
}

/// Maps an exact lowercase verified MIME or OOXML content-type string to [`AssignedAnydocFormat`].
///
/// Accepts a lowercase MIME string. Returns `Some(AssignedAnydocFormat)` on exact match or
/// `None` otherwise. Cannot fail.
fn format_from_exact_mime(mime: &str) -> Option<AssignedAnydocFormat> {
    match mime {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        | "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
        | "application/vnd.ms-word.document.macroenabled.12"
        | "application/vnd.ms-word.document.macroenabled.main+xml"
        | "application/vnd.openxmlformats-officedocument.wordprocessingml.template"
        | "application/vnd.openxmlformats-officedocument.wordprocessingml.template.main+xml"
        | "application/vnd.ms-word.template.macroenabled.12"
        | "application/vnd.ms-word.template.macroenabledtemplate.main+xml" => {
            Some(AssignedAnydocFormat::Docx)
        }
        "application/vnd.openxmlformats-officedocument.presentationml.presentation"
        | "application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"
        | "application/vnd.ms-powerpoint.presentation.macroenabled.12"
        | "application/vnd.ms-powerpoint.presentation.macroenabled.main+xml"
        | "application/vnd.openxmlformats-officedocument.presentationml.slideshow"
        | "application/vnd.openxmlformats-officedocument.presentationml.slideshow.main+xml"
        | "application/vnd.ms-powerpoint.slideshow.macroenabled.12"
        | "application/vnd.ms-powerpoint.slideshow.macroenabled.main+xml"
        | "application/vnd.openxmlformats-officedocument.presentationml.template"
        | "application/vnd.openxmlformats-officedocument.presentationml.template.main+xml"
        | "application/vnd.ms-powerpoint.template.macroenabled.12"
        | "application/vnd.ms-powerpoint.template.macroenabled.main+xml" => {
            Some(AssignedAnydocFormat::Pptx)
        }
        "application/vnd.oasis.opendocument.text"
        | "application/vnd.oasis.opendocument.text-template" => Some(AssignedAnydocFormat::Odt),
        "application/vnd.oasis.opendocument.presentation"
        | "application/vnd.oasis.opendocument.presentation-template" => {
            Some(AssignedAnydocFormat::Odp)
        }
        "application/epub+zip" => Some(AssignedAnydocFormat::Epub),
        "application/msword" => Some(AssignedAnydocFormat::Doc),
        "application/rtf" | "text/rtf" => Some(AssignedAnydocFormat::Rtf),
        "application/vnd.ms-powerpoint" => Some(AssignedAnydocFormat::Ppt),
        "application/vnd.ms-excel" => Some(AssignedAnydocFormat::Xls),
        "application/vnd.ms-excel.sheet.binary.macroenabled.12"
        | "application/vnd.ms-excel.sheet.binary.macroenabled.main" => {
            Some(AssignedAnydocFormat::Xlsb)
        }
        _ => None,
    }
}

/// Explicit unit-level omission preserving original 1-based source ordinals without body leaks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnydocOmission {
    /// Original 1-based source ordinal (`0` only for unattributable legacy tables).
    pub unit_index: usize,
    /// Package-internal source part path when known.
    pub source_part: Option<String>,
    /// Stable machine-readable omission code.
    pub code: String,
    /// Content-free diagnostic explanation.
    pub reason: String,
}

impl From<PlanOmission> for AnydocOmission {
    /// Converts an [`office_plan::PlanOmission`] into an [`AnydocOmission`].
    ///
    /// Accepts an owned `PlanOmission`. Returns `AnydocOmission` with sanitized reason.
    fn from(value: PlanOmission) -> Self {
        Self {
            unit_index: value.unit_index,
            source_part: value.source_part,
            code: value.code,
            reason: sanitize_diagnostic_message(&value.reason),
        }
    }
}

/// Input request for pinned `anydoc`-backed extraction with selection, budgets, and readiness.
pub struct AnydocExtractRequest<'a> {
    /// Descriptor-pinned regular source file (never reopened by pathname).
    pub source: &'a PinnedSource,
    /// Assigned Office/ODF/RTF/EPUB/legacy-workbook format.
    pub format: AssignedAnydocFormat,
    /// Requested native-unit selection (`All`, `FirstN`, or explicit 1-based `Ranges`).
    pub selection: NativeSelection,
    /// Caller total character limit (applied alongside the 65,536-char per-unit ceiling).
    pub max_chars: usize,
    /// Optional caller whitespace-word token limit.
    pub max_tokens: Option<usize>,
    /// Metadata-stage encryption observation; `EncryptedInaccessible` stops immediately with 0 calls.
    pub encryption_status: EncryptionStatus,
}

impl<'a> AnydocExtractRequest<'a> {
    /// Creates a request with standard full-document defaults (`All`, 64 MiB chars, no token cap).
    ///
    /// Accepts a pinned source reference and [`AssignedAnydocFormat`]. Returns an
    /// [`AnydocExtractRequest`] ready for [`extract_anydoc`]. Performs no I/O and cannot fail.
    pub fn new(source: &'a PinnedSource, format: AssignedAnydocFormat) -> Self {
        Self {
            source,
            format,
            selection: NativeSelection::All,
            max_chars: 64 << 20,
            max_tokens: None,
            encryption_status: EncryptionStatus::Unknown,
        }
    }
}

/// Complete extraction outcome produced by [`extract_anydoc`], keeping all `anydoc` types private.
#[derive(Debug, Clone)]
pub struct AnydocExtractOutcome {
    /// Primary native unit kind reported for selection coverage.
    pub primary_unit: NativeUnit,
    /// Qualified pre-selection available source-unit count.
    pub available: QualifiedCount,
    /// Retained v3 [`ContentUnit`] records in ascending original 1-based `unit_index` order.
    pub units: Vec<ContentUnit>,
    /// Private rich Markdown companion aligned to retained `unit_index` values.
    pub companion: RichCompanion,
    /// Content-free extraction diagnostics (always retaining the first trigger diagnostic on recovery).
    pub diagnostics: Vec<Diagnostic>,
    /// Explicit omissions preserving original 1-based source ordinals.
    pub omissions: Vec<AnydocOmission>,
    /// Overall completeness (`Exact`, `Partial`, or `Unavailable`).
    pub completeness: Completeness,
    /// `true` when bounded single native recovery executed on an admitted modern package.
    pub recovery_used: bool,
    /// `true` when a character, token, unit, row, or column cap truncated retained content.
    pub truncated: bool,
    /// Typed ADR-004 terminal outcome when admission failed, encryption locked the file, a cap
    /// stopped work, recovery failed, or a legacy reader failed.
    pub terminal: Option<TerminalOutcome>,
    /// Count of `anydoc::to_document` invocations attempted during this extraction call.
    pub anydoc_calls: usize,
}

impl AnydocExtractOutcome {
    /// Constructs a stopped outcome with zero `anydoc` calls and one terminal diagnostic.
    ///
    /// Accepts a [`TerminalOutcome`] and `anydoc_calls` count. Returns an [`AnydocExtractOutcome`]
    /// with empty units, unavailable coverage, and the sanitized terminal diagnostic.
    fn stopped(terminal: TerminalOutcome, anydoc_calls: usize) -> Self {
        let diag = terminal.to_diagnostic(None);
        let completeness = if terminal.is_resource_cap() {
            Completeness::Partial
        } else {
            Completeness::Unavailable
        };
        let truncated = terminal.is_resource_cap();
        Self {
            primary_unit: NativeUnit::Unknown,
            available: QualifiedCount::default(),
            units: Vec::new(),
            companion: RichCompanion::new(),
            diagnostics: vec![diag],
            omissions: Vec::new(),
            completeness,
            recovery_used: false,
            truncated,
            terminal: Some(terminal),
            anydoc_calls,
        }
    }

    /// Constructs a selection-error outcome preserving known pre-selection availability.
    ///
    /// Accepts the primary unit kind, qualified available count, error code, message, and
    /// optional [`TerminalOutcome`]. Performs no I/O and cannot fail.
    fn selection_error(
        primary_unit: NativeUnit,
        available: QualifiedCount,
        code: &'static str,
        message: String,
        terminal: Option<TerminalOutcome>,
        anydoc_calls: usize,
    ) -> Self {
        Self {
            primary_unit,
            available,
            units: Vec::new(),
            companion: RichCompanion::new(),
            diagnostics: vec![Diagnostic {
                stage: DiagnosticStage::Selection,
                severity: DiagnosticSeverity::Error,
                code: code.to_owned(),
                message: sanitize_diagnostic_message(&message),
                unit_index: None,
            }],
            omissions: Vec::new(),
            completeness: Completeness::Unavailable,
            recovery_used: false,
            truncated: false,
            terminal,
            anydoc_calls,
        }
    }
}

/// Runs the complete ADR-002 / ADR-003 / ADR-004 extraction flow for an admitted regular file
/// assigned to `anydoc`.
///
/// Accepts an [`AnydocExtractRequest`] carrying a descriptor-pinned [`PinnedSource`].
/// Enforces:
/// 1. Immediate stop on confirmed encryption (`encryption_status`, OLE2 `EncryptedPackage`,
///    Word FIB `fEncrypted`, PPT `EncryptedSummary`/`Current User`, BIFF `FILEPASS`, and ODF
///    `manifest:encryption-data`) with zero `anydoc::to_document` calls.
/// 2. Immediate stop on ZIP admission violations or caps via [`PinnedSource::audit_zip`] with
///    zero `anydoc::to_document` calls.
/// 3. Pre-selection source planning and verified correspondence for modern packages (`DOCX`,
///    `PPTX`, `ODT`, `ODP`, `EPUB`), with at most one bounded native recovery on conversion or
///    correspondence failure (never on resource caps) using remaining budgets and retaining the
///    first diagnostic.
/// 4. Logical top-level block extraction for `DOC`/`RTF`, single-document semantics without
///    slide markers for binary `PPT`/`PPS`/`POT`, and bounded 6x256 sheet previews for
///    `XLS`/`XLSB`.
/// 5. Unified plain-text and rich-Markdown source budgeting with single-charge referenced notes.
///
/// Returns [`AnydocExtractOutcome`]; never panics and never reopens the filesystem pathname.
pub fn extract_anydoc(request: &AnydocExtractRequest<'_>) -> AnydocExtractOutcome {
    // 1. Metadata-stage confirmed encryption check stops before any I/O or parser invocation.
    if let Err(terminal) = check_encryption_readiness(request.encryption_status) {
        return AnydocExtractOutcome::stopped(terminal, 0);
    }

    // 2. Legacy workbooks (XLS / XLSB) own directory-first admission and pairing.
    if request.format.is_legacy_workbook() {
        return extract_legacy_workbook(request);
    }

    // 3. Container-level encryption and ZIP admission checks on the pinned descriptor.
    if request.format.may_be_ole_encrypted_ooxml()
        && let Some(terminal) = check_ole_encrypted_ooxml(request.source)
    {
        return AnydocExtractOutcome::stopped(terminal, 0);
    }

    if matches!(
        request.format,
        AssignedAnydocFormat::Doc | AssignedAnydocFormat::Ppt
    ) && let Some(terminal) = check_legacy_ole_encryption(request.source)
    {
        return AnydocExtractOutcome::stopped(terminal, 0);
    }

    if request.format.is_zip_package() {
        if let Err(terminal) = request.source.audit_zip() {
            return AnydocExtractOutcome::stopped(terminal, 0);
        }
        if matches!(
            request.format,
            AssignedAnydocFormat::Odt | AssignedAnydocFormat::Odp
        ) && let Some(terminal) = check_odf_manifest_encryption(request.source)
        {
            return AnydocExtractOutcome::stopped(terminal, 0);
        }
    }

    // 4. Binary PPT/PPS/POT validates selection BEFORE reading full bytes or calling anydoc.
    if request.format == AssignedAnydocFormat::Ppt {
        return extract_binary_ppt(request);
    }

    // 5. Read bounded admitted bytes directly from the pinned descriptor.
    let bytes = match request.source.read_admitted_bytes() {
        Ok(bytes) => bytes,
        Err(terminal) => return AnydocExtractOutcome::stopped(terminal, 0),
    };

    // 6. Dispatch to modern package or legacy reflowable (DOC/RTF) flow.
    match request.format {
        AssignedAnydocFormat::Docx
        | AssignedAnydocFormat::Pptx
        | AssignedAnydocFormat::Odt
        | AssignedAnydocFormat::Odp
        | AssignedAnydocFormat::Epub => extract_modern_package(request, &bytes),
        AssignedAnydocFormat::Doc | AssignedAnydocFormat::Rtf => {
            extract_doc_or_rtf(request, &bytes)
        }
        AssignedAnydocFormat::Ppt | AssignedAnydocFormat::Xls | AssignedAnydocFormat::Xlsb => {
            unreachable!("handled above")
        }
    }
}

/// Applies pinned `anydoc` extraction directly onto a transitional [`InspectReport`] for
/// Wave 5 integration in `lib.rs`.
///
/// Accepts an admitted `&PinnedSource`, mutable `&mut InspectReport` (with `report.format`
/// already detected), and `&InspectOptions`.
/// - Returns `Ok(false)` immediately when the detected format is NOT assigned to `anydoc`
///   (such as PDF, raster images, XLSX, XLSM, ODS, XLTX, XLTM, OTS, CSV, JSON, XML, text).
/// - Returns `Err(TerminalOutcome)` when admission fails, confirmed encryption locks the
///   document, an admission resource cap fires with zero verified units, or a legacy reader
///   fails with zero verified units.
/// - Returns `Ok(true)` when handled, populating `report.native_unit`, `report.native_available`,
///   `report.native_units`, `report.rich_companion`, `report.counts`, `report.text`, and any
///   non-fatal selection, omission, cap, or `native_fallback` diagnostics in `report.errors`.
pub fn apply_anydoc_extraction_to_report(
    pinned: &PinnedSource,
    report: &mut InspectReport,
    options: &InspectOptions,
) -> Result<bool, TerminalOutcome> {
    let Some(format) = AssignedAnydocFormat::from_metadata(report) else {
        return Ok(false);
    };

    let selection = options
        .native_selection
        .clone()
        .unwrap_or(NativeSelection::All);
    let request = AnydocExtractRequest {
        source: pinned,
        format,
        selection,
        max_chars: options.max_chars,
        max_tokens: options.max_tokens,
        encryption_status: EncryptionStatus::Unknown,
    };

    let outcome = extract_anydoc(&request);

    if let Some(terminal) = outcome.terminal.clone()
        && (terminal.is_confirmed_encrypted()
            || matches!(terminal, TerminalOutcome::AdmissionRejected { .. })
            || (outcome.units.is_empty() && !is_selection_only_outcome(&outcome)))
    {
        for diag in &outcome.diagnostics {
            report.error(diagnostic_stage_tag(diag), &diag.message);
        }
        return Err(terminal);
    }

    report.native_unit = outcome.primary_unit.clone();
    report.native_available = outcome.available.clone();
    report.rich_companion = (!outcome.companion.is_empty()).then_some(outcome.companion);
    report.text.truncated |= outcome.truncated || outcome.completeness == Completeness::Partial;

    // Populate summary counts for transitional callers.
    if let Some(total) = report
        .native_available
        .value
        .and_then(|v| usize::try_from(v).ok())
    {
        match format {
            AssignedAnydocFormat::Pptx | AssignedAnydocFormat::Odp => {
                report.counts.slides = Some(total);
            }
            AssignedAnydocFormat::Epub => {
                report.counts.spine_items = Some(total);
            }
            AssignedAnydocFormat::Xls | AssignedAnydocFormat::Xlsb => {
                report.counts.sheets = Some(total);
            }
            AssignedAnydocFormat::Docx
            | AssignedAnydocFormat::Odt
            | AssignedAnydocFormat::Doc
            | AssignedAnydocFormat::Rtf => {
                let table_count = outcome
                    .units
                    .iter()
                    .filter(|u| u.unit == NativeUnit::Table)
                    .count();
                if table_count > 0 {
                    report.counts.tables = Some(table_count);
                }
                report.counts.paragraphs = Some(total);
            }
            AssignedAnydocFormat::Ppt => {}
        }
    }

    // Mirror retained plain text into `report.text` within `options.max_chars` for transitional
    // callers while preserving `report.native_units` untouched.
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
    report.native_units = outcome.units;

    for diag in &outcome.diagnostics {
        report.error(diagnostic_stage_tag(diag), &diag.message);
    }

    Ok(true)
}

/// Reports whether an extraction outcome contains only a selection-stage error.
///
/// Accepts `&AnydocExtractOutcome`. Returns `true` when at least one diagnostic has
/// `DiagnosticStage::Selection`. Performs no I/O and cannot fail.
fn is_selection_only_outcome(outcome: &AnydocExtractOutcome) -> bool {
    outcome
        .diagnostics
        .iter()
        .any(|d| d.stage == DiagnosticStage::Selection)
}

/// Maps a [`Diagnostic`] to a stable static stage tag accepted by `InspectReport::error`.
///
/// Accepts `&Diagnostic`. Returns `&'static str`. Performs no I/O and cannot fail.
fn diagnostic_stage_tag(diag: &Diagnostic) -> &'static str {
    if diag.code == NATIVE_FALLBACK_ENGINE {
        return NATIVE_FALLBACK_ENGINE;
    }
    match diag.stage {
        DiagnosticStage::Selection => "selection",
        DiagnosticStage::Input => "input",
        DiagnosticStage::Detection => "detection",
        DiagnosticStage::Ocr => "ocr",
        DiagnosticStage::Media => "media",
        DiagnosticStage::Artifact => "output",
        _ => "anydoc",
    }
}

// ---------------------------------------------------------------------------
// Pre-conversion encryption checks on pinned descriptors (ADR-004)
// ---------------------------------------------------------------------------

/// Checks whether a pinned descriptor starts with the 8-byte OLE2 CFB signature.
///
/// Accepts `&PinnedSource`. Clones and rewinds the descriptor without reopening any path.
/// Returns `true` when the first 8 bytes equal [`OLE_MAGIC`], `false` otherwise.
fn pinned_starts_with_ole_magic(source: &PinnedSource) -> bool {
    let Ok(mut file) = source.try_clone() else {
        return false;
    };
    let mut magic = [0u8; 8];
    let matched = file.seek(SeekFrom::Start(0)).is_ok()
        && file.read_exact(&mut magic).is_ok()
        && magic == OLE_MAGIC;
    let _ = file.seek(SeekFrom::Start(0));
    matched
}

/// Inspects an OLE2-wrapped OOXML candidate (`Docx`, `Pptx`, `Xlsb`) for `EncryptedPackage`.
///
/// Accepts `&PinnedSource`. Returns `Some(TerminalOutcome::ConfirmedEncrypted)` when OLE2
/// encryption is confirmed, `Some(TerminalOutcome::AdmissionRejected)` on descriptor failure,
/// or `None` when the file is not OLE2-wrapped. Never calls `anydoc`.
fn check_ole_encrypted_ooxml(source: &PinnedSource) -> Option<TerminalOutcome> {
    if !pinned_starts_with_ole_magic(source) {
        return None;
    }
    let mut cloned = match source.try_clone() {
        Ok(file) => file,
        Err(terminal) => return Some(terminal),
    };
    match legacy_office::inspect_ole_file(&mut cloned, source.len()) {
        Ok(ole) => match ole.encrypted {
            EncryptionState::Locked(reason) => Some(TerminalOutcome::ConfirmedEncrypted {
                code: "confirmed_encrypted_package",
                message: format!(
                    "confirmed encryption ({reason}) prevents offline content extraction"
                ),
            }),
            _ => None,
        },
        Err(_) => None,
    }
}

/// Inspects a legacy OLE2 document (`Doc`, `Ppt`) for confirmed encryption before conversion.
///
/// Accepts `&PinnedSource`. Returns `Some(TerminalOutcome::ConfirmedEncrypted)` on confirmed
/// Word FIB `fEncrypted`, `EncryptedPackage`, or PowerPoint encryption,
/// `Some(TerminalOutcome::ResourceCap)` on physical cap overflow, or `None` to proceed.
/// Never calls `anydoc`.
fn check_legacy_ole_encryption(source: &PinnedSource) -> Option<TerminalOutcome> {
    let mut cloned = match source.try_clone() {
        Ok(file) => file,
        Err(terminal) => return Some(terminal),
    };
    if !pinned_starts_with_ole_magic(source) {
        return None;
    }
    match legacy_office::inspect_ole_file(&mut cloned, source.len()) {
        Ok(ole) => match ole.encrypted {
            EncryptionState::Locked(reason) => Some(TerminalOutcome::ConfirmedEncrypted {
                code: "confirmed_encrypted_package",
                message: format!(
                    "confirmed encryption ({reason}) prevents offline content extraction"
                ),
            }),
            _ => None,
        },
        Err(err) if is_resource_cap_reason(&err) => Some(TerminalOutcome::ResourceCap {
            code: "ole_resource_cap_exceeded",
            message: sanitize_diagnostic_message(&err),
        }),
        Err(_) => None,
    }
}

/// Inspects an already-audited ODF ZIP package's `META-INF/manifest.xml` for
/// `<manifest:encryption-data>` before calling `anydoc`.
///
/// Accepts `&PinnedSource`. Returns `Some(TerminalOutcome::ConfirmedEncrypted)` when the ODF
/// manifest declares encrypted entries, or `None` when unencrypted or absent. Never calls `anydoc`.
fn check_odf_manifest_encryption(source: &PinnedSource) -> Option<TerminalOutcome> {
    const MANIFEST_NS: &str = "urn:oasis:names:tc:opendocument:xmlns:manifest:1.0";
    let cloned = match source.try_clone() {
        Ok(file) => file,
        Err(terminal) => return Some(terminal),
    };
    let (mut archive, _summary) = match Archive::audit_file(cloned, source.len()) {
        Ok(pair) => pair,
        Err(err) => return Some(map_archive_audit_error(err)),
    };
    if !archive
        .names
        .iter()
        .any(|name| name == "META-INF/manifest.xml")
    {
        return None;
    }
    let Ok(Some(bytes)) = archive.read("META-INF/manifest.xml") else {
        return None;
    };
    if bytes.len() as u64 > MAX_ODF_MANIFEST_BYTES {
        return Some(TerminalOutcome::ResourceCap {
            code: "odf_manifest_cap_exceeded",
            message: "ODF manifest exceeds bounded inspection cap".to_owned(),
        });
    }
    if let Ok(root) = crate::xml::parse(&bytes)
        && !root.descendants(MANIFEST_NS, "encryption-data").is_empty()
    {
        return Some(TerminalOutcome::ConfirmedEncrypted {
            code: "confirmed_encrypted_odf",
            message: "ODF manifest declares encrypted content".to_owned(),
        });
    }
    None
}

// ---------------------------------------------------------------------------
// Modern package extraction + single bounded native recovery (ADR-002/003/004)
// ---------------------------------------------------------------------------

/// Extracts an admitted modern ZIP-backed package (`DOCX`, `PPTX`, `ODT`, `ODP`, `EPUB`)
/// with pre-selection planning, correspondence verification, unified plain/rich budgeting,
/// and at most one bounded native recovery on non-cap conversion or correspondence failure.
///
/// Accepts `&AnydocExtractRequest` and verified admitted package `bytes`. Returns
/// [`AnydocExtractOutcome`] preserving original 1-based ordinals, independent table/page-break
/// counters, speaker notes on owning slides, and the first diagnostic whenever recovery runs.
fn extract_modern_package(
    request: &AnydocExtractRequest<'_>,
    bytes: &[u8],
) -> AnydocExtractOutcome {
    let planned_format = request
        .format
        .to_planned_format()
        .expect("modern formats always map to PlannedOfficeFormat");

    // Step 1: Plan source units BEFORE applying selection (ADR-002).
    let plan: SourcePlan = match planned_format {
        PlannedOfficeFormat::Docx => office_plan::plan_docx(bytes),
        PlannedOfficeFormat::Pptx => office_plan::plan_pptx(bytes),
        PlannedOfficeFormat::Odt => office_plan::plan_odt(bytes),
        PlannedOfficeFormat::Odp => office_plan::plan_odp(bytes),
        PlannedOfficeFormat::Epub => office_plan::plan_epub(bytes),
        _ => unreachable!(),
    }
    .unwrap_or_else(|err| SourcePlan {
        format: planned_format,
        primary_unit_kind: NativeUnit::Unknown,
        units: Vec::new(),
        total_source_units: 0,
        capped: false,
        omissions: vec![PlanOmission {
            unit_index: 0,
            source_part: None,
            code: if is_resource_cap_reason(&err) {
                "plan_resource_cap".into()
            } else {
                "plan_failed".into()
            },
            reason: err,
        }],
    });

    if plan.primary_unit_kind == NativeUnit::Unknown
        && let Some(omission) = plan.omissions.first()
    {
        let terminal = if omission.code == "plan_resource_cap" {
            TerminalOutcome::ResourceCap {
                code: "plan_resource_cap_exceeded",
                message: sanitize_diagnostic_message(&omission.reason),
            }
        } else {
            TerminalOutcome::RecoverableModernFailure {
                code: "modern_plan_failed",
                message: sanitize_diagnostic_message(&omission.reason),
            }
        };
        return AnydocExtractOutcome::stopped(terminal, 0);
    }

    let primary_unit = plan.primary_unit_kind.clone();
    let available = QualifiedCount {
        unit: primary_unit.clone(),
        value: Some(plan.total_source_units as u64),
        source: FactSource::NativeStructure,
        completeness: if plan.capped {
            Completeness::Partial
        } else {
            Completeness::Exact
        },
    };

    // Handle zero-unit valid documents cleanly before selection slicing.
    if plan.total_source_units == 0 {
        if matches!(request.selection, NativeSelection::Ranges { .. }) {
            return AnydocExtractOutcome::selection_error(
                primary_unit,
                available,
                "selection",
                "every selected native-unit index is outside the available count 0".to_owned(),
                None,
                0,
            );
        }
        if matches!(request.selection, NativeSelection::FirstN { count: 0 }) {
            return AnydocExtractOutcome::selection_error(
                primary_unit,
                available,
                "selection",
                "native-unit first-N selection count must be positive".to_owned(),
                None,
                0,
            );
        }
        return AnydocExtractOutcome {
            primary_unit,
            available,
            units: Vec::new(),
            companion: RichCompanion::new(),
            diagnostics: Vec::new(),
            omissions: plan
                .omissions
                .into_iter()
                .map(AnydocOmission::from)
                .collect(),
            completeness: if plan.capped {
                Completeness::Partial
            } else {
                Completeness::Exact
            },
            recovery_used: false,
            truncated: plan.capped,
            terminal: plan.capped.then(|| TerminalOutcome::ResourceCap {
                code: "modern_unit_cap_exceeded",
                message: "modern document source plan reached unit cap".to_owned(),
            }),
            anydoc_calls: 0,
        };
    }

    // Step 2: Validate selection against pre-selection SourcePlan.
    let selected_units = match plan.select_units(&request.selection) {
        Ok(selected) => selected,
        Err(sel_err) => {
            return AnydocExtractOutcome::selection_error(
                primary_unit,
                available,
                "selection",
                sel_err,
                None,
                0,
            );
        }
    };
    let selected_ordinals: Vec<usize> = selected_units.iter().map(|u| u.unit_index).collect();

    // Step 3: Run verified correspondence via `office_plan::correspond_*`.
    let correspondence_res = match planned_format {
        PlannedOfficeFormat::Docx => office_plan::correspond_docx(bytes, &request.selection),
        PlannedOfficeFormat::Pptx => office_plan::correspond_pptx(bytes, &request.selection),
        PlannedOfficeFormat::Odt => office_plan::correspond_odt(bytes, &request.selection),
        PlannedOfficeFormat::Odp => office_plan::correspond_odp(bytes, &request.selection),
        PlannedOfficeFormat::Epub => office_plan::correspond_epub(bytes, &request.selection),
        _ => unreachable!(),
    };

    let correspondence: CorrespondenceReport = match correspondence_res {
        Ok(report) => report,
        Err(err) => {
            if is_resource_cap_reason(&err) {
                return AnydocExtractOutcome::stopped(
                    TerminalOutcome::ResourceCap {
                        code: "correspondence_resource_cap",
                        message: sanitize_diagnostic_message(&err),
                    },
                    0,
                );
            }
            // Attempt at most one bounded native recovery for a non-cap correspondence failure.
            return run_single_modern_recovery(
                request,
                planned_format,
                &plan,
                primary_unit,
                available,
                &selected_ordinals,
                Vec::new(),
                RichCompanion::new(),
                BTreeSet::new(),
                Vec::new(),
                Vec::new(),
                DocumentBudgetState::new(SourceBudget::new(request.max_chars, request.max_tokens)),
                false,
                "correspondence_failed",
                &err,
                selected_ordinals.first().copied(),
                0,
            );
        }
    };

    let anydoc_calls = correspondence.anydoc_calls;
    let scope_notes_per_unit = matches!(
        planned_format,
        PlannedOfficeFormat::Pptx | PlannedOfficeFormat::Odp | PlannedOfficeFormat::Epub
    );

    let mut units_by_index: BTreeMap<usize, ContentUnit> = BTreeMap::new();
    let mut companion = RichCompanion::new();
    let mut committed_ordinals: BTreeSet<usize> = BTreeSet::new();
    let mut diagnostics: Vec<Diagnostic> = Vec::new();
    let mut omissions: Vec<AnydocOmission> = Vec::new();
    let mut ambiguous_ordinals: Vec<usize> = Vec::new();
    let mut first_recoverable_trigger: Option<(usize, String)> = None;
    let mut hit_resource_cap: Option<(usize, String)> = None;

    // Record plan-level cap omissions (for example 4,096-unit DOCX/ODT/EPUB cap).
    if correspondence.plan.capped {
        for omission in &correspondence.plan.omissions {
            omissions.push(AnydocOmission::from(omission.clone()));
            diagnostics.push(Diagnostic {
                stage: DiagnosticStage::Extraction,
                severity: DiagnosticSeverity::Warning,
                code: omission.code.clone(),
                message: sanitize_diagnostic_message(&omission.reason),
                unit_index: (omission.unit_index > 0).then_some(omission.unit_index as u64),
            });
        }
    }

    for binding in correspondence.bindings {
        match binding.outcome {
            CorrespondenceOutcome::Bound { blocks, notes, .. } => {
                if !committed_ordinals.insert(binding.unit_index) {
                    continue;
                }
                if binding.unit_kind == NativeUnit::PageBreak {
                    units_by_index.insert(
                        binding.unit_index,
                        ContentUnit {
                            unit_index: binding.unit_index as u64,
                            unit: NativeUnit::PageBreak,
                            source_part: binding.source_part,
                            label: binding.label,
                            marker_index: binding.marker_index.map(|m| m as u64),
                            start_ms: None,
                            end_ms: None,
                            text: None,
                            rows: Vec::new(),
                            provenance: vec![anydoc_provenance("rich-ast-extract")],
                            completeness: Completeness::Exact,
                        },
                    );
                    continue;
                }

                let prefix_owned = scope_notes_per_unit.then(|| format!("u{}", binding.unit_index));
                let fragment = convert_anydoc_unit_to_fragment(
                    binding.unit_index,
                    &blocks,
                    &notes,
                    false,
                    prefix_owned.as_deref(),
                );
                for note in &fragment.notes {
                    companion.add_note(note.clone());
                }
                let plain_text = render_plain_fragment(&fragment);
                companion.insert_fragment(fragment);
                if let Some(list_context) = binding.list_context {
                    companion.insert_list_context(binding.unit_index, list_context);
                }

                units_by_index.insert(
                    binding.unit_index,
                    ContentUnit {
                        unit_index: binding.unit_index as u64,
                        unit: binding.unit_kind,
                        source_part: binding.source_part,
                        label: binding.label,
                        marker_index: binding.marker_index.map(|m| m as u64),
                        start_ms: None,
                        end_ms: None,
                        text: Some(plain_text),
                        rows: Vec::new(),
                        provenance: vec![anydoc_provenance("rich-ast-extract")],
                        completeness: Completeness::Exact,
                    },
                );
            }
            CorrespondenceOutcome::Omitted { code, reason } => {
                let sanitized = sanitize_diagnostic_message(&reason);
                omissions.push(AnydocOmission {
                    unit_index: binding.unit_index,
                    source_part: binding.source_part,
                    code: code.clone(),
                    reason: sanitized.clone(),
                });
                diagnostics.push(Diagnostic {
                    stage: DiagnosticStage::Extraction,
                    severity: DiagnosticSeverity::Warning,
                    code,
                    message: sanitized,
                    unit_index: Some(binding.unit_index as u64),
                });
            }
            CorrespondenceOutcome::Ambiguous { reason } => {
                if is_resource_cap_reason(&reason) {
                    if hit_resource_cap.is_none() {
                        hit_resource_cap = Some((binding.unit_index, reason.clone()));
                    }
                    let sanitized = sanitize_diagnostic_message(&reason);
                    omissions.push(AnydocOmission {
                        unit_index: binding.unit_index,
                        source_part: binding.source_part,
                        code: "anydoc_resource_cap".to_owned(),
                        reason: sanitized.clone(),
                    });
                    diagnostics.push(Diagnostic {
                        stage: DiagnosticStage::Extraction,
                        severity: DiagnosticSeverity::Warning,
                        code: "anydoc_resource_cap".to_owned(),
                        message: sanitized,
                        unit_index: Some(binding.unit_index as u64),
                    });
                } else {
                    if first_recoverable_trigger.is_none() {
                        first_recoverable_trigger = Some((binding.unit_index, reason));
                    }
                    ambiguous_ordinals.push(binding.unit_index);
                }
            }
        }
    }

    // Step 4: Apply shared source budgeting to all committed rich units ONCE so both
    // `ContentUnit.text` and `RichCompanion` share the exact same retained content and we know
    // the exact remaining budget before any single native recovery pass.
    let mut committed_units: Vec<ContentUnit> = units_by_index.into_values().collect();
    let mut budget_state =
        DocumentBudgetState::new(SourceBudget::new(request.max_chars, request.max_tokens));
    let doc_notes = companion.notes.clone();
    let mut any_truncated = correspondence.plan.capped;

    for unit in &mut committed_units {
        if unit.unit == NativeUnit::PageBreak || !unit.rows.is_empty() {
            continue;
        }
        let Ok(unit_idx) = usize::try_from(unit.unit_index) else {
            continue;
        };
        let Some(fragment) = companion.get_fragment(unit_idx).cloned() else {
            continue;
        };
        let budgeted = budget_unit_fragment_shared(&fragment, &doc_notes, &mut budget_state);
        unit.text = Some(budgeted.plain_text);
        if budgeted.telemetry.truncated {
            unit.completeness = Completeness::Partial;
            any_truncated = true;
        }
        companion.insert_fragment(budgeted.fragment);
    }
    companion.notes = budget_state.retained_notes();

    // Step 5: ADR-004 classification before fallback.
    // Resource caps NEVER trigger a looser retry: keep verified units, mark Partial, return cap.
    if let Some((_cap_idx, cap_reason)) = hit_resource_cap {
        let terminal = TerminalOutcome::ResourceCap {
            code: "anydoc_resource_cap",
            message: sanitize_diagnostic_message(&cap_reason),
        };
        return AnydocExtractOutcome {
            primary_unit,
            available,
            units: committed_units,
            companion,
            diagnostics,
            omissions,
            completeness: Completeness::Partial,
            recovery_used: false,
            truncated: true,
            terminal: Some(terminal),
            anydoc_calls,
        };
    }

    // If a non-cap conversion/correspondence failure occurred on an admitted modern package
    // and the plan itself was NOT stopped by a cap, execute AT MOST ONE bounded native recovery.
    if !ambiguous_ordinals.is_empty() && !correspondence.plan.capped {
        let (trigger_idx, trigger_reason) = first_recoverable_trigger.unwrap_or_else(|| {
            let reason = match &correspondence.strategy {
                CorrespondenceStrategy::NativeFallbackRequired { reason } => reason.clone(),
                _ => "rich correspondence ambiguous".to_owned(),
            };
            (ambiguous_ordinals[0], reason)
        });
        return run_single_modern_recovery(
            request,
            planned_format,
            &correspondence.plan,
            primary_unit,
            available,
            &ambiguous_ordinals,
            committed_units,
            companion,
            committed_ordinals,
            diagnostics,
            omissions,
            budget_state,
            any_truncated,
            "correspondence_ambiguous",
            &trigger_reason,
            Some(trigger_idx),
            anydoc_calls,
        );
    }

    // If plan was capped AND some units were ambiguous, do not retry on a looser engine;
    // preserve verified units and emit ResourceCap outcome.
    if correspondence.plan.capped {
        for &ord in &ambiguous_ordinals {
            let source_part = correspondence
                .plan
                .unit(ord)
                .and_then(|u| u.source_part.clone());
            omissions.push(AnydocOmission {
                unit_index: ord,
                source_part,
                code: "resource_cap_no_fallback".to_owned(),
                reason: "unit omitted because a resource cap stopped processing without fallback"
                    .to_owned(),
            });
        }
        let cap_msg = correspondence
            .plan
            .omissions
            .first()
            .map(|o| sanitize_diagnostic_message(&o.reason))
            .unwrap_or_else(|| "modern package reached unit resource cap".to_owned());
        return AnydocExtractOutcome {
            primary_unit,
            available,
            units: committed_units,
            companion,
            diagnostics,
            omissions,
            completeness: Completeness::Partial,
            recovery_used: false,
            truncated: true,
            terminal: Some(TerminalOutcome::ResourceCap {
                code: "modern_unit_cap_exceeded",
                message: cap_msg,
            }),
            anydoc_calls,
        };
    }

    let completeness = if any_truncated || !omissions.is_empty() {
        Completeness::Partial
    } else {
        Completeness::Exact
    };

    AnydocExtractOutcome {
        primary_unit,
        available,
        units: committed_units,
        companion,
        diagnostics,
        omissions,
        completeness,
        recovery_used: false,
        truncated: any_truncated,
        terminal: None,
        anydoc_calls,
    }
}

/// Executes at most one bounded native recovery pass on an admitted modern package under ADR-004.
///
/// Accepts the original request, planned format, source plan, ordinals needing recovery,
/// already-committed rich units and companion, committed-ordinal set (preventing duplicate
/// commits), accumulated diagnostics/omissions, remaining [`DocumentBudgetState`], and the
/// first trigger code/reason/unit index. Reuses the same [`PinnedSource`] descriptor and exact
/// remaining char/token budgets, retains the first `native_fallback` diagnostic even when
/// 100% of requested units recover, and returns [`AnydocExtractOutcome`].
#[allow(clippy::too_many_arguments)]
fn run_single_modern_recovery(
    request: &AnydocExtractRequest<'_>,
    planned_format: PlannedOfficeFormat,
    plan: &SourcePlan,
    primary_unit: NativeUnit,
    available: QualifiedCount,
    recovery_ordinals: &[usize],
    mut committed_units: Vec<ContentUnit>,
    companion: RichCompanion,
    mut committed_ordinals: BTreeSet<usize>,
    mut diagnostics: Vec<Diagnostic>,
    mut omissions: Vec<AnydocOmission>,
    budget_state: DocumentBudgetState,
    mut any_truncated: bool,
    trigger_code: &str,
    trigger_reason: &str,
    trigger_unit_index: Option<usize>,
    anydoc_calls: usize,
) -> AnydocExtractOutcome {
    let recovery_budget = NativeRecoveryBudget {
        remaining_chars: budget_state.remaining_chars,
        remaining_tokens: budget_state.remaining_tokens,
        per_unit_char_cap: MAX_UNIT_CHARS,
    };

    match office_plan::recover_modern_units(
        planned_format,
        request.source,
        plan,
        recovery_ordinals,
        &committed_ordinals,
        recovery_budget,
        trigger_code,
        trigger_reason,
    ) {
        Ok(recovery) => {
            let mut recovered_count = 0usize;
            for recovered in recovery.recovered_units {
                // Commit each original `unit_index` at most once (ADR-004).
                if !committed_ordinals.insert(recovered.unit_index) {
                    continue;
                }
                recovered_count += 1;
                if recovered.truncated {
                    any_truncated = true;
                }

                let text = if recovered.unit_kind == NativeUnit::PageBreak {
                    None
                } else {
                    let combined = match (&recovered.text.is_empty(), &recovered.notes_text) {
                        (true, Some(notes)) => notes.clone(),
                        (false, Some(notes)) if !notes.is_empty() => {
                            format!("{}\n\n{notes}", recovered.text)
                        }
                        _ => recovered.text,
                    };
                    Some(combined)
                };

                committed_units.push(ContentUnit {
                    unit_index: recovered.unit_index as u64,
                    unit: recovered.unit_kind,
                    source_part: recovered.source_part,
                    label: recovered.label,
                    marker_index: recovered.marker_index.map(|m| m as u64),
                    start_ms: None,
                    end_ms: None,
                    text,
                    rows: Vec::new(),
                    provenance: vec![ExtractionProvenance {
                        reader: recovery.engine.to_owned(),
                        stage: NATIVE_FALLBACK_ENGINE.to_owned(),
                        source: FactSource::NativeStructure,
                        origin: ContentOrigin::Native,
                        ocr: None,
                    }],
                    completeness: if recovered.truncated {
                        Completeness::Partial
                    } else {
                        Completeness::Exact
                    },
                });
            }

            if recovery.capped {
                any_truncated = true;
            }

            let remaining_omissions_count = recovery.omissions.len();
            for omission in recovery.omissions {
                let converted = AnydocOmission::from(omission);
                diagnostics.push(Diagnostic {
                    stage: DiagnosticStage::Extraction,
                    severity: DiagnosticSeverity::Warning,
                    code: converted.code.clone(),
                    message: converted.reason.clone(),
                    unit_index: (converted.unit_index > 0).then_some(converted.unit_index as u64),
                });
                omissions.push(converted);
            }

            // Retain the FIRST diagnostic unconditionally even when fallback recovers 100% of units!
            let first_diag = Diagnostic {
                stage: DiagnosticStage::Extraction,
                severity: DiagnosticSeverity::Warning,
                code: NATIVE_FALLBACK_ENGINE.to_owned(),
                message: sanitize_diagnostic_message(&format!(
                    "engine={NATIVE_FALLBACK_ENGINE} ({}); trigger={}: {}; recovered_units={recovered_count}; remaining_omissions={remaining_omissions_count}",
                    recovery.engine, recovery.trigger_code, recovery.trigger_reason
                )),
                unit_index: trigger_unit_index.map(|idx| idx as u64),
            };
            diagnostics.insert(0, first_diag);

            committed_units.sort_by_key(|u| u.unit_index);
            omissions.sort_by_key(|o| o.unit_index);

            let completeness = if any_truncated || !omissions.is_empty() {
                Completeness::Partial
            } else {
                Completeness::Exact
            };

            let terminal = if recovery.capped {
                Some(TerminalOutcome::ResourceCap {
                    code: "recovery_budget_cap",
                    message: "remaining character or token budget capped native recovery"
                        .to_owned(),
                })
            } else {
                None
            };

            AnydocExtractOutcome {
                primary_unit,
                available,
                units: committed_units,
                companion,
                diagnostics,
                omissions,
                completeness,
                recovery_used: true,
                truncated: any_truncated,
                terminal,
                anydoc_calls,
            }
        }
        Err(recovery_err) => {
            let sanitized_trigger = sanitize_diagnostic_message(trigger_reason);
            let sanitized_err = sanitize_diagnostic_message(&recovery_err);
            diagnostics.insert(
                0,
                Diagnostic {
                    stage: DiagnosticStage::Extraction,
                    severity: DiagnosticSeverity::Error,
                    code: NATIVE_FALLBACK_ENGINE.to_owned(),
                    message: sanitize_diagnostic_message(&format!(
                        "engine={NATIVE_FALLBACK_ENGINE}; trigger={trigger_code}: {sanitized_trigger}; recovery_failed={sanitized_err}"
                    )),
                    unit_index: trigger_unit_index.map(|idx| idx as u64),
                },
            );
            for &ord in recovery_ordinals {
                if !committed_ordinals.contains(&ord) {
                    let source_part = plan.unit(ord).and_then(|u| u.source_part.clone());
                    omissions.push(AnydocOmission {
                        unit_index: ord,
                        source_part,
                        code: "native_fallback_failed".to_owned(),
                        reason: sanitized_err.clone(),
                    });
                }
            }
            committed_units.sort_by_key(|u| u.unit_index);
            omissions.sort_by_key(|o| o.unit_index);

            let terminal = if is_resource_cap_reason(&recovery_err) {
                TerminalOutcome::ResourceCap {
                    code: "native_fallback_cap_exceeded",
                    message: sanitized_err,
                }
            } else {
                TerminalOutcome::RecoverableModernFailure {
                    code: "native_fallback_failed",
                    message: sanitized_err,
                }
            };
            let completeness = if committed_units.is_empty() {
                Completeness::Unavailable
            } else {
                Completeness::Partial
            };

            AnydocExtractOutcome {
                primary_unit,
                available,
                units: committed_units,
                companion,
                diagnostics,
                omissions,
                completeness,
                recovery_used: true,
                truncated: any_truncated || terminal.is_resource_cap(),
                terminal: Some(terminal),
                anydoc_calls,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// DOC / RTF extraction (ADR-002 + ADR-003 + ADR-004)
// ---------------------------------------------------------------------------

/// Extracts logical top-level blocks from an admitted legacy `.doc` or `.rtf` file with
/// independent 1-based data-table marker ordinals, pre-allocation DOC work-budget gating,
/// and shared plain/rich budgeting.
///
/// Accepts `&AnydocExtractRequest` and admitted bytes. Checks
/// [`legacy_office::inspect_doc_work_budget`] on binary `.doc` inputs before invoking
/// `anydoc::to_document` so oversized FIB character declarations or streams stop cleanly
/// with [`TerminalOutcome::ResourceCap`] and `anydoc_calls == 0`. Never attempts modern
/// native recovery on failure; returns `TerminalOutcome::LegacyFailure` (or
/// `ConfirmedEncrypted`/`ResourceCap` if classified) with observed `anydoc_calls`.
fn extract_doc_or_rtf(request: &AnydocExtractRequest<'_>, bytes: &[u8]) -> AnydocExtractOutcome {
    let planned_format = request
        .format
        .to_planned_format()
        .expect("Doc and Rtf always map to PlannedOfficeFormat");

    if request.format == AssignedAnydocFormat::Doc {
        match legacy_office::inspect_doc_work_budget(bytes) {
            Ok(budget) if !budget.within_cap => {
                return AnydocExtractOutcome::stopped(
                    TerminalOutcome::ResourceCap {
                        code: "doc_work_budget_exceeded",
                        message: sanitize_diagnostic_message(
                            budget
                                .reason
                                .as_deref()
                                .unwrap_or("binary Word pre-allocation work budget exceeded"),
                        ),
                    },
                    0,
                );
            }
            Err(err) if is_resource_cap_reason(&err) => {
                return AnydocExtractOutcome::stopped(
                    TerminalOutcome::ResourceCap {
                        code: "doc_work_budget_exceeded",
                        message: sanitize_diagnostic_message(&err),
                    },
                    0,
                );
            }
            Ok(_) | Err(_) => {}
        }
    }

    let correspondence =
        match office_plan::correspond_doc_or_rtf(bytes, planned_format, &request.selection) {
            Ok(report) => report,
            Err(err) => {
                if is_selection_error_message(&err) {
                    return AnydocExtractOutcome::selection_error(
                        NativeUnit::DocumentBlock,
                        QualifiedCount::default(),
                        "selection",
                        err,
                        None,
                        1,
                    );
                }
                let terminal = classify_legacy_error(&err, "legacy_doc_rtf_failed");
                return AnydocExtractOutcome::stopped(terminal, 1);
            }
        };

    let anydoc_calls = correspondence.anydoc_calls;

    let primary_unit = correspondence.plan.primary_unit_kind.clone();
    let available = QualifiedCount {
        unit: primary_unit.clone(),
        value: Some(correspondence.plan.total_source_units as u64),
        source: FactSource::NativeStructure,
        completeness: Completeness::Exact,
    };

    let mut units = Vec::with_capacity(correspondence.bindings.len());
    let mut companion = RichCompanion::new();

    for binding in correspondence.bindings {
        if let CorrespondenceOutcome::Bound { blocks, notes, .. } = binding.outcome {
            let fragment =
                convert_anydoc_unit_to_fragment(binding.unit_index, &blocks, &notes, false, None);
            for note in &fragment.notes {
                companion.add_note(note.clone());
            }
            let plain_text = render_plain_fragment(&fragment);
            companion.insert_fragment(fragment);

            units.push(ContentUnit {
                unit_index: binding.unit_index as u64,
                unit: binding.unit_kind,
                source_part: binding.source_part,
                label: binding.label,
                marker_index: binding.marker_index.map(|m| m as u64),
                start_ms: None,
                end_ms: None,
                text: Some(plain_text),
                rows: Vec::new(),
                provenance: vec![anydoc_provenance("rich-ast-extract")],
                completeness: Completeness::Exact,
            });
        }
    }

    let truncated = budget_companion(
        &mut units,
        &mut companion,
        request.max_chars,
        request.max_tokens,
    );

    AnydocExtractOutcome {
        primary_unit,
        available,
        units,
        companion,
        diagnostics: Vec::new(),
        omissions: Vec::new(),
        completeness: if truncated {
            Completeness::Partial
        } else {
            Completeness::Exact
        },
        recovery_used: false,
        truncated,
        terminal: None,
        anydoc_calls,
    }
}

// ---------------------------------------------------------------------------
// Binary PPT / PPS / POT single-document extraction (ADR-002 + ADR-003)
// ---------------------------------------------------------------------------

/// Extracts a binary PowerPoint deck (`.ppt`, `.pps`, `.pot`) as one `NativeUnit::Document`
/// with slide markers suppressed (`suppress_marker = true`, `marker_index = None`).
///
/// Accepts `&AnydocExtractRequest`. Validates selection FIRST via
/// [`office_plan::validate_binary_deck_selection`]: bare positive `FirstN` saturates at 1,
/// explicit `1..=1` selects unit 1, and any explicit range addressing units beyond 1 returns
/// an unsupported-selection diagnostic with zero `anydoc::to_document` calls.
fn extract_binary_ppt(request: &AnydocExtractRequest<'_>) -> AnydocExtractOutcome {
    let available = QualifiedCount {
        unit: NativeUnit::Document,
        value: Some(1),
        source: FactSource::NativeStructure,
        completeness: Completeness::Exact,
    };

    if let Err(sel_err) = office_plan::validate_binary_deck_selection(&request.selection) {
        let sanitized = sanitize_diagnostic_message(&sel_err);
        let terminal = TerminalOutcome::LegacyFailure {
            code: "unsupported_binary_deck_selection",
            message: sanitized.clone(),
        };
        return AnydocExtractOutcome::selection_error(
            NativeUnit::Document,
            available,
            "unsupported_binary_deck_selection",
            sanitized,
            Some(terminal),
            0,
        );
    }

    let bytes = match request.source.read_admitted_bytes() {
        Ok(bytes) => bytes,
        Err(terminal) => return AnydocExtractOutcome::stopped(terminal, 0),
    };

    let correspondence = match office_plan::correspond_ppt(&bytes, &request.selection) {
        Ok(report) => report,
        Err(err) => {
            let terminal = classify_legacy_error(&err, "legacy_ppt_parse_failed");
            return AnydocExtractOutcome::stopped(terminal, 1);
        }
    };

    let anydoc_calls = correspondence.anydoc_calls;
    let mut units = Vec::with_capacity(1);
    let mut companion = RichCompanion::new();

    if let Some(binding) = correspondence.bindings.into_iter().next()
        && let CorrespondenceOutcome::Bound { blocks, notes, .. } = binding.outcome
    {
        // ADR-002: binary PPT/PPS/POT emits one NativeUnit::Document and omits slide markers.
        let fragment = convert_anydoc_unit_to_fragment(1, &blocks, &notes, true, None);
        for note in &fragment.notes {
            companion.add_note(note.clone());
        }
        let plain_text = render_plain_fragment(&fragment);
        companion.insert_fragment(fragment);

        units.push(ContentUnit {
            unit_index: 1,
            unit: NativeUnit::Document,
            source_part: binding
                .source_part
                .or_else(|| Some("PowerPoint Document".to_owned())),
            label: None,
            marker_index: None,
            start_ms: None,
            end_ms: None,
            text: Some(plain_text),
            rows: Vec::new(),
            provenance: vec![anydoc_provenance("rich-ast-extract")],
            completeness: Completeness::Exact,
        });
    }

    let truncated = budget_companion(
        &mut units,
        &mut companion,
        request.max_chars,
        request.max_tokens,
    );

    AnydocExtractOutcome {
        primary_unit: NativeUnit::Document,
        available,
        units,
        companion,
        diagnostics: Vec::new(),
        omissions: Vec::new(),
        completeness: if truncated {
            Completeness::Partial
        } else {
            Completeness::Exact
        },
        recovery_used: false,
        truncated,
        terminal: None,
        anydoc_calls,
    }
}

// ---------------------------------------------------------------------------
// Legacy workbooks XLS / XLSB bounded preview extraction (ADR-002/003/004)
// ---------------------------------------------------------------------------

/// Extracts bounded 6x256 worksheet previews from an admitted `.xls` or `.xlsb` workbook
/// through the pinned descriptor, stopping before `anydoc` on confirmed encryption or ZIP
/// admission violations.
///
/// Accepts `&AnydocExtractRequest`. Validates `NativeSelection` against the bounded BIFF8 /
/// XLSB sheet directory first, delegates extraction to
/// [`legacy_sheet::extract_legacy_workbook_preview_pinned_budgeted`] with caller `max_chars`
/// and `max_tokens` budgets, emits `ContentUnit`s with `NativeUnit::Worksheet`, `DerivedPreview`
/// provenance, and structured `rows`, attaches typed `RichBlock::Table` fragments to
/// [`RichCompanion`], skips trailing previews without emitting empty units when the document
/// budget is exhausted, preserves verified earlier worksheets and exact observed `anydoc_calls`
/// across later worksheet safety caps, and propagates any mid-workbook `ResourceCap` diagnostic
/// and terminal outcome. Returns [`AnydocExtractOutcome`]; never panics or reopens pathnames.
fn extract_legacy_workbook(request: &AnydocExtractRequest<'_>) -> AnydocExtractOutcome {
    let legacy_fmt = match request.format {
        AssignedAnydocFormat::Xls => LegacyWorkbookFormat::Xls,
        AssignedAnydocFormat::Xlsb => LegacyWorkbookFormat::Xlsb,
        _ => unreachable!(),
    };

    // Inspect directory and encryption through the pinned descriptor BEFORE calling anydoc.
    let dir_inspection = match legacy_fmt {
        LegacyWorkbookFormat::Xls => {
            let mut cloned = match request.source.try_clone() {
                Ok(file) => file,
                Err(terminal) => return AnydocExtractOutcome::stopped(terminal, 0),
            };
            match legacy_office::inspect_xls_directory_file(&mut cloned, request.source.len()) {
                Ok(insp) => insp,
                Err(err) => {
                    let terminal = classify_legacy_error(&err, "xls_directory_inspect_failed");
                    return AnydocExtractOutcome::stopped(terminal, 0);
                }
            }
        }
        LegacyWorkbookFormat::Xlsb => {
            if let Some(terminal) = check_ole_encrypted_ooxml(request.source) {
                return AnydocExtractOutcome::stopped(terminal, 0);
            }
            if pinned_starts_with_ole_magic(request.source) {
                return AnydocExtractOutcome::stopped(
                    TerminalOutcome::LegacyFailure {
                        code: "xlsb_invalid_container",
                        message: "OLE2 container is not an unencrypted XLSB package".to_owned(),
                    },
                    0,
                );
            }
            let cloned = match request.source.try_clone() {
                Ok(file) => file,
                Err(terminal) => return AnydocExtractOutcome::stopped(terminal, 0),
            };
            let (mut archive, _summary) = match Archive::audit_file(cloned, request.source.len()) {
                Ok(pair) => pair,
                Err(err) => {
                    return AnydocExtractOutcome::stopped(map_archive_audit_error(err), 0);
                }
            };
            match legacy_office::inspect_xlsb_directory_from_archive(&mut archive) {
                Ok(insp) => insp,
                Err(err) => {
                    let terminal = classify_legacy_error(&err, "xlsb_directory_inspect_failed");
                    return AnydocExtractOutcome::stopped(terminal, 0);
                }
            }
        }
    };

    if let EncryptionState::Locked(reason) = &dir_inspection.directory.encrypted {
        return AnydocExtractOutcome::stopped(
            TerminalOutcome::ConfirmedEncrypted {
                code: "confirmed_encrypted_workbook",
                message: format!(
                    "confirmed encryption ({reason}) prevents legacy workbook extraction"
                ),
            },
            0,
        );
    }

    let total_sheets = dir_inspection.directory.entries.len();
    let available = QualifiedCount {
        unit: NativeUnit::Worksheet,
        value: Some(total_sheets as u64),
        source: FactSource::NativeStructure,
        completeness: Completeness::Exact,
    };

    let selected_ordinals: Option<Vec<usize>> = match &request.selection {
        NativeSelection::All => None,
        NativeSelection::FirstN { count: 0 } => {
            return AnydocExtractOutcome::selection_error(
                NativeUnit::Worksheet,
                available,
                "selection",
                "native-unit first-N selection count must be positive".to_owned(),
                None,
                0,
            );
        }
        NativeSelection::FirstN { count } => {
            let end = usize::try_from(*count)
                .unwrap_or(total_sheets)
                .min(total_sheets);
            Some((1..=end).collect())
        }
        NativeSelection::Ranges { .. } => {
            match SelectionPlan::new(&request.selection, total_sheets as u64) {
                Ok(plan) => Some(plan.indices().into_iter().map(|i| i as usize).collect()),
                Err(sel_err) => {
                    return AnydocExtractOutcome::selection_error(
                        NativeUnit::Worksheet,
                        available,
                        "selection",
                        sel_err,
                        None,
                        0,
                    );
                }
            }
        }
    };

    let preview_result = match legacy_sheet::extract_legacy_workbook_preview_pinned_budgeted(
        legacy_fmt,
        request.source,
        selected_ordinals.as_deref(),
        Some(request.max_chars),
        request.max_tokens,
    ) {
        Ok(res) => res,
        Err(err) => return AnydocExtractOutcome::stopped(err.outcome, err.anydoc_calls),
    };

    let anydoc_calls = preview_result.anydoc_calls;
    let mut units = Vec::with_capacity(preview_result.previews.len());
    let mut companion = RichCompanion::new();
    let mut budget_state =
        DocumentBudgetState::new(SourceBudget::new(request.max_chars, request.max_tokens));
    let mut budget_truncated = false;
    let mut omitted_sheet_indices: BTreeSet<usize> = preview_result
        .omissions
        .iter()
        .map(|o| o.sheet_index)
        .collect();
    let mut omissions = Vec::with_capacity(preview_result.omissions.len());
    let mut diagnostics = Vec::with_capacity(preview_result.omissions.len() + 1);

    for preview in &preview_result.previews {
        let exhausted =
            budget_state.remaining_chars == 0 || budget_state.remaining_tokens == Some(0);
        if exhausted {
            budget_truncated = true;
            if omitted_sheet_indices.insert(preview.sheet_index) {
                let code = legacy_sheet::SheetOmissionReason::BudgetExhausted
                    .code()
                    .to_owned();
                let reason = sanitize_diagnostic_message(&format!(
                    "worksheet '{}' (ordinal {}) skipped because the document character/token budget was exhausted",
                    preview.sheet_name, preview.sheet_index
                ));
                diagnostics.push(Diagnostic {
                    stage: DiagnosticStage::Extraction,
                    severity: DiagnosticSeverity::Warning,
                    code: code.clone(),
                    message: reason.clone(),
                    unit_index: Some(preview.sheet_index as u64),
                });
                omissions.push(AnydocOmission {
                    unit_index: preview.sheet_index,
                    source_part: Some(preview.source_part.clone()),
                    code,
                    reason,
                });
            }
            continue;
        }
        let (unit, fragment, truncated) =
            project_budgeted_sheet_preview(preview, &mut budget_state);
        budget_truncated |= truncated;
        if unit.rows.is_empty() && unit.text.is_none() && truncated {
            if omitted_sheet_indices.insert(preview.sheet_index) {
                let code = legacy_sheet::SheetOmissionReason::BudgetExhausted
                    .code()
                    .to_owned();
                let reason = sanitize_diagnostic_message(&format!(
                    "worksheet '{}' (ordinal {}) skipped because the remaining document character/token budget could not admit its header row",
                    preview.sheet_name, preview.sheet_index
                ));
                diagnostics.push(Diagnostic {
                    stage: DiagnosticStage::Extraction,
                    severity: DiagnosticSeverity::Warning,
                    code: code.clone(),
                    message: reason.clone(),
                    unit_index: Some(preview.sheet_index as u64),
                });
                omissions.push(AnydocOmission {
                    unit_index: preview.sheet_index,
                    source_part: Some(preview.source_part.clone()),
                    code,
                    reason,
                });
            }
            continue;
        }
        companion.insert_fragment(fragment);
        units.push(unit);
    }

    let mut capped_unit_index: Option<u64> = None;
    for omission in preview_result.omissions {
        if capped_unit_index.is_none()
            && omission.reason == legacy_sheet::SheetOmissionReason::ResourceCap
            && omission.sheet_index > 0
        {
            capped_unit_index = Some(omission.sheet_index as u64);
        }
        let code = omission.reason.code().to_owned();
        let sanitized = sanitize_diagnostic_message(&omission.message);
        let source_part =
            (omission.sheet_index > 0).then(|| legacy_fmt.source_part(omission.sheet_index));
        diagnostics.push(Diagnostic {
            stage: DiagnosticStage::Extraction,
            severity: DiagnosticSeverity::Warning,
            code: code.clone(),
            message: sanitized.clone(),
            unit_index: (omission.sheet_index > 0).then_some(omission.sheet_index as u64),
        });
        omissions.push(AnydocOmission {
            unit_index: omission.sheet_index,
            source_part,
            code,
            reason: sanitized,
        });
    }
    omissions.sort_by_key(|o| o.unit_index);

    if preview_result.capped
        && let Some(ref cap) = preview_result.terminal_cap
    {
        diagnostics.push(cap.to_diagnostic(capped_unit_index));
    }

    let partial = preview_result.partial
        || preview_result.capped
        || preview_result.budget_exhausted
        || budget_truncated;
    let completeness = if partial {
        Completeness::Partial
    } else {
        Completeness::Exact
    };

    AnydocExtractOutcome {
        primary_unit: NativeUnit::Worksheet,
        available,
        units,
        companion,
        diagnostics,
        omissions,
        completeness,
        recovery_used: false,
        truncated: partial,
        terminal: preview_result.terminal_cap,
        anydoc_calls,
    }
}

/// Extracts normalized plain cell strings from a budgeted single-table [`RichUnitFragment`].
///
/// Accepts a [`RichUnitFragment`] produced by [`budget_unit_fragment_shared`] over a
/// worksheet preview table. Returns the retained rectangular row grid (`Vec<Vec<String>>`),
/// normalizing embedded tabs/newlines to single spaces identically to `render_plain_table`.
/// Performs no I/O and cannot fail.
fn extract_retained_table_rows(fragment: &RichUnitFragment) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    for block in &fragment.blocks {
        if let RichBlock::Table(table) = block {
            for row in table.headers.iter().chain(table.rows.iter()) {
                let values: Vec<String> = row
                    .iter()
                    .map(|cell| {
                        if cell.is_covered {
                            String::new()
                        } else {
                            let cell_frag = RichUnitFragment {
                                unit_index: fragment.unit_index,
                                blocks: vec![RichBlock::Paragraph(cell.inlines.clone())],
                                notes: Vec::new(),
                                suppress_marker: true,
                            };
                            render_plain_fragment(&cell_frag).replace(['\t', '\n'], " ")
                        }
                    })
                    .collect();
                rows.push(values);
            }
        }
    }
    rows
}

/// Budgets one [`BoundedSheetPreview`] into a single retained row set enforcing BOTH
/// [`MAX_UNIT_CHARS`] (65,536 chars per unit) and the shared caller `budget_state`
/// (`remaining_chars` and `remaining_tokens`, charging `\t`/`\n` separators consistently),
/// then projects that exact same retained row set into [`ContentUnit`]`::rows`,
/// [`ContentUnit`]`::text`, and [`RichUnitFragment`].
///
/// Accepts `&BoundedSheetPreview` and `&mut DocumentBudgetState`. Returns
/// `(unit, budgeted_fragment, budget_truncated)` where JSON rows, plain text, and
/// Markdown table rendering all derive from the exact same retained rows and never exceed
/// `MAX_UNIT_CHARS` or remaining caller limits. Performs no I/O and cannot fail.
#[doc(hidden)]
pub fn project_budgeted_sheet_preview(
    preview: &BoundedSheetPreview,
    budget_state: &mut DocumentBudgetState,
) -> (ContentUnit, RichUnitFragment, bool) {
    let raw_fragment = bounded_sheet_preview_to_fragment(preview);
    let budgeted = budget_unit_fragment_shared(&raw_fragment, &[], budget_state);
    let retained_rows = extract_retained_table_rows(&budgeted.fragment);
    let mut unit = preview.to_content_unit();

    unit.rows = retained_rows
        .iter()
        .enumerate()
        .map(|(idx, values)| ContentRow {
            row_index: idx as u64 + 1,
            values: values.clone(),
        })
        .collect();
    unit.text = if retained_rows.is_empty() {
        None
    } else {
        Some(
            retained_rows
                .iter()
                .map(|row| row.join("\t"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
    };
    if budgeted.telemetry.truncated {
        unit.completeness = Completeness::Partial;
    }

    (unit, budgeted.fragment, budgeted.telemetry.truncated)
}

// ---------------------------------------------------------------------------
// Error classification and provenance helpers
// ---------------------------------------------------------------------------

/// Constructs a standard native-structure [`ExtractionProvenance`] attributed to `anydoc`.
///
/// Accepts a static `stage` label. Returns [`ExtractionProvenance`]. Cannot fail.
fn anydoc_provenance(stage: &str) -> ExtractionProvenance {
    ExtractionProvenance {
        reader: ANYDOC_ENGINE.to_owned(),
        stage: stage.to_owned(),
        source: FactSource::NativeStructure,
        origin: ContentOrigin::Native,
        ocr: None,
    }
}

/// Reports whether an error message represents a resource, size, entry, expansion, retention,
/// isolation, or work cap.
///
/// Accepts an error message slice. Returns `true` when the message indicates a cap/limit stop
/// across `anydoc`, `archive`, `legacy_office`, or `legacy_sheet` so cap diagnostics are never
/// degraded to `LegacyFailure`. Performs no I/O and cannot fail.
fn is_resource_cap_reason(reason: &str) -> bool {
    let lower = reason.to_ascii_lowercase();
    lower.contains("resource limit exceeded")
        || lower.contains("cap exceeded")
        || lower.contains("budget exceeded")
        || lower.contains("exceeded entry cap")
        || lower.contains("exceeded byte cap")
        || lower.contains("exceeds byte cap")
        || lower.contains("expanded beyond byte cap")
        || lower.contains("exceeds read cap")
        || lower.contains("exceeds cap")
        || lower.contains("size overflow")
        || lower.contains("retention cap")
        || lower.contains("isolation copy cap")
        || lower.contains("legacy_workbook_isolation_cap")
        || lower.contains("legacy_workbook_retention_cap")
        || lower.contains("legacy_workbook_cell_cap")
        || lower.contains("legacy_workbook_vml_cap")
        || lower.contains("legacy_workbook_record_cap")
        || lower.contains("legacy_workbook_sst_cap")
        || lower.contains("legacy_workbook_globals_cap")
        || lower.contains("legacy_workbook_styles_cap")
        || lower.contains("legacy_workbook_resource_cap")
        || lower.contains("max_expansion")
        || lower.contains("max_entry_bytes")
        || lower.contains("max_nodes")
        || lower.contains("physical_byte_cap_exceeded")
}

/// Reports whether a planner error message came from invalid or out-of-range native selection.
///
/// Accepts an error message slice. Returns `true` for selection-validation messages. Cannot fail.
fn is_selection_error_message(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    lower.contains("outside the available count")
        || lower.contains("native-unit indices")
        || lower.contains("first-n selection count")
        || lower.contains("selection must contain")
}

/// Classifies a legacy reader error into [`TerminalOutcome::ConfirmedEncrypted`],
/// [`TerminalOutcome::ResourceCap`], or [`TerminalOutcome::LegacyFailure`].
///
/// Accepts the raw error message and default legacy error code. Returns [`TerminalOutcome`].
/// Performs no I/O and cannot fail.
fn classify_legacy_error(err: &str, default_code: &'static str) -> TerminalOutcome {
    let lower = err.to_ascii_lowercase();
    if lower.contains("document is encrypted") || lower.contains("confirmed encryption") {
        return TerminalOutcome::ConfirmedEncrypted {
            code: "confirmed_encrypted_package",
            message: sanitize_diagnostic_message(err),
        };
    }
    if is_resource_cap_reason(err) {
        return TerminalOutcome::ResourceCap {
            code: "anydoc_resource_limit",
            message: sanitize_diagnostic_message(err),
        };
    }
    TerminalOutcome::LegacyFailure {
        code: default_code,
        message: sanitize_diagnostic_message(err),
    }
}

/// Maps an [`ArchiveError`] from [`Archive::audit_file`] into a content-free [`TerminalOutcome`].
///
/// Accepts an [`ArchiveError`]. Returns [`TerminalOutcome::ResourceCap`] for archive caps and
/// [`TerminalOutcome::AdmissionRejected`] for structural or duplicate-entry violations.
fn map_archive_audit_error(error: ArchiveError) -> TerminalOutcome {
    match (error.classify(), &error) {
        (ArchiveErrorClass::ResourceCap(code), ArchiveError::Limit(msg)) => {
            TerminalOutcome::ResourceCap {
                code,
                message: (*msg).to_owned(),
            }
        }
        (ArchiveErrorClass::ResourceCap(code), _) => TerminalOutcome::ResourceCap {
            code,
            message: "ZIP resource cap exceeded during admission".to_owned(),
        },
        (ArchiveErrorClass::AdmissionRejected(code), ArchiveError::Limit(msg)) => {
            TerminalOutcome::AdmissionRejected {
                code,
                message: (*msg).to_owned(),
            }
        }
        (ArchiveErrorClass::AdmissionRejected(code), ArchiveError::Zip(_)) => {
            TerminalOutcome::AdmissionRejected {
                code,
                message: "ZIP container is malformed or unreadable".to_owned(),
            }
        }
        (ArchiveErrorClass::AdmissionRejected(code), ArchiveError::Io(_)) => {
            TerminalOutcome::AdmissionRejected {
                code,
                message: "ZIP descriptor I/O failed during admission".to_owned(),
            }
        }
    }
}
