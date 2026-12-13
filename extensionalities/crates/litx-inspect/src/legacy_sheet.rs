//! Module: glassbox-inspect bounded legacy workbook (XLS/XLSB) preview extractor.
//! File: legacy_sheet.rs.
//! Responsibility: Isolate selected visible BIFF8/XLSB worksheets within strict pre-allocation work bounds before invoking `anydoc`, apply row/column visibility and hidden-origin merge relocation before preview row quotas, filter blank/whitespace cached formula strings, preserve bounded XLSB VML and BIFF8 drawing checkbox visibility, enforce independent retention and cumulative isolation byte caps alongside document char/token budgets during traversal, preserve verified earlier sheets and exact observed `anydoc` invocation counts through later worksheet caps, and stop confirmed encryption before conversion.

use crate::anydoc_render::bounded_sheet_preview_to_fragment;
use crate::legacy_office::{
    self, EncryptionState, LegacyDirectoryInspection, OLE_MAGIC, SheetDirectoryEntry, SheetKind,
    SheetVisibility, WorkbookSheetDirectory,
};
use crate::office_admission::{
    AdmittedSource, PinnedSource, TerminalOutcome, sanitize_diagnostic_message,
};
use crate::reports::{
    Completeness, ContentOrigin, ContentRow, ContentUnit, ExtractionProvenance, FactSource,
    NativeUnit,
};
use crate::rich_projection::{
    DocumentBudgetState, MAX_UNIT_CHARS, SourceBudget, budget_unit_fragment_shared,
};
use anydoc::model::{Block, CellSlot, Table, inlines_to_plain_text};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;
use std::io::{Cursor, Read, Write};

/// Uniform maximum non-empty preview rows retained per worksheet (1 header + up to 5 data rows).
pub const MAX_PREVIEW_ROWS: usize = 6;

/// Uniform maximum columns retained per worksheet preview row.
pub const MAX_PREVIEW_COLS: usize = 256;

/// Engine identifier recorded on bounded legacy workbook preview results.
pub const LEGACY_SHEET_ENGINE: &str = "anydoc";

/// Number of distinct visible non-empty rows retained in an isolated sheet before stopping cell copies
/// (6 preview rows + 1 sentinel row so `truncated_rows` is observed accurately without materializing full sheets).
const STOP_NON_EMPTY_ROWS: usize = MAX_PREVIEW_ROWS + 1;

/// Maximum cumulative cell records scanned across one legacy workbook before stopping with `ResourceCap`.
const MAX_LEGACY_WORK_CELLS: usize = 262_144;

/// Maximum BIFF8/XLSB shared string table bytes admitted before invoking `anydoc` (16 MiB).
const MAX_LEGACY_SST_BYTES: usize = 16 << 20;

/// Maximum BIFF8 workbook globals bytes copied into an isolated single-sheet stream (16 MiB).
const MAX_LEGACY_GLOBALS_BYTES: usize = 16 << 20;

/// Maximum XLSB `styles.bin` bytes admitted for isolated sheet conversion (8 MiB).
const MAX_LEGACY_STYLES_BYTES: usize = 8 << 20;

/// Maximum bytes admitted for one preserved XLSB VML drawing part (4 MiB).
const MAX_LEGACY_VML_PART_BYTES: usize = 4 << 20;

/// Maximum cumulative bytes admitted across all preserved XLSB VML drawing parts in one workbook (16 MiB).
const MAX_LEGACY_VML_CUMULATIVE_BYTES: usize = 16 << 20;

/// Maximum VML drawing relationships preserved for one isolated XLSB worksheet.
const MAX_LEGACY_VML_PARTS_PER_SHEET: usize = 16;

/// Canonical OPC relationship type for worksheet VML form-control drawings.
const VML_DRAWING_REL: &str =
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/vmlDrawing";

/// Maximum cumulative binary records scanned across one legacy workbook before stopping with `ResourceCap`.
const MAX_LEGACY_RECORDS: usize = 500_000;

/// Maximum cumulative retained cell characters across one legacy workbook preview result (8 MiB),
/// enforced independently of oversized caller `max_chars` limits.
const MAX_LEGACY_TOTAL_RETAINED_CHARS: usize = 8 << 20;

/// Maximum cumulative payload bytes copied into synthetic isolated legacy worksheet containers
/// across one workbook before stopping with `ResourceCap` (64 MiB).
const MAX_LEGACY_ISOLATED_BYTES: usize = 64 << 20;

/// Maximum XML events scanned per preserved VML drawing part while collecting checkbox anchors.
const MAX_VML_XML_EVENTS: usize = 200_000;

// BIFF5/7/8 record IDs needed for bounded single-sheet source isolation ([MS-XLS] 2.3.2).
const BIFF_EOF: u16 = 0x000A;
const BIFF_FILEPASS: u16 = 0x002F;
const BIFF_CODEPAGE: u16 = 0x0042;
const BIFF_DATEMODE: u16 = 0x0022;
const BIFF_BOUNDSHEET: u16 = 0x0085;
const BIFF_SST: u16 = 0x00FC;
const BIFF_CONTINUE: u16 = 0x003C;
const BIFF_FORMAT: u16 = 0x041E;
const BIFF_XF: u16 = 0x00E0;
const BIFF_ROW: u16 = 0x0208;
const BIFF_COLINFO: u16 = 0x007D;
const BIFF_MERGEDCELLS: u16 = 0x00E5;
const BIFF_LABELSST: u16 = 0x00FD;
const BIFF_LABEL: u16 = 0x0204;
const BIFF_RSTRING: u16 = 0x00D6;
const BIFF_NUMBER: u16 = 0x0203;
const BIFF_RK: u16 = 0x027E;
const BIFF_MULRK: u16 = 0x00BD;
const BIFF_BOOLERR: u16 = 0x0205;
const BIFF_FORMULA: u16 = 0x0006;
const BIFF_STRING: u16 = 0x0207;
const BIFF_MSODRAWING: u16 = 0x00EC;
const BIFF_OBJ: u16 = 0x005D;
const BIFF_TXO: u16 = 0x01B6;
const BIFF_WORKSHEET_SUBSTREAM: u16 = 0x0010;
const BIFF_MAX_COLS: u32 = 256;

// MS-XLSB record IDs needed for bounded single-sheet source isolation ([MS-XLSB] 2.3).
const BRT_ROW_HDR: u16 = 0;
const BRT_CELL_RK: u16 = 2;
const BRT_CELL_ERROR: u16 = 3;
const BRT_CELL_BOOL: u16 = 4;
const BRT_CELL_REAL: u16 = 5;
const BRT_CELL_ST: u16 = 6;
const BRT_CELL_ISST: u16 = 7;
const BRT_FMLA_STRING: u16 = 8;
const BRT_FMLA_NUM: u16 = 9;
const BRT_FMLA_BOOL: u16 = 10;
const BRT_FMLA_ERROR: u16 = 11;
const BRT_SST_ITEM: u16 = 19;
const BRT_COL_INFO: u16 = 60;
const BRT_CELL_RSTRING: u16 = 62;
const BRT_BEGIN_SHEET: u16 = 129;
const BRT_END_SHEET: u16 = 130;
const BRT_BEGIN_SHEET_DATA: u16 = 145;
const BRT_END_SHEET_DATA: u16 = 146;
const BRT_WB_PROP: u16 = 153;
const BRT_BUNDLE_SH: u16 = 156;
const BRT_MERGE_CELL: u16 = 176;
const XLSB_MAX_ROWS: u32 = 1_048_576;
const XLSB_MAX_COLS: u32 = 16_384;

/// Legacy binary spreadsheet container format handled by this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegacyWorkbookFormat {
    /// Legacy Excel 97-2003 OLE2/BIFF workbook (`.xls`).
    Xls,
    /// Binary SpreadsheetML OPC ZIP workbook (`.xlsb`).
    Xlsb,
}

impl LegacyWorkbookFormat {
    /// Builds the canonical package-internal `source_part` locator for one 1-based sheet ordinal.
    ///
    /// Accepts `self` and the original 1-based `sheet_index`. Returns a stable source-part
    /// identifier string. Performs no I/O and cannot fail.
    pub fn source_part(self, sheet_index: usize) -> String {
        match self {
            Self::Xls => format!("Workbook#sheet/{sheet_index}"),
            Self::Xlsb => format!("xl/workbook.bin#sheet/{sheet_index}"),
        }
    }
}

/// Reason a workbook directory entry or extracted table was omitted from bounded preview output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SheetOmissionReason {
    /// Directory marks the sheet `hidden` (`hsState == 1`).
    Hidden,
    /// Directory marks the sheet `veryHidden` (`hsState == 2`).
    VeryHidden,
    /// Directory identifies the entry as a chart sheet rather than a tabular worksheet.
    Chart,
    /// Visible worksheet produced no non-empty rows after parsing.
    Empty,
    /// Worksheet substream, target part, or non-worksheet sheet type could not be read.
    Unreadable,
    /// Case-insensitive sheet name appears more than once in the workbook directory.
    AmbiguousName,
    /// Extracted sheet heading appeared out of strictly monotonic workbook directory order.
    NonMonotonicOrder,
    /// Extracted table could not be unambiguously matched to a unique directory entry.
    UnmatchedTable,
    /// Workbook sheet directory was missing or lacked the requested 1-based ordinal.
    MissingDirectory,
    /// Worksheet isolation or parsing stopped because a pre-allocation work or resource cap was reached.
    ResourceCap,
    /// Worksheet was skipped without materialization because the caller character or token budget was exhausted.
    BudgetExhausted,
}

impl SheetOmissionReason {
    /// Returns a stable machine-readable diagnostic code for this omission reason.
    ///
    /// Accepts `self`. Returns `&'static str`. Performs no I/O and cannot fail.
    pub fn code(self) -> &'static str {
        match self {
            Self::Hidden => "sheet_hidden_omitted",
            Self::VeryHidden => "sheet_very_hidden_omitted",
            Self::Chart => "sheet_chart_omitted",
            Self::Empty => "sheet_empty_omitted",
            Self::Unreadable => "sheet_unreadable_omitted",
            Self::AmbiguousName => "sheet_ambiguous_name_omitted",
            Self::NonMonotonicOrder => "sheet_non_monotonic_order_omitted",
            Self::UnmatchedTable => "sheet_unmatched_table_omitted",
            Self::MissingDirectory => "sheet_missing_directory_omitted",
            Self::ResourceCap => "sheet_resource_cap_omitted",
            Self::BudgetExhausted => "sheet_budget_exhausted_omitted",
        }
    }
}

/// Explicit omission record preserving the original 1-based worksheet ordinal when known.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SheetOmission {
    /// Original 1-based workbook sheet ordinal (`0` only when an unmatched table has no directory entry).
    pub sheet_index: usize,
    /// Declared or extracted sheet name when available.
    pub sheet_name: Option<String>,
    /// Typed structural reason for omitting the sheet or table.
    pub reason: SheetOmissionReason,
    /// Content-free diagnostic explanation suitable for extraction reports.
    pub message: String,
}

/// One bounded worksheet preview retaining original 1-based identity and truncation flags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundedSheetPreview {
    /// Original 1-based workbook sheet ordinal from the BIFF8/XLSB directory.
    pub sheet_index: usize,
    /// Declared worksheet tab name from the workbook directory.
    pub sheet_name: String,
    /// Stable source-part locator (`Workbook#sheet/N` or `xl/workbook.bin#sheet/N`).
    pub source_part: String,
    /// Retained non-empty rows (at most [`MAX_PREVIEW_ROWS`] rows, each at most [`MAX_PREVIEW_COLS`] cells).
    pub rows: Vec<Vec<String>>,
    /// True when the worksheet contained more than [`MAX_PREVIEW_ROWS`] non-empty rows.
    pub truncated_rows: bool,
    /// True when any retained row contained more than [`MAX_PREVIEW_COLS`] columns.
    pub truncated_cols: bool,
    /// Total non-empty rows observed in the parsed table prior to slicing.
    pub total_observed_rows: usize,
    /// Maximum column width observed across non-empty rows prior to slicing.
    pub total_observed_cols: usize,
}

impl BoundedSheetPreview {
    /// Converts this bounded worksheet preview into a canonical v3 [`ContentUnit`].
    ///
    /// Accepts `&self`. Returns a [`ContentUnit`] with `NativeUnit::Worksheet`, original
    /// 1-based `unit_index`, `source_part`, `label` carrying `sheet_name`, tab-delimited
    /// `text`, structured 1-based [`ContentRow`] entries, `DerivedPreview` provenance,
    /// and honest `Completeness::Partial` whenever rows or columns were truncated.
    /// Performs no I/O and cannot fail.
    pub fn to_content_unit(&self) -> ContentUnit {
        let text = self
            .rows
            .iter()
            .map(|row| row.join("\t"))
            .collect::<Vec<_>>()
            .join("\n");
        let rows = self
            .rows
            .iter()
            .enumerate()
            .map(|(idx, values)| ContentRow {
                row_index: idx as u64 + 1,
                values: values.clone(),
            })
            .collect();
        let completeness = if self.truncated_rows || self.truncated_cols {
            Completeness::Partial
        } else {
            Completeness::Exact
        };
        ContentUnit {
            unit_index: self.sheet_index as u64,
            unit: NativeUnit::Worksheet,
            source_part: Some(self.source_part.clone()),
            label: Some(self.sheet_name.clone()),
            marker_index: None,
            start_ms: None,
            end_ms: None,
            status: None,
            text: Some(text),
            rows,
            provenance: vec![ExtractionProvenance {
                reader: LEGACY_SHEET_ENGINE.to_owned(),
                stage: "bounded-dataset-preview".to_owned(),
                source: FactSource::DerivedPreview,
                origin: ContentOrigin::DerivedPreview,
                ocr: None,
            }],
            completeness,
        }
    }
}

/// Structured error returned by budgeted legacy workbook preview extraction carrying both
/// the typed ADR-004 [`TerminalOutcome`] and the exact observed `anydoc::to_document` call count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LegacyWorkbookError {
    /// Typed ADR-004 terminal outcome explaining why extraction stopped.
    pub outcome: TerminalOutcome,
    /// Exact observed number of `anydoc::to_document` invocations executed before stopping
    /// (`0` when stopped prior to conversion, `N` when `N` calls actually executed).
    pub anydoc_calls: usize,
}

impl LegacyWorkbookError {
    /// Creates a pre-conversion [`LegacyWorkbookError`] with `anydoc_calls == 0`.
    ///
    /// Accepts a typed [`TerminalOutcome`]. Returns [`LegacyWorkbookError`]. Performs no I/O.
    fn pre_conversion(outcome: TerminalOutcome) -> Self {
        Self {
            outcome,
            anydoc_calls: 0,
        }
    }
}

impl fmt::Display for LegacyWorkbookError {
    /// Formats the underlying [`TerminalOutcome`] without exposing workbook body contents.
    ///
    /// Accepts `&self` and formatter. Returns `fmt::Result`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.outcome)
    }
}

impl std::error::Error for LegacyWorkbookError {}

/// Complete bounded preview result for one legacy `.xls` or `.xlsb` workbook.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LegacyWorkbookPreviewResult {
    /// Bounded workbook sheet directory parsed prior to conversion.
    pub directory: WorkbookSheetDirectory,
    /// Paired and sliced worksheet previews in ascending original 1-based sheet order.
    pub previews: Vec<BoundedSheetPreview>,
    /// Explicit omissions for skipped, hidden, chart, empty, unreadable, or invalid sheets.
    pub omissions: Vec<SheetOmission>,
    /// True whenever any sheet was truncated, any selected sheet was omitted, or any
    /// directory entry was omitted/unmatched during a full-workbook preview.
    pub partial: bool,
    /// Extraction engine identifier (`"anydoc"`).
    pub engine: &'static str,
    /// Exact observed number of `anydoc::to_document` invocations performed (`0` when stopped
    /// before conversion or when every selected sheet was omitted/empty/unreadable).
    pub anydoc_calls: usize,
    /// True when a work cap or `anydoc` resource limit stopped traversal mid-workbook
    /// after preserving earlier verified worksheet previews.
    pub capped: bool,
    /// Exact `ResourceCap` diagnostic recorded when a safety cap stopped mid-workbook
    /// traversal after retaining earlier verified previews.
    pub terminal_cap: Option<TerminalOutcome>,
    /// True when caller `max_chars` or `max_tokens` was exhausted mid-workbook so later
    /// selected worksheets were skipped without isolation or `anydoc` materialization.
    pub budget_exhausted: bool,
}

/// Extracts bounded worksheet previews from admitted legacy `.xls` or `.xlsb` bytes.
///
/// Accepts the [`LegacyWorkbookFormat`], raw workbook `bytes`, and optional caller-selected
/// 1-based sheet ordinals (`None` selects the full workbook). Reads the bounded BIFF8
/// `BoundSheet8` or XLSB `BrtBundleSh` sheet directory first and stops immediately with
/// [`TerminalOutcome::ConfirmedEncrypted`] if confirmed encryption is detected, before
/// invoking `anydoc::to_document`. Delegates to [`extract_legacy_workbook_preview_budgeted`]
/// with unconstrained caller char/token budgets and returns `Ok(LegacyWorkbookPreviewResult)`
/// or a typed [`TerminalOutcome`].
pub fn extract_legacy_workbook_preview(
    format: LegacyWorkbookFormat,
    bytes: &[u8],
    selected_ordinals: Option<&[usize]>,
) -> Result<LegacyWorkbookPreviewResult, TerminalOutcome> {
    extract_legacy_workbook_preview_budgeted(format, bytes, selected_ordinals, None, None)
        .map_err(|err| err.outcome)
}

/// Extracts bounded worksheet previews from admitted legacy `.xls` or `.xlsb` bytes while
/// enforcing optional document `max_chars`/`max_tokens` budgets during traversal and reporting
/// exact observed `anydoc::to_document` call counts on every success or error path.
///
/// Accepts the [`LegacyWorkbookFormat`], raw workbook `bytes`, optional 1-based sheet ordinals,
/// optional `max_chars` budget, and optional `max_tokens` budget. Stops before conversion on
/// confirmed encryption or pre-conversion errors (`anydoc_calls == 0`), preserves already
/// verified earlier worksheets if a later sheet triggers a work/resource cap, and skips
/// trailing sheets without materialization once the document budget is exhausted. Returns
/// `Ok(LegacyWorkbookPreviewResult)` or `Err(LegacyWorkbookError)`.
pub fn extract_legacy_workbook_preview_budgeted(
    format: LegacyWorkbookFormat,
    bytes: &[u8],
    selected_ordinals: Option<&[usize]>,
    max_chars: Option<usize>,
    max_tokens: Option<usize>,
) -> Result<LegacyWorkbookPreviewResult, LegacyWorkbookError> {
    let inspection = match format {
        LegacyWorkbookFormat::Xls => legacy_office::inspect_xls_directory_bytes(bytes)
            .map_err(|err| LegacyWorkbookError::pre_conversion(classify_directory_error(err)))?,
        LegacyWorkbookFormat::Xlsb => legacy_office::inspect_xlsb_directory_bytes(bytes)
            .map_err(|err| LegacyWorkbookError::pre_conversion(classify_directory_error(err)))?,
    };
    extract_after_directory_inspection(
        format,
        inspection,
        bytes,
        selected_ordinals,
        max_chars,
        max_tokens,
    )
}

/// Extracts bounded worksheet previews from a descriptor-pinned [`PinnedSource`] without
/// reopening any pathname.
///
/// Accepts the [`LegacyWorkbookFormat`], an admitted [`PinnedSource`], and optional 1-based
/// sheet ordinals. Delegates to [`extract_legacy_workbook_preview_pinned_budgeted`] with
/// unconstrained caller char/token budgets and returns `Ok(LegacyWorkbookPreviewResult)` or
/// a typed [`TerminalOutcome`].
pub fn extract_legacy_workbook_preview_pinned(
    format: LegacyWorkbookFormat,
    source: &PinnedSource,
    selected_ordinals: Option<&[usize]>,
) -> Result<LegacyWorkbookPreviewResult, TerminalOutcome> {
    extract_legacy_workbook_preview_pinned_budgeted(format, source, selected_ordinals, None, None)
        .map_err(|err| err.outcome)
}

/// Extracts bounded worksheet previews from a descriptor-pinned [`PinnedSource`] without
/// reopening any pathname while applying caller `max_chars`/`max_tokens` budgets during
/// worksheet traversal and reporting exact observed `anydoc::to_document` call counts on
/// every success or error path.
///
/// Accepts the [`LegacyWorkbookFormat`], an admitted [`PinnedSource`], optional 1-based
/// sheet ordinals, optional `max_chars`, and optional `max_tokens`. Delegates directly to
/// [`extract_legacy_workbook_preview_admitted_budgeted`] over [`AdmittedSource::from_pinned`].
/// Returns `Ok(LegacyWorkbookPreviewResult)` or `Err(LegacyWorkbookError)`.
pub fn extract_legacy_workbook_preview_pinned_budgeted(
    format: LegacyWorkbookFormat,
    source: &PinnedSource,
    selected_ordinals: Option<&[usize]>,
    max_chars: Option<usize>,
    max_tokens: Option<usize>,
) -> Result<LegacyWorkbookPreviewResult, LegacyWorkbookError> {
    extract_legacy_workbook_preview_admitted_budgeted(
        format,
        AdmittedSource::from_pinned(source),
        selected_ordinals,
        max_chars,
        max_tokens,
    )
}

/// Extracts bounded worksheet previews from a transport-neutral [`AdmittedSource`] (either a
/// pinned native file descriptor or a borrowed byte slice) without reopening any pathname.
///
/// Accepts the [`LegacyWorkbookFormat`], an [`AdmittedSource`], and optional 1-based sheet
/// ordinals. Delegates to [`extract_legacy_workbook_preview_admitted_budgeted`] with
/// unconstrained caller char/token budgets and returns `Ok(LegacyWorkbookPreviewResult)` or a
/// typed [`TerminalOutcome`].
pub fn extract_legacy_workbook_preview_admitted(
    format: LegacyWorkbookFormat,
    source: AdmittedSource<'_>,
    selected_ordinals: Option<&[usize]>,
) -> Result<LegacyWorkbookPreviewResult, TerminalOutcome> {
    extract_legacy_workbook_preview_admitted_budgeted(format, source, selected_ordinals, None, None)
        .map_err(|err| err.outcome)
}

/// Extracts bounded worksheet previews from a transport-neutral [`AdmittedSource`] while
/// applying caller `max_chars`/`max_tokens` budgets during worksheet traversal and reporting
/// exact observed `anydoc::to_document` call counts on every success or error path.
///
/// Accepts the [`LegacyWorkbookFormat`], an [`AdmittedSource`], optional 1-based sheet ordinals,
/// optional `max_chars`, and optional `max_tokens`. Inspects the sheet directory and encryption
/// status through [`AdmittedSource::open_reader`] or [`AdmittedSource::open_audited_archive`]
/// first, stops before reading full bytes or invoking `anydoc` (`anydoc_calls == 0`) on
/// confirmed encryption or ZIP admission violations, reads bounded verified bytes (zero-copy
/// for byte inputs), preserves earlier verified sheets across later worksheet safety caps, and
/// skips later sheets without materialization once the document budget is exhausted. Returns
/// `Ok(LegacyWorkbookPreviewResult)` or `Err(LegacyWorkbookError)`.
pub fn extract_legacy_workbook_preview_admitted_budgeted(
    format: LegacyWorkbookFormat,
    source: AdmittedSource<'_>,
    selected_ordinals: Option<&[usize]>,
    max_chars: Option<usize>,
    max_tokens: Option<usize>,
) -> Result<LegacyWorkbookPreviewResult, LegacyWorkbookError> {
    let inspection = match format {
        LegacyWorkbookFormat::Xls => {
            let mut reader = source
                .open_reader()
                .map_err(LegacyWorkbookError::pre_conversion)?;
            legacy_office::inspect_xls_directory_from_reader(&mut reader, source.len())
                .map_err(|err| LegacyWorkbookError::pre_conversion(classify_directory_error(err)))?
        }
        LegacyWorkbookFormat::Xlsb => {
            if source
                .starts_with_prefix(&OLE_MAGIC)
                .map_err(LegacyWorkbookError::pre_conversion)?
            {
                let mut reader = source
                    .open_reader()
                    .map_err(LegacyWorkbookError::pre_conversion)?;
                let ole = legacy_office::inspect_ole_from_reader(&mut reader, source.len())
                    .map_err(|err| {
                        LegacyWorkbookError::pre_conversion(classify_directory_error(err))
                    })?;
                if let EncryptionState::Locked(reason) = ole.encrypted {
                    return Err(LegacyWorkbookError::pre_conversion(
                        TerminalOutcome::ConfirmedEncrypted {
                            code: "confirmed_encrypted_workbook",
                            message: format!(
                                "confirmed encryption ({reason}) prevents legacy workbook extraction"
                            ),
                        },
                    ));
                }
                return Err(LegacyWorkbookError::pre_conversion(
                    TerminalOutcome::LegacyFailure {
                        code: "xlsb_invalid_container",
                        message: "OLE2 container is not an unencrypted XLSB package".to_owned(),
                    },
                ));
            }
            let (mut archive, _summary) = source
                .open_audited_archive()
                .map_err(LegacyWorkbookError::pre_conversion)?;
            legacy_office::inspect_xlsb_directory_from_archive(&mut archive)
                .map_err(|err| LegacyWorkbookError::pre_conversion(classify_directory_error(err)))?
        }
    };

    if let EncryptionState::Locked(reason) = &inspection.directory.encrypted {
        return Err(LegacyWorkbookError::pre_conversion(
            TerminalOutcome::ConfirmedEncrypted {
                code: "confirmed_encrypted_workbook",
                message: format!(
                    "confirmed encryption ({reason}) prevents legacy workbook extraction"
                ),
            },
        ));
    }

    let bytes = source
        .read_admitted_bytes()
        .map_err(LegacyWorkbookError::pre_conversion)?;
    extract_after_directory_inspection(
        format,
        inspection,
        &bytes,
        selected_ordinals,
        max_chars,
        max_tokens,
    )
}

/// Pairs a pre-parsed [`WorkbookSheetDirectory`] with `anydoc` document blocks under ADR-002.
///
/// Accepts the bounded workbook sheet directory and the slice of [`Block`] values emitted by
/// `anydoc`. Uses strict monotonic pairing against unique case-insensitive directory names,
/// permits direct single-table binding only when `directory.entries.len() == 1`, slices every
/// matched table to 6 non-empty rows by 256 columns, and records explicit omissions with
/// original 1-based sheet ordinals. Returns [`LegacyWorkbookPreviewResult`]. Performs no I/O.
pub fn pair_directory_with_anydoc_blocks(
    directory: &WorkbookSheetDirectory,
    blocks: &[Block],
) -> LegacyWorkbookPreviewResult {
    pair_directory_with_anydoc_blocks_for_selection(
        directory,
        blocks,
        LegacyWorkbookFormat::Xls,
        None,
    )
}

/// Pairs a pre-parsed [`WorkbookSheetDirectory`] with `anydoc` blocks for a specific format
/// and optional 1-based sheet ordinal selection.
///
/// Accepts the bounded directory, `anydoc` blocks, [`LegacyWorkbookFormat`] (for canonical
/// `source_part` locators), and optional 1-based `selected_ordinals`. Returns
/// [`LegacyWorkbookPreviewResult`]. Performs no I/O and cannot fail.
pub fn pair_directory_with_anydoc_blocks_for_selection(
    directory: &WorkbookSheetDirectory,
    blocks: &[Block],
    format: LegacyWorkbookFormat,
    selected_ordinals: Option<&[usize]>,
) -> LegacyWorkbookPreviewResult {
    pair_directory_with_anydoc_blocks_with_context(
        directory,
        blocks,
        format,
        &HashSet::new(),
        selected_ordinals,
    )
}

/// Extracts bounded per-sheet previews via source isolation after directory/encryption verification.
///
/// Accepts format, verified directory inspection, admitted workbook bytes, optional 1-based
/// selection ordinals, and optional caller `max_chars`/`max_tokens` budgets. Stops before
/// `anydoc` on confirmed encryption (`anydoc_calls == 0`), enforces pre-allocation SST/record/cell
/// work bounds, applies row/column visibility before charging preview row quotas, applies
/// document char/token budgets during traversal, preserves earlier verified sheets across
/// later worksheet safety caps, and reports exact observed `anydoc_calls`.
fn extract_after_directory_inspection(
    format: LegacyWorkbookFormat,
    inspection: LegacyDirectoryInspection,
    bytes: &[u8],
    selected_ordinals: Option<&[usize]>,
    max_chars: Option<usize>,
    max_tokens: Option<usize>,
) -> Result<LegacyWorkbookPreviewResult, LegacyWorkbookError> {
    if let EncryptionState::Locked(reason) = &inspection.directory.encrypted {
        return Err(LegacyWorkbookError::pre_conversion(
            TerminalOutcome::ConfirmedEncrypted {
                code: "confirmed_encrypted_workbook",
                message: format!(
                    "confirmed encryption ({reason}) prevents legacy workbook extraction"
                ),
            },
        ));
    }

    let unreadable_set: HashSet<usize> = inspection.unreadable_indices.into_iter().collect();
    let selected_set: Option<BTreeSet<usize>> =
        selected_ordinals.map(|ords| ords.iter().copied().collect());
    let ambiguous_indices = compute_ambiguous_indices(&inspection.directory);

    match format {
        LegacyWorkbookFormat::Xls => extract_xls_isolated(
            &inspection.directory,
            &unreadable_set,
            &ambiguous_indices,
            bytes,
            selected_set.as_ref(),
            max_chars,
            max_tokens,
        ),
        LegacyWorkbookFormat::Xlsb => extract_xlsb_isolated(
            &inspection.directory,
            &unreadable_set,
            &ambiguous_indices,
            bytes,
            selected_set.as_ref(),
            max_chars,
            max_tokens,
        ),
    }
}

/// Sorted, merged disjoint inclusive hidden-column intervals `(first, last)` for logarithmic
/// visibility lookups and visible-column span counting without expanding column ranges.
#[derive(Debug, Default)]
struct HiddenColRanges {
    ranges: Vec<(u32, u32)>,
    /// Cumulative hidden column count before each finalized interval (`len == ranges.len() + 1`
    /// after [`Self::finalize`]), enabling `O(log k)` visibility offset queries.
    prefix_hidden: Vec<u64>,
}

impl HiddenColRanges {
    /// Records one inclusive hidden column range `[first, last]` clamped to `max_col_inclusive`.
    ///
    /// Accepts 0-based `first`, `last`, and inclusive format column ceiling. Ignores inverted or
    /// out-of-range intervals. Performs no I/O and cannot fail.
    fn push(&mut self, first: u32, last: u32, max_col_inclusive: u32) {
        if first <= last && first <= max_col_inclusive {
            self.ranges.push((first, last.min(max_col_inclusive)));
        }
    }

    /// Sorts and merges overlapping or adjacent intervals and builds prefix sums so visibility
    /// and offset queries run in `O(log k)`.
    ///
    /// Accepts `&mut self`. Performs no I/O and cannot fail.
    fn finalize(&mut self) {
        if self.ranges.len() > 1 {
            self.ranges.sort_unstable();
            let mut merged: Vec<(u32, u32)> = Vec::with_capacity(self.ranges.len());
            for (start, end) in self.ranges.drain(..) {
                if let Some(last) = merged.last_mut()
                    && start <= last.1.saturating_add(1)
                {
                    last.1 = last.1.max(end);
                } else {
                    merged.push((start, end));
                }
            }
            self.ranges = merged;
        }
        self.prefix_hidden.clear();
        self.prefix_hidden.reserve(self.ranges.len() + 1);
        self.prefix_hidden.push(0);
        let mut acc = 0u64;
        for &(start, end) in &self.ranges {
            acc = acc.saturating_add(u64::from(end - start) + 1);
            self.prefix_hidden.push(acc);
        }
    }

    /// Reports whether 0-based column `col` is hidden by any finalized interval.
    ///
    /// Accepts 0-based `col`. Returns `true` when hidden, `false` otherwise. Performs no I/O.
    fn is_hidden(&self, col: u32) -> bool {
        let idx = self.ranges.partition_point(|&(start, _)| start <= col);
        idx > 0 && col <= self.ranges[idx - 1].1
    }

    /// Counts how many columns inside the inclusive range `[lo, hi]` are hidden.
    ///
    /// Accepts inclusive bounds `lo <= hi`. Returns hidden column count. Performs no I/O.
    fn count_hidden_in(&self, lo: u32, hi: u32) -> u32 {
        if lo > hi || self.ranges.is_empty() {
            return 0;
        }
        let mut hidden = 0u32;
        let start_idx = self.ranges.partition_point(|&(_, end)| end < lo);
        for &(r_start, r_end) in &self.ranges[start_idx..] {
            if r_start > hi {
                break;
            }
            let overlap_lo = r_start.max(lo);
            let overlap_hi = r_end.min(hi);
            hidden = hidden.saturating_add(overlap_hi - overlap_lo + 1);
        }
        hidden
    }

    /// Returns the number of visible columns in the inclusive range `[lo, hi]`.
    ///
    /// Accepts inclusive bounds `lo <= hi`. Returns visible column span count. Performs no I/O.
    fn visible_span(&self, lo: u32, hi: u32) -> u32 {
        if lo > hi {
            return 0;
        }
        hi.saturating_sub(lo)
            .saturating_add(1)
            .saturating_sub(self.count_hidden_in(lo, hi))
    }

    /// Returns the first 0-based visible column in inclusive `[lo, hi]` absent from finalized
    /// merged hidden intervals in `O(log k)`.
    ///
    /// Accepts inclusive bounds `lo` and `hi`. Returns `Some(col)` for the smallest visible
    /// column inside `[lo, hi]`, or `None` when the range is inverted or entirely hidden.
    /// Performs no I/O and cannot fail.
    fn first_visible_in(&self, lo: u32, hi: u32) -> Option<u32> {
        if lo > hi {
            return None;
        }
        let idx = self.ranges.partition_point(|&(start, _)| start <= lo);
        if idx > 0 && lo <= self.ranges[idx - 1].1 {
            // Intervals are finalized (merged and non-adjacent), so end + 1 is guaranteed visible.
            let candidate = self.ranges[idx - 1].1.checked_add(1)?;
            (candidate <= hi).then_some(candidate)
        } else {
            Some(lo)
        }
    }

    /// Returns the 1-based `count`-th visible 0-based column starting at or after `start_col`,
    /// clamped to `max_col`, in `O(log k)` time over finalized hidden intervals.
    ///
    /// Accepts `start_col` (0-based), 1-based visible `count` (`count >= 1`; `0` is treated as
    /// `start_col.min(max_col)`), and inclusive upper bound `max_col`. Returns the 0-based column
    /// index of the `count`-th visible column (or `max_col` when fewer than `count` visible
    /// columns exist in `start_col..=max_col`). Performs no I/O and cannot fail.
    fn nth_visible_col_from(&self, start_col: u32, count: usize, max_col: u32) -> u32 {
        if count == 0 || start_col >= max_col {
            return start_col.min(max_col);
        }
        let needed = count as u64;
        if self.ranges.is_empty() {
            return u64::from(start_col)
                .saturating_add(needed - 1)
                .min(u64::from(max_col)) as u32;
        }
        let mut start_idx = self.ranges.partition_point(|&(_, end)| end < start_col);
        let base = if start_idx < self.ranges.len() && self.ranges[start_idx].0 <= start_col {
            let r_end = self.ranges[start_idx].1;
            if r_end >= max_col {
                return max_col;
            }
            start_idx += 1;
            r_end + 1
        } else {
            start_col
        };

        let base_hidden = self.prefix_hidden[start_idx];
        let tail_len = self.ranges.len() - start_idx;
        let (mut lo, mut hi) = (0usize, tail_len);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let idx = start_idx + mid;
            let vis_before =
                u64::from(self.ranges[idx].0 - base) - (self.prefix_hidden[idx] - base_hidden);
            if vis_before < needed {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let skipped = self.prefix_hidden[start_idx + lo] - base_hidden;
        u64::from(base)
            .saturating_add(needed - 1)
            .saturating_add(skipped)
            .min(u64::from(max_col)) as u32
    }
}

/// Finds the first coordinate in inclusive `lo..=hi` absent from a sorted deduplicated hidden list.
///
/// Accepts a sorted slice of hidden coordinates and inclusive bounds `lo` and `hi`. Uses binary
/// search over the consecutive hidden prefix starting at `lo` so long hidden runs stay `O(log n)`,
/// matching `anydoc::formats::sheet::xlsx::first_visible`. Returns `Some(coord)` or `None`.
/// Performs no I/O and cannot fail.
fn first_visible_sorted(hidden: &[u32], lo: u32, hi: u32) -> Option<u32> {
    if lo > hi {
        return None;
    }
    let tail = &hidden[hidden.partition_point(|&h| h < lo)..];
    let (mut a, mut b) = (0usize, tail.len());
    while a < b {
        let mid = (a + b) / 2;
        if lo.checked_add(mid as u32) == Some(tail[mid]) {
            a = mid + 1;
        } else {
            b = mid;
        }
    }
    let first = lo.checked_add(u32::try_from(a).ok()?)?;
    (first <= hi).then_some(first)
}

/// Counts visible row coordinates in inclusive `lo..=hi` absent from a sorted deduplicated hidden
/// row slice in `O(log n)`.
///
/// Accepts sorted deduplicated `hidden_rows`, inclusive `lo`, and inclusive `hi`. Returns the
/// number of visible rows in `lo..=hi` (`0` when `lo > hi`). Performs no I/O and cannot fail.
fn visible_row_span(hidden_rows: &[u32], lo: u32, hi: u32) -> u32 {
    if lo > hi {
        return 0;
    }
    let a = hidden_rows.partition_point(|&h| h < lo);
    let b = hidden_rows.partition_point(|&h| h <= hi);
    let hidden = (b - a) as u32;
    hi.saturating_sub(lo)
        .saturating_add(1)
        .saturating_sub(hidden)
}

/// Returns the 1-based `count`-th visible 0-based row coordinate starting at or after `start_row`,
/// clamped to `max_row`, in `O(log n)` time over a sorted deduplicated hidden row slice.
///
/// Accepts `start_row` (0-based), 1-based visible `count` (`count >= 1`; `0` is treated as
/// `start_row.min(max_row)`), sorted deduplicated `hidden_rows`, and inclusive upper bound
/// `max_row`. Returns the 0-based row index of the `count`-th visible row (or `max_row` when
/// fewer than `count` visible rows exist in `start_row..=max_row`). Performs no I/O and cannot
/// fail.
fn nth_visible_row_from(start_row: u32, count: usize, hidden_rows: &[u32], max_row: u32) -> u32 {
    if count == 0 || start_row >= max_row {
        return start_row.min(max_row);
    }
    let needed = count as u64;
    let tail = &hidden_rows[hidden_rows.partition_point(|&h| h < start_row)..];
    let (mut lo, mut hi) = (0usize, tail.len());
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let vis_before = u64::from(tail[mid] - start_row) - mid as u64;
        if vis_before < needed {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    u64::from(start_row)
        .saturating_add(needed - 1)
        .saturating_add(lo as u64)
        .min(u64::from(max_row)) as u32
}

/// Computes the effective visible `(row, col)` position for a cell at `(row, col)`, relocating
/// hidden merge origins onto their first surviving visible cell identically to `anydoc::build_table`.
///
/// Accepts cell `(row, col)`, hidden row set, finalized hidden column ranges, and the pre-scanned
/// `merge_origin_to_visible` map. Returns `Some((eff_row, eff_col, is_relocated))` when the cell
/// survives visibility filtering, or `None` when hidden. Performs no I/O and cannot fail.
fn effective_cell_pos(
    row: u32,
    col: u32,
    hidden_rows: &HashSet<u32>,
    hidden_cols: &HiddenColRanges,
    merge_origin_to_visible: &HashMap<(u32, u32), (u32, u32)>,
) -> Option<(u32, u32, bool)> {
    if !hidden_rows.contains(&row) && !hidden_cols.is_hidden(col) {
        Some((row, col, false))
    } else {
        merge_origin_to_visible
            .get(&(row, col))
            .map(|&(vr, vc)| (vr, vc, true))
    }
}

/// Running document-level character/token budget tracker applied during legacy sheet traversal
/// so trailing sheets are never isolated or parsed once the caller budget is exhausted.
struct LegacyDocumentBudget {
    state: DocumentBudgetState,
    exhausted: bool,
}

impl LegacyDocumentBudget {
    /// Initializes a document budget tracker from optional caller `max_chars` and `max_tokens`.
    ///
    /// Accepts optional caller `max_chars` and `max_tokens`. Defaults unconstrained char cap to
    /// 64 MiB (`SourceBudget::default`) while independent retention caps remain enforced separately.
    /// Performs no I/O and cannot fail.
    fn new(max_chars: Option<usize>, max_tokens: Option<usize>) -> Self {
        let default_chars = SourceBudget::default().max_chars;
        let state = DocumentBudgetState::new(SourceBudget::new(
            max_chars.unwrap_or(default_chars),
            max_tokens,
        ));
        let exhausted = max_chars == Some(0) || max_tokens == Some(0);
        Self { state, exhausted }
    }

    /// Reports whether the document char or token budget is already exhausted.
    ///
    /// Accepts `&self`. Returns `true` when subsequent sheets must be skipped without conversion.
    fn is_exhausted(&self) -> bool {
        self.exhausted
    }

    /// Charges one verified [`BoundedSheetPreview`] against the shared document char/token state
    /// using the exact same table separator and token rules as `rich_projection`.
    ///
    /// Accepts `&mut self` and a verified `&BoundedSheetPreview`. Marks `exhausted` strictly when
    /// cumulative document `remaining_chars == 0` or `remaining_tokens == Some(0)` so per-unit
    /// `MAX_UNIT_CHARS` truncation never falsely exhausts an ample document budget for later sheets.
    fn charge_preview(&mut self, preview: &BoundedSheetPreview) {
        let raw_fragment = bounded_sheet_preview_to_fragment(preview);
        let _budgeted = budget_unit_fragment_shared(&raw_fragment, &[], &mut self.state);
        if self.state.remaining_chars == 0 || self.state.remaining_tokens == Some(0) {
            self.exhausted = true;
        }
    }
}

/// Counts total Unicode scalar characters retained in one [`BoundedSheetPreview`], including
/// `\t` column separators and `\n` row separators matching `to_content_unit`.
///
/// Accepts a `&BoundedSheetPreview`. Returns the exact scalar count. Performs no I/O and cannot fail.
fn preview_char_count(preview: &BoundedSheetPreview) -> usize {
    let mut total = preview.rows.len().saturating_sub(1);
    for row in &preview.rows {
        total = total.saturating_add(row.len().saturating_sub(1));
        for cell in row {
            total = total.saturating_add(cell.chars().count());
        }
    }
    total
}

/// Charges `add` retained preview characters against [`MAX_LEGACY_TOTAL_RETAINED_CHARS`].
///
/// Accepts mutable `cumulative` retained char total and the new preview's `add` count.
/// Returns `Ok(())` when within the 8 MiB independent aggregate retention cap, or
/// `Err(TerminalOutcome::ResourceCap)` with code `"legacy_workbook_retention_cap"` when exceeded.
fn charge_retained_chars(cumulative: &mut usize, add: usize) -> Result<(), TerminalOutcome> {
    let next = cumulative.saturating_add(add);
    if next > MAX_LEGACY_TOTAL_RETAINED_CHARS {
        return Err(TerminalOutcome::ResourceCap {
            code: "legacy_workbook_retention_cap",
            message: format!(
                "legacy workbook exceeded {MAX_LEGACY_TOTAL_RETAINED_CHARS}-character aggregate retention cap"
            ),
        });
    }
    *cumulative = next;
    Ok(())
}

/// Charges `add` synthetic isolation copy bytes against [`MAX_LEGACY_ISOLATED_BYTES`].
///
/// Accepts mutable `cumulative` copied byte total and the pending isolated container payload size.
/// Returns `Ok(())` when within the 64 MiB cumulative isolation copy cap, or
/// `Err(TerminalOutcome::ResourceCap)` with code `"legacy_workbook_isolation_cap"` when exceeded.
fn charge_isolated_copy_bytes(cumulative: &mut usize, add: usize) -> Result<(), TerminalOutcome> {
    let next = cumulative.saturating_add(add);
    if next > MAX_LEGACY_ISOLATED_BYTES {
        return Err(TerminalOutcome::ResourceCap {
            code: "legacy_workbook_isolation_cap",
            message: format!(
                "legacy workbook exceeded {MAX_LEGACY_ISOLATED_BYTES}-byte cumulative isolation copy cap"
            ),
        });
    }
    *cumulative = next;
    Ok(())
}

/// Bounds in-memory cell text inside one [`BoundedSheetPreview`] to at most `MAX_UNIT_CHARS + 1`
/// Unicode scalars (counting `\t`/`\n` separators) so adversarial megabyte cells never bloat RSS
/// while preserving `> MAX_UNIT_CHARS` truncation detection in downstream projection.
///
/// Accepts a mutable [`BoundedSheetPreview`]. Leaves every preview within `MAX_UNIT_CHARS`
/// untouched. Performs no I/O and cannot fail.
fn clamp_preview_for_memory(preview: &mut BoundedSheetPreview) {
    let limit = MAX_UNIT_CHARS.saturating_add(1);
    let mut used = 0usize;
    let mut exceeded = false;
    let mut kept_rows = Vec::with_capacity(preview.rows.len());

    for (r_idx, row) in preview.rows.iter().enumerate() {
        if exceeded {
            break;
        }
        if r_idx > 0 {
            if used >= limit {
                exceeded = true;
                break;
            }
            used += 1; // '\n' row separator
        }
        let mut clamped_row = Vec::with_capacity(row.len());
        for (c_idx, cell) in row.iter().enumerate() {
            if c_idx > 0 {
                if used < limit {
                    used += 1; // '\t' column separator
                } else {
                    exceeded = true;
                }
            }
            if exceeded {
                clamped_row.push(String::new());
                continue;
            }
            let remaining = limit.saturating_sub(used);
            let mut take_bytes = 0usize;
            let mut take_chars = 0usize;
            for (byte_idx, ch) in cell.char_indices() {
                if take_chars >= remaining {
                    exceeded = true;
                    break;
                }
                take_chars += 1;
                take_bytes = byte_idx + ch.len_utf8();
            }
            used += take_chars;
            clamped_row.push(cell[..take_bytes].to_owned());
        }
        kept_rows.push(clamped_row);
    }

    if exceeded {
        preview.rows = kept_rows;
    }
}

/// Control-flow action decided when isolating or converting one worksheet fails mid-workbook.
enum SheetErrorDisposition {
    /// Stop traversal immediately and preserve already verified earlier previews (`capped = true`).
    StopPreservingVerified,
    /// Record an omission for this sheet and continue to subsequent selected sheets.
    SkipSheet,
    /// Abort extraction and return the structured [`LegacyWorkbookError`] with exact `anydoc_calls`.
    Abort(LegacyWorkbookError),
}

/// Classifies a per-sheet isolation or `anydoc` failure while preserving verified earlier sheets
/// across later worksheet safety caps and maintaining exact observed `anydoc_calls`.
///
/// Accepts the sheet's directory entry, the typed [`TerminalOutcome`], current observed
/// `anydoc_calls`, whether verified previews already exist, mutable `omissions`, `capped`, and
/// `terminal_cap`. Returns [`SheetErrorDisposition`]. Performs no I/O and cannot fail.
fn handle_sheet_error(
    entry: &SheetDirectoryEntry,
    outcome: TerminalOutcome,
    anydoc_calls: usize,
    has_verified_previews: bool,
    omissions: &mut Vec<SheetOmission>,
    capped: &mut bool,
    terminal_cap: &mut Option<TerminalOutcome>,
) -> SheetErrorDisposition {
    if outcome.is_confirmed_encrypted() {
        return SheetErrorDisposition::Abort(LegacyWorkbookError {
            outcome,
            anydoc_calls,
        });
    }
    if outcome.is_resource_cap() {
        omissions.push(SheetOmission {
            sheet_index: entry.index,
            sheet_name: Some(entry.name.clone()),
            reason: SheetOmissionReason::ResourceCap,
            message: format!(
                "worksheet '{}' (ordinal {}) stopped by safety cap ({}): {}",
                entry.name,
                entry.index,
                outcome.code(),
                outcome.message()
            ),
        });
        if has_verified_previews {
            *capped = true;
            *terminal_cap = Some(outcome);
            return SheetErrorDisposition::StopPreservingVerified;
        }
        return SheetErrorDisposition::Abort(LegacyWorkbookError {
            outcome,
            anydoc_calls,
        });
    }
    if has_verified_previews && matches!(outcome, TerminalOutcome::LegacyFailure { .. }) {
        omissions.push(SheetOmission {
            sheet_index: entry.index,
            sheet_name: Some(entry.name.clone()),
            reason: SheetOmissionReason::Unreadable,
            message: format!(
                "worksheet '{}' (ordinal {}) could not be extracted ({}): {}",
                entry.name,
                entry.index,
                outcome.code(),
                outcome.message()
            ),
        });
        return SheetErrorDisposition::SkipSheet;
    }
    SheetErrorDisposition::Abort(LegacyWorkbookError {
        outcome,
        anydoc_calls,
    })
}

/// Identifies 1-based directory ordinals sharing a duplicate case-insensitive non-empty sheet name.
///
/// Accepts the workbook sheet directory. Skips undecodable directory placeholders so corrupt
/// declarations emit `Unreadable` rather than colliding as `AmbiguousName`. Returns the set of
/// ambiguous 1-based sheet indices. Performs no I/O and cannot fail.
fn compute_ambiguous_indices(directory: &WorkbookSheetDirectory) -> HashSet<usize> {
    let mut name_positions: HashMap<String, Vec<usize>> = HashMap::new();
    for (pos, entry) in directory.entries.iter().enumerate() {
        if entry.is_undecodable_placeholder() {
            continue;
        }
        name_positions
            .entry(normalize_sheet_name(&entry.name))
            .or_default()
            .push(pos);
    }
    let mut ambiguous = HashSet::new();
    for positions in name_positions.values() {
        if positions.len() > 1 {
            for &pos in positions {
                ambiguous.insert(directory.entries[pos].index);
            }
        }
    }
    ambiguous
}

/// Outcome of slicing one isolated legacy worksheet substream prior to `anydoc` conversion.
enum IsolatedSliceOutcome {
    /// Bounded worksheet payload ready for 1-sheet `anydoc` conversion.
    Ready {
        /// Isolated worksheet stream bytes.
        sheet_bytes: Vec<u8>,
        /// Optional compacted per-sheet XLSB `sharedStrings.bin` payload.
        isolated_sst: Option<Vec<u8>>,
        /// True when the slicer stopped copying cells after observing more than [`STOP_NON_EMPTY_ROWS`].
        truncated_rows: bool,
        /// True when the slicer dropped overflow columns beyond `MAX_PREVIEW_COLS + 1`.
        truncated_cols: bool,
        /// Observed column span when overflow columns were dropped.
        observed_col_span: usize,
    },
    /// Worksheet substream contained no visible non-empty cells or drawing checkboxes.
    Empty,
    /// Worksheet substream or part was missing, non-worksheet, or structurally unreadable.
    Unreadable,
}

/// Parsed BIFF workbook globals prepared once for per-sheet XLS source isolation.
struct XlsGlobalsContext {
    /// Raw BIFF workbook stream bytes from OLE2 `Workbook` or `Book`.
    stream: Vec<u8>,
    /// Copied globals records (`BOF`, `CODEPAGE`, `DATEMODE`, `FORMAT`, `XF`, `SST`+`CONTINUE`s)
    /// excluding all `BOUNDSHEET` records and the closing `EOF`.
    globals_records: Vec<u8>,
    /// True when the workbook is BIFF8 (`0x0600`).
    biff8: bool,
    /// BIFF5/BIFF7 byte-string code page resolved from `CODEPAGE` (defaults to Windows-1252).
    encoding: &'static encoding_rs::Encoding,
    /// Original raw `BoundSheet8` body and `lbPlyPos` offset indexed by 1-based declared ordinal.
    boundsheets: HashMap<usize, (Vec<u8>, u32)>,
    /// SST indices whose strings are empty or whitespace-only (for blank-row filtering).
    blank_sst_indices: HashSet<u32>,
    /// Total number of SST entries present (`None` when no SST record was seen).
    sst_count: Option<u32>,
}

/// Extracts bounded worksheet previews from an `.xls` OLE2 workbook using per-sheet BIFF isolation.
///
/// Accepts the verified directory, pre-flagged unreadable ordinals, ambiguous-name ordinals,
/// raw `.xls` bytes, optional selected 1-based ordinals, and optional caller `max_chars` /
/// `max_tokens` budgets. Isolates only selected visible readable worksheets into tiny 1-sheet
/// OLE2 containers capped at [`STOP_NON_EMPTY_ROWS`] visible rows, enforces pre-allocation
/// SST/record/cell caps and document char/token budgets during traversal, preserves verified
/// earlier sheets across later worksheet safety caps, and returns exact observed `anydoc_calls`.
fn extract_xls_isolated(
    directory: &WorkbookSheetDirectory,
    unreadable_set: &HashSet<usize>,
    ambiguous_indices: &HashSet<usize>,
    bytes: &[u8],
    selected_set: Option<&BTreeSet<usize>>,
    max_chars: Option<usize>,
    max_tokens: Option<usize>,
) -> Result<LegacyWorkbookPreviewResult, LegacyWorkbookError> {
    let is_selected =
        |index: usize| -> bool { selected_set.is_none_or(|set| set.contains(&index)) };

    let mut previews = Vec::new();
    let mut omissions = Vec::new();
    let mut any_truncated = false;
    let mut anydoc_calls = 0usize;
    let mut capped = false;
    let mut terminal_cap: Option<TerminalOutcome> = None;
    let mut budget_exhausted = false;
    let mut budget = LegacyDocumentBudget::new(max_chars, max_tokens);
    let mut globals_ctx: Option<XlsGlobalsContext> = None;
    let mut work_records = 0usize;
    let mut work_cells = 0usize;
    let mut cumulative_isolated_bytes = 0usize;
    let mut cumulative_retained_chars = 0usize;

    for entry in &directory.entries {
        if !is_selected(entry.index) {
            continue;
        }
        if entry.is_undecodable_placeholder() {
            omissions.push(SheetOmission {
                sheet_index: entry.index,
                sheet_name: None,
                reason: SheetOmissionReason::Unreadable,
                message: format!(
                    "sheet directory entry (ordinal {}) could not be decoded and is omitted from preview",
                    entry.index
                ),
            });
            continue;
        }
        if ambiguous_indices.contains(&entry.index) {
            omissions.push(SheetOmission {
                sheet_index: entry.index,
                sheet_name: Some(entry.name.clone()),
                reason: SheetOmissionReason::AmbiguousName,
                message: format!(
                    "sheet '{}' (ordinal {}) shares a duplicate case-insensitive directory name and cannot be unambiguously paired",
                    entry.name, entry.index
                ),
            });
            continue;
        }
        if entry.visibility != SheetVisibility::Visible
            || entry.kind != SheetKind::Worksheet
            || unreadable_set.contains(&entry.index)
        {
            let (reason, detail) =
                classify_unpaired_entry(entry, unreadable_set.contains(&entry.index), false);
            omissions.push(SheetOmission {
                sheet_index: entry.index,
                sheet_name: Some(entry.name.clone()),
                reason,
                message: detail,
            });
            continue;
        }
        if budget.is_exhausted() {
            budget_exhausted = true;
            omissions.push(SheetOmission {
                sheet_index: entry.index,
                sheet_name: Some(entry.name.clone()),
                reason: SheetOmissionReason::BudgetExhausted,
                message: format!(
                    "worksheet '{}' (ordinal {}) skipped because the document character/token budget was exhausted",
                    entry.name, entry.index
                ),
            });
            continue;
        }

        if globals_ctx.is_none() {
            match parse_xls_globals_for_isolation(bytes, &mut work_records) {
                Ok(parsed) => globals_ctx = Some(parsed),
                Err(outcome) => {
                    return Err(LegacyWorkbookError {
                        outcome,
                        anydoc_calls,
                    });
                }
            }
        }
        let ctx = globals_ctx.as_ref().expect("initialized above");
        let Some((raw_bs, offset)) = ctx.boundsheets.get(&entry.index) else {
            let (reason, detail) = classify_unpaired_entry(entry, true, false);
            omissions.push(SheetOmission {
                sheet_index: entry.index,
                sheet_name: Some(entry.name.clone()),
                reason,
                message: detail,
            });
            continue;
        };

        let sliced = match slice_xls_worksheet_substream(
            &ctx.stream,
            *offset as usize,
            ctx.biff8,
            ctx.encoding,
            &ctx.blank_sst_indices,
            ctx.sst_count,
            &mut work_records,
            &mut work_cells,
        ) {
            Ok(sliced) => sliced,
            Err(outcome) => match handle_sheet_error(
                entry,
                outcome,
                anydoc_calls,
                !previews.is_empty(),
                &mut omissions,
                &mut capped,
                &mut terminal_cap,
            ) {
                SheetErrorDisposition::StopPreservingVerified => break,
                SheetErrorDisposition::SkipSheet => continue,
                SheetErrorDisposition::Abort(err) => return Err(err),
            },
        };

        let (sheet_bytes, sliced_trunc_rows) = match sliced {
            IsolatedSliceOutcome::Empty => {
                let (reason, detail) = classify_unpaired_entry(entry, false, false);
                omissions.push(SheetOmission {
                    sheet_index: entry.index,
                    sheet_name: Some(entry.name.clone()),
                    reason,
                    message: detail,
                });
                continue;
            }
            IsolatedSliceOutcome::Unreadable => {
                let (reason, detail) = classify_unpaired_entry(entry, true, false);
                omissions.push(SheetOmission {
                    sheet_index: entry.index,
                    sheet_name: Some(entry.name.clone()),
                    reason,
                    message: detail,
                });
                continue;
            }
            IsolatedSliceOutcome::Ready {
                sheet_bytes,
                truncated_rows,
                ..
            } => (sheet_bytes, truncated_rows),
        };

        let isolated_copy_bytes = ctx
            .globals_records
            .len()
            .saturating_add(4 + raw_bs.len())
            .saturating_add(4)
            .saturating_add(sheet_bytes.len());
        if let Err(outcome) =
            charge_isolated_copy_bytes(&mut cumulative_isolated_bytes, isolated_copy_bytes)
        {
            match handle_sheet_error(
                entry,
                outcome,
                anydoc_calls,
                !previews.is_empty(),
                &mut omissions,
                &mut capped,
                &mut terminal_cap,
            ) {
                SheetErrorDisposition::StopPreservingVerified => break,
                SheetErrorDisposition::SkipSheet => continue,
                SheetErrorDisposition::Abort(err) => return Err(err),
            }
        }

        let isolated_ole = match build_isolated_xls_ole(&ctx.globals_records, raw_bs, &sheet_bytes)
        {
            Ok(ole) => ole,
            Err(outcome) => match handle_sheet_error(
                entry,
                outcome,
                anydoc_calls,
                !previews.is_empty(),
                &mut omissions,
                &mut capped,
                &mut terminal_cap,
            ) {
                SheetErrorDisposition::StopPreservingVerified => break,
                SheetErrorDisposition::SkipSheet => continue,
                SheetErrorDisposition::Abort(err) => return Err(err),
            },
        };
        anydoc_calls += 1;
        let blocks = match invoke_anydoc_isolated(&isolated_ole) {
            Ok(Some(blocks)) => blocks,
            Ok(None) => {
                let (reason, detail) = classify_unpaired_entry(entry, true, false);
                omissions.push(SheetOmission {
                    sheet_index: entry.index,
                    sheet_name: Some(entry.name.clone()),
                    reason,
                    message: detail,
                });
                continue;
            }
            Err(outcome) => match handle_sheet_error(
                entry,
                outcome,
                anydoc_calls,
                !previews.is_empty(),
                &mut omissions,
                &mut capped,
                &mut terminal_cap,
            ) {
                SheetErrorDisposition::StopPreservingVerified => break,
                SheetErrorDisposition::SkipSheet => continue,
                SheetErrorDisposition::Abort(err) => return Err(err),
            },
        };

        let single_dir = WorkbookSheetDirectory {
            entries: vec![entry.clone()],
            encrypted: EncryptionState::None,
        };
        let mut single_res = pair_directory_with_anydoc_blocks_with_context(
            &single_dir,
            &blocks,
            LegacyWorkbookFormat::Xls,
            &HashSet::new(),
            None,
        );
        if let Some(mut preview) = single_res.previews.pop() {
            if sliced_trunc_rows {
                preview.truncated_rows = true;
                preview.total_observed_rows = preview.total_observed_rows.max(STOP_NON_EMPTY_ROWS);
            }
            clamp_preview_for_memory(&mut preview);
            if let Err(outcome) =
                charge_retained_chars(&mut cumulative_retained_chars, preview_char_count(&preview))
            {
                match handle_sheet_error(
                    entry,
                    outcome,
                    anydoc_calls,
                    !previews.is_empty(),
                    &mut omissions,
                    &mut capped,
                    &mut terminal_cap,
                ) {
                    SheetErrorDisposition::StopPreservingVerified => break,
                    SheetErrorDisposition::SkipSheet => continue,
                    SheetErrorDisposition::Abort(err) => return Err(err),
                }
            }
            budget.charge_preview(&preview);
            any_truncated |= preview.truncated_rows || preview.truncated_cols;
            previews.push(preview);
        } else {
            let (reason, detail) = classify_unpaired_entry(entry, false, !blocks.is_empty());
            omissions.push(SheetOmission {
                sheet_index: entry.index,
                sheet_name: Some(entry.name.clone()),
                reason,
                message: detail,
            });
        }
    }

    append_missing_selected_omissions(directory, selected_set, &mut omissions);
    let partial = any_truncated || !omissions.is_empty() || capped || budget_exhausted;

    Ok(LegacyWorkbookPreviewResult {
        directory: directory.clone(),
        previews,
        omissions,
        partial,
        engine: LEGACY_SHEET_ENGINE,
        anydoc_calls,
        capped,
        terminal_cap,
        budget_exhausted,
    })
}

/// Appends [`SheetOmissionReason::MissingDirectory`] records for out-of-range selected ordinals.
///
/// Accepts the sheet directory, optional selected ordinal set, and mutable omissions vector.
/// Performs no I/O and cannot fail.
fn append_missing_selected_omissions(
    directory: &WorkbookSheetDirectory,
    selected_set: Option<&BTreeSet<usize>>,
    omissions: &mut Vec<SheetOmission>,
) {
    if let Some(selected) = selected_set {
        let known_indices: HashSet<usize> = directory.entries.iter().map(|e| e.index).collect();
        for &ord in selected {
            if !known_indices.contains(&ord) {
                omissions.push(SheetOmission {
                    sheet_index: ord,
                    sheet_name: None,
                    reason: SheetOmissionReason::MissingDirectory,
                    message: format!(
                        "selected sheet ordinal {ord} is outside the {}-entry workbook directory",
                        directory.entries.len()
                    ),
                });
            }
        }
    }
}

/// Calls `anydoc::to_document` on one isolated single-sheet XLS/XLSB container and maps errors.
///
/// Accepts isolated single-sheet bytes. Returns `Ok(Some(blocks))` on success, `Ok(None)` when
/// `anydoc` reports the isolated worksheet itself was unreadable, or `Err(TerminalOutcome)` for
/// confirmed encryption, resource caps, or fatal parser failures.
fn invoke_anydoc_isolated(isolated_bytes: &[u8]) -> Result<Option<Vec<Block>>, TerminalOutcome> {
    match anydoc::to_document(isolated_bytes, anydoc::Format::Excel) {
        Ok(doc) => Ok(Some(doc.blocks)),
        Err(anydoc::ConvertError::Encrypted) => Err(TerminalOutcome::ConfirmedEncrypted {
            code: "confirmed_encrypted_workbook",
            message: "confirmed encryption prevents legacy workbook extraction".to_owned(),
        }),
        Err(anydoc::ConvertError::ResourceLimit { limit, detail }) => {
            Err(TerminalOutcome::ResourceCap {
                code: "anydoc_resource_limit",
                message: sanitize_diagnostic_message(&format!(
                    "legacy workbook hit {limit} cap: {detail}"
                )),
            })
        }
        Err(anydoc::ConvertError::Malformed { detail, .. })
            if detail.contains("no sheet in the workbook could be read") =>
        {
            Ok(None)
        }
        Err(err) => Err(TerminalOutcome::LegacyFailure {
            code: "legacy_workbook_parse_failed",
            message: sanitize_diagnostic_message(&err.to_string()),
        }),
    }
}

/// Reads a 4-byte BIFF record header and payload slice at `pos` inside `data`.
///
/// Accepts the BIFF stream slice and byte offset `pos`. Returns `Some((rec_type, body, next_pos))`
/// when the record fits completely inside `data`, or `None` at EOF/truncation.
fn biff_record_at(data: &[u8], pos: usize) -> Option<(u16, &[u8], usize)> {
    let hdr = data.get(pos..pos.checked_add(4)?)?;
    let rec_type = u16::from_le_bytes([hdr[0], hdr[1]]);
    let len = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
    let body_start = pos + 4;
    let body_end = body_start.checked_add(len)?;
    let body = data.get(body_start..body_end)?;
    Some((rec_type, body, body_end))
}

/// Appends one BIFF record `(rec_type, len, body)` into `out`.
///
/// Accepts destination buffer, 16-bit record type, and payload slice. Performs no I/O.
fn push_biff_record(out: &mut Vec<u8>, rec_type: u16, body: &[u8]) {
    out.extend_from_slice(&rec_type.to_le_bytes());
    out.extend_from_slice(&(body.len() as u16).to_le_bytes());
    out.extend_from_slice(body);
}

/// Parses OLE2 `Workbook`/`Book` globals once with strict SST/record/globals byte caps.
///
/// Accepts raw `.xls` bytes and mutable cumulative `work_records`. Stops immediately on
/// `FILEPASS`, enforces [`MAX_LEGACY_SST_BYTES`], [`MAX_LEGACY_GLOBALS_BYTES`], and
/// [`MAX_LEGACY_RECORDS`], records blank SST indices without allocating owned strings, and
/// captures raw `BoundSheet8` bodies keyed by original 1-based declared ordinal.
fn parse_xls_globals_for_isolation(
    bytes: &[u8],
    work_records: &mut usize,
) -> Result<XlsGlobalsContext, TerminalOutcome> {
    let mut ole = cfb::CompoundFile::open(Cursor::new(bytes)).map_err(|err| {
        TerminalOutcome::LegacyFailure {
            code: "legacy_workbook_parse_failed",
            message: sanitize_diagnostic_message(&format!("invalid OLE2 container: {err}")),
        }
    })?;
    let wb_name = ole
        .read_root_storage()
        .find(|e| {
            e.is_stream()
                && (e.name().eq_ignore_ascii_case("Workbook")
                    || e.name().eq_ignore_ascii_case("Book"))
        })
        .map(|e| e.name().to_owned())
        .ok_or_else(|| TerminalOutcome::LegacyFailure {
            code: "legacy_workbook_parse_failed",
            message: "missing BIFF Workbook stream in OLE2 container".to_owned(),
        })?;
    let mut wb_stream =
        ole.open_stream(&wb_name)
            .map_err(|err| TerminalOutcome::LegacyFailure {
                code: "legacy_workbook_parse_failed",
                message: sanitize_diagnostic_message(&format!(
                    "failed to open Workbook stream: {err}"
                )),
            })?;
    if wb_stream.len() > crate::archive::MAX_PHYSICAL_BYTES {
        return Err(TerminalOutcome::ResourceCap {
            code: "legacy_workbook_resource_cap",
            message: "BIFF Workbook stream exceeds physical byte cap".to_owned(),
        });
    }
    let mut stream = Vec::with_capacity(wb_stream.len() as usize);
    (&mut wb_stream)
        .take(crate::archive::MAX_PHYSICAL_BYTES + 1)
        .read_to_end(&mut stream)
        .map_err(|err| TerminalOutcome::LegacyFailure {
            code: "legacy_workbook_parse_failed",
            message: sanitize_diagnostic_message(&format!("failed to read Workbook stream: {err}")),
        })?;
    if stream.len() as u64 > crate::archive::MAX_PHYSICAL_BYTES {
        return Err(TerminalOutcome::ResourceCap {
            code: "legacy_workbook_resource_cap",
            message: "BIFF Workbook stream expanded beyond physical byte cap".to_owned(),
        });
    }

    let Some((bof_type, bof_body, mut pos)) = biff_record_at(&stream, 0) else {
        return Err(TerminalOutcome::LegacyFailure {
            code: "legacy_workbook_parse_failed",
            message: "empty BIFF workbook stream".to_owned(),
        });
    };
    if !legacy_office::is_biff_bof(bof_type) || bof_body.len() < 4 {
        return Err(TerminalOutcome::LegacyFailure {
            code: "legacy_workbook_parse_failed",
            message: "BIFF workbook stream does not start with a valid BOF record".to_owned(),
        });
    }
    let biff8 = u16::from_le_bytes([bof_body[0], bof_body[1]]) == 0x0600;
    let mut globals_records = Vec::new();
    push_biff_record(&mut globals_records, bof_type, bof_body);

    let mut depth = 1usize;
    let mut declared_index = 0usize;
    let mut encoding = encoding_rs::WINDOWS_1252;
    let mut boundsheets: HashMap<usize, (Vec<u8>, u32)> = HashMap::new();
    let mut blank_sst_indices: HashSet<u32> = HashSet::new();
    let mut sst_count: Option<u32> = None;
    let mut sst_bytes = 0usize;

    while let Some((rec_type, body, next)) = biff_record_at(&stream, pos) {
        *work_records += 1;
        if *work_records > MAX_LEGACY_RECORDS {
            return Err(TerminalOutcome::ResourceCap {
                code: "legacy_workbook_record_cap",
                message: format!("legacy workbook exceeded {MAX_LEGACY_RECORDS} binary records"),
            });
        }
        pos = next;
        match rec_type {
            t if legacy_office::is_biff_bof(t) => depth += 1,
            BIFF_EOF => {
                if depth == 1 {
                    break;
                }
                depth -= 1;
            }
            _ if depth > 1 => {}
            BIFF_FILEPASS => {
                return Err(TerminalOutcome::ConfirmedEncrypted {
                    code: "confirmed_encrypted_workbook",
                    message:
                        "confirmed encryption (biff_filepass) prevents legacy workbook extraction"
                            .to_owned(),
                });
            }
            BIFF_BOUNDSHEET => {
                declared_index += 1;
                if body.len() >= 7 {
                    let offset = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
                    boundsheets.insert(declared_index, (body.to_vec(), offset));
                }
            }
            BIFF_CODEPAGE | BIFF_DATEMODE | BIFF_FORMAT | BIFF_XF => {
                if rec_type == BIFF_CODEPAGE && body.len() >= 2 {
                    encoding = biff_codepage_encoding(u16::from_le_bytes([body[0], body[1]]));
                }
                let next_len = globals_records.len().saturating_add(4 + body.len());
                if next_len > MAX_LEGACY_GLOBALS_BYTES {
                    return Err(TerminalOutcome::ResourceCap {
                        code: "legacy_workbook_globals_cap",
                        message: "BIFF workbook globals exceeded 16 MiB cap".to_owned(),
                    });
                }
                push_biff_record(&mut globals_records, rec_type, body);
            }
            BIFF_SST if biff8 => {
                let mut segs = vec![body];
                sst_bytes = sst_bytes.saturating_add(4 + body.len());
                while let Some((ct, cb, cnext)) = biff_record_at(&stream, pos) {
                    if ct != BIFF_CONTINUE {
                        break;
                    }
                    *work_records += 1;
                    if *work_records > MAX_LEGACY_RECORDS {
                        return Err(TerminalOutcome::ResourceCap {
                            code: "legacy_workbook_record_cap",
                            message: format!(
                                "legacy workbook exceeded {MAX_LEGACY_RECORDS} binary records"
                            ),
                        });
                    }
                    sst_bytes = sst_bytes.saturating_add(4 + cb.len());
                    if sst_bytes > MAX_LEGACY_SST_BYTES {
                        return Err(TerminalOutcome::ResourceCap {
                            code: "legacy_workbook_sst_cap",
                            message: "BIFF shared string table exceeded 16 MiB cap".to_owned(),
                        });
                    }
                    segs.push(cb);
                    pos = cnext;
                }
                if sst_bytes > MAX_LEGACY_SST_BYTES {
                    return Err(TerminalOutcome::ResourceCap {
                        code: "legacy_workbook_sst_cap",
                        message: "BIFF shared string table exceeded 16 MiB cap".to_owned(),
                    });
                }
                let next_len = globals_records.len().saturating_add(sst_bytes);
                if next_len > MAX_LEGACY_GLOBALS_BYTES {
                    return Err(TerminalOutcome::ResourceCap {
                        code: "legacy_workbook_globals_cap",
                        message: "BIFF workbook globals exceeded 16 MiB cap".to_owned(),
                    });
                }
                let (count, blanks) = scan_biff8_sst_blank_indices(&segs);
                sst_count = Some(count);
                blank_sst_indices = blanks;
                for (idx, seg) in segs.iter().enumerate() {
                    let rt = if idx == 0 { BIFF_SST } else { BIFF_CONTINUE };
                    push_biff_record(&mut globals_records, rt, seg);
                }
            }
            _ => {}
        }
    }

    Ok(XlsGlobalsContext {
        stream,
        globals_records,
        biff8,
        encoding,
        boundsheets,
        blank_sst_indices,
        sst_count,
    })
}

/// Checks whether a single Unicode scalar is blank/invisible for worksheet row emptiness.
///
/// Accepts a `char`. Returns `true` for whitespace, layout invisibles, or control characters.
/// Performs no I/O and cannot fail.
fn is_blank_cell_char(c: char) -> bool {
    c.is_whitespace()
        || matches!(c, '\u{00A0}' | '\u{00AD}' | '\u{200B}' | '\u{FEFF}')
        || c.is_control()
}

/// Maps a BIFF5/BIFF7 `CODEPAGE` number to its corresponding `encoding_rs` decoder.
///
/// Accepts a 16-bit Windows code page number. Returns a static encoding reference,
/// defaulting to Windows-1252 for unrecognized values. Performs no I/O and cannot fail.
fn biff_codepage_encoding(cp: u16) -> &'static encoding_rs::Encoding {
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

/// Checks whether a BIFF/XLSB error cell byte code maps to a recognized Excel error literal.
///
/// Accepts the raw error byte code. Returns `true` for the 7 standard BIFF/XLSB error codes
/// (`#NULL!`, `#DIV/0!`, `#VALUE!`, `#REF!`, `#NAME?`, `#NUM!`, `#N/A`). Performs no I/O.
fn is_known_biff_error_code(code: u8) -> bool {
    matches!(code, 0x00 | 0x07 | 0x0F | 0x17 | 0x1D | 0x24 | 0x2A)
}

/// Zero-allocation cursor across a BIFF record payload plus its immediately following `CONTINUE`
/// record slices.
struct BiffSegCursor<'a> {
    segs: &'a [&'a [u8]],
    seg: usize,
    off: usize,
}

impl<'a> BiffSegCursor<'a> {
    /// Creates a segment cursor starting at `(seg = 0, off = 0)`.
    ///
    /// Accepts a non-empty slice of BIFF record body slices. Performs no I/O and cannot fail.
    fn new(segs: &'a [&'a [u8]]) -> Self {
        Self {
            segs,
            seg: 0,
            off: 0,
        }
    }

    /// Returns bytes remaining in the active segment.
    ///
    /// Accepts `&self`. Returns remaining byte count in `self.segs[self.seg]`. Performs no I/O.
    fn in_seg(&self) -> usize {
        self.segs.get(self.seg).map_or(0, |s| s.len() - self.off)
    }

    /// Advances past any exhausted segments so fixed fields can begin on a segment boundary.
    ///
    /// Accepts `&mut self`. Performs no I/O and cannot fail.
    fn normalize(&mut self) {
        while self.seg < self.segs.len() && self.in_seg() == 0 {
            self.seg += 1;
            self.off = 0;
        }
    }

    /// Advances explicitly to the start of the next `CONTINUE` segment.
    ///
    /// Accepts `&mut self`. Returns `Some(())` when another segment exists, else `None`.
    fn next_seg(&mut self) -> Option<()> {
        if self.seg + 1 < self.segs.len() {
            self.seg += 1;
            self.off = 0;
            Some(())
        } else {
            None
        }
    }

    /// Reads `n` contiguous bytes from the active segment.
    ///
    /// Accepts `&mut self` and byte count `n`. Returns `Some(&[u8])` or `None` if truncated.
    fn bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        self.normalize();
        let seg = self.segs.get(self.seg)?;
        let out = seg.get(self.off..self.off.checked_add(n)?)?;
        self.off += n;
        Some(out)
    }

    /// Reads one unsigned byte from the active segment.
    ///
    /// Accepts `&mut self`. Returns `Some(u8)` or `None` if truncated.
    fn u8(&mut self) -> Option<u8> {
        self.bytes(1).map(|b| b[0])
    }

    /// Reads one little-endian `u16` from the active segment.
    ///
    /// Accepts `&mut self`. Returns `Some(u16)` or `None` if truncated.
    fn u16(&mut self) -> Option<u16> {
        self.bytes(2).map(|b| u16::from_le_bytes([b[0], b[1]]))
    }

    /// Reads one little-endian `u32` from the active segment.
    ///
    /// Accepts `&mut self`. Returns `Some(u32)` or `None` if truncated.
    fn u32(&mut self) -> Option<u32> {
        self.bytes(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Skips `n` non-character bytes across segment boundaries.
    ///
    /// Accepts `&mut self` and byte count `n`. Returns `Some(())` or `None` if truncated.
    fn skip(&mut self, mut n: usize) -> Option<()> {
        while n > 0 {
            self.normalize();
            let step = self.in_seg().min(n);
            if step == 0 {
                return None;
            }
            self.off += step;
            n -= step;
        }
        Some(())
    }
}

/// Checks whether a BIFF `STRING`, `LABEL`, or `RSTRING` record chain decodes to an empty,
/// truncated, or whitespace-only string matching `anydoc`'s BIFF string reader.
///
/// Accepts the record segment slices `[body, continue_1, ...]`, leading cell header byte count
/// `skip` (`0` for `BIFF_STRING`, `6` for `BIFF_LABEL`/`BIFF_RSTRING`), `biff8` flag, and BIFF5
/// code page `encoding`. Returns `true` when the string is empty, malformed/truncated, or contains
/// only blank/whitespace/control scalars, and `false` when at least one visible character exists.
/// Performs no I/O and cannot fail.
fn is_biff_string_blank(
    segs: &[&[u8]],
    skip: usize,
    biff8: bool,
    encoding: &'static encoding_rs::Encoding,
) -> bool {
    let Some(first) = segs.first().and_then(|s| s.get(skip..)) else {
        return true;
    };
    let mut parts: Vec<&[u8]> = Vec::with_capacity(segs.len());
    parts.push(first);
    parts.extend_from_slice(&segs[1..]);
    let mut cur = BiffSegCursor::new(&parts);

    let Some(cch) = cur.u16().map(usize::from) else {
        return true;
    };
    if cch == 0 {
        return true;
    }

    if biff8 {
        let Some(flags) = cur.u8() else {
            return true;
        };
        let mut wide = flags & 0x01 != 0;
        let mut remaining = cch;
        let mut has_non_blank = false;
        while remaining > 0 {
            if cur.in_seg() == 0 {
                if cur.next_seg().is_none() {
                    return true;
                }
                let Some(next_flags) = cur.u8() else {
                    return true;
                };
                wide = next_flags & 0x01 != 0;
            }
            let unit = if wide { 2 } else { 1 };
            let take = (cur.in_seg() / unit).min(remaining);
            if take == 0 {
                return true;
            }
            let Some(raw) = cur.bytes(take * unit) else {
                return true;
            };
            if !has_non_blank {
                if wide {
                    for &pair in raw.as_chunks::<2>().0 {
                        let code = u16::from_le_bytes(pair);
                        let ch =
                            char::from_u32(u32::from(code)).unwrap_or(char::REPLACEMENT_CHARACTER);
                        if !is_blank_cell_char(ch) {
                            has_non_blank = true;
                            break;
                        }
                    }
                } else if raw.iter().any(|&b| !is_blank_cell_char(char::from(b))) {
                    has_non_blank = true;
                }
            }
            remaining -= take;
        }
        !has_non_blank
    } else {
        let mut raw_bytes = Vec::with_capacity(cch);
        let mut remaining = cch;
        while remaining > 0 {
            cur.normalize();
            let take = cur.in_seg().min(remaining);
            if take == 0 {
                return true;
            }
            let Some(chunk) = cur.bytes(take) else {
                return true;
            };
            raw_bytes.extend_from_slice(chunk);
            remaining -= take;
        }
        let (decoded, _) = encoding.decode_without_bom_handling(&raw_bytes);
        decoded.chars().all(is_blank_cell_char)
    }
}

/// Extracts OfficeArt `CLIENT_ANCHOR` `(row, col)` cell anchors from a BIFF8 `MSODRAWING`
/// (+ `CONTINUE`) record chain without allocating for single-segment records.
///
/// Accepts the segment slices `[msodrawing_body, continue_1, ...]` and a mutable destination
/// vector of `(row, col)` anchors. Bounds multi-segment concatenation to [`MAX_LEGACY_VML_PART_BYTES`].
/// Performs no I/O and cannot fail.
fn collect_biff_drawing_anchors(segs: &[&[u8]], anchors: &mut Vec<(u32, u32)>) {
    const CLIENT_ANCHOR: u16 = 0xF010;
    let total_len: usize = segs.iter().map(|s| s.len()).sum();
    if total_len > MAX_LEGACY_VML_PART_BYTES {
        return;
    }
    let owned: Vec<u8>;
    let data: &[u8] = if segs.len() == 1 {
        segs[0]
    } else {
        owned = segs.concat();
        &owned
    };
    let mut off = 0usize;
    while let Some(hdr) = data.get(off..off.saturating_add(8)) {
        let ver_inst = u16::from_le_bytes([hdr[0], hdr[1]]);
        let rec_type = u16::from_le_bytes([hdr[2], hdr[3]]);
        let rec_len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        if ver_inst & 0x000F == 0x000F {
            off = match off.checked_add(8) {
                Some(next) if next <= data.len() => next,
                _ => break,
            };
            continue;
        }
        let body_start = off + 8;
        let Some(body_end) = body_start.checked_add(rec_len) else {
            break;
        };
        let Some(body) = data.get(body_start..body_end) else {
            break;
        };
        if rec_type == CLIENT_ANCHOR && body.len() >= 8 {
            let col = u32::from(u16::from_le_bytes([body[2], body[3]]));
            let row = u32::from(u16::from_le_bytes([body[6], body[7]]));
            anchors.push((row, col));
        }
        off = body_end;
    }
}

/// Scans a BIFF8 `SST` (+ `CONTINUE`) record chain without allocating owned strings, returning
/// `(parsed_entry_count, blank_entry_indices)` so blank `LABELSST` rows are never counted as
/// non-empty preview rows.
///
/// Accepts the segment slices `[sst_body, continue_1, ...]`. Performs no I/O and cannot fail.
fn scan_biff8_sst_blank_indices(segs: &[&[u8]]) -> (u32, HashSet<u32>) {
    let mut cur = BiffSegCursor::new(segs);
    let Some(_total) = cur.u32() else {
        return (0, HashSet::new());
    };
    let Some(unique) = cur.u32() else {
        return (0, HashSet::new());
    };
    let mut blanks = HashSet::new();
    let mut count = 0u32;
    while count < unique {
        let Some(cch) = cur.u16().map(usize::from) else {
            break;
        };
        let Some(flags) = cur.u8() else {
            break;
        };
        let mut wide = flags & 0x01 != 0;
        let runs = if flags & 0x08 != 0 {
            let Some(v) = cur.u16() else {
                break;
            };
            usize::from(v)
        } else {
            0
        };
        let ext = if flags & 0x04 != 0 {
            let Some(v) = cur.u32() else {
                break;
            };
            v as usize
        } else {
            0
        };

        let mut remaining = cch;
        let mut has_non_blank = false;
        let mut ok = true;
        while remaining > 0 {
            if cur.in_seg() == 0 {
                if cur.next_seg().is_none() {
                    ok = false;
                    break;
                }
                let Some(next_flags) = cur.u8() else {
                    ok = false;
                    break;
                };
                wide = next_flags & 0x01 != 0;
            }
            let unit = if wide { 2 } else { 1 };
            let take = (cur.in_seg() / unit).min(remaining);
            if take == 0 {
                ok = false;
                break;
            }
            let Some(raw) = cur.bytes(take * unit) else {
                ok = false;
                break;
            };
            if !has_non_blank {
                if wide {
                    for &pair in raw.as_chunks::<2>().0 {
                        let code = u16::from_le_bytes(pair);
                        let ch =
                            char::from_u32(u32::from(code)).unwrap_or(char::REPLACEMENT_CHARACTER);
                        if !is_blank_cell_char(ch) {
                            has_non_blank = true;
                            break;
                        }
                    }
                } else if raw.iter().any(|&b| !is_blank_cell_char(char::from(b))) {
                    has_non_blank = true;
                }
            }
            remaining -= take;
        }
        if !ok {
            break;
        }
        let _ = cur
            .skip(runs.saturating_mul(4))
            .and_then(|()| cur.skip(ext));
        if !has_non_blank {
            blanks.insert(count);
        }
        count += 1;
    }
    (count, blanks)
}

/// Pending BIFF `FORMULA` record awaiting its trailing `STRING` record so whitespace-only cached
/// formula strings are discarded before charging [`STOP_NON_EMPTY_ROWS`].
struct PendingXlsFormula<'a> {
    row: u32,
    col: u32,
    eff_row: u32,
    eff_col: u32,
    is_relocated: bool,
    body: &'a [u8],
}

/// Slices one BIFF worksheet substream at `offset` to at most [`STOP_NON_EMPTY_ROWS`] distinct
/// visible non-empty rows while charging cumulative record and cell work budgets.
///
/// Accepts the full BIFF workbook stream, substream byte offset, `biff8` flag, BIFF5 code page
/// `encoding`, pre-scanned blank SST indices, SST count, and shared workbook
/// `work_records`/`work_cells` counters. Runs a bounded pre-scan (charging `work_records` up to
/// [`MAX_LEGACY_RECORDS`]) to collect all hidden `ROW` records, `COLINFO` hidden column ranges,
/// `MERGEDCELLS` regions, and `MSODRAWING` checkbox anchors BEFORE counting visible non-empty
/// rows; maps hidden merge origins onto their first surviving visible cells identically to
/// `anydoc::build_table`; defers `FORMULA` string cells until their `STRING` record is verified
/// non-blank; skips blank `LABEL`/`RSTRING`/`LABELSST` cells before charging preview row quotas;
/// always charges every cell record against `work_cells` up to [`MAX_LEGACY_WORK_CELLS`]; emits
/// hidden `ROW` records for retained merge origins and drawing anchors plus Pass-1-collected
/// retained `MERGEDCELLS` records before `EOF`. Returns [`IsolatedSliceOutcome`] or
/// [`TerminalOutcome::ResourceCap`].
#[allow(clippy::too_many_arguments)]
fn slice_xls_worksheet_substream(
    stream: &[u8],
    offset: usize,
    biff8: bool,
    encoding: &'static encoding_rs::Encoding,
    blank_sst_indices: &HashSet<u32>,
    sst_count: Option<u32>,
    work_records: &mut usize,
    work_cells: &mut usize,
) -> Result<IsolatedSliceOutcome, TerminalOutcome> {
    let Some((bof_type, bof_body, start_pos)) = biff_record_at(stream, offset) else {
        return Ok(IsolatedSliceOutcome::Unreadable);
    };
    if !legacy_office::is_biff_bof(bof_type)
        || bof_body.len() < 4
        || u16::from_le_bytes([bof_body[2], bof_body[3]]) != BIFF_WORKSHEET_SUBSTREAM
    {
        return Ok(IsolatedSliceOutcome::Unreadable);
    }

    // Pass 1 (bounded pre-scan): collect all ROW hidden indices/bodies, COLINFO hidden ranges,
    // MERGEDCELLS regions, and MSODRAWING anchors BEFORE charging the 7-row visible preview quota.
    let mut hidden_rows: HashSet<u32> = HashSet::new();
    let mut hidden_row_bodies: HashMap<u32, &[u8]> = HashMap::new();
    let mut hidden_cols = HiddenColRanges::default();
    let mut colinfo_bodies: Vec<&[u8]> = Vec::new();
    let mut all_merges: Vec<[u32; 4]> = Vec::new();
    let mut xls_drawing_anchors: Vec<(u32, u32)> = Vec::new();
    let mut scan_pos = start_pos;
    let mut scan_depth = 1usize;
    while let Some((rec_type, body, next)) = biff_record_at(stream, scan_pos) {
        *work_records += 1;
        if *work_records > MAX_LEGACY_RECORDS {
            return Err(TerminalOutcome::ResourceCap {
                code: "legacy_workbook_record_cap",
                message: format!("legacy workbook exceeded {MAX_LEGACY_RECORDS} binary records"),
            });
        }
        scan_pos = next;
        match rec_type {
            t if legacy_office::is_biff_bof(t) => scan_depth += 1,
            BIFF_EOF => {
                if scan_depth == 1 {
                    break;
                }
                scan_depth -= 1;
            }
            _ if scan_depth > 1 => {}
            BIFF_ROW if body.get(12).is_some_and(|flags| flags & 0x20 != 0) && body.len() >= 2 => {
                let rw = u32::from(u16::from_le_bytes([body[0], body[1]]));
                hidden_rows.insert(rw);
                hidden_row_bodies.entry(rw).or_insert(body);
            }
            BIFF_COLINFO => {
                colinfo_bodies.push(body);
                if body.len() >= 10 {
                    let first = u16::from_le_bytes([body[0], body[1]]);
                    let last = u16::from_le_bytes([body[2], body[3]]);
                    let flags = u16::from_le_bytes([body[8], body[9]]);
                    if flags & 0x01 != 0 && first <= last {
                        hidden_cols.push(u32::from(first), u32::from(last), BIFF_MAX_COLS - 1);
                    }
                }
            }
            BIFF_MERGEDCELLS if body.len() >= 2 => {
                let count = usize::from(u16::from_le_bytes([body[0], body[1]]))
                    .min(body.len().saturating_sub(2) / 8);
                for i in 0..count {
                    let at = 2 + i * 8;
                    let r1 = u16::from_le_bytes([body[at], body[at + 1]]);
                    let r2 = u16::from_le_bytes([body[at + 2], body[at + 3]]);
                    let c1 = u16::from_le_bytes([body[at + 4], body[at + 5]]);
                    let c2 = u16::from_le_bytes([body[at + 6], body[at + 7]]);
                    let (lo_r, hi_r) = (u32::from(r1.min(r2)), u32::from(r1.max(r2)));
                    let (lo_c, hi_c) = (u32::from(c1.min(c2)), u32::from(c1.max(c2)));
                    if lo_c >= BIFF_MAX_COLS || (lo_r == hi_r && lo_c == hi_c) {
                        continue;
                    }
                    all_merges.push([lo_r, hi_r, lo_c, hi_c.min(BIFF_MAX_COLS - 1)]);
                }
            }
            BIFF_MSODRAWING if biff8 => {
                let mut segs = vec![body];
                while let Some((ct, cb, cnext)) = biff_record_at(stream, scan_pos) {
                    if ct != BIFF_CONTINUE {
                        break;
                    }
                    *work_records += 1;
                    if *work_records > MAX_LEGACY_RECORDS {
                        return Err(TerminalOutcome::ResourceCap {
                            code: "legacy_workbook_record_cap",
                            message: format!(
                                "legacy workbook exceeded {MAX_LEGACY_RECORDS} binary records"
                            ),
                        });
                    }
                    segs.push(cb);
                    scan_pos = cnext;
                }
                collect_biff_drawing_anchors(&segs, &mut xls_drawing_anchors);
            }
            _ => {}
        }
    }
    hidden_cols.finalize();

    let mut hidden_rows_sorted: Vec<u32> = hidden_rows.iter().copied().collect();
    hidden_rows_sorted.sort_unstable();

    let mut merge_origin_to_visible: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
    let mut active_merges: Vec<([u32; 4], (u32, u32))> = Vec::new();
    for [r1, r2, c1, c2] in all_merges {
        if let (Some(vr), Some(vc)) = (
            first_visible_sorted(&hidden_rows_sorted, r1, r2),
            hidden_cols.first_visible_in(c1, c2),
        ) {
            if (vr, vc) != (r1, c1) {
                merge_origin_to_visible.entry((r1, c1)).or_insert((vr, vc));
            }
            active_merges.push(([r1, r2, c1, c2], (vr, vc)));
        }
    }

    let mut out = Vec::new();
    push_biff_record(&mut out, bof_type, bof_body);
    for colinfo in colinfo_bodies {
        push_biff_record(&mut out, BIFF_COLINFO, colinfo);
    }

    // Pass 2 (slicing pass): every substream record was already charged to `work_records`
    // in Pass 1; every cell record is charged against `work_cells` before visibility checks.
    let mut pos = start_pos;
    let mut depth = 1usize;
    let mut kept_rows: BTreeSet<u32> = BTreeSet::new();
    let mut min_kept_col: Option<u32> = None;
    let mut max_kept_col: u32 = 0;
    let mut emitted_hidden_rows: HashSet<u32> = HashSet::new();
    let mut emitted_merge_origins: HashSet<(u32, u32)> = HashSet::new();
    let mut truncated_rows = false;
    let mut pending_formula: Option<PendingXlsFormula<'_>> = None;
    let mut saw_drawing_obj = false;

    while let Some((rec_type, body, next)) = biff_record_at(stream, pos) {
        pos = next;

        match rec_type {
            t if legacy_office::is_biff_bof(t) => {
                depth += 1;
                continue;
            }
            BIFF_EOF => {
                if depth == 1 {
                    break;
                }
                depth -= 1;
                continue;
            }
            _ if depth > 1 => continue,
            _ => {}
        }

        match rec_type {
            BIFF_ROW if body.get(12).is_some_and(|flags| flags & 0x20 != 0) && body.len() >= 2 => {
                pending_formula = None;
                let rw = u32::from(u16::from_le_bytes([body[0], body[1]]));
                if emitted_hidden_rows.insert(rw) {
                    push_biff_record(&mut out, rec_type, body);
                }
            }
            BIFF_COLINFO | BIFF_MERGEDCELLS => {}
            BIFF_LABELSST => {
                *work_cells += 1;
                if *work_cells > MAX_LEGACY_WORK_CELLS {
                    return Err(TerminalOutcome::ResourceCap {
                        code: "legacy_workbook_cell_cap",
                        message: format!(
                            "legacy workbook exceeded {MAX_LEGACY_WORK_CELLS} cell work cap"
                        ),
                    });
                }
                pending_formula = None;
                if body.len() >= 10 {
                    let row = u32::from(u16::from_le_bytes([body[0], body[1]]));
                    let col = u32::from(u16::from_le_bytes([body[2], body[3]]));
                    let isst = u32::from_le_bytes([body[6], body[7], body[8], body[9]]);
                    let is_blank =
                        sst_count.is_none_or(|c| isst >= c) || blank_sst_indices.contains(&isst);
                    if col < BIFF_MAX_COLS
                        && !is_blank
                        && let Some((eff_row, eff_col, is_relocated)) = effective_cell_pos(
                            row,
                            col,
                            &hidden_rows,
                            &hidden_cols,
                            &merge_origin_to_visible,
                        )
                    {
                        if !kept_rows.contains(&eff_row) {
                            if kept_rows.len() >= STOP_NON_EMPTY_ROWS {
                                truncated_rows = true;
                                break;
                            }
                            kept_rows.insert(eff_row);
                        }
                        min_kept_col = Some(min_kept_col.map_or(eff_col, |m| m.min(eff_col)));
                        max_kept_col = max_kept_col.max(eff_col);
                        if is_relocated {
                            emitted_merge_origins.insert((row, col));
                            if hidden_rows.contains(&row)
                                && emitted_hidden_rows.insert(row)
                                && let Some(row_body) = hidden_row_bodies.get(&row)
                            {
                                push_biff_record(&mut out, BIFF_ROW, row_body);
                            }
                        }
                        push_biff_record(&mut out, rec_type, body);
                    }
                }
            }
            BIFF_LABEL | BIFF_RSTRING => {
                *work_cells += 1;
                if *work_cells > MAX_LEGACY_WORK_CELLS {
                    return Err(TerminalOutcome::ResourceCap {
                        code: "legacy_workbook_cell_cap",
                        message: format!(
                            "legacy workbook exceeded {MAX_LEGACY_WORK_CELLS} cell work cap"
                        ),
                    });
                }
                pending_formula = None;
                let mut conts: Vec<&[u8]> = Vec::new();
                while let Some((ct, cb, cnext)) = biff_record_at(stream, pos) {
                    if ct != BIFF_CONTINUE {
                        break;
                    }
                    conts.push(cb);
                    pos = cnext;
                }
                if body.len() >= 6 {
                    let row = u32::from(u16::from_le_bytes([body[0], body[1]]));
                    let col = u32::from(u16::from_le_bytes([body[2], body[3]]));
                    if col < BIFF_MAX_COLS
                        && let Some((eff_row, eff_col, is_relocated)) = effective_cell_pos(
                            row,
                            col,
                            &hidden_rows,
                            &hidden_cols,
                            &merge_origin_to_visible,
                        )
                    {
                        let mut segs = Vec::with_capacity(1 + conts.len());
                        segs.push(body);
                        segs.extend_from_slice(&conts);
                        if !is_biff_string_blank(&segs, 6, biff8, encoding) {
                            if !kept_rows.contains(&eff_row) {
                                if kept_rows.len() >= STOP_NON_EMPTY_ROWS {
                                    truncated_rows = true;
                                    break;
                                }
                                kept_rows.insert(eff_row);
                            }
                            min_kept_col = Some(min_kept_col.map_or(eff_col, |m| m.min(eff_col)));
                            max_kept_col = max_kept_col.max(eff_col);
                            if is_relocated {
                                emitted_merge_origins.insert((row, col));
                                if hidden_rows.contains(&row)
                                    && emitted_hidden_rows.insert(row)
                                    && let Some(row_body) = hidden_row_bodies.get(&row)
                                {
                                    push_biff_record(&mut out, BIFF_ROW, row_body);
                                }
                            }
                            push_biff_record(&mut out, rec_type, body);
                            for cb in conts {
                                push_biff_record(&mut out, BIFF_CONTINUE, cb);
                            }
                        }
                    }
                }
            }
            BIFF_NUMBER | BIFF_RK | BIFF_BOOLERR => {
                *work_cells += 1;
                if *work_cells > MAX_LEGACY_WORK_CELLS {
                    return Err(TerminalOutcome::ResourceCap {
                        code: "legacy_workbook_cell_cap",
                        message: format!(
                            "legacy workbook exceeded {MAX_LEGACY_WORK_CELLS} cell work cap"
                        ),
                    });
                }
                pending_formula = None;
                let valid_cell = if rec_type == BIFF_BOOLERR {
                    body.len() >= 8
                        && (body[7] == 0 || (body[7] == 1 && is_known_biff_error_code(body[6])))
                } else {
                    body.len() >= 6
                };
                if valid_cell {
                    let row = u32::from(u16::from_le_bytes([body[0], body[1]]));
                    let col = u32::from(u16::from_le_bytes([body[2], body[3]]));
                    if col < BIFF_MAX_COLS
                        && let Some((eff_row, eff_col, is_relocated)) = effective_cell_pos(
                            row,
                            col,
                            &hidden_rows,
                            &hidden_cols,
                            &merge_origin_to_visible,
                        )
                    {
                        if !kept_rows.contains(&eff_row) {
                            if kept_rows.len() >= STOP_NON_EMPTY_ROWS {
                                truncated_rows = true;
                                break;
                            }
                            kept_rows.insert(eff_row);
                        }
                        min_kept_col = Some(min_kept_col.map_or(eff_col, |m| m.min(eff_col)));
                        max_kept_col = max_kept_col.max(eff_col);
                        if is_relocated {
                            emitted_merge_origins.insert((row, col));
                            if hidden_rows.contains(&row)
                                && emitted_hidden_rows.insert(row)
                                && let Some(row_body) = hidden_row_bodies.get(&row)
                            {
                                push_biff_record(&mut out, BIFF_ROW, row_body);
                            }
                        }
                        push_biff_record(&mut out, rec_type, body);
                    }
                }
            }
            BIFF_MULRK => {
                let entry_count = body.len().saturating_sub(6) / 6;
                *work_cells = work_cells.saturating_add(entry_count.max(1));
                if *work_cells > MAX_LEGACY_WORK_CELLS {
                    return Err(TerminalOutcome::ResourceCap {
                        code: "legacy_workbook_cell_cap",
                        message: format!(
                            "legacy workbook exceeded {MAX_LEGACY_WORK_CELLS} cell work cap"
                        ),
                    });
                }
                pending_formula = None;
                if body.len() >= 6 {
                    let row_u16 = u16::from_le_bytes([body[0], body[1]]);
                    let row = u32::from(row_u16);
                    let col_first = u32::from(u16::from_le_bytes([body[2], body[3]]));
                    if col_first < BIFF_MAX_COLS {
                        let mut hit_row_cap = false;
                        for i in 0..entry_count {
                            let col = col_first + i as u32;
                            if col >= BIFF_MAX_COLS {
                                break;
                            }
                            let Some(pair) = body.get(4 + i * 6..10 + i * 6) else {
                                break;
                            };
                            let Some((eff_row, eff_col, is_relocated)) = effective_cell_pos(
                                row,
                                col,
                                &hidden_rows,
                                &hidden_cols,
                                &merge_origin_to_visible,
                            ) else {
                                continue;
                            };
                            if !kept_rows.contains(&eff_row) {
                                if kept_rows.len() >= STOP_NON_EMPTY_ROWS {
                                    truncated_rows = true;
                                    hit_row_cap = true;
                                    break;
                                }
                                kept_rows.insert(eff_row);
                            }
                            min_kept_col = Some(min_kept_col.map_or(eff_col, |m| m.min(eff_col)));
                            max_kept_col = max_kept_col.max(eff_col);
                            if is_relocated {
                                emitted_merge_origins.insert((row, col));
                                if hidden_rows.contains(&row)
                                    && emitted_hidden_rows.insert(row)
                                    && let Some(row_body) = hidden_row_bodies.get(&row)
                                {
                                    push_biff_record(&mut out, BIFF_ROW, row_body);
                                }
                            }
                            let mut rk_body = [0u8; 10];
                            rk_body[0..2].copy_from_slice(&row_u16.to_le_bytes());
                            rk_body[2..4].copy_from_slice(&(col as u16).to_le_bytes());
                            rk_body[4..10].copy_from_slice(pair);
                            push_biff_record(&mut out, BIFF_RK, &rk_body);
                        }
                        if hit_row_cap {
                            break;
                        }
                    }
                }
            }
            BIFF_FORMULA => {
                *work_cells += 1;
                if *work_cells > MAX_LEGACY_WORK_CELLS {
                    return Err(TerminalOutcome::ResourceCap {
                        code: "legacy_workbook_cell_cap",
                        message: format!(
                            "legacy workbook exceeded {MAX_LEGACY_WORK_CELLS} cell work cap"
                        ),
                    });
                }
                pending_formula = None;
                if body.len() >= 14 {
                    let row = u32::from(u16::from_le_bytes([body[0], body[1]]));
                    let col = u32::from(u16::from_le_bytes([body[2], body[3]]));
                    if col < BIFF_MAX_COLS
                        && let Some((eff_row, eff_col, is_relocated)) = effective_cell_pos(
                            row,
                            col,
                            &hidden_rows,
                            &hidden_cols,
                            &merge_origin_to_visible,
                        )
                    {
                        let is_special = body[12] == 0xFF && body[13] == 0xFF;
                        if is_special {
                            match body[6] {
                                0x00 => {
                                    // Cached string value lives in the following BIFF_STRING record;
                                    // defer charging `kept_rows` until verified non-whitespace.
                                    pending_formula = Some(PendingXlsFormula {
                                        row,
                                        col,
                                        eff_row,
                                        eff_col,
                                        is_relocated,
                                        body,
                                    });
                                }
                                0x01 => {
                                    if !kept_rows.contains(&eff_row) {
                                        if kept_rows.len() >= STOP_NON_EMPTY_ROWS {
                                            truncated_rows = true;
                                            break;
                                        }
                                        kept_rows.insert(eff_row);
                                    }
                                    min_kept_col =
                                        Some(min_kept_col.map_or(eff_col, |m| m.min(eff_col)));
                                    max_kept_col = max_kept_col.max(eff_col);
                                    if is_relocated {
                                        emitted_merge_origins.insert((row, col));
                                        if hidden_rows.contains(&row)
                                            && emitted_hidden_rows.insert(row)
                                            && let Some(row_body) = hidden_row_bodies.get(&row)
                                        {
                                            push_biff_record(&mut out, BIFF_ROW, row_body);
                                        }
                                    }
                                    push_biff_record(&mut out, rec_type, body);
                                }
                                0x02 if is_known_biff_error_code(body[8]) => {
                                    if !kept_rows.contains(&eff_row) {
                                        if kept_rows.len() >= STOP_NON_EMPTY_ROWS {
                                            truncated_rows = true;
                                            break;
                                        }
                                        kept_rows.insert(eff_row);
                                    }
                                    min_kept_col =
                                        Some(min_kept_col.map_or(eff_col, |m| m.min(eff_col)));
                                    max_kept_col = max_kept_col.max(eff_col);
                                    if is_relocated {
                                        emitted_merge_origins.insert((row, col));
                                        if hidden_rows.contains(&row)
                                            && emitted_hidden_rows.insert(row)
                                            && let Some(row_body) = hidden_row_bodies.get(&row)
                                        {
                                            push_biff_record(&mut out, BIFF_ROW, row_body);
                                        }
                                    }
                                    push_biff_record(&mut out, rec_type, body);
                                }
                                _ => {}
                            }
                        } else {
                            if !kept_rows.contains(&eff_row) {
                                if kept_rows.len() >= STOP_NON_EMPTY_ROWS {
                                    truncated_rows = true;
                                    break;
                                }
                                kept_rows.insert(eff_row);
                            }
                            min_kept_col = Some(min_kept_col.map_or(eff_col, |m| m.min(eff_col)));
                            max_kept_col = max_kept_col.max(eff_col);
                            if is_relocated {
                                emitted_merge_origins.insert((row, col));
                                if hidden_rows.contains(&row)
                                    && emitted_hidden_rows.insert(row)
                                    && let Some(row_body) = hidden_row_bodies.get(&row)
                                {
                                    push_biff_record(&mut out, BIFF_ROW, row_body);
                                }
                            }
                            push_biff_record(&mut out, rec_type, body);
                        }
                    }
                }
            }
            BIFF_STRING => {
                let pending = pending_formula.take();
                let mut conts: Vec<&[u8]> = Vec::new();
                while let Some((ct, cb, cnext)) = biff_record_at(stream, pos) {
                    if ct != BIFF_CONTINUE {
                        break;
                    }
                    conts.push(cb);
                    pos = cnext;
                }
                if let Some(pf) = pending {
                    let mut segs = Vec::with_capacity(1 + conts.len());
                    segs.push(body);
                    segs.extend_from_slice(&conts);
                    if !is_biff_string_blank(&segs, 0, biff8, encoding) {
                        if !kept_rows.contains(&pf.eff_row) {
                            if kept_rows.len() >= STOP_NON_EMPTY_ROWS {
                                truncated_rows = true;
                                break;
                            }
                            kept_rows.insert(pf.eff_row);
                        }
                        min_kept_col = Some(min_kept_col.map_or(pf.eff_col, |m| m.min(pf.eff_col)));
                        max_kept_col = max_kept_col.max(pf.eff_col);
                        if pf.is_relocated {
                            emitted_merge_origins.insert((pf.row, pf.col));
                            if hidden_rows.contains(&pf.row)
                                && emitted_hidden_rows.insert(pf.row)
                                && let Some(row_body) = hidden_row_bodies.get(&pf.row)
                            {
                                push_biff_record(&mut out, BIFF_ROW, row_body);
                            }
                        }
                        push_biff_record(&mut out, BIFF_FORMULA, pf.body);
                        push_biff_record(&mut out, rec_type, body);
                        for cb in conts {
                            push_biff_record(&mut out, BIFF_CONTINUE, cb);
                        }
                    }
                }
            }
            BIFF_MSODRAWING if biff8 => {
                pending_formula = None;
                push_biff_record(&mut out, rec_type, body);
                while let Some((ct, cb, cnext)) = biff_record_at(stream, pos) {
                    if ct != BIFF_CONTINUE {
                        break;
                    }
                    push_biff_record(&mut out, BIFF_CONTINUE, cb);
                    pos = cnext;
                }
            }
            BIFF_OBJ if biff8 => {
                pending_formula = None;
                saw_drawing_obj = true;
                push_biff_record(&mut out, rec_type, body);
            }
            BIFF_TXO => {
                pending_formula = None;
                push_biff_record(&mut out, rec_type, body);
                while let Some((ct, cb, cnext)) = biff_record_at(stream, pos) {
                    if ct != BIFF_CONTINUE {
                        break;
                    }
                    push_biff_record(&mut out, BIFF_CONTINUE, cb);
                    pos = cnext;
                }
            }
            _ => {}
        }
    }

    // Ensure every hidden drawing-anchor row retains its hidden ROW record even when placed after
    // drawings or past the 7-row cutoff, and register any drawing anchored on a hidden merge origin.
    for &(anchor_row, anchor_col) in &xls_drawing_anchors {
        if hidden_rows.contains(&anchor_row)
            && emitted_hidden_rows.insert(anchor_row)
            && let Some(row_body) = hidden_row_bodies.get(&anchor_row)
        {
            push_biff_record(&mut out, BIFF_ROW, row_body);
        }
        if merge_origin_to_visible.contains_key(&(anchor_row, anchor_col)) {
            emitted_merge_origins.insert((anchor_row, anchor_col));
        }
    }

    let has_visible_drawing = saw_drawing_obj
        && (xls_drawing_anchors.is_empty()
            || xls_drawing_anchors.iter().any(|&(r, c)| {
                c < BIFF_MAX_COLS
                    && ((!hidden_rows.contains(&r) && !hidden_cols.is_hidden(c))
                        || merge_origin_to_visible.contains_key(&(r, c)))
            }));
    if kept_rows.is_empty() && !has_visible_drawing {
        return Ok(IsolatedSliceOutcome::Empty);
    }

    let mut pop_min_r: Option<u32> = kept_rows.first().copied();
    let mut pop_max_r: Option<u32> = kept_rows.last().copied();
    let mut pop_min_c: Option<u32> = min_kept_col;
    let mut pop_max_c: Option<u32> = min_kept_col.map(|_| max_kept_col);
    for &(r, c) in &xls_drawing_anchors {
        if c < BIFF_MAX_COLS
            && let Some((eff_r, eff_c, _)) =
                effective_cell_pos(r, c, &hidden_rows, &hidden_cols, &merge_origin_to_visible)
        {
            pop_min_r = Some(pop_min_r.map_or(eff_r, |m| m.min(eff_r)));
            pop_max_r = Some(pop_max_r.map_or(eff_r, |m| m.max(eff_r)));
            pop_min_c = Some(pop_min_c.map_or(eff_c, |m| m.min(eff_c)));
            pop_max_c = Some(pop_max_c.map_or(eff_c, |m| m.max(eff_c)));
        }
    }

    emit_biff_mergedcells(
        &mut out,
        &active_merges,
        &emitted_merge_origins,
        &hidden_rows_sorted,
        kept_rows.len(),
        (pop_min_r, pop_max_r),
        (pop_min_c, pop_max_c),
        &mut truncated_rows,
    );
    push_biff_record(&mut out, BIFF_EOF, &[]);
    Ok(IsolatedSliceOutcome::Ready {
        sheet_bytes: out,
        isolated_sst: None,
        truncated_rows,
        truncated_cols: false,
        observed_col_span: 0,
    })
}

/// Emits Pass-1-collected retained BIFF `MERGEDCELLS` regions into `out` in bounded BIFF8 chunks,
/// preserving exact hidden origin coordinates `(r1, c1)` for relocated merge cells and vertical
/// merge tails up to [`STOP_NON_EMPTY_ROWS`] visible rows while clipping giant vertical merges
/// safely and recording `truncated_rows`.
///
/// Accepts the destination BIFF buffer, Pass-1 `active_merges` `([r1, r2, c1, c2], (vr, vc))`,
/// the set of relocated hidden merge origins emitted in Pass 2, sorted hidden row indices,
/// retained non-empty row count, populated visible row/column bounds, and mutable
/// `truncated_rows`. Performs no I/O and cannot fail.
#[allow(clippy::too_many_arguments)]
fn emit_biff_mergedcells(
    out: &mut Vec<u8>,
    active_merges: &[([u32; 4], (u32, u32))],
    emitted_merge_origins: &HashSet<(u32, u32)>,
    hidden_rows_sorted: &[u32],
    kept_row_count: usize,
    pop_rows: (Option<u32>, Option<u32>),
    pop_cols: (Option<u32>, Option<u32>),
    truncated_rows: &mut bool,
) {
    const MAX_MERGES_PER_RECORD: usize = 1_024;
    let biff_max_row = u32::from(u16::MAX);
    let (pop_min_r, pop_max_r) = pop_rows;
    let (pop_min_c, pop_max_c) = pop_cols;
    let is_touching = |r1: u32, r2: u32, c1: u32, c2: u32| -> bool {
        emitted_merge_origins.contains(&(r1, c1))
            || matches!(
                (pop_min_r, pop_max_r, pop_min_c, pop_max_c),
                (Some(min_r), Some(max_r), Some(min_c), Some(max_c))
                    if r1 <= max_r && r2 >= min_r && c1 <= max_c && c2 >= min_c
            )
    };

    let mut min_vis_row = pop_min_r;
    for &([r1, r2, c1, c2], (vr, _vc)) in active_merges {
        if !is_touching(r1, r2, c1, c2) {
            continue;
        }
        if let Some(max_r) = pop_max_r {
            if vr < min_vis_row.unwrap_or(vr)
                && visible_row_span(hidden_rows_sorted, vr, max_r) <= STOP_NON_EMPTY_ROWS as u32
            {
                min_vis_row = Some(vr);
            }
        } else {
            min_vis_row = Some(min_vis_row.map_or(vr, |m| m.min(vr)));
        }
    }

    let max_allowed_row = min_vis_row.map(|min_r| {
        let from_min =
            nth_visible_row_from(min_r, STOP_NON_EMPTY_ROWS, hidden_rows_sorted, biff_max_row);
        match pop_max_r {
            Some(max_r) if max_r > min_r => {
                let extra = STOP_NON_EMPTY_ROWS.saturating_sub(kept_row_count);
                let from_max = nth_visible_row_from(
                    max_r,
                    extra.saturating_add(1),
                    hidden_rows_sorted,
                    biff_max_row,
                );
                from_min.max(from_max)
            }
            _ => from_min,
        }
    });

    let mut retained: Vec<[u16; 4]> = Vec::new();
    for &([r1, r2, c1, c2], (vr, _vc)) in active_merges {
        if !is_touching(r1, r2, c1, c2) {
            continue;
        }
        let max_r = max_allowed_row.unwrap_or(vr);
        if emitted_merge_origins.contains(&(r1, c1)) {
            let cr2 = r2.min(max_r).max(vr);
            if r2 > cr2 && first_visible_sorted(hidden_rows_sorted, cr2 + 1, r2).is_some() {
                *truncated_rows = true;
            }
            if r1 != cr2 || c1 != c2 {
                retained.push([r1 as u16, cr2 as u16, c1 as u16, c2 as u16]);
            }
        } else {
            let min_r = min_vis_row.unwrap_or(vr);
            let cr1 = vr.max(min_r);
            let cr2 = r2.min(max_r);
            if cr1 > vr
                || (r2 > cr2 && first_visible_sorted(hidden_rows_sorted, cr2 + 1, r2).is_some())
            {
                *truncated_rows = true;
            }
            if cr1 <= cr2 && (cr1 != cr2 || c1 != c2) {
                retained.push([cr1 as u16, cr2 as u16, c1 as u16, c2 as u16]);
            }
        }
    }

    for chunk in retained.chunks(MAX_MERGES_PER_RECORD) {
        let mut body = Vec::with_capacity(2 + chunk.len() * 8);
        body.extend_from_slice(&(chunk.len() as u16).to_le_bytes());
        for &[r1, r2, c1, c2] in chunk {
            body.extend_from_slice(&r1.to_le_bytes());
            body.extend_from_slice(&r2.to_le_bytes());
            body.extend_from_slice(&c1.to_le_bytes());
            body.extend_from_slice(&c2.to_le_bytes());
        }
        push_biff_record(out, BIFF_MERGEDCELLS, &body);
    }
}

/// Builds a tiny valid single-sheet OLE2 `.xls` container in memory for `anydoc`.
///
/// Accepts shared BIFF `globals_records`, the target sheet's raw `BoundSheet8` body, and the
/// bounded worksheet substream bytes. Patches `lbPlyPos` to the exact isolated substream offset
/// and returns serialized OLE2 bytes or [`TerminalOutcome::LegacyFailure`].
fn build_isolated_xls_ole(
    globals_records: &[u8],
    raw_boundsheet_body: &[u8],
    sheet_substream: &[u8],
) -> Result<Vec<u8>, TerminalOutcome> {
    let mut patched_bs = raw_boundsheet_body.to_vec();
    if patched_bs.len() < 7 {
        return Err(TerminalOutcome::LegacyFailure {
            code: "legacy_workbook_isolate_failed",
            message: "BoundSheet8 record shorter than fixed header".to_owned(),
        });
    }
    let sheet_offset = globals_records
        .len()
        .checked_add(4)
        .and_then(|v| v.checked_add(patched_bs.len()))
        .and_then(|v| v.checked_add(4))
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| TerminalOutcome::ResourceCap {
            code: "legacy_workbook_globals_cap",
            message: "isolated BIFF stream offset overflow".to_owned(),
        })?;
    patched_bs[0..4].copy_from_slice(&sheet_offset.to_le_bytes());
    // Clear hidden bits on the isolated single-sheet copy so anydoc always converts it.
    patched_bs[4] &= !0x03;

    let mut isolated_stream = Vec::with_capacity(sheet_offset as usize + sheet_substream.len());
    isolated_stream.extend_from_slice(globals_records);
    push_biff_record(&mut isolated_stream, BIFF_BOUNDSHEET, &patched_bs);
    push_biff_record(&mut isolated_stream, BIFF_EOF, &[]);
    isolated_stream.extend_from_slice(sheet_substream);

    let mut ole = cfb::CompoundFile::create(Cursor::new(Vec::new())).map_err(|err| {
        TerminalOutcome::LegacyFailure {
            code: "legacy_workbook_isolate_failed",
            message: sanitize_diagnostic_message(&format!(
                "failed to create isolated OLE2 container: {err}"
            )),
        }
    })?;
    ole.create_stream("Workbook")
        .and_then(|mut s| s.write_all(&isolated_stream))
        .map_err(|err| TerminalOutcome::LegacyFailure {
            code: "legacy_workbook_isolate_failed",
            message: sanitize_diagnostic_message(&format!(
                "failed to write isolated Workbook stream: {err}"
            )),
        })?;
    Ok(ole.into_inner().into_inner())
}

/// Parsed XLSB ZIP context prepared once for per-sheet BIFF12 source isolation.
struct XlsbIsolationContext<'a> {
    zip: zip::ZipArchive<Cursor<&'a [u8]>>,
    names_set: HashSet<String>,
    date1904: bool,
    sheet_targets: HashMap<usize, String>,
    styles_bytes: Option<Vec<u8>>,
    sst_bytes: Option<Vec<u8>>,
    /// `(raw_record_start, raw_record_end, is_blank)` for each `BrtSSTItem` in `sst_bytes`.
    sst_items: Vec<(usize, usize, bool)>,
}

/// Extracts bounded worksheet previews from an `.xlsb` OPC ZIP using per-sheet BIFF12 isolation.
///
/// Accepts the verified directory, pre-flagged unreadable ordinals, ambiguous-name ordinals,
/// raw `.xlsb` bytes, optional selected 1-based ordinals, and optional caller `max_chars` /
/// `max_tokens` budgets. Isolates only selected visible readable worksheets into tiny 1-sheet
/// XLSB ZIPs capped at [`STOP_NON_EMPTY_ROWS`] visible rows with compacted per-sheet shared
/// strings and bounded VML checkbox parts, applies row/column visibility before charging row
/// quotas, enforces cumulative work caps and document char/token budgets during traversal,
/// preserves verified earlier sheets across later worksheet safety caps, and returns exact
/// observed `anydoc_calls`.
fn extract_xlsb_isolated(
    directory: &WorkbookSheetDirectory,
    unreadable_set: &HashSet<usize>,
    ambiguous_indices: &HashSet<usize>,
    bytes: &[u8],
    selected_set: Option<&BTreeSet<usize>>,
    max_chars: Option<usize>,
    max_tokens: Option<usize>,
) -> Result<LegacyWorkbookPreviewResult, LegacyWorkbookError> {
    let is_selected =
        |index: usize| -> bool { selected_set.is_none_or(|set| set.contains(&index)) };

    let mut previews = Vec::new();
    let mut omissions = Vec::new();
    let mut any_truncated = false;
    let mut anydoc_calls = 0usize;
    let mut capped = false;
    let mut terminal_cap: Option<TerminalOutcome> = None;
    let mut budget_exhausted = false;
    let mut budget = LegacyDocumentBudget::new(max_chars, max_tokens);
    let mut ctx: Option<XlsbIsolationContext<'_>> = None;
    let mut work_records = 0usize;
    let mut work_cells = 0usize;
    let mut work_vml_bytes = 0usize;
    let mut cumulative_isolated_bytes = 0usize;
    let mut cumulative_retained_chars = 0usize;

    for entry in &directory.entries {
        if !is_selected(entry.index) {
            continue;
        }
        if entry.is_undecodable_placeholder() {
            omissions.push(SheetOmission {
                sheet_index: entry.index,
                sheet_name: None,
                reason: SheetOmissionReason::Unreadable,
                message: format!(
                    "sheet directory entry (ordinal {}) could not be decoded and is omitted from preview",
                    entry.index
                ),
            });
            continue;
        }
        if ambiguous_indices.contains(&entry.index) {
            omissions.push(SheetOmission {
                sheet_index: entry.index,
                sheet_name: Some(entry.name.clone()),
                reason: SheetOmissionReason::AmbiguousName,
                message: format!(
                    "sheet '{}' (ordinal {}) shares a duplicate case-insensitive directory name and cannot be unambiguously paired",
                    entry.name, entry.index
                ),
            });
            continue;
        }
        if entry.visibility != SheetVisibility::Visible
            || entry.kind != SheetKind::Worksheet
            || unreadable_set.contains(&entry.index)
        {
            let (reason, detail) =
                classify_unpaired_entry(entry, unreadable_set.contains(&entry.index), false);
            omissions.push(SheetOmission {
                sheet_index: entry.index,
                sheet_name: Some(entry.name.clone()),
                reason,
                message: detail,
            });
            continue;
        }
        if budget.is_exhausted() {
            budget_exhausted = true;
            omissions.push(SheetOmission {
                sheet_index: entry.index,
                sheet_name: Some(entry.name.clone()),
                reason: SheetOmissionReason::BudgetExhausted,
                message: format!(
                    "worksheet '{}' (ordinal {}) skipped because the document character/token budget was exhausted",
                    entry.name, entry.index
                ),
            });
            continue;
        }

        if ctx.is_none() {
            match open_xlsb_isolation_context(bytes, &mut work_records) {
                Ok(opened) => ctx = Some(opened),
                Err(outcome) => {
                    return Err(LegacyWorkbookError {
                        outcome,
                        anydoc_calls,
                    });
                }
            }
        }
        let xlsb = ctx.as_mut().expect("initialized above");
        let Some(target_path) = xlsb.sheet_targets.get(&entry.index).cloned() else {
            let (reason, detail) = classify_unpaired_entry(entry, true, false);
            omissions.push(SheetOmission {
                sheet_index: entry.index,
                sheet_name: Some(entry.name.clone()),
                reason,
                message: detail,
            });
            continue;
        };
        if !xlsb.names_set.contains(&target_path) {
            let (reason, detail) = classify_unpaired_entry(entry, true, false);
            omissions.push(SheetOmission {
                sheet_index: entry.index,
                sheet_name: Some(entry.name.clone()),
                reason,
                message: detail,
            });
            continue;
        }

        let sheet_raw = match legacy_office::read_bounded_zip_entry(
            &mut xlsb.zip,
            &target_path,
            crate::archive::MAX_ENTRY_BYTES as usize,
        ) {
            Ok(data) => data,
            Err(err) => match handle_sheet_error(
                entry,
                classify_directory_error(err),
                anydoc_calls,
                !previews.is_empty(),
                &mut omissions,
                &mut capped,
                &mut terminal_cap,
            ) {
                SheetErrorDisposition::StopPreservingVerified => break,
                SheetErrorDisposition::SkipSheet => continue,
                SheetErrorDisposition::Abort(err) => return Err(err),
            },
        };

        let vml_parts = match collect_xlsb_sheet_vml_parts(xlsb, &target_path, &mut work_vml_bytes)
        {
            Ok(parts) => parts,
            Err(outcome) => match handle_sheet_error(
                entry,
                outcome,
                anydoc_calls,
                !previews.is_empty(),
                &mut omissions,
                &mut capped,
                &mut terminal_cap,
            ) {
                SheetErrorDisposition::StopPreservingVerified => break,
                SheetErrorDisposition::SkipSheet => continue,
                SheetErrorDisposition::Abort(err) => return Err(err),
            },
        };

        let sliced = match slice_xlsb_worksheet_stream(
            &sheet_raw,
            xlsb.sst_bytes.as_deref(),
            &xlsb.sst_items,
            &vml_parts,
            &mut work_records,
            &mut work_cells,
        ) {
            Ok(sliced) => sliced,
            Err(outcome) => match handle_sheet_error(
                entry,
                outcome,
                anydoc_calls,
                !previews.is_empty(),
                &mut omissions,
                &mut capped,
                &mut terminal_cap,
            ) {
                SheetErrorDisposition::StopPreservingVerified => break,
                SheetErrorDisposition::SkipSheet => continue,
                SheetErrorDisposition::Abort(err) => return Err(err),
            },
        };

        let (sheet_bytes, isolated_sst, sliced_trunc_rows, sliced_trunc_cols, observed_col_span) =
            match sliced {
                IsolatedSliceOutcome::Empty => {
                    let (reason, detail) = classify_unpaired_entry(entry, false, false);
                    omissions.push(SheetOmission {
                        sheet_index: entry.index,
                        sheet_name: Some(entry.name.clone()),
                        reason,
                        message: detail,
                    });
                    continue;
                }
                IsolatedSliceOutcome::Unreadable => {
                    let (reason, detail) = classify_unpaired_entry(entry, true, false);
                    omissions.push(SheetOmission {
                        sheet_index: entry.index,
                        sheet_name: Some(entry.name.clone()),
                        reason,
                        message: detail,
                    });
                    continue;
                }
                IsolatedSliceOutcome::Ready {
                    sheet_bytes,
                    isolated_sst,
                    truncated_rows,
                    truncated_cols,
                    observed_col_span,
                } => (
                    sheet_bytes,
                    isolated_sst,
                    truncated_rows,
                    truncated_cols,
                    observed_col_span,
                ),
            };

        let vml_copy_bytes: usize = vml_parts.iter().map(Vec::len).sum();
        let isolated_copy_bytes = sheet_bytes
            .len()
            .saturating_add(xlsb.styles_bytes.as_ref().map_or(0, Vec::len))
            .saturating_add(isolated_sst.as_ref().map_or(0, Vec::len))
            .saturating_add(vml_copy_bytes);
        if let Err(outcome) =
            charge_isolated_copy_bytes(&mut cumulative_isolated_bytes, isolated_copy_bytes)
        {
            match handle_sheet_error(
                entry,
                outcome,
                anydoc_calls,
                !previews.is_empty(),
                &mut omissions,
                &mut capped,
                &mut terminal_cap,
            ) {
                SheetErrorDisposition::StopPreservingVerified => break,
                SheetErrorDisposition::SkipSheet => continue,
                SheetErrorDisposition::Abort(err) => return Err(err),
            }
        }

        let isolated_zip = match build_isolated_xlsb_zip(
            xlsb.date1904,
            &entry.name,
            &sheet_bytes,
            xlsb.styles_bytes.as_deref(),
            isolated_sst.as_deref(),
            &vml_parts,
        ) {
            Ok(zip) => zip,
            Err(outcome) => match handle_sheet_error(
                entry,
                outcome,
                anydoc_calls,
                !previews.is_empty(),
                &mut omissions,
                &mut capped,
                &mut terminal_cap,
            ) {
                SheetErrorDisposition::StopPreservingVerified => break,
                SheetErrorDisposition::SkipSheet => continue,
                SheetErrorDisposition::Abort(err) => return Err(err),
            },
        };
        anydoc_calls += 1;
        let blocks = match invoke_anydoc_isolated(&isolated_zip) {
            Ok(Some(blocks)) => blocks,
            Ok(None) => {
                let (reason, detail) = classify_unpaired_entry(entry, true, false);
                omissions.push(SheetOmission {
                    sheet_index: entry.index,
                    sheet_name: Some(entry.name.clone()),
                    reason,
                    message: detail,
                });
                continue;
            }
            Err(outcome) => match handle_sheet_error(
                entry,
                outcome,
                anydoc_calls,
                !previews.is_empty(),
                &mut omissions,
                &mut capped,
                &mut terminal_cap,
            ) {
                SheetErrorDisposition::StopPreservingVerified => break,
                SheetErrorDisposition::SkipSheet => continue,
                SheetErrorDisposition::Abort(err) => return Err(err),
            },
        };

        let single_dir = WorkbookSheetDirectory {
            entries: vec![entry.clone()],
            encrypted: EncryptionState::None,
        };
        let mut single_res = pair_directory_with_anydoc_blocks_with_context(
            &single_dir,
            &blocks,
            LegacyWorkbookFormat::Xlsb,
            &HashSet::new(),
            None,
        );
        if let Some(mut preview) = single_res.previews.pop() {
            if sliced_trunc_rows {
                preview.truncated_rows = true;
                preview.total_observed_rows = preview.total_observed_rows.max(STOP_NON_EMPTY_ROWS);
            }
            if sliced_trunc_cols {
                preview.truncated_cols = true;
                preview.total_observed_cols = preview.total_observed_cols.max(observed_col_span);
            }
            clamp_preview_for_memory(&mut preview);
            if let Err(outcome) =
                charge_retained_chars(&mut cumulative_retained_chars, preview_char_count(&preview))
            {
                match handle_sheet_error(
                    entry,
                    outcome,
                    anydoc_calls,
                    !previews.is_empty(),
                    &mut omissions,
                    &mut capped,
                    &mut terminal_cap,
                ) {
                    SheetErrorDisposition::StopPreservingVerified => break,
                    SheetErrorDisposition::SkipSheet => continue,
                    SheetErrorDisposition::Abort(err) => return Err(err),
                }
            }
            budget.charge_preview(&preview);
            any_truncated |= preview.truncated_rows || preview.truncated_cols;
            previews.push(preview);
        } else {
            let (reason, detail) = classify_unpaired_entry(entry, false, !blocks.is_empty());
            omissions.push(SheetOmission {
                sheet_index: entry.index,
                sheet_name: Some(entry.name.clone()),
                reason,
                message: detail,
            });
        }
    }

    append_missing_selected_omissions(directory, selected_set, &mut omissions);
    let partial = any_truncated || !omissions.is_empty() || capped || budget_exhausted;

    Ok(LegacyWorkbookPreviewResult {
        directory: directory.clone(),
        previews,
        omissions,
        partial,
        engine: LEGACY_SHEET_ENGINE,
        anydoc_calls,
        capped,
        terminal_cap,
        budget_exhausted,
    })
}

/// Collects bounded VML drawing part payloads referenced by an XLSB worksheet's `.rels` file
/// so form-control checkboxes survive per-sheet XLSB isolation.
///
/// Accepts the mutable [`XlsbIsolationContext`], source worksheet part path, and cumulative
/// `work_vml_bytes` counter. Reads `sheet_part`'s `.rels` part, keeps internal relationships
/// whose type ends in `/vmlDrawing` or whose target ends in `.vml`, enforces the per-sheet
/// [`MAX_LEGACY_VML_PARTS_PER_SHEET`] (16-part) quota with a typed `legacy_workbook_vml_cap`
/// error rather than silently dropping excess parts, bounds each part to
/// [`MAX_LEGACY_VML_PART_BYTES`] (4 MiB) and cumulative bytes across the workbook to
/// [`MAX_LEGACY_VML_CUMULATIVE_BYTES`] (16 MiB), and returns `Ok(Vec<Vec<u8>>)` or
/// `Err(TerminalOutcome::ResourceCap)`.
fn collect_xlsb_sheet_vml_parts(
    xlsb: &mut XlsbIsolationContext<'_>,
    sheet_part: &str,
    work_vml_bytes: &mut usize,
) -> Result<Vec<Vec<u8>>, TerminalOutcome> {
    let sheet_rels_part = legacy_office::workbook_rels_part_path(sheet_part);
    if !xlsb.names_set.contains(&sheet_rels_part) {
        return Ok(Vec::new());
    }
    let rels_bytes = match legacy_office::read_bounded_zip_entry(
        &mut xlsb.zip,
        &sheet_rels_part,
        MAX_LEGACY_VML_PART_BYTES,
    ) {
        Ok(bytes) => bytes,
        Err(err) if is_cap_error_message(&err) => {
            return Err(TerminalOutcome::ResourceCap {
                code: "legacy_workbook_vml_cap",
                message: "XLSB worksheet relationships part exceeded 4 MiB cap".to_owned(),
            });
        }
        Err(_) => return Ok(Vec::new()),
    };
    let Ok(root) = crate::xml::parse(&rels_bytes) else {
        return Ok(Vec::new());
    };
    if !root.is(crate::office::PKG, "Relationships") {
        return Ok(Vec::new());
    }

    let mut targets: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for rel in root
        .children()
        .filter(|n| n.is(crate::office::PKG, "Relationship"))
    {
        if rel.attr("TargetMode").is_some_and(|m| m != "Internal") {
            continue;
        }
        let (Some(rel_type), Some(target)) = (rel.attr("Type"), rel.attr("Target")) else {
            continue;
        };
        let is_vml =
            rel_type.ends_with("/vmlDrawing") || target.to_ascii_lowercase().ends_with(".vml");
        if !is_vml {
            continue;
        }
        if let Ok(resolved) = crate::office::resolve_part(sheet_part, target)
            && xlsb.names_set.contains(&resolved)
            && seen.insert(resolved.clone())
        {
            if targets.len() >= MAX_LEGACY_VML_PARTS_PER_SHEET {
                return Err(TerminalOutcome::ResourceCap {
                    code: "legacy_workbook_vml_cap",
                    message: format!(
                        "XLSB worksheet exceeded {MAX_LEGACY_VML_PARTS_PER_SHEET}-part VML drawing cap"
                    ),
                });
            }
            targets.push(resolved);
        }
    }

    let mut vml_parts = Vec::with_capacity(targets.len());
    for target in targets {
        let remaining = MAX_LEGACY_VML_CUMULATIVE_BYTES.saturating_sub(*work_vml_bytes);
        let cap = MAX_LEGACY_VML_PART_BYTES.min(remaining);
        if cap == 0 {
            return Err(TerminalOutcome::ResourceCap {
                code: "legacy_workbook_vml_cap",
                message: "XLSB cumulative VML drawing bytes exceeded 16 MiB cap".to_owned(),
            });
        }
        match legacy_office::read_bounded_zip_entry(&mut xlsb.zip, &target, cap) {
            Ok(data) => {
                *work_vml_bytes = work_vml_bytes.saturating_add(data.len());
                vml_parts.push(data);
            }
            Err(err) if is_cap_error_message(&err) => {
                return Err(TerminalOutcome::ResourceCap {
                    code: "legacy_workbook_vml_cap",
                    message:
                        "XLSB VML drawing part exceeded 4 MiB per-part or 16 MiB cumulative cap"
                            .to_owned(),
                });
            }
            Err(_) => {}
        }
    }

    Ok(vml_parts)
}

/// One parsed MS-XLSB binary record: `(record_id, payload_slice, full_raw_record_slice, next_offset)`.
type XlsbRecord<'a> = (u16, &'a [u8], &'a [u8], usize);

/// Reads one MS-XLSB variable-length record at `pos` inside `data`.
///
/// Accepts the part slice and byte cursor `pos`. Returns `Ok(None)` at EOF,
/// `Ok(Some((rec_id, payload, raw_record, next_pos)))` on a valid record, or `Err(String)`
/// when the record framing is truncated or malformed.
fn xlsb_record_at(data: &[u8], pos: usize) -> Result<Option<XlsbRecord<'_>>, String> {
    if pos >= data.len() {
        return Ok(None);
    }
    let start = pos;
    let mut cur = pos;
    let b0 = *data
        .get(cur)
        .ok_or_else(|| "truncated XLSB record id".to_owned())?;
    cur += 1;
    let rec_id = if b0 & 0x80 != 0 {
        let b1 = *data
            .get(cur)
            .ok_or_else(|| "truncated two-byte XLSB record id".to_owned())?;
        cur += 1;
        if b1 & 0x80 != 0 {
            return Err("malformed XLSB record id exceeding two bytes".into());
        }
        u16::from(b0 & 0x7F) | (u16::from(b1 & 0x7F) << 7)
    } else {
        u16::from(b0)
    };
    let mut size = 0usize;
    for shift in 0..4 {
        let b = *data
            .get(cur)
            .ok_or_else(|| "truncated XLSB record size".to_owned())?;
        cur += 1;
        size |= usize::from(b & 0x7F) << (7 * shift);
        if b & 0x80 == 0 {
            break;
        }
        if shift == 3 {
            return Err("malformed XLSB record size exceeding four bytes".into());
        }
    }
    let end = cur
        .checked_add(size)
        .filter(|&end| end <= data.len())
        .ok_or_else(|| "XLSB record payload runs past end of part".to_owned())?;
    Ok(Some((rec_id, &data[cur..end], &data[start..end], end)))
}

/// Appends one canonical MS-XLSB binary record into `out`.
///
/// Accepts destination buffer, record ID, and payload slice. Performs no I/O and cannot fail.
fn push_xlsb_record(out: &mut Vec<u8>, rec_id: u16, payload: &[u8]) {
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
}

/// Encodes one MS-XLSB `XLWideString` (`u32 cch` + UTF-16LE code units).
///
/// Accepts a string slice. Returns encoded bytes. Performs no I/O and cannot fail.
fn encode_xlsb_wstr(value: &str) -> Vec<u8> {
    let units: Vec<u16> = value.encode_utf16().collect();
    let mut out = Vec::with_capacity(4 + units.len() * 2);
    out.extend_from_slice(&(units.len() as u32).to_le_bytes());
    for unit in units {
        out.extend_from_slice(&unit.to_le_bytes());
    }
    out
}

/// Checks whether an MS-XLSB `XLWideString` at `offset` inside `payload` is empty or blank.
///
/// Accepts a record payload slice and starting byte offset of the `XLWideString`. Returns `true`
/// when the string is empty, truncated, or contains only blank/invisible/control characters.
/// Performs no allocation and cannot fail.
fn is_xlsb_wide_string_blank(payload: &[u8], offset: usize) -> bool {
    let Some(len_bytes) = payload.get(offset..offset.saturating_add(4)) else {
        return true;
    };
    let cch = u32::from_le_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]]) as usize;
    if cch == 0 {
        return true;
    }
    let Some(byte_len) = cch.checked_mul(2) else {
        return true;
    };
    let Some(raw) = payload.get(offset + 4..offset.saturating_add(4).saturating_add(byte_len))
    else {
        return true;
    };
    !raw.as_chunks::<2>().0.iter().any(|&pair| {
        let code = u16::from_le_bytes(pair);
        let ch = char::from_u32(u32::from(code)).unwrap_or(char::REPLACEMENT_CHARACTER);
        !is_blank_cell_char(ch)
    })
}

/// Opens an audited XLSB ZIP once, resolves the canonical workbook part, maps sheet ordinals to
/// worksheet part paths, and indexes `sharedStrings.bin` without allocating owned strings.
///
/// Accepts admitted `.xlsb` bytes and mutable cumulative `work_records`. Enforces
/// [`MAX_LEGACY_SST_BYTES`], [`MAX_LEGACY_STYLES_BYTES`], and [`MAX_LEGACY_RECORDS`]. Returns
/// `Ok(XlsbIsolationContext)` or a typed [`TerminalOutcome`].
fn open_xlsb_isolation_context<'a>(
    bytes: &'a [u8],
    work_records: &mut usize,
) -> Result<XlsbIsolationContext<'a>, TerminalOutcome> {
    let mut zip =
        zip::ZipArchive::new(Cursor::new(bytes)).map_err(|err| TerminalOutcome::LegacyFailure {
            code: "legacy_workbook_parse_failed",
            message: sanitize_diagnostic_message(&format!("invalid XLSB ZIP container: {err}")),
        })?;
    let mut names = Vec::with_capacity(zip.len());
    for i in 0..zip.len() {
        let entry = zip
            .by_index_data(i)
            .map_err(|err| TerminalOutcome::LegacyFailure {
                code: "legacy_workbook_parse_failed",
                message: sanitize_diagnostic_message(&format!("invalid XLSB ZIP entry: {err}")),
            })?;
        let name = entry
            .name()
            .map_err(|err| TerminalOutcome::LegacyFailure {
                code: "legacy_workbook_parse_failed",
                message: sanitize_diagnostic_message(&format!(
                    "invalid XLSB ZIP entry name: {err}"
                )),
            })?
            .into_owned();
        names.push(name);
    }
    let names_set: HashSet<String> = names.iter().cloned().collect();

    // Enforce bounded reads on root OPC routing parts before resolving the workbook part so
    // oversized `_rels/.rels` or `[Content_Types].xml` members always return typed ResourceCap.
    for routing_part in ["_rels/.rels", "[Content_Types].xml"] {
        if names_set.contains(routing_part)
            && let Err(err) = legacy_office::read_bounded_zip_entry(
                &mut zip,
                routing_part,
                crate::archive::MAX_ENTRY_BYTES as usize,
            )
            && is_cap_error_message(&err)
        {
            return Err(classify_directory_error(err));
        }
    }

    let wb_part = legacy_office::resolve_xlsb_workbook_part_from_zip(&mut zip, &names)
        .map_err(classify_directory_error)?;
    let workbook_bin = legacy_office::read_bounded_zip_entry(
        &mut zip,
        &wb_part,
        crate::archive::MAX_ENTRY_BYTES as usize,
    )
    .map_err(classify_directory_error)?;

    // Parse BrtWbProp (date1904) and BrtBundleSh rel_ids by explicit 1-based declared ordinal.
    let mut date1904 = false;
    let mut rel_ids_by_index: HashMap<usize, String> = HashMap::new();
    let mut declared_index = 0usize;
    let mut pos = 0usize;
    while let Some((rec_id, payload, _, next)) =
        xlsb_record_at(&workbook_bin, pos).map_err(|err| TerminalOutcome::LegacyFailure {
            code: "legacy_workbook_parse_failed",
            message: sanitize_diagnostic_message(&err),
        })?
    {
        *work_records += 1;
        if *work_records > MAX_LEGACY_RECORDS {
            return Err(TerminalOutcome::ResourceCap {
                code: "legacy_workbook_record_cap",
                message: format!("legacy workbook exceeded {MAX_LEGACY_RECORDS} binary records"),
            });
        }
        pos = next;
        match rec_id {
            BRT_WB_PROP if payload.len() >= 4 => {
                date1904 =
                    u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) & 1 != 0;
            }
            BRT_BUNDLE_SH => {
                declared_index += 1;
                if let Some(rid) = extract_xlsb_bundle_rel_id(payload) {
                    rel_ids_by_index.insert(declared_index, rid);
                }
            }
            _ => {}
        }
    }

    // Parse workbook relationships to resolve worksheet, styles, and sharedStrings part paths.
    let rels_part = legacy_office::workbook_rels_part_path(&wb_part);
    let mut rel_targets: HashMap<String, (String, String)> = HashMap::new();
    if names_set.contains(&rels_part) {
        let rels_bytes = match legacy_office::read_bounded_zip_entry(
            &mut zip,
            &rels_part,
            crate::archive::MAX_ENTRY_BYTES as usize,
        ) {
            Ok(bytes) => Some(bytes),
            Err(err) if is_cap_error_message(&err) => {
                return Err(classify_directory_error(err));
            }
            Err(_) => None,
        };
        if let Some(rels_bytes) = rels_bytes
            && let Ok(root) = crate::xml::parse(&rels_bytes)
            && root.is(crate::office::PKG, "Relationships")
        {
            for rel in root
                .children()
                .filter(|n| n.is(crate::office::PKG, "Relationship"))
            {
                if rel.attr("TargetMode").is_none_or(|m| m == "Internal")
                    && let (Some(id), Some(rel_type), Some(target)) =
                        (rel.attr("Id"), rel.attr("Type"), rel.attr("Target"))
                    && let Ok(resolved) = crate::office::resolve_part(&wb_part, target)
                {
                    rel_targets.insert(id.to_owned(), (rel_type.to_owned(), resolved));
                }
            }
        }
    }

    let mut sheet_targets = HashMap::new();
    for (idx, rid) in rel_ids_by_index {
        if let Some((rel_type, target)) = rel_targets.get(&rid)
            && rel_type.ends_with("/worksheet")
        {
            sheet_targets.insert(idx, target.clone());
        }
    }

    let wb_dir = wb_part.rsplit_once('/').map_or("", |(d, _)| d);
    let sibling = |filename: &str| -> String {
        if wb_dir.is_empty() {
            filename.to_owned()
        } else {
            format!("{wb_dir}/{filename}")
        }
    };
    let styles_part = rel_targets
        .values()
        .find(|(rt, _)| rt.ends_with("/styles"))
        .map(|(_, t)| t.clone())
        .unwrap_or_else(|| sibling("styles.bin"));
    let sst_part = rel_targets
        .values()
        .find(|(rt, _)| rt.ends_with("/sharedStrings"))
        .map(|(_, t)| t.clone())
        .unwrap_or_else(|| sibling("sharedStrings.bin"));

    let styles_bytes = if names_set.contains(&styles_part) {
        Some(
            legacy_office::read_bounded_zip_entry(&mut zip, &styles_part, MAX_LEGACY_STYLES_BYTES)
                .map_err(classify_directory_error)?,
        )
    } else {
        None
    };

    let (sst_bytes, sst_items) = if names_set.contains(&sst_part) {
        let raw_sst =
            legacy_office::read_bounded_zip_entry(&mut zip, &sst_part, MAX_LEGACY_SST_BYTES)
                .map_err(classify_directory_error)?;
        let items = index_xlsb_sst_items(&raw_sst, work_records)?;
        (Some(raw_sst), items)
    } else {
        (None, Vec::new())
    };

    Ok(XlsbIsolationContext {
        zip,
        names_set,
        date1904,
        sheet_targets,
        styles_bytes,
        sst_bytes,
        sst_items,
    })
}

/// Extracts the nullable `strRelID` from one `BrtBundleSh` payload without failing on corrupt entries.
///
/// Accepts the raw `BrtBundleSh` payload slice. Returns `Some(rid)` when present and valid,
/// or `None` for null or truncated records. Performs no I/O and cannot fail.
fn extract_xlsb_bundle_rel_id(payload: &[u8]) -> Option<String> {
    let hdr = payload.get(8..12)?;
    if hdr == [0xFF, 0xFF, 0xFF, 0xFF] {
        return None;
    }
    let cch = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
    let byte_len = cch.checked_mul(2)?;
    let raw = payload.get(12..12usize.checked_add(byte_len)?)?;
    let units = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&p| u16::from_le_bytes(p));
    Some(
        char::decode_utf16(units)
            .map(|r| r.unwrap_or(char::REPLACEMENT_CHARACTER))
            .collect(),
    )
}

/// Indexes raw `BrtSSTItem` byte ranges and emptiness flags in `sharedStrings.bin` in one
/// bounded pass without allocating owned strings.
///
/// Accepts raw `sharedStrings.bin` bytes and mutable cumulative `work_records`. Returns
/// `Ok(Vec<(start, end, is_blank)>)` or [`TerminalOutcome::ResourceCap`] on record cap.
fn index_xlsb_sst_items(
    sst_bytes: &[u8],
    work_records: &mut usize,
) -> Result<Vec<(usize, usize, bool)>, TerminalOutcome> {
    let mut items = Vec::new();
    let mut pos = 0usize;
    while let Ok(Some((rec_id, payload, raw, next))) = xlsb_record_at(sst_bytes, pos) {
        *work_records += 1;
        if *work_records > MAX_LEGACY_RECORDS {
            return Err(TerminalOutcome::ResourceCap {
                code: "legacy_workbook_record_cap",
                message: format!("legacy workbook exceeded {MAX_LEGACY_RECORDS} binary records"),
            });
        }
        let rec_start = pos;
        let rec_end = pos + raw.len();
        pos = next;
        if rec_id == BRT_SST_ITEM {
            let is_blank = is_xlsb_wide_string_blank(payload, 1);
            items.push((rec_start, rec_end, is_blank));
        }
    }
    Ok(items)
}

/// Collected row and cell anchor positions from bounded XLSB VML drawing parts.
#[derive(Debug, Default)]
struct VmlAnchorSummary {
    /// All 0-based rows referenced by `<x:Anchor>` (`row1`) or `<x:Row>` elements.
    anchor_rows: HashSet<u32>,
    /// All `(row1, col1)` anchor origins parsed from `<x:Anchor>` elements.
    anchor_cells: Vec<(u32, u32)>,
}

/// Scans bounded VML drawing XML parts with a streaming parser to collect `<x:Anchor>` (`row1`,
/// `col1`) and `<x:Row>` row indices without allocating a DOM tree.
///
/// Accepts a slice of bounded VML drawing part byte buffers. Caps XML event inspection at
/// [`MAX_VML_XML_EVENTS`] per part and ignores malformed fragments safely. Returns a
/// [`VmlAnchorSummary`]. Performs no I/O and cannot fail.
fn collect_vml_anchor_summary(vml_parts: &[Vec<u8>]) -> VmlAnchorSummary {
    use quick_xml::{Reader, events::Event};

    const MAX_CAPTURE_BYTES: usize = 256;
    enum ActiveTag {
        Anchor,
        Row,
    }

    let mut summary = VmlAnchorSummary::default();
    for part in vml_parts {
        let mut reader = Reader::from_reader(part.as_slice());
        reader.config_mut().trim_text(false);
        let mut buf = Vec::new();
        let mut active: Option<ActiveTag> = None;
        let mut text = String::new();
        let mut events = 0usize;

        loop {
            events += 1;
            if events > MAX_VML_XML_EVENTS {
                break;
            }
            buf.clear();
            match reader.read_event_into(&mut buf) {
                Ok(Event::Start(e)) => {
                    let local = e.local_name();
                    if local.as_ref() == "Anchor" {
                        active = Some(ActiveTag::Anchor);
                        text.clear();
                    } else if local.as_ref() == "Row" {
                        active = Some(ActiveTag::Row);
                        text.clear();
                    }
                }
                Ok(Event::Text(e)) if active.is_some() && text.len() < MAX_CAPTURE_BYTES => {
                    let chunk: &str = e.as_ref();
                    let avail = MAX_CAPTURE_BYTES.saturating_sub(text.len());
                    let take = chunk.floor_char_boundary(avail.min(chunk.len()));
                    text.push_str(&chunk[..take]);
                }
                Ok(Event::End(e)) => {
                    let local = e.local_name();
                    match (&active, local.as_ref()) {
                        (Some(ActiveTag::Anchor), "Anchor") => {
                            let mut parts = text.split(',').map(|p| p.trim().parse::<u32>().ok());
                            if let (Some(Some(col)), Some(Some(_)), Some(Some(row))) =
                                (parts.next(), parts.next(), parts.next())
                            {
                                summary.anchor_rows.insert(row);
                                summary.anchor_cells.push((row, col));
                            }
                            active = None;
                            text.clear();
                        }
                        (Some(ActiveTag::Row), "Row") => {
                            if let Ok(row) = text.trim().parse::<u32>() {
                                summary.anchor_rows.insert(row);
                            }
                            active = None;
                            text.clear();
                        }
                        _ => {}
                    }
                }
                Ok(Event::Eof) | Err(_) => break,
                _ => {}
            }
        }
    }
    summary
}

/// Appends a canonical hidden MS-XLSB `BrtRowHdr` record (`fDyZero = 0x10`) for 0-based row `rw`.
///
/// Accepts destination buffer `out` and 0-based row index `rw`. Performs no I/O and cannot fail.
fn push_hidden_xlsb_row_hdr(out: &mut Vec<u8>, rw: u32) {
    let mut p = [0u8; 17];
    p[0..4].copy_from_slice(&rw.to_le_bytes());
    p[11] = 0x10;
    push_xlsb_record(out, BRT_ROW_HDR, &p);
}

/// Slices one XLSB worksheet BIFF12 stream to at most [`STOP_NON_EMPTY_ROWS`] visible rows and
/// at most `MAX_PREVIEW_COLS + 1` visible columns while compacting referenced shared strings.
///
/// Accepts raw worksheet part bytes, optional `sharedStrings.bin` slice, indexed SST item
/// ranges, preserved bounded VML drawing parts (`vml_parts`), and shared cumulative
/// `work_records`/`work_cells` counters. Runs a bounded pre-scan (charging `work_records` up to
/// [`MAX_LEGACY_RECORDS`]) to collect all `BrtColInfo` hidden column ranges, `BrtRowHdr` hidden
/// row indices (preserving raw hidden headers for VML anchor rows), and `BrtMergeCell` regions
/// BEFORE counting visible non-empty rows; maps hidden merge origins onto their first surviving
/// visible positions identically to `anydoc::build_table`; preserves hidden `BrtRowHdr` records
/// for hidden VML anchor rows and relocated merge origins so hidden-row checkboxes are filtered
/// out; skips blank string and cached-formula cells before charging preview row quotas; always
/// charges every cell record against `work_cells` up to [`MAX_LEGACY_WORK_CELLS`]; drops overflow
/// visible columns beyond `MAX_PREVIEW_COLS + 1`; preserves all `BrtColInfo` records and
/// Pass-1-collected retained `BrtMergeCell` records; closes with `BrtEndSheetData` and
/// `BrtEndSheet`; and returns [`IsolatedSliceOutcome`] or [`TerminalOutcome::ResourceCap`].
fn slice_xlsb_worksheet_stream(
    sheet_bytes: &[u8],
    sst_bytes: Option<&[u8]>,
    sst_items: &[(usize, usize, bool)],
    vml_parts: &[Vec<u8>],
    work_records: &mut usize,
    work_cells: &mut usize,
) -> Result<IsolatedSliceOutcome, TerminalOutcome> {
    let vml = collect_vml_anchor_summary(vml_parts);

    // Pass 1 (bounded pre-scan): collect all BrtColInfo hidden column ranges, BrtRowHdr hidden
    // row indices (plus raw headers for VML anchor rows), and BrtMergeCell regions BEFORE
    // charging the 7-row visible preview quota.
    let mut hidden_rows: HashSet<u32> = HashSet::new();
    let mut hidden_vml_row_hdrs: HashMap<u32, &[u8]> = HashMap::new();
    let mut hidden_cols = HiddenColRanges::default();
    let mut col_info_raws: Vec<&[u8]> = Vec::new();
    let mut all_merges: Vec<[u32; 4]> = Vec::new();
    let mut scan_pos = 0usize;
    while let Ok(Some((rec_id, payload, raw, next))) = xlsb_record_at(sheet_bytes, scan_pos) {
        *work_records += 1;
        if *work_records > MAX_LEGACY_RECORDS {
            return Err(TerminalOutcome::ResourceCap {
                code: "legacy_workbook_record_cap",
                message: format!("legacy workbook exceeded {MAX_LEGACY_RECORDS} binary records"),
            });
        }
        scan_pos = next;
        match rec_id {
            BRT_COL_INFO => {
                col_info_raws.push(raw);
                if payload.len() >= 18 {
                    let first =
                        u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
                    let last = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
                    let flags = u16::from_le_bytes([payload[16], payload[17]]);
                    if flags & 0x01 != 0 && first <= last && first < XLSB_MAX_COLS {
                        hidden_cols.push(first, last, XLSB_MAX_COLS - 1);
                    }
                }
            }
            BRT_ROW_HDR if payload.len() >= 12 => {
                let rw = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
                if rw < XLSB_MAX_ROWS && payload[11] & 0x10 != 0 {
                    hidden_rows.insert(rw);
                    if vml.anchor_rows.contains(&rw) {
                        hidden_vml_row_hdrs.entry(rw).or_insert(raw);
                    }
                }
            }
            BRT_MERGE_CELL if payload.len() >= 16 => {
                let r1 = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
                let r2 = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
                let c1 = u32::from_le_bytes([payload[8], payload[9], payload[10], payload[11]]);
                let c2 = u32::from_le_bytes([payload[12], payload[13], payload[14], payload[15]]);
                let (lo_r, hi_r) = (r1.min(r2), r1.max(r2));
                let (lo_c, hi_c) = (c1.min(c2), c1.max(c2));
                if hi_r < XLSB_MAX_ROWS && hi_c < XLSB_MAX_COLS && (lo_r != hi_r || lo_c != hi_c) {
                    all_merges.push([lo_r, hi_r, lo_c, hi_c]);
                }
            }
            _ => {}
        }
    }
    hidden_cols.finalize();

    let mut hidden_rows_sorted: Vec<u32> = hidden_rows.iter().copied().collect();
    hidden_rows_sorted.sort_unstable();

    let mut merge_origin_to_visible: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
    let mut active_merges: Vec<([u32; 4], (u32, u32))> = Vec::new();
    for [r1, r2, c1, c2] in all_merges {
        if let (Some(vr), Some(vc)) = (
            first_visible_sorted(&hidden_rows_sorted, r1, r2),
            hidden_cols.first_visible_in(c1, c2),
        ) {
            if (vr, vc) != (r1, c1) {
                merge_origin_to_visible.entry((r1, c1)).or_insert((vr, vc));
            }
            active_merges.push(([r1, r2, c1, c2], (vr, vc)));
        }
    }

    let mut out = Vec::new();
    push_xlsb_record(&mut out, BRT_BEGIN_SHEET, &[]);
    push_xlsb_record(&mut out, BRT_BEGIN_SHEET_DATA, &[]);

    let mut current_row: Option<u32> = None;
    let mut current_row_hidden = false;
    let mut current_row_hdr_raw: Option<&[u8]> = None;
    let mut current_row_hdr_has_hidden_bit = false;
    let mut current_row_emitted = false;
    let mut emitted_hidden_row_hdrs: HashSet<u32> = HashSet::new();
    let mut emitted_merge_origins: HashSet<(u32, u32)> = HashSet::new();
    let mut kept_rows: BTreeSet<u32> = BTreeSet::new();
    let mut min_kept_col: Option<u32> = None;
    let mut max_kept_col: u32 = 0;
    let mut true_min_col: Option<u32> = None;
    let mut true_max_col: u32 = 0;
    let mut truncated_rows = false;
    let mut truncated_cols = false;

    let mut sst_remap: HashMap<u32, u32> = HashMap::new();
    let mut isolated_sst = Vec::new();

    // Pass 2 (slicing pass): every valid record was already charged to `work_records` in Pass 1;
    // every cell record is charged against `work_cells` before visibility checks.
    let mut pos = 0usize;
    loop {
        let record = match xlsb_record_at(sheet_bytes, pos) {
            Ok(Some(rec)) => rec,
            Ok(None) => break,
            Err(_) => return Ok(IsolatedSliceOutcome::Unreadable),
        };
        let (rec_id, payload, raw, next) = record;
        pos = next;

        match rec_id {
            BRT_ROW_HDR => {
                if payload.len() < 12 {
                    return Ok(IsolatedSliceOutcome::Unreadable);
                }
                let rw = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
                if rw >= XLSB_MAX_ROWS {
                    current_row = None;
                    current_row_hdr_raw = None;
                    current_row_hdr_has_hidden_bit = false;
                    current_row_emitted = false;
                    continue;
                }
                let hdr_has_hidden_bit = payload[11] & 0x10 != 0;
                current_row = Some(rw);
                current_row_hidden = hdr_has_hidden_bit || hidden_rows.contains(&rw);
                current_row_hdr_raw = Some(raw);
                current_row_hdr_has_hidden_bit = hdr_has_hidden_bit;
                current_row_emitted = false;
                if current_row_hidden && vml.anchor_rows.contains(&rw) {
                    if hdr_has_hidden_bit {
                        out.extend_from_slice(raw);
                    } else {
                        push_hidden_xlsb_row_hdr(&mut out, rw);
                    }
                    current_row_emitted = true;
                    emitted_hidden_row_hdrs.insert(rw);
                }
            }
            BRT_COL_INFO | BRT_MERGE_CELL => {}
            BRT_CELL_RK | BRT_CELL_ERROR | BRT_CELL_BOOL | BRT_CELL_REAL | BRT_CELL_ST
            | BRT_CELL_ISST | BRT_CELL_RSTRING | BRT_FMLA_STRING | BRT_FMLA_NUM | BRT_FMLA_BOOL
            | BRT_FMLA_ERROR => {
                *work_cells += 1;
                if *work_cells > MAX_LEGACY_WORK_CELLS {
                    return Err(TerminalOutcome::ResourceCap {
                        code: "legacy_workbook_cell_cap",
                        message: format!(
                            "legacy workbook exceeded {MAX_LEGACY_WORK_CELLS} cell work cap"
                        ),
                    });
                }
                if payload.len() < 8 {
                    return Ok(IsolatedSliceOutcome::Unreadable);
                }
                let Some(rw) = current_row else {
                    continue;
                };
                let col = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
                if col >= XLSB_MAX_COLS {
                    continue;
                }
                let Some((eff_row, eff_col, is_relocated)) = effective_cell_pos(
                    rw,
                    col,
                    &hidden_rows,
                    &hidden_cols,
                    &merge_origin_to_visible,
                ) else {
                    continue;
                };
                let is_blank = match rec_id {
                    BRT_CELL_ISST => {
                        if payload.len() < 12 {
                            return Ok(IsolatedSliceOutcome::Unreadable);
                        }
                        let isst =
                            u32::from_le_bytes([payload[8], payload[9], payload[10], payload[11]])
                                as usize;
                        sst_items.get(isst).is_none_or(|&(_, _, blank)| blank)
                    }
                    BRT_CELL_ST | BRT_FMLA_STRING => is_xlsb_wide_string_blank(payload, 8),
                    BRT_CELL_RSTRING => is_xlsb_wide_string_blank(payload, 9),
                    BRT_CELL_BOOL | BRT_FMLA_BOOL => payload.get(8).is_none_or(|&v| v > 1),
                    BRT_CELL_ERROR | BRT_FMLA_ERROR => {
                        payload.get(8).is_none_or(|&c| !is_known_biff_error_code(c))
                    }
                    _ => false,
                };
                if is_blank {
                    continue;
                }

                if !kept_rows.contains(&eff_row) {
                    if kept_rows.len() >= STOP_NON_EMPTY_ROWS {
                        truncated_rows = true;
                        break;
                    }
                    kept_rows.insert(eff_row);
                }

                true_min_col = Some(true_min_col.map_or(eff_col, |m| m.min(eff_col)));
                true_max_col = true_max_col.max(eff_col);
                let cand_min = min_kept_col.map_or(eff_col, |m| m.min(eff_col));
                let cand_max = max_kept_col.max(eff_col);
                if hidden_cols.visible_span(cand_min, cand_max) > (MAX_PREVIEW_COLS + 1) as u32 {
                    truncated_cols = true;
                    continue;
                }
                min_kept_col = Some(cand_min);
                max_kept_col = cand_max;

                if is_relocated {
                    emitted_merge_origins.insert((rw, col));
                }

                if !current_row_emitted {
                    if current_row_hidden {
                        if current_row_hdr_has_hidden_bit && let Some(hdr_raw) = current_row_hdr_raw
                        {
                            out.extend_from_slice(hdr_raw);
                        } else {
                            push_hidden_xlsb_row_hdr(&mut out, rw);
                        }
                        emitted_hidden_row_hdrs.insert(rw);
                    } else if let Some(hdr_raw) = current_row_hdr_raw {
                        out.extend_from_slice(hdr_raw);
                    }
                    current_row_emitted = true;
                }

                if rec_id == BRT_CELL_ISST {
                    let old_isst =
                        u32::from_le_bytes([payload[8], payload[9], payload[10], payload[11]]);
                    let new_isst = if let Some(&mapped) = sst_remap.get(&old_isst) {
                        mapped
                    } else if let (Some(raw_sst), Some(&(s, e, _))) =
                        (sst_bytes, sst_items.get(old_isst as usize))
                    {
                        let mapped = sst_remap.len() as u32;
                        sst_remap.insert(old_isst, mapped);
                        isolated_sst.extend_from_slice(&raw_sst[s..e]);
                        mapped
                    } else {
                        continue;
                    };
                    let mut rewritten = [0u8; 12];
                    rewritten[..8].copy_from_slice(&payload[..8]);
                    rewritten[8..12].copy_from_slice(&new_isst.to_le_bytes());
                    push_xlsb_record(&mut out, BRT_CELL_ISST, &rewritten);
                } else {
                    out.extend_from_slice(raw);
                }
            }
            _ => {}
        }
    }

    // Emit any remaining hidden VML anchor row headers collected in Pass 1 (e.g., rows with no
    // cells or located after the 7-row cutoff) so `anydoc` always filters hidden-row checkboxes.
    let mut pending_vml_rows: Vec<u32> = hidden_vml_row_hdrs
        .keys()
        .copied()
        .filter(|rw| !emitted_hidden_row_hdrs.contains(rw))
        .collect();
    pending_vml_rows.sort_unstable();
    for rw in pending_vml_rows {
        if let Some(raw) = hidden_vml_row_hdrs.get(&rw) {
            out.extend_from_slice(raw);
            emitted_hidden_row_hdrs.insert(rw);
        }
    }

    for &(r, c) in &vml.anchor_cells {
        if merge_origin_to_visible.contains_key(&(r, c)) {
            emitted_merge_origins.insert((r, c));
        }
    }

    let has_visible_vml = vml.anchor_cells.iter().any(|&(r, c)| {
        r < XLSB_MAX_ROWS
            && c < XLSB_MAX_COLS
            && ((!hidden_rows.contains(&r) && !hidden_cols.is_hidden(c))
                || merge_origin_to_visible.contains_key(&(r, c)))
    });
    if kept_rows.is_empty() && !has_visible_vml {
        return Ok(IsolatedSliceOutcome::Empty);
    }

    push_xlsb_record(&mut out, BRT_END_SHEET_DATA, &[]);
    for col_raw in col_info_raws {
        out.extend_from_slice(col_raw);
    }

    let mut pop_min_r: Option<u32> = kept_rows.first().copied();
    let mut pop_max_r: Option<u32> = kept_rows.last().copied();
    let mut pop_min_c: Option<u32> = min_kept_col;
    let mut pop_max_c: Option<u32> = min_kept_col.map(|_| max_kept_col);

    for &(r, c) in &vml.anchor_cells {
        if r < XLSB_MAX_ROWS
            && c < XLSB_MAX_COLS
            && let Some((eff_r, eff_c, _)) =
                effective_cell_pos(r, c, &hidden_rows, &hidden_cols, &merge_origin_to_visible)
        {
            pop_min_r = Some(pop_min_r.map_or(eff_r, |m| m.min(eff_r)));
            pop_max_r = Some(pop_max_r.map_or(eff_r, |m| m.max(eff_r)));
            pop_min_c = Some(pop_min_c.map_or(eff_c, |m| m.min(eff_c)));
            pop_max_c = Some(pop_max_c.map_or(eff_c, |m| m.max(eff_c)));
            true_min_col = Some(true_min_col.map_or(eff_c, |m| m.min(eff_c)));
            true_max_col = true_max_col.max(eff_c);
        }
    }

    let is_touching_merge = |r1: u32, r2: u32, c1: u32, c2: u32| -> bool {
        emitted_merge_origins.contains(&(r1, c1))
            || matches!(
                (pop_min_r, pop_max_r, pop_min_c, pop_max_c),
                (Some(min_r), Some(max_r), Some(min_c), Some(max_c))
                    if r1 <= max_r && r2 >= min_r && c1 <= max_c && c2 >= min_c
            )
    };

    let mut min_vis_col = pop_min_c;
    let mut min_vis_row = pop_min_r;
    for &([r1, r2, c1, c2], (vr, vc)) in &active_merges {
        if !is_touching_merge(r1, r2, c1, c2) {
            continue;
        }
        true_min_col = Some(true_min_col.map_or(vc, |m| m.min(vc)));
        true_max_col = true_max_col.max(c2);
        if let Some(max_c) = pop_max_c {
            if vc < min_vis_col.unwrap_or(vc)
                && hidden_cols.visible_span(vc, max_c) <= (MAX_PREVIEW_COLS + 1) as u32
            {
                min_vis_col = Some(vc);
            }
        } else {
            min_vis_col = Some(min_vis_col.map_or(vc, |m| m.min(vc)));
        }
        if let Some(max_r) = pop_max_r {
            if vr < min_vis_row.unwrap_or(vr)
                && visible_row_span(&hidden_rows_sorted, vr, max_r) <= STOP_NON_EMPTY_ROWS as u32
            {
                min_vis_row = Some(vr);
            }
        } else {
            min_vis_row = Some(min_vis_row.map_or(vr, |m| m.min(vr)));
        }
    }

    let max_allowed_col = min_vis_col.map(|min_c| {
        hidden_cols.nth_visible_col_from(min_c, MAX_PREVIEW_COLS + 1, XLSB_MAX_COLS - 1)
    });
    let max_allowed_row = min_vis_row.map(|min_r| {
        let from_min = nth_visible_row_from(
            min_r,
            STOP_NON_EMPTY_ROWS,
            &hidden_rows_sorted,
            XLSB_MAX_ROWS - 1,
        );
        match pop_max_r {
            Some(max_r) if max_r > min_r => {
                let extra = STOP_NON_EMPTY_ROWS.saturating_sub(kept_rows.len());
                let from_max = nth_visible_row_from(
                    max_r,
                    extra.saturating_add(1),
                    &hidden_rows_sorted,
                    XLSB_MAX_ROWS - 1,
                );
                from_min.max(from_max)
            }
            _ => from_min,
        }
    });

    for &([r1, r2, c1, c2], (vr, vc)) in &active_merges {
        if !is_touching_merge(r1, r2, c1, c2) {
            continue;
        }
        let max_r = max_allowed_row.unwrap_or(vr);
        let max_c = max_allowed_col.unwrap_or(vc);
        if emitted_merge_origins.contains(&(r1, c1)) {
            let cr2 = r2.min(max_r).max(vr);
            let cc2 = c2.min(max_c).max(vc);
            if r2 > cr2 && first_visible_sorted(&hidden_rows_sorted, cr2 + 1, r2).is_some() {
                truncated_rows = true;
            }
            if c2 > cc2 && hidden_cols.first_visible_in(cc2 + 1, c2).is_some() {
                truncated_cols = true;
            }
            if r1 != cr2 || c1 != cc2 {
                let mut mp = [0u8; 16];
                mp[0..4].copy_from_slice(&r1.to_le_bytes());
                mp[4..8].copy_from_slice(&cr2.to_le_bytes());
                mp[8..12].copy_from_slice(&c1.to_le_bytes());
                mp[12..16].copy_from_slice(&cc2.to_le_bytes());
                push_xlsb_record(&mut out, BRT_MERGE_CELL, &mp);
            }
        } else {
            let min_r = min_vis_row.unwrap_or(vr);
            let min_c = min_vis_col.unwrap_or(vc);
            let cr1 = vr.max(min_r);
            let cr2 = r2.min(max_r);
            let cc1 = vc.max(min_c);
            let cc2 = c2.min(max_c);
            if cr1 > vr
                || (r2 > cr2 && first_visible_sorted(&hidden_rows_sorted, cr2 + 1, r2).is_some())
            {
                truncated_rows = true;
            }
            if cc1 > vc || (c2 > cc2 && hidden_cols.first_visible_in(cc2 + 1, c2).is_some()) {
                truncated_cols = true;
            }
            if cr1 <= cr2 && cc1 <= cc2 && (cr1 != cr2 || cc1 != cc2) {
                let mut mp = [0u8; 16];
                mp[0..4].copy_from_slice(&cr1.to_le_bytes());
                mp[4..8].copy_from_slice(&cr2.to_le_bytes());
                mp[8..12].copy_from_slice(&cc1.to_le_bytes());
                mp[12..16].copy_from_slice(&cc2.to_le_bytes());
                push_xlsb_record(&mut out, BRT_MERGE_CELL, &mp);
            }
        }
    }
    push_xlsb_record(&mut out, BRT_END_SHEET, &[]);

    let observed_col_span = true_min_col
        .map(|min_c| hidden_cols.visible_span(min_c, true_max_col) as usize)
        .unwrap_or(0);

    Ok(IsolatedSliceOutcome::Ready {
        sheet_bytes: out,
        isolated_sst: (!isolated_sst.is_empty()).then_some(isolated_sst),
        truncated_rows,
        truncated_cols,
        observed_col_span,
    })
}

/// Builds a tiny valid 1-sheet `.xlsb` OPC ZIP in memory for `anydoc`.
///
/// Accepts `date1904`, sheet name, bounded worksheet BIFF12 stream, optional `styles.bin`,
/// optional compacted per-sheet `sharedStrings.bin`, and preserved bounded VML drawing part
/// payloads (`vml_parts`). When `vml_parts` is non-empty, emits `xl/worksheets/_rels/sheet1.bin.rels`,
/// writes each VML part at `xl/drawings/vmlDrawing{N}.vml`, and registers the `vml` content
/// type in `[Content_Types].xml`. Returns serialized ZIP bytes or [`TerminalOutcome::LegacyFailure`].
fn build_isolated_xlsb_zip(
    date1904: bool,
    sheet_name: &str,
    sheet_bytes: &[u8],
    styles_bytes: Option<&[u8]>,
    sst_bytes: Option<&[u8]>,
    vml_parts: &[Vec<u8>],
) -> Result<Vec<u8>, TerminalOutcome> {
    const NS_CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
    const NS_PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const NS_R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";

    let mut wb_bin = Vec::new();
    let mut prop = u32::from(date1904).to_le_bytes().to_vec();
    prop.extend_from_slice(&0u32.to_le_bytes());
    prop.extend(encode_xlsb_wstr(""));
    push_xlsb_record(&mut wb_bin, BRT_WB_PROP, &prop);

    let mut bundle = Vec::new();
    bundle.extend_from_slice(&0u32.to_le_bytes()); // hsState = visible
    bundle.extend_from_slice(&1u32.to_le_bytes()); // iTabID = 1
    bundle.extend(encode_xlsb_wstr("rId1"));
    bundle.extend(encode_xlsb_wstr(sheet_name));
    push_xlsb_record(&mut wb_bin, BRT_BUNDLE_SH, &bundle);

    let mut wb_rels = format!(
        r#"<Relationship Id="rId1" Type="{NS_R}/worksheet" Target="worksheets/sheet1.bin"/>"#
    );
    if styles_bytes.is_some() {
        wb_rels.push_str(&format!(
            r#"<Relationship Id="rId90" Type="{NS_R}/styles" Target="styles.bin"/>"#
        ));
    }
    if sst_bytes.is_some() {
        wb_rels.push_str(&format!(
            r#"<Relationship Id="rId91" Type="{NS_R}/sharedStrings" Target="sharedStrings.bin"/>"#
        ));
    }
    let wb_rels_xml = format!(
        r#"<?xml version="1.0"?><Relationships xmlns="{NS_PKG}">{wb_rels}</Relationships>"#
    );
    let root_rels_xml = format!(
        r#"<?xml version="1.0"?><Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="xl/workbook.bin"/></Relationships>"#
    );
    let vml_ct = if vml_parts.is_empty() {
        ""
    } else {
        r#"<Default Extension="vml" ContentType="application/vnd.openxmlformats-officedocument.vmlDrawing"/>"#
    };
    let ct_xml = format!(
        r#"<?xml version="1.0"?><Types xmlns="{NS_CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="bin" ContentType="application/octet-stream"/>{vml_ct}<Override PartName="/xl/workbook.bin" ContentType="application/vnd.ms-excel.sheet.binary.macroEnabled.main"/></Types>"#
    );

    let mut cursor = Cursor::new(Vec::new());
    {
        let mut zip = zip::ZipWriter::new(&mut cursor);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        let mut add = |name: &str, body: &[u8]| -> Result<(), TerminalOutcome> {
            zip.start_file(name, opts)
                .map_err(|err| TerminalOutcome::LegacyFailure {
                    code: "legacy_workbook_isolate_failed",
                    message: sanitize_diagnostic_message(&format!(
                        "failed to start isolated XLSB ZIP entry: {err}"
                    )),
                })?;
            zip.write_all(body)
                .map_err(|err| TerminalOutcome::LegacyFailure {
                    code: "legacy_workbook_isolate_failed",
                    message: sanitize_diagnostic_message(&format!(
                        "failed to write isolated XLSB ZIP entry: {err}"
                    )),
                })
        };
        add("[Content_Types].xml", ct_xml.as_bytes())?;
        add("_rels/.rels", root_rels_xml.as_bytes())?;
        add("xl/workbook.bin", &wb_bin)?;
        add("xl/_rels/workbook.bin.rels", wb_rels_xml.as_bytes())?;
        add("xl/worksheets/sheet1.bin", sheet_bytes)?;
        if let Some(styles) = styles_bytes {
            add("xl/styles.bin", styles)?;
        }
        if let Some(sst) = sst_bytes {
            add("xl/sharedStrings.bin", sst)?;
        }
        if !vml_parts.is_empty() {
            let mut sh_rels = String::new();
            for (idx, vml_bytes) in vml_parts.iter().enumerate() {
                let num = idx + 1;
                sh_rels.push_str(&format!(
                    r#"<Relationship Id="rId{num}" Type="{VML_DRAWING_REL}" Target="../drawings/vmlDrawing{num}.vml"/>"#
                ));
                add(&format!("xl/drawings/vmlDrawing{num}.vml"), vml_bytes)?;
            }
            let sh_rels_xml = format!(
                r#"<?xml version="1.0"?><Relationships xmlns="{NS_PKG}">{sh_rels}</Relationships>"#
            );
            add(
                "xl/worksheets/_rels/sheet1.bin.rels",
                sh_rels_xml.as_bytes(),
            )?;
        }
        zip.finish().map_err(|err| TerminalOutcome::LegacyFailure {
            code: "legacy_workbook_isolate_failed",
            message: sanitize_diagnostic_message(&format!(
                "failed to finish isolated XLSB ZIP: {err}"
            )),
        })?;
    }
    Ok(cursor.into_inner())
}

/// Core ADR-002 monotonic pairing, preview slicing, selection filtering, and omission builder.
///
/// Accepts the sheet directory, `anydoc` blocks, workbook format, pre-identified unreadable
/// 1-based sheet ordinals, and optional caller-selected 1-based ordinals. Returns
/// [`LegacyWorkbookPreviewResult`]. Performs no I/O and cannot fail.
fn pair_directory_with_anydoc_blocks_with_context(
    directory: &WorkbookSheetDirectory,
    blocks: &[Block],
    format: LegacyWorkbookFormat,
    unreadable_indices: &HashSet<usize>,
    selected_ordinals: Option<&[usize]>,
) -> LegacyWorkbookPreviewResult {
    let selected_set: Option<BTreeSet<usize>> =
        selected_ordinals.map(|ords| ords.iter().copied().collect());
    let is_selected =
        |index: usize| -> bool { selected_set.as_ref().is_none_or(|set| set.contains(&index)) };

    // Case-insensitive directory name frequency map across all decodable entries (including hidden/chart).
    let mut name_positions: HashMap<String, Vec<usize>> = HashMap::new();
    for (pos, entry) in directory.entries.iter().enumerate() {
        if entry.is_undecodable_placeholder() {
            continue;
        }
        name_positions
            .entry(normalize_sheet_name(&entry.name))
            .or_default()
            .push(pos);
    }

    let mut ambiguous_indices: HashSet<usize> = HashSet::new();
    for positions in name_positions.values() {
        if positions.len() > 1 {
            for &pos in positions {
                ambiguous_indices.insert(directory.entries[pos].index);
            }
        }
    }

    // Count headings and tables to evaluate the exact bare lone-table direct-bind rule.
    let heading_count = blocks
        .iter()
        .filter(|b| matches!(b, Block::Heading { .. }))
        .count();
    let table_count = blocks
        .iter()
        .filter(|b| matches!(b, Block::Table(_)))
        .count();

    let mut paired: HashMap<usize, BoundedSheetPreview> = HashMap::new();
    let mut non_monotonic_omissions: HashMap<usize, SheetOmission> = HashMap::new();
    let mut empty_table_indices: HashSet<usize> = HashSet::new();
    let mut extra_omissions: Vec<SheetOmission> = Vec::new();
    let mut last_matched_index = 0usize;
    let mut pending_heading: Option<String> = None;

    if directory.entries.is_empty() {
        if table_count > 0 {
            extra_omissions.push(SheetOmission {
                sheet_index: 0,
                sheet_name: None,
                reason: SheetOmissionReason::MissingDirectory,
                message: format!(
                    "extracted {table_count} table(s) cannot be attributed without a workbook sheet directory"
                ),
            });
        }
    } else {
        for block in blocks {
            match block {
                Block::Heading { content, .. } => {
                    pending_heading = Some(inlines_to_plain_text(content));
                }
                Block::Table(table) => {
                    if let Some(heading_name) = pending_heading.take() {
                        let norm = normalize_sheet_name(&heading_name);
                        match name_positions.get(&norm) {
                            None => {
                                extra_omissions.push(SheetOmission {
                                    sheet_index: 0,
                                    sheet_name: Some(heading_name),
                                    reason: SheetOmissionReason::UnmatchedTable,
                                    message: "extracted sheet heading does not match any workbook directory entry"
                                        .to_owned(),
                                });
                            }
                            Some(positions) if positions.len() > 1 => {
                                // Duplicate case-insensitive names are never guessed; per-entry
                                // AmbiguousName omissions are emitted below for each directory entry.
                            }
                            Some(positions) => {
                                let entry = &directory.entries[positions[0]];
                                if entry.index <= last_matched_index {
                                    non_monotonic_omissions.entry(entry.index).or_insert_with(
                                        || SheetOmission {
                                            sheet_index: entry.index,
                                            sheet_name: Some(entry.name.clone()),
                                            reason: SheetOmissionReason::NonMonotonicOrder,
                                            message: format!(
                                                "extracted sheet '{}' (ordinal {}) appeared out of monotonic directory order after ordinal {last_matched_index}",
                                                entry.name, entry.index
                                            ),
                                        },
                                    );
                                } else if entry.visibility != SheetVisibility::Visible
                                    || entry.kind == SheetKind::Chart
                                {
                                    extra_omissions.push(SheetOmission {
                                        sheet_index: entry.index,
                                        sheet_name: Some(entry.name.clone()),
                                        reason: SheetOmissionReason::UnmatchedTable,
                                        message: format!(
                                            "table matched non-visible or non-worksheet directory entry '{}' (ordinal {})",
                                            entry.name, entry.index
                                        ),
                                    });
                                } else {
                                    last_matched_index = entry.index;
                                    match slice_anydoc_table(entry, table, format) {
                                        Some(preview) => {
                                            paired.insert(entry.index, preview);
                                        }
                                        None => {
                                            empty_table_indices.insert(entry.index);
                                        }
                                    }
                                }
                            }
                        }
                    } else if heading_count == 0 && table_count == 1 && directory.entries.len() == 1
                    {
                        let entry = &directory.entries[0];
                        if entry.visibility == SheetVisibility::Visible
                            && entry.kind != SheetKind::Chart
                        {
                            last_matched_index = entry.index;
                            match slice_anydoc_table(entry, table, format) {
                                Some(preview) => {
                                    paired.insert(entry.index, preview);
                                }
                                None => {
                                    empty_table_indices.insert(entry.index);
                                }
                            }
                        } else {
                            extra_omissions.push(SheetOmission {
                                sheet_index: entry.index,
                                sheet_name: Some(entry.name.clone()),
                                reason: SheetOmissionReason::UnmatchedTable,
                                message: format!(
                                    "bare table cannot bind to non-visible or non-worksheet entry '{}' (ordinal {})",
                                    entry.name, entry.index
                                ),
                            });
                        }
                    } else {
                        extra_omissions.push(SheetOmission {
                            sheet_index: 0,
                            sheet_name: None,
                            reason: SheetOmissionReason::UnmatchedTable,
                            message: format!(
                                "bare unheaded table cannot be unambiguously bound across {} workbook directory entries",
                                directory.entries.len()
                            ),
                        });
                    }
                }
                _ => {}
            }
        }
    }

    let mut previews = Vec::new();
    let mut omissions = Vec::new();
    let mut any_truncated = false;

    for entry in &directory.entries {
        if !is_selected(entry.index) {
            continue;
        }
        if let Some(preview) = paired.remove(&entry.index) {
            any_truncated |= preview.truncated_rows || preview.truncated_cols;
            previews.push(preview);
            continue;
        }
        if let Some(omission) = non_monotonic_omissions.remove(&entry.index) {
            omissions.push(omission);
            continue;
        }
        if ambiguous_indices.contains(&entry.index) {
            omissions.push(SheetOmission {
                sheet_index: entry.index,
                sheet_name: Some(entry.name.clone()),
                reason: SheetOmissionReason::AmbiguousName,
                message: format!(
                    "sheet '{}' (ordinal {}) shares a duplicate case-insensitive directory name and cannot be unambiguously paired",
                    entry.name, entry.index
                ),
            });
            continue;
        }
        let (reason, detail) = classify_unpaired_entry(
            entry,
            unreadable_indices.contains(&entry.index),
            empty_table_indices.contains(&entry.index),
        );
        omissions.push(SheetOmission {
            sheet_index: entry.index,
            sheet_name: (!entry.name.is_empty()).then(|| entry.name.clone()),
            reason,
            message: detail,
        });
    }

    // Record out-of-range selected ordinals explicitly if the caller asked for them.
    if let Some(selected) = &selected_set {
        let known_indices: HashSet<usize> = directory.entries.iter().map(|e| e.index).collect();
        for &ord in selected {
            if !known_indices.contains(&ord) {
                omissions.push(SheetOmission {
                    sheet_index: ord,
                    sheet_name: None,
                    reason: SheetOmissionReason::MissingDirectory,
                    message: format!(
                        "selected sheet ordinal {ord} is outside the {}-entry workbook directory",
                        directory.entries.len()
                    ),
                });
            }
        }
    }

    // Attach unmatched/global table omissions when full workbook was requested, or when they
    // directly reference a selected ordinal, or when a bare table prevented pairing a selected sheet.
    let had_unmatched = !extra_omissions.is_empty();
    for omission in extra_omissions {
        if selected_set.is_none() || omission.sheet_index == 0 || is_selected(omission.sheet_index)
        {
            omissions.push(omission);
        }
    }

    let partial =
        any_truncated || !omissions.is_empty() || (selected_set.is_none() && had_unmatched);

    LegacyWorkbookPreviewResult {
        directory: directory.clone(),
        previews,
        omissions,
        partial,
        engine: LEGACY_SHEET_ENGINE,
        anydoc_calls: 0,
        capped: false,
        terminal_cap: None,
        budget_exhausted: false,
    }
}

/// Classifies an unpaired workbook directory entry into its accurate [`SheetOmissionReason`].
///
/// Accepts the directory entry and flags indicating whether its substream/part was detected
/// unreadable or yielded an all-blank table. Returns `(SheetOmissionReason, String)`.
/// Performs no I/O and cannot fail.
fn classify_unpaired_entry(
    entry: &SheetDirectoryEntry,
    is_unreadable: bool,
    had_empty_table: bool,
) -> (SheetOmissionReason, String) {
    match entry.visibility {
        SheetVisibility::Hidden => (
            SheetOmissionReason::Hidden,
            format!(
                "sheet '{}' (ordinal {}) is hidden and omitted from preview",
                entry.name, entry.index
            ),
        ),
        SheetVisibility::VeryHidden => (
            SheetOmissionReason::VeryHidden,
            format!(
                "sheet '{}' (ordinal {}) is veryHidden and omitted from preview",
                entry.name, entry.index
            ),
        ),
        SheetVisibility::Visible => match entry.kind {
            SheetKind::Chart => (
                SheetOmissionReason::Chart,
                format!(
                    "chart sheet '{}' (ordinal {}) has no tabular cells and is omitted from preview",
                    entry.name, entry.index
                ),
            ),
            SheetKind::Macro | SheetKind::Dialog | SheetKind::Unknown => (
                SheetOmissionReason::Unreadable,
                format!(
                    "non-worksheet entry '{}' (ordinal {}) is not readable as a tabular worksheet",
                    entry.name, entry.index
                ),
            ),
            SheetKind::Worksheet if is_unreadable => (
                SheetOmissionReason::Unreadable,
                format!(
                    "worksheet '{}' (ordinal {}) substream or target part could not be read",
                    entry.name, entry.index
                ),
            ),
            SheetKind::Worksheet => {
                let note = if had_empty_table {
                    "contained only blank cells"
                } else {
                    "contained no non-empty rows"
                };
                (
                    SheetOmissionReason::Empty,
                    format!(
                        "worksheet '{}' (ordinal {}) {note} and is omitted from preview",
                        entry.name, entry.index
                    ),
                )
            }
        },
    }
}

/// Slices one `anydoc::model::Table` into a [`BoundedSheetPreview`] enforcing at most
/// [`MAX_PREVIEW_ROWS`] non-empty rows and [`MAX_PREVIEW_COLS`] columns per row.
///
/// Accepts the owning [`SheetDirectoryEntry`], parsed [`Table`], and [`LegacyWorkbookFormat`].
/// Emits merged cell origins once and leaves covered slots empty. Preserves explicit header
/// rows and filters out whitespace-only body rows. Pads ragged retained rows to a rectangular
/// width `<= MAX_PREVIEW_COLS`. Returns `Some(BoundedSheetPreview)` or `None` when the table
/// contains zero retained non-empty rows. Performs no I/O and cannot fail.
fn slice_anydoc_table(
    entry: &SheetDirectoryEntry,
    table: &Table,
    format: LegacyWorkbookFormat,
) -> Option<BoundedSheetPreview> {
    let mut retained_rows: Vec<Vec<String>> = Vec::with_capacity(MAX_PREVIEW_ROWS);
    let mut truncated_rows = false;
    let mut truncated_cols = false;
    let mut total_observed_rows = 0usize;
    let mut total_observed_cols = 0usize;

    for (row_idx, grid_row) in table.grid.iter().enumerate() {
        let mut row_cells: Vec<String> = Vec::with_capacity(grid_row.len());
        for slot in grid_row {
            match slot {
                CellSlot::Origin(cell) => row_cells.push(extract_blocks_plain_text(&cell.blocks)),
                CellSlot::Covered { .. } => row_cells.push(String::new()),
            }
        }
        let has_content = row_cells.iter().any(|cell| !cell.trim().is_empty());
        let is_header = row_idx < table.header_rows;
        if !has_content && !is_header {
            continue;
        }
        // Skip an all-blank header row if it is literally empty with no non-blank cells at all
        // and nothing follows; preserve header rows that have content or accompany data rows.
        total_observed_rows += 1;
        total_observed_cols = total_observed_cols.max(row_cells.len());

        if retained_rows.len() < MAX_PREVIEW_ROWS {
            if row_cells.len() > MAX_PREVIEW_COLS {
                truncated_cols = true;
                row_cells.truncate(MAX_PREVIEW_COLS);
            }
            retained_rows.push(row_cells);
        } else {
            truncated_rows = true;
        }
    }

    if retained_rows.is_empty()
        || retained_rows
            .iter()
            .all(|row| row.iter().all(|cell| cell.trim().is_empty()))
    {
        return None;
    }

    let width = retained_rows.iter().map(Vec::len).max().unwrap_or(0);
    for row in &mut retained_rows {
        if row.len() < width {
            row.resize(width, String::new());
        }
    }

    Some(BoundedSheetPreview {
        sheet_index: entry.index,
        sheet_name: entry.name.clone(),
        source_part: format.source_part(entry.index),
        rows: retained_rows,
        truncated_rows,
        truncated_cols,
        total_observed_rows,
        total_observed_cols,
    })
}

/// Flattens one cell's `anydoc` block slice into plain cell text.
///
/// Accepts a slice of [`Block`] items inside a `CellSlot::Origin`. Joins multiple blocks
/// with `'\n'` without panicking on nested lists, blockquotes, code, or formulas. Performs
/// no I/O and cannot fail.
fn extract_blocks_plain_text(blocks: &[Block]) -> String {
    let mut parts = Vec::new();
    for block in blocks {
        let text = extract_single_block_text(block);
        if !text.is_empty() {
            parts.push(text);
        }
    }
    parts.join("\n")
}

/// Flattens one [`Block`] into plain text for tabular cell previews.
///
/// Accepts a [`Block`] reference. Returns its plain text representation. Performs no I/O.
fn extract_single_block_text(block: &Block) -> String {
    match block {
        Block::Paragraph(inlines)
        | Block::Heading {
            content: inlines, ..
        } => inlines_to_plain_text(inlines),
        Block::CodeBlock { text, .. } | Block::Math(text) => text.clone(),
        Block::BlockQuote(inner) => extract_blocks_plain_text(inner),
        Block::List(list) => list
            .items
            .iter()
            .map(|item| extract_blocks_plain_text(&item.blocks))
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        Block::Table(nested) => nested
            .grid
            .iter()
            .map(|row| {
                row.iter()
                    .map(|slot| match slot {
                        CellSlot::Origin(cell) => extract_blocks_plain_text(&cell.blocks),
                        CellSlot::Covered { .. } => String::new(),
                    })
                    .collect::<Vec<_>>()
                    .join("\t")
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Block::Rule => String::new(),
    }
}

/// Normalizes a workbook sheet name for case-insensitive matching consistent with `anydoc`.
///
/// Accepts a raw sheet name string. Strips layout invisibles and control characters,
/// normalizes NBSP and line breaks to ASCII space, and applies Unicode lowercasing.
/// Performs no I/O and cannot fail.
fn normalize_sheet_name(name: &str) -> String {
    let mut cleaned = String::with_capacity(name.len());
    let mut chars = name.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\u{00A0}' => cleaned.push(' '),
            '\u{00AD}' | '\u{200B}' | '\u{FEFF}' => {}
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                cleaned.push(' ');
            }
            '\n' => cleaned.push(' '),
            c if c.is_control() && c != '\t' => {}
            c => cleaned.push(c),
        }
    }
    cleaned.to_lowercase()
}

/// Reports whether a bounded archive or `legacy_office` error message represents a resource cap.
///
/// Accepts a raw error message slice. Returns `true` for physical, entry-count, declared-expansion,
/// per-entry read, expanded-read, or size-overflow caps. Performs no I/O and cannot fail.
fn is_cap_error_message(error: &str) -> bool {
    error.contains("cap exceeded")
        || error.contains("exceeds byte cap")
        || error.contains("expanded beyond byte cap")
        || error.contains("exceeds read cap")
        || error.contains("size overflow")
}

/// Maps a bounded directory-inspection error string into an ADR-004 [`TerminalOutcome`].
///
/// Accepts the raw error message from `legacy_office`. Classifies physical, expansion,
/// per-member byte/read, and entry-count caps as [`TerminalOutcome::ResourceCap`],
/// duplicate/traversal ZIP errors as [`TerminalOutcome::AdmissionRejected`], and structural
/// workbook failures as [`TerminalOutcome::LegacyFailure`]. Performs no I/O and cannot fail.
fn classify_directory_error(error: String) -> TerminalOutcome {
    let sanitized = sanitize_diagnostic_message(&error);
    if is_cap_error_message(&error) {
        TerminalOutcome::ResourceCap {
            code: "legacy_workbook_resource_cap",
            message: sanitized,
        }
    } else if error.contains("duplicate ZIP entry") || error.contains("path traversal") {
        TerminalOutcome::AdmissionRejected {
            code: "legacy_workbook_admission_rejected",
            message: sanitized,
        }
    } else {
        TerminalOutcome::LegacyFailure {
            code: "legacy_workbook_directory_failed",
            message: sanitized,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anydoc::model::{Cell, Inline, TableKind};

    fn make_entry(
        index: usize,
        name: &str,
        visibility: SheetVisibility,
        kind: SheetKind,
    ) -> SheetDirectoryEntry {
        SheetDirectoryEntry {
            index,
            name: name.to_owned(),
            visibility,
            kind,
        }
    }

    fn make_table(rows: &[&[&str]]) -> Table {
        let cell_rows: Vec<Vec<Cell>> = rows
            .iter()
            .map(|r| {
                r.iter()
                    .map(|val| Cell::from_inlines(vec![Inline::plain(*val)]))
                    .collect()
            })
            .collect();
        Table::from_rows(cell_rows, usize::from(!rows.is_empty()), TableKind::Data)
    }

    #[test]
    fn single_sheet_bare_table_binds_only_for_one_entry_directory() {
        let single_dir = WorkbookSheetDirectory {
            entries: vec![make_entry(
                1,
                "SingleBudget",
                SheetVisibility::Visible,
                SheetKind::Worksheet,
            )],
            encrypted: EncryptionState::None,
        };
        let blocks = vec![Block::Table(make_table(&[&["Key", "Val"], &["A", "10"]]))];
        let res = pair_directory_with_anydoc_blocks(&single_dir, &blocks);
        assert!(!res.partial);
        assert!(res.omissions.is_empty());
        assert_eq!(res.previews.len(), 1);
        assert_eq!(res.previews[0].sheet_index, 1);
        assert_eq!(res.previews[0].sheet_name, "SingleBudget");
        assert_eq!(res.previews[0].rows.len(), 2);

        // Two-entry directory must reject a bare lone table (never guess!).
        let two_dir = WorkbookSheetDirectory {
            entries: vec![
                make_entry(
                    1,
                    "VisibleOne",
                    SheetVisibility::Visible,
                    SheetKind::Worksheet,
                ),
                make_entry(
                    2,
                    "HiddenTwo",
                    SheetVisibility::Hidden,
                    SheetKind::Worksheet,
                ),
            ],
            encrypted: EncryptionState::None,
        };
        let rej = pair_directory_with_anydoc_blocks(&two_dir, &blocks);
        assert!(rej.partial);
        assert!(rej.previews.is_empty());
        assert!(
            rej.omissions
                .iter()
                .any(|o| o.reason == SheetOmissionReason::UnmatchedTable)
        );
    }

    #[test]
    fn duplicate_case_insensitive_names_and_non_monotonic_order_are_rejected() {
        // Duplicate case-insensitive names ("Report" and "report").
        let dup_dir = WorkbookSheetDirectory {
            entries: vec![
                make_entry(1, "Report", SheetVisibility::Visible, SheetKind::Worksheet),
                make_entry(2, "report", SheetVisibility::Visible, SheetKind::Worksheet),
            ],
            encrypted: EncryptionState::None,
        };
        let dup_blocks = vec![
            Block::heading(2, vec![Inline::plain("Report")]),
            Block::Table(make_table(&[&["Col"], &["1"]])),
        ];
        let dup_res = pair_directory_with_anydoc_blocks(&dup_dir, &dup_blocks);
        assert!(dup_res.partial);
        assert!(dup_res.previews.is_empty());
        assert_eq!(dup_res.omissions.len(), 2);
        assert!(
            dup_res
                .omissions
                .iter()
                .all(|o| o.reason == SheetOmissionReason::AmbiguousName)
        );

        // Non-monotonic order: Sheet 3 followed by Sheet 1.
        let mono_dir = WorkbookSheetDirectory {
            entries: vec![
                make_entry(1, "Alpha", SheetVisibility::Visible, SheetKind::Worksheet),
                make_entry(2, "Beta", SheetVisibility::Visible, SheetKind::Worksheet),
                make_entry(3, "Gamma", SheetVisibility::Visible, SheetKind::Worksheet),
            ],
            encrypted: EncryptionState::None,
        };
        let mono_blocks = vec![
            Block::heading(2, vec![Inline::plain("Gamma")]),
            Block::Table(make_table(&[&["H"], &["G1"]])),
            Block::heading(2, vec![Inline::plain("Alpha")]),
            Block::Table(make_table(&[&["H"], &["A1"]])),
        ];
        let mono_res = pair_directory_with_anydoc_blocks(&mono_dir, &mono_blocks);
        assert!(mono_res.partial);
        assert_eq!(mono_res.previews.len(), 1);
        assert_eq!(mono_res.previews[0].sheet_index, 3);
        assert_eq!(mono_res.previews[0].sheet_name, "Gamma");
        assert!(
            mono_res.omissions.iter().any(|o| {
                o.sheet_index == 1 && o.reason == SheetOmissionReason::NonMonotonicOrder
            })
        );
    }

    #[test]
    fn merged_cells_emit_origin_once_and_leave_covered_slots_empty() {
        let dir = WorkbookSheetDirectory {
            entries: vec![make_entry(
                1,
                "Merged",
                SheetVisibility::Visible,
                SheetKind::Worksheet,
            )],
            encrypted: EncryptionState::None,
        };
        let table = Table {
            grid: vec![
                vec![
                    CellSlot::Origin(Cell::spanning(
                        vec![Block::Paragraph(vec![Inline::plain("SpanHeader")])],
                        2,
                        1,
                    )),
                    CellSlot::Covered {
                        origin_row: 0,
                        origin_col: 0,
                    },
                    CellSlot::Origin(Cell::from_inlines(vec![Inline::plain("Third")])),
                ],
                vec![
                    CellSlot::Origin(Cell::from_inlines(vec![Inline::plain("A")])),
                    CellSlot::Origin(Cell::from_inlines(vec![Inline::plain("B")])),
                    CellSlot::Origin(Cell::from_inlines(vec![Inline::plain("C")])),
                ],
            ],
            header_rows: 1,
            kind: TableKind::Data,
        };

        let res = pair_directory_with_anydoc_blocks(&dir, &[Block::Table(table)]);
        assert!(!res.partial);
        assert_eq!(res.previews[0].rows[0], vec!["SpanHeader", "", "Third"]);
        assert_eq!(res.previews[0].rows[1], vec!["A", "B", "C"]);
    }

    #[test]
    fn hidden_col_ranges_merge_and_compute_visible_spans() {
        let mut ranges = HiddenColRanges::default();
        ranges.push(5, 7, 255);
        ranges.push(0, 0, 255);
        ranges.push(1, 2, 255);
        ranges.push(6, 10, 255);
        ranges.finalize();

        assert!(ranges.is_hidden(0));
        assert!(ranges.is_hidden(1));
        assert!(ranges.is_hidden(2));
        assert!(!ranges.is_hidden(3));
        assert!(!ranges.is_hidden(4));
        assert!(ranges.is_hidden(5));
        assert!(ranges.is_hidden(10));
        assert!(!ranges.is_hidden(11));
        assert_eq!(ranges.count_hidden_in(0, 11), 9);
        assert_eq!(ranges.visible_span(0, 11), 3);
        assert_eq!(ranges.visible_span(3, 4), 2);
        // Visible columns: 3 (1st), 4 (2nd), 11 (3rd), 12 (4th), ...
        assert_eq!(ranges.nth_visible_col_from(0, 1, 255), 3);
        assert_eq!(ranges.nth_visible_col_from(0, 2, 255), 4);
        assert_eq!(ranges.nth_visible_col_from(0, 3, 255), 11);
        assert_eq!(ranges.nth_visible_col_from(3, 3, 255), 11);
        assert_eq!(ranges.nth_visible_col_from(4, 2, 255), 11);
        assert_eq!(ranges.nth_visible_col_from(0, 500, 255), 255);

        // No hidden cols: 257th visible col from 0 is 256.
        let mut empty = HiddenColRanges::default();
        empty.finalize();
        assert_eq!(empty.nth_visible_col_from(0, 257, XLSB_MAX_COLS - 1), 256);

        // Single hidden col 0: 257th visible col from 1 (and from 0) is 257.
        let mut col0 = HiddenColRanges::default();
        col0.push(0, 0, XLSB_MAX_COLS - 1);
        col0.finalize();
        assert_eq!(col0.nth_visible_col_from(1, 257, XLSB_MAX_COLS - 1), 257);
        assert_eq!(col0.nth_visible_col_from(0, 257, XLSB_MAX_COLS - 1), 257);

        // Row visibility helpers over sorted deduplicated hidden rows.
        let hidden_rows = [0u32, 2, 3, 6];
        // Visible rows: 1 (1st), 4 (2nd), 5 (3rd), 7 (4th), 8 (5th)
        assert_eq!(visible_row_span(&hidden_rows, 0, 8), 5);
        assert_eq!(nth_visible_row_from(0, 1, &hidden_rows, 100), 1);
        assert_eq!(nth_visible_row_from(0, 2, &hidden_rows, 100), 4);
        assert_eq!(nth_visible_row_from(0, 3, &hidden_rows, 100), 5);
        assert_eq!(nth_visible_row_from(0, 4, &hidden_rows, 100), 7);
        assert_eq!(nth_visible_row_from(1, 4, &hidden_rows, 100), 7);
        assert_eq!(nth_visible_row_from(0, 7, &[], 100), 6);
        assert_eq!(nth_visible_row_from(0, 200, &hidden_rows, 100), 100);
    }

    #[test]
    fn clamp_preview_for_memory_bounds_giant_cells_while_preserving_truncation_signal() {
        let mut preview = BoundedSheetPreview {
            sheet_index: 1,
            sheet_name: "Giant".to_owned(),
            source_part: "xl/workbook.bin#sheet/1".to_owned(),
            rows: vec![
                vec!["A".repeat(MAX_UNIT_CHARS + 5_000)],
                vec!["TrailingRow".to_owned()],
            ],
            truncated_rows: false,
            truncated_cols: false,
            total_observed_rows: 2,
            total_observed_cols: 1,
        };
        clamp_preview_for_memory(&mut preview);
        let total_chars: usize = preview
            .rows
            .iter()
            .map(|r| r.iter().map(|c| c.chars().count()).sum::<usize>())
            .sum();
        assert_eq!(total_chars, MAX_UNIT_CHARS + 1);
        assert_eq!(preview.rows.len(), 1);
    }

    #[test]
    fn clamp_preview_for_memory_replaces_rows_at_exact_row_boundary() {
        // Row 0 fills `MAX_UNIT_CHARS + 1` chars exactly; Row 1 must be dropped rather than
        // left untouched when `used >= limit` triggers at `r_idx > 0`.
        let mut preview = BoundedSheetPreview {
            sheet_index: 1,
            sheet_name: "ExactBoundary".to_owned(),
            source_part: "xl/workbook.bin#sheet/1".to_owned(),
            rows: vec![
                vec!["B".repeat(MAX_UNIT_CHARS + 1)],
                vec!["MustNotSurvive".to_owned()],
                vec!["AlsoDropped".to_owned()],
            ],
            truncated_rows: false,
            truncated_cols: false,
            total_observed_rows: 3,
            total_observed_cols: 1,
        };
        clamp_preview_for_memory(&mut preview);
        assert_eq!(preview.rows.len(), 1);
        assert_eq!(preview.rows[0][0].chars().count(), MAX_UNIT_CHARS + 1);
        assert_eq!(preview_char_count(&preview), MAX_UNIT_CHARS + 1);
    }

    #[test]
    fn legacy_document_budget_separates_per_unit_char_cap_from_token_budget() {
        let mut budget = LegacyDocumentBudget::new(None, Some(100));
        let giant_two_token = BoundedSheetPreview {
            sheet_index: 1,
            sheet_name: "GiantOne".to_owned(),
            source_part: "xl/workbook.bin#sheet/1".to_owned(),
            rows: vec![vec!["x".repeat(40_000), "y".repeat(30_000)]],
            truncated_rows: false,
            truncated_cols: false,
            total_observed_rows: 1,
            total_observed_cols: 2,
        };
        budget.charge_preview(&giant_two_token);
        assert!(
            !budget.is_exhausted(),
            "per-unit MAX_UNIT_CHARS truncation must not exhaust ample token budget (remaining_tokens={:?})",
            budget.state.remaining_tokens
        );
        assert!(budget.state.remaining_chars > 0);
        assert!(budget.state.remaining_tokens.is_some_and(|rem| rem > 0));
    }

    #[test]
    fn retention_and_isolation_caps_and_zip_error_classification_preserve_resource_cap() {
        let mut retained = 0usize;
        assert!(charge_retained_chars(&mut retained, MAX_LEGACY_TOTAL_RETAINED_CHARS).is_ok());
        assert!(matches!(
            charge_retained_chars(&mut retained, 1),
            Err(TerminalOutcome::ResourceCap {
                code: "legacy_workbook_retention_cap",
                ..
            })
        ));

        let mut isolated = 0usize;
        assert!(charge_isolated_copy_bytes(&mut isolated, MAX_LEGACY_ISOLATED_BYTES).is_ok());
        assert!(matches!(
            charge_isolated_copy_bytes(&mut isolated, 1),
            Err(TerminalOutcome::ResourceCap {
                code: "legacy_workbook_isolation_cap",
                ..
            })
        ));

        for cap_msg in [
            "ZIP part xl/worksheets/sheet2.bin exceeds byte cap",
            "ZIP part xl/styles.bin expanded beyond byte cap",
            "failed to read XLSB workbook part: ZIP expanded entry exceeds read cap",
            "ZIP total-uncompressed-bytes cap exceeded",
            "ZIP size overflow",
        ] {
            let outcome = classify_directory_error(cap_msg.to_owned());
            assert!(
                outcome.is_resource_cap(),
                "expected ResourceCap for {cap_msg:?}, got {outcome:?}"
            );
        }

        let vml = br#"<xml xmlns:x="urn:schemas-microsoft-com:office:excel">
            <x:ClientData ObjectType="Checkbox"><x:Anchor>2, 0, 5, 0, 3, 0, 6, 0</x:Anchor></x:ClientData>
            <x:Row>9</x:Row>
        </xml>"#;
        let summary = collect_vml_anchor_summary(&[vml.to_vec()]);
        assert!(summary.anchor_rows.contains(&5));
        assert!(summary.anchor_rows.contains(&9));
        assert_eq!(summary.anchor_cells, vec![(5, 2)]);
    }
}
