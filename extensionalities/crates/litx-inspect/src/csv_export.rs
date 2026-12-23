//! Module: glassbox-inspect full spreadsheet-to-CSV export (.numbers, .xlsx, .xlsm, .xlsb, .xls, .ods, .csv, .tsv).
//! File: csv_export.rs.
//! Responsibility: Export full tabular spreadsheet sheets to RFC 4180 CSV without the
//! 6-row Markdown preview ceiling while preserving Glassbox's physical-size, ZIP-bomb,
//! encryption, metadata-admission, and output-budget safety boundaries across native
//! pinned files and WASM/byte transports.

use crate::archive::{Archive, ArchiveError};
use crate::hashing::HashPolicy;
use crate::office_admission::{
    check_encryption_readiness, map_archive_error, sanitize_diagnostic_message,
};
use crate::reports::{Diagnostic, DiagnosticSeverity, NativeSelection, OperationStatus};
use crate::selection::SelectionPlan;
use crate::validate_logical_filename;
use quick_xml::events::Event;
use quick_xml::{Reader, XmlVersion};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Seek};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

/// Maximum worksheets processed in one OOXML workbook.
const MAX_CSV_SHEETS: usize = 4_096;
/// Maximum cumulative decompressed XML bytes read across an OOXML workbook (64 MiB).
const MAX_CSV_CUMULATIVE_XML_BYTES: u64 = 64 << 20;
/// Maximum shared-string table entries retained from `xl/sharedStrings.xml`.
const MAX_SHARED_STRINGS: usize = 250_000;
/// Maximum cumulative string bytes retained from `xl/sharedStrings.xml` (16 MiB).
const MAX_SHARED_STRING_BYTES: usize = 16 << 20;
/// Maximum non-empty cells retained per worksheet.
const MAX_CSV_CELLS_PER_SHEET: usize = 250_000;
/// Maximum cumulative non-empty cells retained across a workbook.
const MAX_CSV_TOTAL_CELLS: usize = 250_000;
/// Maximum 0-based row count emitted per worksheet.
const MAX_CSV_ROWS_PER_SHEET: usize = 250_000;
/// Maximum 0-based column count emitted per worksheet (Excel `XFD` limit).
const MAX_CSV_COLS_PER_SHEET: usize = 16_384;
/// Maximum total serialized CSV output bytes across all exported sheets (16 MiB).
pub const MAX_CSV_OUTPUT_BYTES: usize = 16 << 20;
/// Maximum cumulative retained cell-text bytes materialized across an OOXML workbook (16 MiB).
pub const MAX_CSV_RETAINED_TEXT_BYTES: usize = 16 << 20;
/// Maximum shared-formula master definitions tracked per worksheet.
const MAX_SHARED_FORMULAS: usize = 65_536;
/// Maximum XML events scanned per OOXML part before stopping safely.
const MAX_CSV_XML_EVENTS_PER_PART: usize = 2_000_000;
/// Maximum bytes retained for one cell value or formula string (64 KiB).
const MAX_CELL_TEXT_BYTES: usize = 65_536;
/// Maximum Excel worksheet row count (1-based `1..=1_048_576`).
const MAX_EXCEL_ROWS: usize = 1_048_576;

/// Optional output-budget caps for [`extract_csv_bytes_with_budget`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CsvExportBudget {
    /// Optional maximum UTF-8 characters emitted across exported CSV sheets.
    pub max_chars: Option<usize>,
    /// Optional maximum whitespace-delimited tokens emitted across exported CSV sheets.
    pub max_tokens: Option<usize>,
    /// Optional maximum total CSV output bytes (clamped to [`MAX_CSV_OUTPUT_BYTES`]).
    pub max_output_bytes: Option<usize>,
}

/// One exported worksheet serialized as RFC 4180 CSV.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CsvSheet {
    /// Original 1-based worksheet ordinal in workbook order.
    pub index: usize,
    /// Worksheet display name.
    pub name: String,
    /// Total exported data rows.
    pub rows: usize,
    /// Maximum column count across exported rows.
    pub cols: usize,
    /// RFC 4180 CSV text payload.
    pub csv: String,
}

/// Complete result of a spreadsheet CSV export operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CsvExport {
    /// Selected exported sheets in ascending 1-based source order.
    pub sheets: Vec<CsvSheet>,
    /// Total worksheets observed in the workbook before `--pages` filtering.
    pub total_sheets: usize,
    /// Whether any cap or member warning left export coverage partial.
    pub truncated: bool,
    /// Content-free operational warnings.
    pub warnings: Vec<String>,
}

impl CsvExport {
    /// Renders stdout CSV output: pure RFC 4180 CSV for one sheet, or `# Sheet N: <name>`
    /// comment headers separating multiple sheets.
    pub fn render_stdout(&self) -> String {
        if self.sheets.len() == 1 {
            return self.sheets[0].csv.clone();
        }
        let mut out = String::new();
        for (i, sheet) in self.sheets.iter().enumerate() {
            if i > 0 && !out.ends_with('\n') {
                out.push('\n');
            }
            if i > 0 {
                out.push('\n');
            }
            out.push_str(&format!("# Sheet {}: {}\n", sheet.index, sheet.name));
            out.push_str(&sheet.csv);
        }
        out
    }

    /// Operation status mapped to Glassbox exit codes (`Complete` -> 0, `Partial` -> 2).
    pub fn status(&self) -> OperationStatus {
        if self.truncated {
            OperationStatus::Partial
        } else {
            OperationStatus::Complete
        }
    }
}

/// Typed failure classifying unsupported formats, confirmed encryption, selection errors, or parse errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvExportError {
    pub status: OperationStatus,
    pub code: &'static str,
    pub message: String,
}

impl std::fmt::Display for CsvExportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for CsvExportError {}

/// Exports a spreadsheet file on disk to full RFC 4180 CSV without reopening pathnames unsafely.
///
/// Enforces regular-file admission and a bounded `MAX_PHYSICAL_BYTES + 1` stream read so
/// concurrently growing files can never exhaust memory.
#[cfg(not(target_arch = "wasm32"))]
pub fn extract_csv(path: &Path, selection: &NativeSelection) -> Result<CsvExport, CsvExportError> {
    let pinned = crate::hashing::admit_regular_file(path).map_err(|e| CsvExportError {
        status: OperationStatus::Failed,
        code: "input_admission_failed",
        message: format!("failed to admit regular file for CSV export: {e:?}"),
    })?;
    if pinned.len() > crate::binary::MAX_PHYSICAL_BYTES {
        return Err(CsvExportError {
            status: OperationStatus::Failed,
            code: "input_too_large",
            message: "input exceeds 256 MiB physical byte cap for CSV export".to_owned(),
        });
    }
    let filename = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| CsvExportError {
            status: OperationStatus::Failed,
            code: "invalid_filename",
            message: "input path has no valid UTF-8 filename".to_owned(),
        })?;
    let file = pinned.try_clone_rewound().map_err(|e| CsvExportError {
        status: OperationStatus::Failed,
        code: "source_clone_failed",
        message: format!("failed to rewind admitted file handle: {e}"),
    })?;
    let mut bytes = Vec::with_capacity((pinned.len() as usize).min(4 << 20));
    file.take(crate::binary::MAX_PHYSICAL_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| CsvExportError {
            status: OperationStatus::Failed,
            code: "input_read_failed",
            message: format!("failed to read admitted file: {e}"),
        })?;
    if bytes.len() as u64 > crate::binary::MAX_PHYSICAL_BYTES {
        return Err(CsvExportError {
            status: OperationStatus::Failed,
            code: "input_too_large",
            message: "input exceeds 256 MiB physical byte cap for CSV export".to_owned(),
        });
    }
    extract_csv_bytes(&bytes, filename, selection)
}

/// Exports full spreadsheet sheets from borrowed bytes (native and `wasm32`) to RFC 4180 CSV.
///
/// Supports `.numbers`, `.xlsx`, `.xlsm`, `.xlsb`, `.xls`, `.ods`, `.csv`, and `.tsv`.
/// Confirmed encrypted workbooks, failed metadata admission, and unsafe ZIP containers stop
/// immediately before any decoder runs.
pub fn extract_csv_bytes(
    bytes: &[u8],
    filename: &str,
    selection: &NativeSelection,
) -> Result<CsvExport, CsvExportError> {
    extract_csv_bytes_with_budget(bytes, filename, selection, CsvExportBudget::default())
}

/// Exports full spreadsheet sheets from borrowed bytes with explicit output-budget caps.
///
/// Accepts raw `bytes`, a logical `filename`, a 1-based [`NativeSelection`], and a
/// [`CsvExportBudget`] limiting emitted bytes, characters, and whitespace tokens. Enforces
/// metadata admission, encryption checks, and strict ZIP-bomb auditing before decoding.
pub fn extract_csv_bytes_with_budget(
    bytes: &[u8],
    filename: &str,
    selection: &NativeSelection,
    budget: CsvExportBudget,
) -> Result<CsvExport, CsvExportError> {
    let valid_name = validate_logical_filename(filename).map_err(|msg| CsvExportError {
        status: OperationStatus::Failed,
        code: "invalid_filename",
        message: msg,
    })?;
    if bytes.len() as u64 > crate::binary::MAX_PHYSICAL_BYTES {
        return Err(CsvExportError {
            status: OperationStatus::Failed,
            code: "input_too_large",
            message: "input exceeds 256 MiB physical byte cap for CSV export".to_owned(),
        });
    }

    let meta = crate::metadata::inspect_bytes_with_policy(
        bytes,
        valid_name,
        HashPolicy::SampledAboveThreshold,
    );
    if let Err(outcome) = check_encryption_readiness(meta.metadata.encryption) {
        return Err(CsvExportError {
            status: OperationStatus::Failed,
            code: outcome.code(),
            message: outcome.message().to_owned(),
        });
    }
    if meta.metadata.status == OperationStatus::Failed {
        return Err(metadata_failed_error(&meta.metadata.diagnostics));
    }

    let mut warnings = Vec::new();
    forward_metadata_warnings(&meta.metadata.diagnostics, &mut warnings);

    let ext = crate::detect::extension_from_basename(valid_name);
    let detected_type = crate::detect::bucket_to_format_type(&meta.metadata.format.bucket);
    if (meta.metadata.format.basis == "bytes" || meta.metadata.format.disagreement)
        && !matches!(detected_type, "spreadsheets" | "tabular_data")
    {
        return Err(CsvExportError {
            status: OperationStatus::Unsupported,
            code: "csv_unsupported_format",
            message: format!(
                "CSV export rejected confirmed non-spreadsheet content (`{detected_type}`) with filename extension `{}`",
                if ext.is_empty() { "unknown" } else { &ext }
            ),
        });
    }
    let mime = meta.metadata.format.detected_mime.as_deref().unwrap_or("");
    let kind = classify_spreadsheet_kind(&ext, mime).ok_or_else(|| CsvExportError {
        status: OperationStatus::Unsupported,
        code: "csv_unsupported_format",
        message: format!(
            "CSV export supports .numbers, .xlsx, .xlsm, .xlsb, .xls, .ods, .csv, and .tsv (got `{}`)",
            if ext.is_empty() { "unknown" } else { &ext }
        ),
    })?;
    let max_retained_bytes = retained_text_byte_cap(budget);

    match kind {
        SpreadsheetKind::Xlsx => {
            let (mut archive, _) = Archive::audit_bytes(bytes).map_err(archive_error_to_csv)?;
            extract_xlsx_direct(&mut archive, selection, budget, warnings)
        }
        SpreadsheetKind::Numbers => {
            let (mut archive, _) = Archive::audit_bytes(bytes).map_err(archive_error_to_csv)?;
            let (tables, num_warnings, truncated) =
                crate::iwork_native::extract_numbers_full_tables(&mut archive).map_err(|e| {
                    CsvExportError {
                        status: OperationStatus::Failed,
                        code: "numbers_decode_failed",
                        message: e,
                    }
                })?;
            for w in num_warnings {
                push_unique_warning(&mut warnings, w);
            }
            let raw_tables: Vec<NamedTable> = tables
                .into_iter()
                .map(|t| (t.display_name(), t.rows))
                .collect();
            finalize_table_export(raw_tables, selection, budget, warnings, truncated)
        }
        SpreadsheetKind::Xlsb => {
            let _ = Archive::audit_bytes(bytes).map_err(archive_error_to_csv)?;
            let (tables, any_warnings, truncated) =
                extract_anydoc_tables(bytes, anydoc::Format::Excel, max_retained_bytes)?;
            for w in any_warnings {
                push_unique_warning(&mut warnings, w);
            }
            finalize_table_export(tables, selection, budget, warnings, truncated)
        }
        SpreadsheetKind::Xls => {
            let (tables, any_warnings, truncated) =
                extract_anydoc_tables(bytes, anydoc::Format::Excel, max_retained_bytes)?;
            for w in any_warnings {
                push_unique_warning(&mut warnings, w);
            }
            finalize_table_export(tables, selection, budget, warnings, truncated)
        }
        SpreadsheetKind::Ods => {
            let _ = Archive::audit_bytes(bytes).map_err(archive_error_to_csv)?;
            let (tables, any_warnings, truncated) =
                extract_anydoc_tables(bytes, anydoc::Format::Ods, max_retained_bytes)?;
            for w in any_warnings {
                push_unique_warning(&mut warnings, w);
            }
            finalize_table_export(tables, selection, budget, warnings, truncated)
        }
        SpreadsheetKind::Csv | SpreadsheetKind::Tsv => {
            let delimiter = if kind == SpreadsheetKind::Tsv {
                b'\t'
            } else {
                b','
            };
            let (rows, csv_warnings, truncated) =
                parse_delimited_rows(bytes, delimiter, max_retained_bytes)?;
            for w in csv_warnings {
                push_unique_warning(&mut warnings, w);
            }
            finalize_table_export(
                vec![(valid_name.to_owned(), rows)],
                selection,
                budget,
                warnings,
                truncated,
            )
        }
    }
}

/// Supported spreadsheet format families for CSV export dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpreadsheetKind {
    Numbers,
    Xlsx,
    Xlsb,
    Xls,
    Ods,
    Csv,
    Tsv,
}

/// Resolves the concrete [`SpreadsheetKind`] preferring confirmed MIME over filename extension.
///
/// Generic container MIMEs (`application/zip`, `text/plain`, etc.) fall through to the
/// normalized filename extension. Returns `None` for unsupported formats.
fn classify_spreadsheet_kind(ext: &str, mime: &str) -> Option<SpreadsheetKind> {
    if mime.eq_ignore_ascii_case("application/vnd.apple.numbers") {
        return Some(SpreadsheetKind::Numbers);
    }
    if mime
        .eq_ignore_ascii_case("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        || mime.eq_ignore_ascii_case("application/vnd.ms-excel.sheet.macroEnabled.12")
    {
        return Some(SpreadsheetKind::Xlsx);
    }
    if mime.eq_ignore_ascii_case("application/vnd.ms-excel.sheet.binary.macroEnabled.12") {
        return Some(SpreadsheetKind::Xlsb);
    }
    if mime.eq_ignore_ascii_case("application/vnd.ms-excel") {
        return Some(SpreadsheetKind::Xls);
    }
    if mime.eq_ignore_ascii_case("application/vnd.oasis.opendocument.spreadsheet") {
        return Some(SpreadsheetKind::Ods);
    }
    if mime.eq_ignore_ascii_case("text/tab-separated-values") {
        return Some(SpreadsheetKind::Tsv);
    }
    if mime.eq_ignore_ascii_case("text/csv") {
        return Some(SpreadsheetKind::Csv);
    }
    match ext {
        "numbers" => Some(SpreadsheetKind::Numbers),
        "xlsx" | "xlsm" => Some(SpreadsheetKind::Xlsx),
        "xlsb" => Some(SpreadsheetKind::Xlsb),
        "xls" => Some(SpreadsheetKind::Xls),
        "ods" => Some(SpreadsheetKind::Ods),
        "tsv" => Some(SpreadsheetKind::Tsv),
        "csv" => Some(SpreadsheetKind::Csv),
        _ => None,
    }
}

/// Converts a failed metadata admission report into a fail-closed [`CsvExportError`].
fn metadata_failed_error(diagnostics: &[Diagnostic]) -> CsvExportError {
    let detail = diagnostics
        .iter()
        .find(|d| d.severity == DiagnosticSeverity::Error)
        .or_else(|| diagnostics.first())
        .map(|d| format!("{}: {}", d.code, sanitize_diagnostic_message(&d.message)))
        .unwrap_or_else(|| "metadata admission failed before CSV export".to_owned());
    CsvExportError {
        status: OperationStatus::Failed,
        code: "metadata_admission_failed",
        message: detail,
    }
}

/// Maps a strict ZIP audit [`ArchiveError`] to a content-free [`CsvExportError`].
fn archive_error_to_csv(err: ArchiveError) -> CsvExportError {
    let outcome = map_archive_error(err);
    CsvExportError {
        status: outcome.operation_status(false),
        code: outcome.code(),
        message: outcome.message().to_owned(),
    }
}

/// Appends deduplicated warning/error diagnostics from metadata admission into `warnings`.
fn forward_metadata_warnings(diagnostics: &[Diagnostic], warnings: &mut Vec<String>) {
    for diag in diagnostics {
        if matches!(
            diag.severity,
            DiagnosticSeverity::Warning | DiagnosticSeverity::Error
        ) {
            let msg = sanitize_diagnostic_message(&diag.message);
            let entry = if msg.is_empty() {
                diag.code.clone()
            } else {
                format!("{}: {msg}", diag.code)
            };
            push_unique_warning(warnings, entry);
        }
    }
}

/// Appends `warning` to `warnings` if an identical entry is not already present.
fn push_unique_warning(warnings: &mut Vec<String>, warning: String) {
    if !warning.is_empty() && !warnings.iter().any(|existing| existing == &warning) {
        warnings.push(warning);
    }
}

/// Tracks cumulative byte, character, and token budgets across serialized CSV output.
struct OutputBudgetTracker {
    max_bytes: usize,
    max_chars: Option<usize>,
    max_tokens: Option<usize>,
    used_bytes: usize,
    used_chars: usize,
    used_tokens: usize,
    truncated: bool,
}

impl OutputBudgetTracker {
    /// Initializes a tracker clamped to [`MAX_CSV_OUTPUT_BYTES`].
    fn new(budget: CsvExportBudget) -> Self {
        let max_bytes = budget
            .max_output_bytes
            .map_or(MAX_CSV_OUTPUT_BYTES, |b| b.min(MAX_CSV_OUTPUT_BYTES));
        Self {
            max_bytes,
            max_chars: budget.max_chars,
            max_tokens: budget.max_tokens,
            used_bytes: 0,
            used_chars: 0,
            used_tokens: 0,
            truncated: false,
        }
    }

    /// Attempts to charge `chunk` against the active budgets, returning `false` on overflow.
    fn try_consume(&mut self, chunk: &str) -> bool {
        if self.truncated {
            return false;
        }
        let next_bytes = self.used_bytes.saturating_add(chunk.len());
        if next_bytes > self.max_bytes {
            self.truncated = true;
            return false;
        }
        let next_chars = if self.max_chars.is_some() {
            let c = self.used_chars.saturating_add(chunk.chars().count());
            if self.max_chars.is_some_and(|lim| c > lim) {
                self.truncated = true;
                return false;
            }
            c
        } else {
            self.used_chars
        };
        let next_tokens = if self.max_tokens.is_some() {
            let t = self
                .used_tokens
                .saturating_add(chunk.split_whitespace().count());
            if self.max_tokens.is_some_and(|lim| t > lim) {
                self.truncated = true;
                return false;
            }
            t
        } else {
            self.used_tokens
        };
        self.used_bytes = next_bytes;
        self.used_chars = next_chars;
        self.used_tokens = next_tokens;
        true
    }
}

/// Applies `--pages` selection and output-budgeted RFC 4180 serialization to pre-extracted tables.
fn finalize_table_export(
    raw_tables: Vec<NamedTable>,
    selection: &NativeSelection,
    budget: CsvExportBudget,
    mut warnings: Vec<String>,
    mut truncated: bool,
) -> Result<CsvExport, CsvExportError> {
    let total_sheets = raw_tables.len();
    let plan = SelectionPlan::new(selection, total_sheets as u64).map_err(|e| CsvExportError {
        status: OperationStatus::Failed,
        code: "invalid_selection",
        message: e,
    })?;

    let mut tracker = OutputBudgetTracker::new(budget);
    let mut sheets = Vec::new();
    for (idx, (name, rows)) in raw_tables.into_iter().enumerate() {
        let one_based = idx + 1;
        if !plan.contains(one_based as u64) {
            continue;
        }
        if tracker.truncated {
            break;
        }
        let (csv_text, emitted_rows, emitted_cols) = serialize_rows_bounded(&rows, &mut tracker)?;
        sheets.push(CsvSheet {
            index: one_based,
            name,
            rows: emitted_rows,
            cols: emitted_cols,
            csv: csv_text,
        });
    }
    if tracker.truncated {
        truncated = true;
        push_unique_warning(&mut warnings, "csv_output_truncated".to_owned());
    }
    Ok(CsvExport {
        sheets,
        total_sheets,
        truncated,
        warnings,
    })
}

/// One ordered `<sheet>` declaration parsed from `xl/workbook.xml`.
struct WorkbookSheetEntry {
    name: String,
    rel_id: String,
}

/// One `<Relationship>` entry parsed from `xl/_rels/workbook.xml.rels`.
struct WorkbookRel {
    rel_type: String,
    target: String,
    is_external: bool,
}

/// Computes the cumulative retained cell-text byte ceiling for workbook parsing.
///
/// Enforces [`MAX_CSV_RETAINED_TEXT_BYTES`] natively and tightens the ceiling when a caller
/// supplies `max_output_bytes` or `max_chars`, leaving headroom for UTF-8 multi-byte encoding
/// and RFC 4180 CSV quoting. Does not clamp by `max_tokens` because a single whitespace-free
/// token has no fixed byte-length bound; final CSV serialization enforces exact `max_tokens`.
fn retained_text_byte_cap(budget: CsvExportBudget) -> usize {
    let mut cap = budget
        .max_output_bytes
        .map_or(MAX_CSV_RETAINED_TEXT_BYTES, |b| {
            b.min(MAX_CSV_RETAINED_TEXT_BYTES)
        });
    if let Some(max_chars) = budget.max_chars {
        let char_cap = max_chars.saturating_mul(4).saturating_add(4_096);
        cap = cap.min(char_cap);
    }
    cap
}

/// Sparse 0-based worksheet grid populated during one streaming XML pass.
struct SparseSheetGrid {
    rows: BTreeMap<usize, BTreeMap<usize, String>>,
    max_row: usize,
    max_col: usize,
    non_empty_cells: usize,
    retained_text_bytes: usize,
    uncached_formulas: usize,
    orphaned_shared_formulas: usize,
    retained_text_capped: bool,
    truncated: bool,
}

/// Direct bounded OOXML (`.xlsx`/`.xlsm`) CSV reader operating on an audited ZIP archive.
///
/// Resolves workbook sheets in exact workbook order via `xl/workbook.xml` and
/// `xl/_rels/workbook.xml.rels`, loads `xl/sharedStrings.xml` boundedly, and streams only
/// selected worksheets with full XML entity decoding and uncached formula recovery.
fn extract_xlsx_direct<R: Read + Seek>(
    archive: &mut Archive<R>,
    selection: &NativeSelection,
    budget: CsvExportBudget,
    mut warnings: Vec<String>,
) -> Result<CsvExport, CsvExportError> {
    let workbook_part =
        crate::spreadsheet::resolve_canonical_ooxml_workbook_part(archive, "xl/workbook.xml");
    let mut cumulative_xml_bytes = 0u64;
    let workbook_xml = read_bounded_xml_part(archive, &workbook_part, &mut cumulative_xml_bytes)?
        .ok_or_else(|| CsvExportError {
        status: OperationStatus::Failed,
        code: "workbook_parse_failed",
        message: format!("missing OOXML workbook part `{workbook_part}`"),
    })?;
    let (sheet_entries, sheets_capped) = parse_workbook_sheets(&workbook_xml)?;
    let mut truncated = sheets_capped;
    if sheets_capped {
        push_unique_warning(&mut warnings, "workbook_sheet_cap_exceeded".to_owned());
    }
    let total_sheets = sheet_entries.len();
    let plan = SelectionPlan::new(selection, total_sheets as u64).map_err(|e| CsvExportError {
        status: OperationStatus::Failed,
        code: "invalid_selection",
        message: e,
    })?;

    let rels_part = rels_path_for_part(&workbook_part);
    let rels_xml = read_bounded_xml_part(archive, &rels_part, &mut cumulative_xml_bytes)?
        .ok_or_else(|| CsvExportError {
            status: OperationStatus::Failed,
            code: "workbook_parse_failed",
            message: format!("missing OOXML workbook relationships part `{rels_part}`"),
        })?;
    let rels = parse_workbook_rels(&rels_xml)?;

    let (shared_strings, sst_truncated) =
        load_shared_strings(archive, &workbook_part, &rels, &mut cumulative_xml_bytes)?;
    if sst_truncated {
        truncated = true;
        push_unique_warning(&mut warnings, "shared_strings_truncated".to_owned());
    }

    let mut tracker = OutputBudgetTracker::new(budget);
    let max_retained_text_bytes = retained_text_byte_cap(budget);
    let mut total_retained_text_bytes = 0usize;
    let mut total_cells = 0usize;
    let mut sheets = Vec::new();
    for (idx, entry) in sheet_entries.into_iter().enumerate() {
        let one_based = idx + 1;
        if !plan.contains(one_based as u64) {
            continue;
        }
        if tracker.truncated {
            break;
        }
        if total_retained_text_bytes >= max_retained_text_bytes {
            truncated = true;
            push_unique_warning(&mut warnings, "csv_retained_text_cap_exceeded".to_owned());
            push_unique_warning(&mut warnings, "csv_output_truncated".to_owned());
            break;
        }
        let Some(rel) = rels.get(&entry.rel_id) else {
            truncated = true;
            push_unique_warning(
                &mut warnings,
                format!("sheet `{}` missing workbook relationship", entry.name),
            );
            continue;
        };
        if rel.is_external || is_non_tabular_sheet_rel(&rel.rel_type) {
            push_unique_warning(
                &mut warnings,
                format!("sheet `{}` is non-tabular and was omitted", entry.name),
            );
            continue;
        }
        let target_part = match crate::office::resolve_part(&workbook_part, &rel.target) {
            Ok(p) => p,
            Err(_) => {
                truncated = true;
                push_unique_warning(
                    &mut warnings,
                    format!("sheet `{}` has an unsafe relationship target", entry.name),
                );
                continue;
            }
        };
        let Some(sheet_xml) =
            read_bounded_xml_part(archive, &target_part, &mut cumulative_xml_bytes)?
        else {
            truncated = true;
            push_unique_warning(
                &mut warnings,
                format!("sheet `{}` XML part `{target_part}` is missing", entry.name),
            );
            continue;
        };
        let remaining_cells = MAX_CSV_TOTAL_CELLS.saturating_sub(total_cells);
        let remaining_text_bytes =
            max_retained_text_bytes.saturating_sub(total_retained_text_bytes);
        let grid = parse_worksheet_grid(
            &sheet_xml,
            &shared_strings,
            remaining_cells,
            remaining_text_bytes,
        )?;
        total_cells = total_cells.saturating_add(grid.non_empty_cells);
        total_retained_text_bytes =
            total_retained_text_bytes.saturating_add(grid.retained_text_bytes);
        if grid.uncached_formulas > 0 {
            push_unique_warning(
                &mut warnings,
                format!(
                    "uncached_formula_recovered: sheet `{}` had {} formula cell(s) without cached values; emitted formula text",
                    entry.name, grid.uncached_formulas
                ),
            );
        }
        if grid.orphaned_shared_formulas > 0 {
            push_unique_warning(
                &mut warnings,
                format!(
                    "orphaned_shared_formula: sheet `{}` had {} shared-formula cell(s) without a matching master formula",
                    entry.name, grid.orphaned_shared_formulas
                ),
            );
        }
        if grid.retained_text_capped {
            truncated = true;
            push_unique_warning(&mut warnings, "csv_retained_text_cap_exceeded".to_owned());
            push_unique_warning(&mut warnings, "csv_output_truncated".to_owned());
        } else if grid.truncated {
            truncated = true;
            push_unique_warning(&mut warnings, "csv_cell_cap_exceeded".to_owned());
        }
        let (csv_text, emitted_rows, emitted_cols) =
            serialize_sparse_grid_bounded(&grid, &mut tracker)?;
        sheets.push(CsvSheet {
            index: one_based,
            name: entry.name,
            rows: emitted_rows,
            cols: emitted_cols,
            csv: csv_text,
        });
    }
    if tracker.truncated {
        truncated = true;
        push_unique_warning(&mut warnings, "csv_output_truncated".to_owned());
    }
    Ok(CsvExport {
        sheets,
        total_sheets,
        truncated,
        warnings,
    })
}

/// Reads one XML member from `archive` while enforcing [`MAX_CSV_CUMULATIVE_XML_BYTES`].
fn read_bounded_xml_part<R: Read + Seek>(
    archive: &mut Archive<R>,
    part: &str,
    cumulative_bytes: &mut u64,
) -> Result<Option<Vec<u8>>, CsvExportError> {
    if let Some(declared) = archive.declared_size(part)
        && cumulative_bytes.saturating_add(declared) > MAX_CSV_CUMULATIVE_XML_BYTES
    {
        return Err(CsvExportError {
            status: OperationStatus::Partial,
            code: "csv_xml_budget_exceeded",
            message: "OOXML workbook XML exceeds 64 MiB cumulative read cap".to_owned(),
        });
    }
    let Some(bytes) = archive.read(part).map_err(archive_error_to_csv)? else {
        return Ok(None);
    };
    *cumulative_bytes = cumulative_bytes.saturating_add(bytes.len() as u64);
    if *cumulative_bytes > MAX_CSV_CUMULATIVE_XML_BYTES {
        return Err(CsvExportError {
            status: OperationStatus::Partial,
            code: "csv_xml_budget_exceeded",
            message: "OOXML workbook XML exceeds 64 MiB cumulative read cap".to_owned(),
        });
    }
    Ok(Some(bytes))
}

/// Computes the OPC sidecar `.rels` path for a package part (e.g. `xl/workbook.xml` -> `xl/_rels/workbook.xml.rels`).
fn rels_path_for_part(part: &str) -> String {
    let (dir, file) = part.rsplit_once('/').unwrap_or(("", part));
    if dir.is_empty() {
        format!("_rels/{file}.rels")
    } else {
        format!("{dir}/_rels/{file}.rels")
    }
}

/// Reports whether an OOXML relationship type points to a non-tabular chart or dialog sheet.
fn is_non_tabular_sheet_rel(rel_type: &str) -> bool {
    rel_type.ends_with("/chartsheet") || rel_type.ends_with("/dialogsheet")
}

/// Decodes a `quick_xml` `Event::GeneralRef` (numeric char ref or XML predefined entity).
fn decode_general_ref_parts(char_ref: Option<char>, entity: &str) -> Option<String> {
    if let Some(ch) = char_ref {
        return Some(ch.to_string());
    }
    match entity {
        "amp" => Some("&".to_owned()),
        "lt" => Some("<".to_owned()),
        "gt" => Some(">".to_owned()),
        "quot" => Some("\"".to_owned()),
        "apos" => Some("'".to_owned()),
        _ => None,
    }
}

/// Appends `text` into `dest` without exceeding `cap` UTF-8 bytes (preserving char boundaries).
fn push_capped_str(dest: &mut String, text: &str, cap: usize) {
    if dest.len() >= cap || text.is_empty() {
        return;
    }
    let remaining = cap - dest.len();
    if text.len() <= remaining {
        dest.push_str(text);
    } else {
        let mut end = remaining;
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        dest.push_str(&text[..end]);
    }
}

/// Parses ordered `<sheet name="..." r:id="..."/>` entries from `xl/workbook.xml`.
fn parse_workbook_sheets(
    xml_bytes: &[u8],
) -> Result<(Vec<WorkbookSheetEntry>, bool), CsvExportError> {
    let mut reader = Reader::from_reader(xml_bytes);
    reader.config_mut().expand_empty_elements = true;
    let mut buf = Vec::new();
    let mut version = XmlVersion::default();
    let mut sheets = Vec::new();
    let mut capped = false;
    let mut events = 0usize;

    loop {
        events += 1;
        if events > MAX_CSV_XML_EVENTS_PER_PART {
            capped = true;
            break;
        }
        match reader.read_event_into(&mut buf) {
            Ok(Event::Decl(d)) => {
                if let Ok(v) = d.xml_version() {
                    version = v;
                }
            }
            Ok(Event::DocType(_)) => {
                return Err(CsvExportError {
                    status: OperationStatus::Failed,
                    code: "workbook_parse_failed",
                    message: "XML DTD declarations are prohibited in OOXML workbook".to_owned(),
                });
            }
            Ok(Event::Start(e)) if e.local_name().as_ref() == "sheet" => {
                if sheets.len() >= MAX_CSV_SHEETS {
                    capped = true;
                    break;
                }
                let mut name = String::new();
                let mut rel_id = String::new();
                for attr in e.attributes().flatten() {
                    let key = attr.key.as_ref();
                    if key == "name"
                        && let Ok(val) = attr.normalized_value(version)
                    {
                        name = val.into_owned();
                    } else if (key == "r:id" || key.ends_with(":id"))
                        && let Ok(val) = attr.normalized_value(version)
                    {
                        rel_id = val.into_owned();
                    }
                }
                if name.is_empty() {
                    name = format!("Sheet {}", sheets.len() + 1);
                }
                if !rel_id.is_empty() {
                    sheets.push(WorkbookSheetEntry { name, rel_id });
                }
            }
            Ok(Event::Eof) => break,
            Err(err) => {
                return Err(CsvExportError {
                    status: OperationStatus::Failed,
                    code: "workbook_parse_failed",
                    message: format!("failed to parse xl/workbook.xml: {err}"),
                });
            }
            _ => {}
        }
        buf.clear();
    }
    Ok((sheets, capped))
}

/// Parses `<Relationship>` entries from `xl/_rels/workbook.xml.rels`.
fn parse_workbook_rels(xml_bytes: &[u8]) -> Result<HashMap<String, WorkbookRel>, CsvExportError> {
    let mut reader = Reader::from_reader(xml_bytes);
    reader.config_mut().expand_empty_elements = true;
    let mut buf = Vec::new();
    let mut version = XmlVersion::default();
    let mut rels = HashMap::new();
    let mut events = 0usize;

    loop {
        events += 1;
        if events > MAX_CSV_XML_EVENTS_PER_PART {
            break;
        }
        match reader.read_event_into(&mut buf) {
            Ok(Event::Decl(d)) => {
                if let Ok(v) = d.xml_version() {
                    version = v;
                }
            }
            Ok(Event::DocType(_)) => {
                return Err(CsvExportError {
                    status: OperationStatus::Failed,
                    code: "workbook_parse_failed",
                    message: "XML DTD declarations are prohibited in OOXML rels".to_owned(),
                });
            }
            Ok(Event::Start(e)) if e.local_name().as_ref() == "Relationship" => {
                let mut id = String::new();
                let mut rel_type = String::new();
                let mut target = String::new();
                let mut is_external = false;
                for attr in e.attributes().flatten() {
                    let key = attr.key.as_ref();
                    let Ok(val) = attr.normalized_value(version) else {
                        continue;
                    };
                    match key {
                        "Id" => id = val.into_owned(),
                        "Type" => rel_type = val.into_owned(),
                        "Target" => target = val.into_owned(),
                        "TargetMode" => is_external = !val.eq_ignore_ascii_case("Internal"),
                        _ => {}
                    }
                }
                if !id.is_empty() && !target.is_empty() {
                    rels.insert(
                        id,
                        WorkbookRel {
                            rel_type,
                            target,
                            is_external,
                        },
                    );
                }
            }
            Ok(Event::Eof) => break,
            Err(err) => {
                return Err(CsvExportError {
                    status: OperationStatus::Failed,
                    code: "workbook_parse_failed",
                    message: format!("failed to parse workbook relationships: {err}"),
                });
            }
            _ => {}
        }
        buf.clear();
    }
    Ok(rels)
}

/// Loads `xl/sharedStrings.xml` (if referenced or present) into a bounded string vector.
fn load_shared_strings<R: Read + Seek>(
    archive: &mut Archive<R>,
    workbook_part: &str,
    rels: &HashMap<String, WorkbookRel>,
    cumulative_bytes: &mut u64,
) -> Result<(Vec<String>, bool), CsvExportError> {
    let target = rels
        .values()
        .find(|r| !r.is_external && r.rel_type.ends_with("/sharedStrings"))
        .and_then(|r| crate::office::resolve_part(workbook_part, &r.target).ok())
        .or_else(|| {
            archive
                .names
                .iter()
                .any(|n| n == "xl/sharedStrings.xml")
                .then(|| "xl/sharedStrings.xml".to_owned())
        });
    let Some(sst_part) = target else {
        return Ok((Vec::new(), false));
    };
    let Some(xml_bytes) = read_bounded_xml_part(archive, &sst_part, cumulative_bytes)? else {
        return Ok((Vec::new(), false));
    };
    parse_shared_strings_xml(&xml_bytes)
}

/// Streams `<si>` entries from `sharedStrings.xml`, concatenating rich-text `<r><t>` runs
/// while skipping `<rPh>` phonetic ruby runs and decoding XML entities.
fn parse_shared_strings_xml(xml_bytes: &[u8]) -> Result<(Vec<String>, bool), CsvExportError> {
    let mut reader = Reader::from_reader(xml_bytes);
    reader.config_mut().expand_empty_elements = true;
    reader.config_mut().trim_text(false);
    let mut buf = Vec::new();
    let mut version = XmlVersion::default();
    let mut strings = Vec::new();
    let mut total_bytes = 0usize;
    let mut truncated = false;
    let mut in_si = false;
    let mut in_t = false;
    let mut in_rph = false;
    let mut cur = String::new();
    let mut events = 0usize;

    loop {
        events += 1;
        if events > MAX_CSV_XML_EVENTS_PER_PART {
            truncated = true;
            break;
        }
        match reader.read_event_into(&mut buf) {
            Ok(Event::Decl(d)) => {
                if let Ok(v) = d.xml_version() {
                    version = v;
                }
            }
            Ok(Event::DocType(_)) => {
                return Err(CsvExportError {
                    status: OperationStatus::Failed,
                    code: "workbook_parse_failed",
                    message: "XML DTD declarations are prohibited in sharedStrings".to_owned(),
                });
            }
            Ok(Event::Start(e)) => match e.local_name().as_ref() {
                "si" => {
                    if strings.len() >= MAX_SHARED_STRINGS || total_bytes >= MAX_SHARED_STRING_BYTES
                    {
                        truncated = true;
                        break;
                    }
                    in_si = true;
                    in_t = false;
                    in_rph = false;
                    cur.clear();
                }
                "rPh" if in_si => in_rph = true,
                "t" if in_si && !in_rph => in_t = true,
                _ => {}
            },
            Ok(Event::Text(t)) if in_t => {
                push_capped_str(&mut cur, &t.xml_content(version), MAX_CELL_TEXT_BYTES);
            }
            Ok(Event::CData(t)) if in_t => {
                push_capped_str(&mut cur, &t.xml_content(version), MAX_CELL_TEXT_BYTES);
            }
            Ok(Event::GeneralRef(e)) if in_t => {
                let char_ref = e.resolve_char_ref().ok().flatten();
                if let Some(decoded) =
                    decode_general_ref_parts(char_ref, e.xml_content(version).as_ref())
                {
                    push_capped_str(&mut cur, &decoded, MAX_CELL_TEXT_BYTES);
                }
            }
            Ok(Event::End(e)) => match e.local_name().as_ref() {
                "t" => in_t = false,
                "rPh" => in_rph = false,
                "si" if in_si => {
                    in_si = false;
                    total_bytes = total_bytes.saturating_add(cur.len());
                    strings.push(std::mem::take(&mut cur));
                }
                _ => {}
            },
            Ok(Event::Eof) => break,
            Err(err) => {
                return Err(CsvExportError {
                    status: OperationStatus::Failed,
                    code: "workbook_parse_failed",
                    message: format!("failed to parse sharedStrings.xml: {err}"),
                });
            }
            _ => {}
        }
        buf.clear();
    }
    Ok((strings, truncated))
}

/// OOXML `<c t="...">` cell value type discriminator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CellType {
    SharedString,
    InlineStr,
    FormulaStr,
    Bool,
    Error,
    NumberOrDefault,
}

impl CellType {
    /// Parses the OOXML `t` attribute on a `<c>` element.
    fn from_attr(raw: &str) -> Self {
        match raw {
            "s" => Self::SharedString,
            "inlineStr" => Self::InlineStr,
            "str" => Self::FormulaStr,
            "b" => Self::Bool,
            "e" => Self::Error,
            _ => Self::NumberOrDefault,
        }
    }
}

/// Master formula recorded for an OOXML `<f t="shared" si="N">...</f>` group.
struct SharedFormulaMaster {
    row: usize,
    col: usize,
    formula: String,
}

/// Resolution result for one `<c>` element inside [`parse_worksheet_grid`].
enum CellResolveOutcome {
    Empty,
    Value {
        text: String,
        uncached_formula: bool,
    },
    OrphanedSharedFormula,
    RetainedTextCapExceeded,
}

/// Per-cell transient accumulation state inside [`parse_worksheet_grid`].
struct ActiveCell {
    row: usize,
    col: usize,
    cell_type: CellType,
    has_formula: bool,
    is_shared_formula: bool,
    shared_index: Option<usize>,
    in_f: bool,
    in_v: bool,
    in_is: bool,
    in_is_t: bool,
    in_rph: bool,
    formula: String,
    value: String,
    inline: String,
}

impl ActiveCell {
    /// Creates a new cell state at 0-based `(row, col)`.
    fn new(row: usize, col: usize, cell_type: CellType) -> Self {
        Self {
            row,
            col,
            cell_type,
            has_formula: false,
            is_shared_formula: false,
            shared_index: None,
            in_f: false,
            in_v: false,
            in_is: false,
            in_is_t: false,
            in_rph: false,
            formula: String::new(),
            value: String::new(),
            inline: String::new(),
        }
    }

    /// Appends decoded text into whichever child element (`<f>`, `<v>`, or `<is><t>`) is active.
    fn push_text(&mut self, text: &str) {
        if self.in_f {
            push_capped_str(&mut self.formula, text, MAX_CELL_TEXT_BYTES);
        } else if self.in_v {
            push_capped_str(&mut self.value, text, MAX_CELL_TEXT_BYTES);
        } else if self.in_is_t {
            push_capped_str(&mut self.inline, text, MAX_CELL_TEXT_BYTES);
        }
    }

    /// Resolves the final cell display text under `remaining_text_bytes`, recovering uncached
    /// direct and shared formulas without cloning shared strings that exceed the byte budget.
    fn resolve(
        self,
        shared_strings: &[String],
        shared_formulas: &HashMap<usize, SharedFormulaMaster>,
        remaining_text_bytes: usize,
    ) -> CellResolveOutcome {
        let mut out = match self.cell_type {
            CellType::InlineStr => self.inline,
            CellType::SharedString => {
                let s = self
                    .value
                    .trim()
                    .parse::<usize>()
                    .ok()
                    .and_then(|idx| shared_strings.get(idx))
                    .map(String::as_str)
                    .unwrap_or("");
                if !s.is_empty() && s.len() > remaining_text_bytes {
                    return CellResolveOutcome::RetainedTextCapExceeded;
                }
                s.to_owned()
            }
            CellType::Bool => match self.value.trim() {
                "1" => "TRUE".to_owned(),
                "0" => "FALSE".to_owned(),
                other => other.to_owned(),
            },
            CellType::FormulaStr | CellType::Error | CellType::NumberOrDefault => self.value,
        };
        let mut uncached_formula = false;
        if self.has_formula && out.is_empty() {
            let f_trim = self.formula.trim();
            if !f_trim.is_empty() {
                let expr = f_trim.strip_prefix('=').unwrap_or(f_trim);
                let mut formatted =
                    String::with_capacity(expr.len().saturating_add(1).min(MAX_CELL_TEXT_BYTES));
                formatted.push('=');
                push_capped_str(&mut formatted, expr, MAX_CELL_TEXT_BYTES);
                if formatted.len() > remaining_text_bytes {
                    return CellResolveOutcome::RetainedTextCapExceeded;
                }
                out = formatted;
                uncached_formula = true;
            } else if self.is_shared_formula {
                let Some(master) = self.shared_index.and_then(|si| shared_formulas.get(&si)) else {
                    return CellResolveOutcome::OrphanedSharedFormula;
                };
                let delta_row = (self.row as isize).saturating_sub(master.row as isize);
                let delta_col = (self.col as isize).saturating_sub(master.col as isize);
                let translated = translate_shared_formula(&master.formula, delta_row, delta_col);
                let mut formatted = String::with_capacity(
                    translated.len().saturating_add(1).min(MAX_CELL_TEXT_BYTES),
                );
                formatted.push('=');
                push_capped_str(&mut formatted, &translated, MAX_CELL_TEXT_BYTES);
                if formatted.len() > remaining_text_bytes {
                    return CellResolveOutcome::RetainedTextCapExceeded;
                }
                out = formatted;
                uncached_formula = true;
            }
        }
        if out.is_empty() {
            return CellResolveOutcome::Empty;
        }
        if out.len() > remaining_text_bytes {
            return CellResolveOutcome::RetainedTextCapExceeded;
        }
        CellResolveOutcome::Value {
            text: out,
            uncached_formula,
        }
    }
}

/// Formats a 0-based column index as an uppercase Excel A1 column label (`0` -> `"A"`).
fn col_to_a1(mut col: usize) -> String {
    let mut buf = Vec::with_capacity(3);
    loop {
        let rem = col % 26;
        buf.push(b'A' + rem as u8);
        if col < 26 {
            break;
        }
        col = (col / 26) - 1;
    }
    buf.reverse();
    String::from_utf8(buf).unwrap_or_default()
}

/// Attempts to parse an A1 cell reference starting at byte offset `start` in `bytes`.
///
/// Returns `(end_offset, abs_col, col_zero_based, abs_row, row_zero_based)` only when the
/// token is a valid Excel A1 cell reference (`A1..=XFD1048576`) bounded cleanly from
/// surrounding identifiers, function calls (`(`), and sheet-name prefixes (`!`).
fn parse_a1_ref_at(bytes: &[u8], start: usize) -> Option<(usize, bool, usize, bool, usize)> {
    if start > 0 {
        let prev = bytes[start - 1];
        if prev.is_ascii_alphanumeric() || prev == b'_' || prev == b'.' {
            return None;
        }
    }
    let mut pos = start;
    let abs_col = if pos < bytes.len() && bytes[pos] == b'$' {
        pos += 1;
        true
    } else {
        false
    };
    let col_start = pos;
    let mut col = 0usize;
    while pos < bytes.len() && bytes[pos].is_ascii_alphabetic() {
        if pos - col_start >= 3 {
            return None;
        }
        let digit = (bytes[pos].to_ascii_uppercase() - b'A') as usize + 1;
        col = col.checked_mul(26)?.checked_add(digit)?;
        pos += 1;
    }
    if pos == col_start || col == 0 || col > MAX_CSV_COLS_PER_SHEET {
        return None;
    }
    let abs_row = if pos < bytes.len() && bytes[pos] == b'$' {
        pos += 1;
        true
    } else {
        false
    };
    let row_start = pos;
    if row_start >= bytes.len() || !bytes[row_start].is_ascii_digit() || bytes[row_start] == b'0' {
        return None;
    }
    let mut row = 0usize;
    while pos < bytes.len() && bytes[pos].is_ascii_digit() {
        if pos - row_start >= 7 {
            return None;
        }
        row = row
            .checked_mul(10)?
            .checked_add((bytes[pos] - b'0') as usize)?;
        pos += 1;
    }
    if row == 0 || row > MAX_EXCEL_ROWS {
        return None;
    }
    if pos < bytes.len() {
        let next = bytes[pos];
        if next.is_ascii_alphanumeric()
            || next == b'_'
            || next == b'('
            || next == b'!'
            || next == b'.'
            || next == b'$'
        {
            return None;
        }
    }
    Some((pos, abs_col, col - 1, abs_row, row - 1))
}

/// Attempts to parse a whole-column range (`A:A`, `$A:B`, `A:$B`, `AA:AB`) starting at `start`.
///
/// Returns `(end_offset, abs1, col1_zero_based, abs2, col2_zero_based)` when cleanly bounded
/// from surrounding identifiers, cell rows, function calls (`(`), and 3D sheet prefixes (`!`).
fn parse_whole_col_range_at(
    bytes: &[u8],
    start: usize,
) -> Option<(usize, bool, usize, bool, usize)> {
    if start > 0 {
        let prev = bytes[start - 1];
        if prev.is_ascii_alphanumeric() || prev == b'_' || prev == b'.' || prev == b':' {
            return None;
        }
    }
    let parse_col = |mut pos: usize| -> Option<(usize, bool, usize)> {
        let abs = if pos < bytes.len() && bytes[pos] == b'$' {
            pos += 1;
            true
        } else {
            false
        };
        let col_start = pos;
        let mut col = 0usize;
        while pos < bytes.len() && bytes[pos].is_ascii_alphabetic() {
            if pos - col_start >= 3 {
                return None;
            }
            let digit = (bytes[pos].to_ascii_uppercase() - b'A') as usize + 1;
            col = col.checked_mul(26)?.checked_add(digit)?;
            pos += 1;
        }
        if pos == col_start || col == 0 || col > MAX_CSV_COLS_PER_SHEET {
            return None;
        }
        Some((pos, abs, col - 1))
    };

    let (mid, abs1, col1) = parse_col(start)?;
    if mid >= bytes.len() || bytes[mid] != b':' {
        return None;
    }
    let (end, abs2, col2) = parse_col(mid + 1)?;
    if end < bytes.len() {
        let next = bytes[end];
        if next.is_ascii_alphanumeric()
            || next == b'_'
            || next == b'('
            || next == b'!'
            || next == b'.'
            || next == b'$'
            || next == b':'
        {
            return None;
        }
    }
    Some((end, abs1, col1, abs2, col2))
}

/// Attempts to parse a whole-row range (`1:1`, `$1:2`, `1:$2`) starting at `start`.
///
/// Returns `(end_offset, abs1, row1_zero_based, abs2, row2_zero_based)` when cleanly bounded
/// from surrounding identifiers, decimals, function calls (`(`), and sheet prefixes (`!`).
fn parse_whole_row_range_at(
    bytes: &[u8],
    start: usize,
) -> Option<(usize, bool, usize, bool, usize)> {
    if start > 0 {
        let prev = bytes[start - 1];
        if prev.is_ascii_alphanumeric() || prev == b'_' || prev == b'.' || prev == b':' {
            return None;
        }
    }
    let parse_row = |mut pos: usize| -> Option<(usize, bool, usize)> {
        let abs = if pos < bytes.len() && bytes[pos] == b'$' {
            pos += 1;
            true
        } else {
            false
        };
        let row_start = pos;
        if row_start >= bytes.len()
            || !bytes[row_start].is_ascii_digit()
            || bytes[row_start] == b'0'
        {
            return None;
        }
        let mut row = 0usize;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            if pos - row_start >= 7 {
                return None;
            }
            row = row
                .checked_mul(10)?
                .checked_add((bytes[pos] - b'0') as usize)?;
            pos += 1;
        }
        if row == 0 || row > MAX_EXCEL_ROWS {
            return None;
        }
        Some((pos, abs, row - 1))
    };

    let (mid, abs1, row1) = parse_row(start)?;
    if mid >= bytes.len() || bytes[mid] != b':' {
        return None;
    }
    let (end, abs2, row2) = parse_row(mid + 1)?;
    if end < bytes.len() {
        let next = bytes[end];
        if next.is_ascii_alphanumeric()
            || next == b'_'
            || next == b'('
            || next == b'!'
            || next == b'.'
            || next == b'$'
            || next == b':'
        {
            return None;
        }
    }
    Some((end, abs1, row1, abs2, row2))
}

/// Recognizes an unquoted worksheet or 3D sheet-range prefix (`Sheet1!`, `Q1!`, `Q1:Q4!`,
/// `FY2024:FY2025!`) starting at a token boundary `start`, returning the byte offset
/// immediately after `!`.
fn scan_unquoted_sheet_prefix_at(bytes: &[u8], start: usize) -> Option<usize> {
    if start > 0 {
        let prev = bytes[start - 1];
        if prev.is_ascii_alphanumeric() || prev == b'_' || prev == b'.' {
            return None;
        }
    }
    let is_sheet_char = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'.';
    let mut pos = start;
    while pos < bytes.len() && is_sheet_char(bytes[pos]) {
        pos += 1;
    }
    if pos == start {
        return None;
    }
    if pos < bytes.len() && bytes[pos] == b':' {
        let second_start = pos + 1;
        let mut second_pos = second_start;
        while second_pos < bytes.len() && is_sheet_char(bytes[second_pos]) {
            second_pos += 1;
        }
        if second_pos == second_start {
            return None;
        }
        pos = second_pos;
    }
    if pos < bytes.len() && bytes[pos] == b'!' {
        Some(pos + 1)
    } else {
        None
    }
}

/// Translates relative A1 cell, whole-column (`A:A`), and whole-row (`1:1`) references in an
/// OOXML shared master formula by `(delta_row, delta_col)`.
///
/// Preserves `$`-anchored column/row components, double-quoted string literals (`"..."` with `""`
/// escapes), single-quoted sheet names (`'...'` with `''` escapes), function names, unquoted
/// sheet prefixes, and non-A1 identifiers. Translates both endpoints of range references (`A2:B5`).
fn translate_shared_formula(formula: &str, delta_row: isize, delta_col: isize) -> String {
    let bytes = formula.as_bytes();
    let mut out = String::with_capacity(formula.len());
    let mut i = 0usize;

    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                let lit_start = i;
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'"' {
                        i += 1;
                        if i < bytes.len() && bytes[i] == b'"' {
                            i += 1;
                            continue;
                        }
                        break;
                    }
                    i += 1;
                }
                out.push_str(&formula[lit_start..i]);
            }
            b'\'' => {
                let lit_start = i;
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\'' {
                        i += 1;
                        if i < bytes.len() && bytes[i] == b'\'' {
                            i += 1;
                            continue;
                        }
                        break;
                    }
                    i += 1;
                }
                out.push_str(&formula[lit_start..i]);
            }
            b'$' | b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' => {
                if let Some(end) = scan_unquoted_sheet_prefix_at(bytes, i) {
                    out.push_str(&formula[i..end]);
                    i = end;
                } else if let Some((end, abs_col, col, abs_row, row)) = parse_a1_ref_at(bytes, i) {
                    let new_col = if abs_col {
                        col as isize
                    } else {
                        (col as isize).saturating_add(delta_col)
                    };
                    let new_row = if abs_row {
                        row as isize
                    } else {
                        (row as isize).saturating_add(delta_row)
                    };
                    if new_col < 0
                        || new_col >= MAX_CSV_COLS_PER_SHEET as isize
                        || new_row < 0
                        || new_row >= MAX_EXCEL_ROWS as isize
                    {
                        out.push_str("#REF!");
                    } else {
                        if abs_col {
                            out.push('$');
                        }
                        out.push_str(&col_to_a1(new_col as usize));
                        if abs_row {
                            out.push('$');
                        }
                        out.push_str(&(new_row as usize + 1).to_string());
                    }
                    i = end;
                } else if let Some((end, abs1, col1, abs2, col2)) =
                    parse_whole_col_range_at(bytes, i)
                {
                    let new_col1 = if abs1 {
                        col1 as isize
                    } else {
                        (col1 as isize).saturating_add(delta_col)
                    };
                    let new_col2 = if abs2 {
                        col2 as isize
                    } else {
                        (col2 as isize).saturating_add(delta_col)
                    };
                    if new_col1 < 0
                        || new_col1 >= MAX_CSV_COLS_PER_SHEET as isize
                        || new_col2 < 0
                        || new_col2 >= MAX_CSV_COLS_PER_SHEET as isize
                    {
                        out.push_str("#REF!");
                    } else {
                        if abs1 {
                            out.push('$');
                        }
                        out.push_str(&col_to_a1(new_col1 as usize));
                        out.push(':');
                        if abs2 {
                            out.push('$');
                        }
                        out.push_str(&col_to_a1(new_col2 as usize));
                    }
                    i = end;
                } else if let Some((end, abs1, row1, abs2, row2)) =
                    parse_whole_row_range_at(bytes, i)
                {
                    let new_row1 = if abs1 {
                        row1 as isize
                    } else {
                        (row1 as isize).saturating_add(delta_row)
                    };
                    let new_row2 = if abs2 {
                        row2 as isize
                    } else {
                        (row2 as isize).saturating_add(delta_row)
                    };
                    if new_row1 < 0
                        || new_row1 >= MAX_EXCEL_ROWS as isize
                        || new_row2 < 0
                        || new_row2 >= MAX_EXCEL_ROWS as isize
                    {
                        out.push_str("#REF!");
                    } else {
                        if abs1 {
                            out.push('$');
                        }
                        out.push_str(&(new_row1 as usize + 1).to_string());
                        out.push(':');
                        if abs2 {
                            out.push('$');
                        }
                        out.push_str(&(new_row2 as usize + 1).to_string());
                    }
                    i = end;
                } else {
                    out.push(bytes[i] as char);
                    i += 1;
                }
            }
            _ => {
                let ch = formula[i..].chars().next().unwrap_or('\0');
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    out
}

/// Streams one worksheet XML into a bounded sparse 0-based [`SparseSheetGrid`].
fn parse_worksheet_grid(
    xml_bytes: &[u8],
    shared_strings: &[String],
    max_cells_budget: usize,
    max_retained_text_bytes: usize,
) -> Result<SparseSheetGrid, CsvExportError> {
    let cell_cap = max_cells_budget.min(MAX_CSV_CELLS_PER_SHEET);
    let mut reader = Reader::from_reader(xml_bytes);
    reader.config_mut().expand_empty_elements = true;
    reader.config_mut().trim_text(false);
    let mut buf = Vec::new();
    let mut version = XmlVersion::default();
    let mut grid = SparseSheetGrid {
        rows: BTreeMap::new(),
        max_row: 0,
        max_col: 0,
        non_empty_cells: 0,
        retained_text_bytes: 0,
        uncached_formulas: 0,
        orphaned_shared_formulas: 0,
        retained_text_capped: false,
        truncated: false,
    };
    let mut shared_formulas: HashMap<usize, SharedFormulaMaster> = HashMap::new();
    let mut in_sheet_data = false;
    let mut current_row: Option<usize> = None;
    let mut next_col = 0usize;
    let mut active: Option<ActiveCell> = None;
    let mut events = 0usize;

    loop {
        events += 1;
        if events > MAX_CSV_XML_EVENTS_PER_PART {
            grid.truncated = true;
            break;
        }
        match reader.read_event_into(&mut buf) {
            Ok(Event::Decl(d)) => {
                if let Ok(v) = d.xml_version() {
                    version = v;
                }
            }
            Ok(Event::DocType(_)) => {
                return Err(CsvExportError {
                    status: OperationStatus::Failed,
                    code: "workbook_parse_failed",
                    message: "XML DTD declarations are prohibited in worksheet XML".to_owned(),
                });
            }
            Ok(Event::Start(e)) => match e.local_name().as_ref() {
                "sheetData" => in_sheet_data = true,
                "row" if in_sheet_data => {
                    let parsed_r = e
                        .attributes()
                        .flatten()
                        .find(|a| a.key.as_ref() == "r")
                        .and_then(|a| a.value.as_ref().parse::<usize>().ok())
                        .and_then(|n| n.checked_sub(1));
                    current_row = Some(match parsed_r {
                        Some(r) => r,
                        None => current_row.map_or(0, |prev| prev.saturating_add(1)),
                    });
                    next_col = 0;
                }
                "c" if in_sheet_data => {
                    let mut explicit_ref = None;
                    let mut cell_type = CellType::NumberOrDefault;
                    for attr in e.attributes().flatten() {
                        match attr.key.as_ref() {
                            "r" => explicit_ref = parse_a1_ref(attr.value.as_ref()),
                            "t" => cell_type = CellType::from_attr(attr.value.as_ref()),
                            _ => {}
                        }
                    }
                    let (row, col) = match explicit_ref {
                        Some((r, c)) => {
                            next_col = c.saturating_add(1);
                            (r, c)
                        }
                        None => {
                            let c = next_col;
                            next_col = next_col.saturating_add(1);
                            (current_row.unwrap_or(0), c)
                        }
                    };
                    active = Some(ActiveCell::new(row, col, cell_type));
                }
                "f" => {
                    if let Some(cell) = active.as_mut() {
                        cell.has_formula = true;
                        cell.in_f = true;
                        for attr in e.attributes().flatten() {
                            match attr.key.as_ref() {
                                "t" => {
                                    cell.is_shared_formula =
                                        attr.value.as_ref().eq_ignore_ascii_case("shared");
                                }
                                "si" => {
                                    cell.shared_index =
                                        attr.value.as_ref().trim().parse::<usize>().ok();
                                }
                                _ => {}
                            }
                        }
                    }
                }
                "v" => {
                    if let Some(cell) = active.as_mut() {
                        cell.in_v = true;
                    }
                }
                "is" => {
                    if let Some(cell) = active.as_mut() {
                        cell.in_is = true;
                    }
                }
                "rPh" => {
                    if let Some(cell) = active.as_mut()
                        && cell.in_is
                    {
                        cell.in_rph = true;
                    }
                }
                "t" => {
                    if let Some(cell) = active.as_mut()
                        && cell.in_is
                        && !cell.in_rph
                    {
                        cell.in_is_t = true;
                    }
                }
                _ => {}
            },
            Ok(Event::Text(t)) => {
                if let Some(cell) = active.as_mut() {
                    cell.push_text(&t.xml_content(version));
                }
            }
            Ok(Event::CData(t)) => {
                if let Some(cell) = active.as_mut() {
                    cell.push_text(&t.xml_content(version));
                }
            }
            Ok(Event::GeneralRef(e)) => {
                if let Some(cell) = active.as_mut() {
                    let char_ref = e.resolve_char_ref().ok().flatten();
                    if let Some(decoded) =
                        decode_general_ref_parts(char_ref, e.xml_content(version).as_ref())
                    {
                        cell.push_text(&decoded);
                    }
                }
            }
            Ok(Event::End(e)) => match e.local_name().as_ref() {
                "sheetData" => in_sheet_data = false,
                "f" => {
                    if let Some(cell) = active.as_mut() {
                        cell.in_f = false;
                    }
                }
                "v" => {
                    if let Some(cell) = active.as_mut() {
                        cell.in_v = false;
                    }
                }
                "is" => {
                    if let Some(cell) = active.as_mut() {
                        cell.in_is = false;
                        cell.in_is_t = false;
                        cell.in_rph = false;
                    }
                }
                "rPh" => {
                    if let Some(cell) = active.as_mut() {
                        cell.in_rph = false;
                    }
                }
                "t" => {
                    if let Some(cell) = active.as_mut() {
                        cell.in_is_t = false;
                    }
                }
                "c" => {
                    if let Some(cell) = active.take() {
                        let (row, col) = (cell.row, cell.col);
                        if cell.is_shared_formula
                            && let Some(si) = cell.shared_index
                        {
                            let f_trim = cell.formula.trim();
                            if !f_trim.is_empty() && shared_formulas.len() < MAX_SHARED_FORMULAS {
                                let expr = f_trim.strip_prefix('=').unwrap_or(f_trim);
                                shared_formulas.insert(
                                    si,
                                    SharedFormulaMaster {
                                        row,
                                        col,
                                        formula: expr.to_owned(),
                                    },
                                );
                            }
                        }
                        let remaining_text_bytes =
                            max_retained_text_bytes.saturating_sub(grid.retained_text_bytes);
                        match cell.resolve(shared_strings, &shared_formulas, remaining_text_bytes) {
                            CellResolveOutcome::Empty => {}
                            CellResolveOutcome::OrphanedSharedFormula => {
                                grid.orphaned_shared_formulas += 1;
                            }
                            CellResolveOutcome::RetainedTextCapExceeded => {
                                grid.retained_text_capped = true;
                                grid.truncated = true;
                                break;
                            }
                            CellResolveOutcome::Value {
                                text,
                                uncached_formula,
                            } => {
                                if row >= MAX_CSV_ROWS_PER_SHEET
                                    || col >= MAX_CSV_COLS_PER_SHEET
                                    || grid.non_empty_cells >= cell_cap
                                {
                                    grid.truncated = true;
                                    break;
                                }
                                if uncached_formula {
                                    grid.uncached_formulas += 1;
                                }
                                grid.retained_text_bytes =
                                    grid.retained_text_bytes.saturating_add(text.len());
                                grid.max_row = grid.max_row.max(row);
                                grid.max_col = grid.max_col.max(col);
                                grid.non_empty_cells += 1;
                                grid.rows.entry(row).or_default().insert(col, text);
                            }
                        }
                    }
                }
                _ => {}
            },
            Ok(Event::Eof) => break,
            Err(err) => {
                return Err(CsvExportError {
                    status: OperationStatus::Failed,
                    code: "workbook_parse_failed",
                    message: format!("failed to parse worksheet XML: {err}"),
                });
            }
            _ => {}
        }
        buf.clear();
    }
    Ok(grid)
}

/// Serializes a [`SparseSheetGrid`] directly to RFC 4180 CSV while enforcing [`OutputBudgetTracker`].
///
/// Preserves exact 0-based row and column alignment (`0..=max_row`, `0..=max_col`) without
/// allocating a dense intermediate matrix, preventing sparse-coordinate OOM attacks.
fn serialize_sparse_grid_bounded(
    grid: &SparseSheetGrid,
    tracker: &mut OutputBudgetTracker,
) -> Result<(String, usize, usize), CsvExportError> {
    if grid.non_empty_cells == 0 {
        return Ok((String::new(), 0, 0));
    }
    let col_count = grid.max_col + 1;
    let mut csv_out = String::new();
    let mut emitted_rows = 0usize;
    let mut scratch = Vec::new();
    let mut row_buf = vec![String::new(); col_count];

    for row_idx in 0..=grid.max_row {
        for slot in &mut row_buf {
            slot.clear();
        }
        if let Some(cols) = grid.rows.get(&row_idx) {
            for (&col_idx, val) in cols {
                if col_idx < col_count {
                    row_buf[col_idx].push_str(val);
                }
            }
        }
        let encoded = encode_csv_row(&row_buf, &mut scratch)?;
        if !tracker.try_consume(encoded) {
            break;
        }
        csv_out.push_str(encoded);
        emitted_rows += 1;
    }
    let emitted_cols = if emitted_rows == 0 { 0 } else { col_count };
    Ok((csv_out, emitted_rows, emitted_cols))
}

/// Serializes a dense `Vec<Vec<String>>` row slice to RFC 4180 CSV under [`OutputBudgetTracker`].
fn serialize_rows_bounded(
    rows: &[Vec<String>],
    tracker: &mut OutputBudgetTracker,
) -> Result<(String, usize, usize), CsvExportError> {
    let mut csv_out = String::new();
    let mut emitted_rows = 0usize;
    let mut max_cols = 0usize;
    let mut scratch = Vec::new();
    for row in rows {
        let encoded = encode_csv_row(row, &mut scratch)?;
        if !tracker.try_consume(encoded) {
            break;
        }
        csv_out.push_str(encoded);
        emitted_rows += 1;
        max_cols = max_cols.max(row.len());
    }
    Ok((csv_out, emitted_rows, max_cols))
}

/// Encodes one row as RFC 4180 CSV into `scratch` and returns the borrowed UTF-8 slice.
fn encode_csv_row<'a>(row: &[String], scratch: &'a mut Vec<u8>) -> Result<&'a str, CsvExportError> {
    scratch.clear();
    {
        let mut wtr = csv::WriterBuilder::new().from_writer(&mut *scratch);
        wtr.write_record(row).map_err(|e| CsvExportError {
            status: OperationStatus::Failed,
            code: "csv_encode_failed",
            message: format!("failed to serialize CSV row: {e}"),
        })?;
        wtr.flush().map_err(|e| CsvExportError {
            status: OperationStatus::Failed,
            code: "csv_encode_failed",
            message: format!("failed to flush CSV buffer: {e}"),
        })?;
    }
    std::str::from_utf8(scratch.as_slice()).map_err(|e| CsvExportError {
        status: OperationStatus::Failed,
        code: "csv_encode_failed",
        message: format!("CSV output contained invalid UTF-8: {e}"),
    })
}

type NamedTable = (String, Vec<Vec<String>>);
type AnydocTablesResult = (Vec<NamedTable>, Vec<String>, bool);

/// Extracts tabular worksheets via `anydoc` (used for `.xls`, `.xlsb`, and `.ods`) while
/// enforcing cell-count and cumulative text-byte bounds on grid materialization.
fn extract_anydoc_tables(
    bytes: &[u8],
    format: anydoc::Format,
    max_retained_bytes: usize,
) -> Result<AnydocTablesResult, CsvExportError> {
    let doc = anydoc::to_document(bytes, format).map_err(|err| {
        let (code, status) = match err {
            anydoc::ConvertError::Encrypted => {
                ("confirmed_encrypted_package", OperationStatus::Failed)
            }
            anydoc::ConvertError::ResourceLimit { .. } => {
                ("resource_limit", OperationStatus::Partial)
            }
            _ => ("workbook_parse_failed", OperationStatus::Failed),
        };
        CsvExportError {
            status,
            code,
            message: format!("spreadsheet conversion failed: {err}"),
        }
    })?;

    let mut tables: Vec<NamedTable> = Vec::new();
    let mut warnings = Vec::new();
    let mut pending_heading: Option<String> = None;
    let mut total_cells = 0usize;
    let mut total_text_bytes = 0usize;
    let mut truncated = false;

    for block in &doc.blocks {
        if truncated {
            break;
        }
        match block {
            anydoc::model::Block::Heading { content, .. } => {
                let text = anydoc::model::inlines_to_plain_text(content)
                    .trim()
                    .to_owned();
                if !text.is_empty() {
                    pending_heading = Some(text);
                }
            }
            anydoc::model::Block::Table(table) => {
                if tables.len() >= MAX_CSV_SHEETS {
                    truncated = true;
                    push_unique_warning(&mut warnings, "workbook_sheet_cap_exceeded".to_owned());
                    break;
                }
                let sheet_name = pending_heading
                    .take()
                    .unwrap_or_else(|| format!("Sheet {}", tables.len() + 1));
                let mut rows = Vec::with_capacity(table.grid.len().min(MAX_CSV_ROWS_PER_SHEET));
                for row_slots in &table.grid {
                    if rows.len() >= MAX_CSV_ROWS_PER_SHEET || truncated {
                        truncated = true;
                        break;
                    }
                    let mut row = Vec::with_capacity(row_slots.len().min(MAX_CSV_COLS_PER_SHEET));
                    for slot in row_slots {
                        if row.len() >= MAX_CSV_COLS_PER_SHEET
                            || total_cells >= MAX_CSV_TOTAL_CELLS
                            || total_text_bytes >= max_retained_bytes
                        {
                            truncated = true;
                            break;
                        }
                        let text = match slot {
                            anydoc::model::CellSlot::Origin(cell) => flatten_anydoc_cell(cell),
                            anydoc::model::CellSlot::Covered { .. } => String::new(),
                        };
                        if total_text_bytes.saturating_add(text.len()) > max_retained_bytes {
                            truncated = true;
                            break;
                        }
                        total_cells = total_cells.saturating_add(1);
                        total_text_bytes = total_text_bytes.saturating_add(text.len());
                        row.push(text);
                    }
                    rows.push(row);
                }
                tables.push((sheet_name, rows));
            }
            _ => {}
        }
    }
    if truncated {
        push_unique_warning(&mut warnings, "csv_output_truncated".to_owned());
    }

    Ok((tables, warnings, truncated))
}

/// Flattens an `anydoc` table cell into newline-separated plain text.
fn flatten_anydoc_cell(cell: &anydoc::model::Cell) -> String {
    let mut parts = Vec::new();
    for block in &cell.blocks {
        match block {
            anydoc::model::Block::Paragraph(inlines)
            | anydoc::model::Block::Heading {
                content: inlines, ..
            } => {
                let t = anydoc::model::inlines_to_plain_text(inlines);
                if !t.is_empty() {
                    parts.push(t);
                }
            }
            anydoc::model::Block::CodeBlock { text, .. } | anydoc::model::Block::Math(text)
                if !text.is_empty() =>
            {
                parts.push(text.clone());
            }
            _ => {}
        }
    }
    parts.join("\n")
}

/// Parses an OOXML A1 cell reference (e.g. `"B3"`) into 0-based `(row, col)` coordinates.
fn parse_a1_ref(cell_ref: &str) -> Option<(usize, usize)> {
    let mut col = 0usize;
    let mut row = 0usize;
    let mut saw_col = false;
    let mut saw_row = false;
    for b in cell_ref.bytes() {
        if b.is_ascii_alphabetic() && !saw_row {
            saw_col = true;
            let digit = (b.to_ascii_uppercase() - b'A') as usize + 1;
            col = col.checked_mul(26)?.checked_add(digit)?;
        } else if b.is_ascii_digit() {
            saw_row = true;
            row = row.checked_mul(10)?.checked_add((b - b'0') as usize)?;
        } else {
            return None;
        }
    }
    (saw_col && saw_row && row > 0 && col > 0).then_some((row - 1, col - 1))
}

/// Bounded rows, warnings, and truncation flag returned by [`parse_delimited_rows`].
type DelimitedParseResult = (Vec<Vec<String>>, Vec<String>, bool);

/// Parses a delimited `.csv`/`.tsv` byte slice into bounded rows.
fn parse_delimited_rows(
    bytes: &[u8],
    delimiter: u8,
    max_retained_bytes: usize,
) -> Result<DelimitedParseResult, CsvExportError> {
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(false)
        .flexible(true)
        .delimiter(delimiter)
        .from_reader(bytes);
    let mut rows = Vec::new();
    let mut warnings = Vec::new();
    let mut total_cells = 0usize;
    let mut total_bytes = 0usize;
    let mut truncated = false;

    for record in reader.records() {
        if rows.len() >= MAX_CSV_ROWS_PER_SHEET
            || total_cells >= MAX_CSV_TOTAL_CELLS
            || total_bytes >= max_retained_bytes
        {
            truncated = true;
            break;
        }
        let rec = record.map_err(|e| CsvExportError {
            status: OperationStatus::Failed,
            code: "delimited_parse_failed",
            message: format!("failed to parse delimited input: {e}"),
        })?;
        let mut row = Vec::with_capacity(rec.len().min(MAX_CSV_COLS_PER_SHEET));
        if rec.len() > MAX_CSV_COLS_PER_SHEET {
            truncated = true;
        }
        for field in rec.iter().take(MAX_CSV_COLS_PER_SHEET) {
            if total_cells >= MAX_CSV_TOTAL_CELLS
                || total_bytes.saturating_add(field.len()) > max_retained_bytes
            {
                truncated = true;
                break;
            }
            total_cells = total_cells.saturating_add(1);
            total_bytes = total_bytes.saturating_add(field.len());
            row.push(field.to_owned());
        }
        rows.push(row);
    }
    if truncated {
        push_unique_warning(&mut warnings, "csv_output_truncated".to_owned());
    }
    Ok((rows, warnings, truncated))
}

/// Sanitizes a worksheet name into a safe filename slug for `--output-dir` CSV persistence.
pub fn safe_sheet_slug(name: &str) -> String {
    let mut slug = String::new();
    let mut prev_dash = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
        if slug.len() >= 48 {
            break;
        }
    }
    while slug.ends_with('-') {
        slug.pop();
    }
    if slug.is_empty() {
        "sheet".to_owned()
    } else {
        slug
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Cursor, Write};
    use zip::write::SimpleFileOptions;
    use zip::{CompressionMethod, ZipWriter};

    /// Builds a valid `.xlsx` ZIP package in memory with custom `sheet1.xml` and optional `sharedStrings.xml`.
    fn build_xlsx_bytes(sheet1_xml: &str, shared_strings_xml: Option<&str>) -> Vec<u8> {
        let content_types = if shared_strings_xml.is_some() {
            r#"<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>
</Types>"#
        } else {
            r#"<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
</Types>"#
        };

        let root_rels = r#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>"#;

        let workbook_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="Data" sheetId="1" r:id="rId1"/>
  </sheets>
</workbook>"#;

        let workbook_rels = if shared_strings_xml.is_some() {
            r#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>
</Relationships>"#
        } else {
            r#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
</Relationships>"#
        };

        let mut cursor = Cursor::new(Vec::new());
        {
            let mut zip = ZipWriter::new(&mut cursor);
            let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
            for (name, body) in [
                ("[Content_Types].xml", content_types),
                ("_rels/.rels", root_rels),
                ("xl/workbook.xml", workbook_xml),
                ("xl/_rels/workbook.xml.rels", workbook_rels),
                ("xl/worksheets/sheet1.xml", sheet1_xml),
            ] {
                zip.start_file(name, opts).expect("start zip entry");
                zip.write_all(body.as_bytes()).expect("write zip entry");
            }
            if let Some(sst) = shared_strings_xml {
                zip.start_file("xl/sharedStrings.xml", opts)
                    .expect("start sharedStrings");
                zip.write_all(sst.as_bytes()).expect("write sharedStrings");
            }
            zip.finish().expect("finish zip");
        }
        cursor.into_inner()
    }

    #[test]
    fn shared_formula_followers_translate_relative_refs_and_preserve_anchors_and_literals() {
        let sheet1 = r#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1">
      <c r="A1" t="inlineStr"><is><t>Qty</t></is></c>
      <c r="B1"><v>10</v></c>
      <c r="C1" t="inlineStr"><is><t>Total</t></is></c>
      <c r="D1" t="inlineStr"><is><t>Literal</t></is></c>
    </row>
    <row r="2">
      <c r="A2"><v>2</v></c>
      <c r="C2"><f t="shared" ref="C2:C4" si="0">A2*$B$1</f></c>
      <c r="D2"><f t="shared" ref="D2:D3" si="1">IF(A2&gt;0,&quot;A2&quot;,LOG10(A2)+SUM(A2:B2))</f></c>
    </row>
    <row r="3">
      <c r="A3"><v>3</v></c>
      <c r="C3"><f t="shared" si="0"/></c>
      <c r="D3"><f t="shared" si="1"/></c>
    </row>
    <row r="4">
      <c r="A4"><v>4</v></c>
      <c r="C4"><f t="shared" si="0"/></c>
      <c r="D4"><f t="shared" si="99"/></c>
    </row>
  </sheetData>
</worksheet>"#;

        let xlsx = build_xlsx_bytes(sheet1, None);
        let exported =
            extract_csv_bytes(&xlsx, "shared.xlsx", &NativeSelection::All).expect("export xlsx");
        assert_eq!(exported.sheets.len(), 1);
        let csv = &exported.sheets[0].csv;
        assert!(
            csv.contains("2,,=A2*$B$1,\"=IF(A2>0,\"\"A2\"\",LOG10(A2)+SUM(A2:B2))\"\n"),
            "unexpected master row in CSV:\n{csv}"
        );
        assert!(
            csv.contains("3,,=A3*$B$1,\"=IF(A3>0,\"\"A2\"\",LOG10(A3)+SUM(A3:B3))\"\n"),
            "unexpected translated row 3 in CSV:\n{csv}"
        );
        assert!(
            csv.contains("4,,=A4*$B$1,\n"),
            "unexpected translated row 4 in CSV:\n{csv}"
        );
        assert!(
            exported
                .warnings
                .iter()
                .any(|w| w.starts_with("uncached_formula_recovered:")),
            "expected uncached_formula_recovered warning, got: {:?}",
            exported.warnings
        );
        assert!(
            exported
                .warnings
                .iter()
                .any(|w| w.starts_with("orphaned_shared_formula:")),
            "expected orphaned_shared_formula warning for si=99, got: {:?}",
            exported.warnings
        );
    }

    #[test]
    fn translate_shared_formula_handles_edge_cases() {
        assert_eq!(translate_shared_formula("A2*$B$1", 2, 0), "A4*$B$1");
        assert_eq!(translate_shared_formula("$A2+B$1", 1, 2), "$A3+D$1");
        assert_eq!(
            translate_shared_formula(r#"IF(A2>0,"A2 ""B2""",'Sheet 1'!A2:B5)"#, 1, 1),
            r#"IF(B3>0,"A2 ""B2""",'Sheet 1'!B3:C6)"#
        );
        assert_eq!(
            translate_shared_formula("LOG10(A2)+ATAN2(B2,C2)+Q1!A2+1E2+R1C1", 1, 0),
            "LOG10(A3)+ATAN2(B3,C3)+Q1!A3+1E2+R1C1"
        );
        // Whole-column and whole-row range shifting with anchors, sheet prefixes, and literals.
        assert_eq!(translate_shared_formula("SUM(A:A)", 0, 1), "SUM(B:B)");
        assert_eq!(translate_shared_formula("SUM($A:A)", 0, 1), "SUM($A:B)");
        assert_eq!(translate_shared_formula("SUM(A:$B)", 0, 1), "SUM(B:$B)");
        assert_eq!(translate_shared_formula("SUM($A:$A)", 0, 2), "SUM($A:$A)");
        assert_eq!(
            translate_shared_formula("SUM(Sheet1!AA:AB)+\"A:A\"", 0, 1),
            "SUM(Sheet1!AB:AC)+\"A:A\""
        );
        assert_eq!(translate_shared_formula("SUM(1:1)", 1, 0), "SUM(2:2)");
        assert_eq!(translate_shared_formula("SUM($1:1)", 1, 0), "SUM($1:2)");
        assert_eq!(translate_shared_formula("SUM(1:$2)", 1, 0), "SUM(2:$2)");
        assert_eq!(translate_shared_formula("SUM($1:$1)", 2, 0), "SUM($1:$1)");
        assert_eq!(
            translate_shared_formula("SUM(Sheet1!1:1)+\"1:1\"", 1, 0),
            "SUM(Sheet1!2:2)+\"1:1\""
        );
        // Unquoted and quoted 3D sheet-range prefixes matching A1 coordinates must stay verbatim.
        assert_eq!(
            translate_shared_formula("SUM(Q1:Q4!A2)", 1, 0),
            "SUM(Q1:Q4!A3)"
        );
        assert_eq!(
            translate_shared_formula("SUM(FY2024:FY2025!A2)", 1, 0),
            "SUM(FY2024:FY2025!A3)"
        );
        assert_eq!(
            translate_shared_formula("SUM(Q1:Q4!A:A)", 0, 1),
            "SUM(Q1:Q4!B:B)"
        );
        assert_eq!(
            translate_shared_formula("SUM('Q1:Q4'!A2)", 1, 0),
            "SUM('Q1:Q4'!A3)"
        );
    }

    #[test]
    fn shared_formula_3d_sheet_range_prefixes_preserved_in_xlsx_export() {
        let sheet1 = r#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="2">
      <c r="B2"><f t="shared" ref="B2:B3" si="0">SUM(Q1:Q4!A2)</f></c>
      <c r="C2"><f t="shared" ref="C2:C3" si="1">SUM(FY2024:FY2025!A2)</f></c>
      <c r="D2"><f t="shared" ref="D2:E2" si="2">SUM(Q1:Q4!A:A)</f></c>
      <c r="E2"><f t="shared" si="2"/></c>
    </row>
    <row r="3">
      <c r="B3"><f t="shared" si="0"/></c>
      <c r="C3"><f t="shared" si="1"/></c>
    </row>
  </sheetData>
</worksheet>"#;

        let xlsx = build_xlsx_bytes(sheet1, None);
        let exported = extract_csv_bytes(&xlsx, "3d_sheet_ranges.xlsx", &NativeSelection::All)
            .expect("export");
        let csv = &exported.sheets[0].csv;
        assert!(
            csv.contains("=SUM(Q1:Q4!A2),=SUM(FY2024:FY2025!A2),=SUM(Q1:Q4!A:A),=SUM(Q1:Q4!B:B)\n"),
            "unexpected row 2 CSV:\n{csv}"
        );
        assert!(
            csv.contains("=SUM(Q1:Q4!A3),=SUM(FY2024:FY2025!A3)"),
            "unexpected row 3 CSV:\n{csv}"
        );
    }

    #[test]
    fn shared_formula_whole_column_and_whole_row_ranges_shift_in_xlsx_export() {
        let sheet1 = r#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="2">
      <c r="C2"><f t="shared" ref="C2:D2" si="0">SUM(A:A)</f></c>
      <c r="D2"><f t="shared" si="0"/></c>
      <c r="E2"><f t="shared" ref="E2:F2" si="1">SUM($A:A)</f></c>
      <c r="F2"><f t="shared" si="1"/></c>
      <c r="G2"><f t="shared" ref="G2:G3" si="2">SUM(1:1)</f></c>
      <c r="H2"><f t="shared" ref="H2:H3" si="3">SUM($1:1)</f></c>
    </row>
    <row r="3">
      <c r="G3"><f t="shared" si="2"/></c>
      <c r="H3"><f t="shared" si="3"/></c>
    </row>
  </sheetData>
</worksheet>"#;

        let xlsx = build_xlsx_bytes(sheet1, None);
        let exported =
            extract_csv_bytes(&xlsx, "whole_ranges.xlsx", &NativeSelection::All).expect("export");
        let csv = &exported.sheets[0].csv;
        assert!(
            csv.contains("=SUM(A:A),=SUM(B:B),=SUM($A:A),=SUM($A:B),=SUM(1:1),=SUM($1:1)\n"),
            "unexpected row 2 CSV:\n{csv}"
        );
        assert!(
            csv.contains(",=SUM(2:2),=SUM($1:2)\n"),
            "unexpected row 3 CSV:\n{csv}"
        );
    }

    #[test]
    fn csv_max_tokens_does_not_drop_single_long_token_cell_before_serialization() {
        let long_token = "T".repeat(5_000);
        let sheet1 = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1"><c r="A1" t="inlineStr"><is><t>{long_token}</t></is></c></row>
  </sheetData>
</worksheet>"#
        );
        let xlsx = build_xlsx_bytes(&sheet1, None);

        // 1 whitespace token, 5,000 chars <= max_chars 10,000 -> must retain full cell cleanly.
        let exported = extract_csv_bytes_with_budget(
            &xlsx,
            "one_token.xlsx",
            &NativeSelection::All,
            CsvExportBudget {
                max_chars: Some(10_000),
                max_tokens: Some(1),
                max_output_bytes: None,
            },
        )
        .expect("one-token export");
        assert!(
            !exported.truncated,
            "single 5,000-char token under max_tokens=1, max_chars=10_000 must not truncate"
        );
        assert_eq!(exported.sheets[0].csv, format!("{long_token}\n"));

        // Negative control: a two-token cell under max_tokens=1 must still truncate at serialization.
        let two_token_sheet = r#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1"><c r="A1" t="inlineStr"><is><t>alpha beta</t></is></c></row>
  </sheetData>
</worksheet>"#;
        let two_token_xlsx = build_xlsx_bytes(two_token_sheet, None);
        let capped = extract_csv_bytes_with_budget(
            &two_token_xlsx,
            "two_tokens.xlsx",
            &NativeSelection::All,
            CsvExportBudget {
                max_chars: Some(10_000),
                max_tokens: Some(1),
                max_output_bytes: None,
            },
        )
        .expect("two-token export");
        assert!(
            capped.truncated,
            "two-token cell under max_tokens=1 must truncate during serialization"
        );
    }

    #[test]
    fn shared_string_amplification_enforces_retained_text_budget() {
        let payload = "X".repeat(65_536);
        let sst = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="1000" uniqueCount="1">
  <si><t>{payload}</t></si>
</sst>"#
        );
        let mut rows_xml = String::new();
        for r in 1..=1_000 {
            rows_xml.push_str(&format!(
                r#"<row r="{r}"><c r="A{r}" t="s"><v>0</v></c></row>"#
            ));
        }
        let sheet1 = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>{rows_xml}</sheetData>
</worksheet>"#
        );
        let xlsx = build_xlsx_bytes(&sheet1, Some(&sst));

        // Default native budget caps retained text at MAX_CSV_RETAINED_TEXT_BYTES (16 MiB),
        // stopping far short of the 64 MiB (1,000 * 64 KiB) uncompressed expansion.
        let exported =
            extract_csv_bytes(&xlsx, "amp.xlsx", &NativeSelection::All).expect("bounded export");
        assert!(
            exported.truncated,
            "expected amplification export to truncate"
        );
        assert!(
            exported.sheets[0].rows <= (MAX_CSV_RETAINED_TEXT_BYTES / 65_536),
            "retained rows {} exceeded 16 MiB ceiling",
            exported.sheets[0].rows
        );
        assert!(
            exported
                .warnings
                .iter()
                .any(|w| w == "csv_retained_text_cap_exceeded"),
            "expected csv_retained_text_cap_exceeded warning, got: {:?}",
            exported.warnings
        );

        // Tight caller max_chars budget stops immediately before cloning the 64 KiB shared string.
        let budgeted = extract_csv_bytes_with_budget(
            &xlsx,
            "amp.xlsx",
            &NativeSelection::All,
            CsvExportBudget {
                max_chars: Some(256),
                max_tokens: None,
                max_output_bytes: None,
            },
        )
        .expect("budgeted export");
        assert!(budgeted.truncated);
        assert_eq!(budgeted.sheets[0].rows, 0);
        assert!(
            budgeted
                .warnings
                .iter()
                .any(|w| w == "csv_retained_text_cap_exceeded")
        );
    }

    #[test]
    fn csv_export_rejects_non_spreadsheet_renamed_csv_and_accepts_valid_inputs() {
        // 1. HTML renamed .csv must be rejected as unsupported format.
        let html = b"<!doctype html><html><body>Hello</body></html>";
        let err = extract_csv_bytes(html, "report.csv", &NativeSelection::All)
            .expect_err("HTML renamed .csv must fail");
        assert_eq!(err.status, OperationStatus::Unsupported);
        assert_eq!(err.code, "csv_unsupported_format");

        // 2. Valid .xlsx renamed .csv must succeed and export its cells cleanly.
        let sheet1 = r#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1"><c r="A1" t="inlineStr"><is><t>alpha</t></is></c><c r="B1"><v>42</v></c></row>
  </sheetData>
</worksheet>"#;
        let xlsx = build_xlsx_bytes(sheet1, None);
        let renamed = extract_csv_bytes(&xlsx, "renamed.csv", &NativeSelection::All)
            .expect("valid xlsx renamed .csv must succeed");
        assert_eq!(renamed.sheets.len(), 1);
        assert_eq!(renamed.sheets[0].csv, "alpha,42\n");

        // 3. Genuine .csv must succeed cleanly.
        let genuine = extract_csv_bytes(b"a,b\n1,2\n", "genuine.csv", &NativeSelection::All)
            .expect("genuine .csv must succeed");
        assert_eq!(genuine.sheets.len(), 1);
        assert_eq!(genuine.sheets[0].csv, "a,b\n1,2\n");
    }
}
