//! Module: glassbox-inspect bounded legacy workbook (XLS/XLSB) preview extractor.
//! File: legacy_sheet.rs.
//! Responsibility: Pair bounded BIFF8/XLSB sheet directories monotonically against `anydoc` workbook tables, enforce the uniform 6-row by 256-column preview ceiling, preserve original 1-based sheet ordinals and explicit omissions, and stop confirmed encryption before conversion.

use crate::archive::Archive;
use crate::legacy_office::{
    self, EncryptionState, LegacyDirectoryInspection, OLE_MAGIC, SheetDirectoryEntry, SheetKind,
    SheetVisibility, WorkbookSheetDirectory,
};
use crate::office_admission::{PinnedSource, TerminalOutcome, sanitize_diagnostic_message};
use crate::reports::{
    Completeness, ContentOrigin, ContentRow, ContentUnit, ExtractionProvenance, FactSource,
    NativeUnit,
};
use anydoc::model::{Block, CellSlot, Table, inlines_to_plain_text};
use std::collections::{BTreeSet, HashMap, HashSet};

/// Uniform maximum non-empty preview rows retained per worksheet (1 header + up to 5 data rows).
pub const MAX_PREVIEW_ROWS: usize = 6;

/// Uniform maximum columns retained per worksheet preview row.
pub const MAX_PREVIEW_COLS: usize = 256;

/// Engine identifier recorded on bounded legacy workbook preview results.
pub const LEGACY_SHEET_ENGINE: &str = "anydoc";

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
}

/// Extracts bounded worksheet previews from admitted legacy `.xls` or `.xlsb` bytes.
///
/// Accepts the [`LegacyWorkbookFormat`], raw workbook `bytes`, and optional caller-selected
/// 1-based sheet ordinals (`None` selects the full workbook). Reads the bounded BIFF8
/// `BoundSheet8` or XLSB `BrtBundleSh` sheet directory first and stops immediately with
/// [`TerminalOutcome::ConfirmedEncrypted`] if confirmed encryption is detected, before
/// invoking `anydoc::to_document`. Pairs emitted blocks monotonically against unique
/// case-insensitive directory names, direct-binds a bare lone table only when the directory
/// has exactly one entry, slices every matched table to at most 6 non-empty rows by 256
/// columns, and filters by `selected_ordinals` while preserving original 1-based indices.
/// Returns `Ok(LegacyWorkbookPreviewResult)` or a typed [`TerminalOutcome`].
pub fn extract_legacy_workbook_preview(
    format: LegacyWorkbookFormat,
    bytes: &[u8],
    selected_ordinals: Option<&[usize]>,
) -> Result<LegacyWorkbookPreviewResult, TerminalOutcome> {
    let inspection =
        match format {
            LegacyWorkbookFormat::Xls => legacy_office::inspect_xls_directory_bytes(bytes)
                .map_err(classify_directory_error)?,
            LegacyWorkbookFormat::Xlsb => legacy_office::inspect_xlsb_directory_bytes(bytes)
                .map_err(classify_directory_error)?,
        };
    extract_after_directory_inspection(format, inspection, bytes, selected_ordinals)
}

/// Extracts bounded worksheet previews from a descriptor-pinned [`PinnedSource`] without
/// reopening any pathname.
///
/// Accepts the [`LegacyWorkbookFormat`], an admitted [`PinnedSource`], and optional 1-based
/// sheet ordinals. Inspects the sheet directory and encryption status directly through cloned
/// rewound descriptors first, stops before reading full bytes or invoking `anydoc` on
/// confirmed encryption or ZIP admission violations, reads bounded verified bytes from the
/// same pinned descriptor, and pairs/slices extracted tables under ADR-002. Returns
/// `Ok(LegacyWorkbookPreviewResult)` or a typed [`TerminalOutcome`].
pub fn extract_legacy_workbook_preview_pinned(
    format: LegacyWorkbookFormat,
    source: &PinnedSource,
    selected_ordinals: Option<&[usize]>,
) -> Result<LegacyWorkbookPreviewResult, TerminalOutcome> {
    let inspection = match format {
        LegacyWorkbookFormat::Xls => {
            let mut cloned = source.try_clone()?;
            legacy_office::inspect_xls_directory_file(&mut cloned, source.len())
                .map_err(classify_directory_error)?
        }
        LegacyWorkbookFormat::Xlsb => {
            let mut cloned = source.try_clone()?;
            if starts_with_ole_magic(&mut cloned) {
                let ole = legacy_office::inspect_ole_file(&mut cloned, source.len())
                    .map_err(classify_directory_error)?;
                if let EncryptionState::Locked(reason) = ole.encrypted {
                    return Err(TerminalOutcome::ConfirmedEncrypted {
                        code: "confirmed_encrypted_workbook",
                        message: format!(
                            "confirmed encryption ({reason}) prevents legacy workbook extraction"
                        ),
                    });
                }
                return Err(TerminalOutcome::LegacyFailure {
                    code: "xlsb_invalid_container",
                    message: "OLE2 container is not an unencrypted XLSB package".to_owned(),
                });
            }
            let (mut archive, _summary) =
                Archive::audit_file(cloned, source.len()).map_err(classify_archive_audit_error)?;
            legacy_office::inspect_xlsb_directory_from_archive(&mut archive)
                .map_err(classify_directory_error)?
        }
    };

    if let EncryptionState::Locked(reason) = &inspection.directory.encrypted {
        return Err(TerminalOutcome::ConfirmedEncrypted {
            code: "confirmed_encrypted_workbook",
            message: format!("confirmed encryption ({reason}) prevents legacy workbook extraction"),
        });
    }

    let bytes = source.read_admitted_bytes()?;
    extract_after_directory_inspection(format, inspection, &bytes, selected_ordinals)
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

/// Runs `anydoc::to_document` after bounded directory/encryption verification and pairs blocks.
///
/// Accepts format, verified directory inspection, admitted workbook bytes, and optional
/// 1-based selection ordinals. Stops before `anydoc` on confirmed encryption, maps `anydoc`
/// resource limits and encryption errors to ADR-004 [`TerminalOutcome`] variants, and handles
/// all-unreadable sheet workbooks gracefully with explicit omissions.
fn extract_after_directory_inspection(
    format: LegacyWorkbookFormat,
    inspection: LegacyDirectoryInspection,
    bytes: &[u8],
    selected_ordinals: Option<&[usize]>,
) -> Result<LegacyWorkbookPreviewResult, TerminalOutcome> {
    if let EncryptionState::Locked(reason) = &inspection.directory.encrypted {
        return Err(TerminalOutcome::ConfirmedEncrypted {
            code: "confirmed_encrypted_workbook",
            message: format!("confirmed encryption ({reason}) prevents legacy workbook extraction"),
        });
    }

    let mut unreadable_set: HashSet<usize> = inspection.unreadable_indices.into_iter().collect();

    let blocks = match anydoc::to_document(bytes, anydoc::Format::Excel) {
        Ok(doc) => doc.blocks,
        Err(anydoc::ConvertError::Encrypted) => {
            return Err(TerminalOutcome::ConfirmedEncrypted {
                code: "confirmed_encrypted_workbook",
                message: "confirmed encryption prevents legacy workbook extraction".to_owned(),
            });
        }
        Err(anydoc::ConvertError::ResourceLimit { limit, detail }) => {
            return Err(TerminalOutcome::ResourceCap {
                code: "anydoc_resource_limit",
                message: sanitize_diagnostic_message(&format!(
                    "legacy workbook hit {limit} cap: {detail}"
                )),
            });
        }
        Err(anydoc::ConvertError::Malformed { detail, .. })
            if detail.contains("no sheet in the workbook could be read")
                && !inspection.directory.entries.is_empty() =>
        {
            for entry in &inspection.directory.entries {
                if entry.visibility == SheetVisibility::Visible
                    && entry.kind == SheetKind::Worksheet
                {
                    unreadable_set.insert(entry.index);
                }
            }
            Vec::new()
        }
        Err(err) => {
            return Err(TerminalOutcome::LegacyFailure {
                code: "legacy_workbook_parse_failed",
                message: sanitize_diagnostic_message(&err.to_string()),
            });
        }
    };

    Ok(pair_directory_with_anydoc_blocks_with_context(
        &inspection.directory,
        &blocks,
        format,
        &unreadable_set,
        selected_ordinals,
    ))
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

    // Case-insensitive directory name frequency map across all entries (including hidden/chart).
    let mut name_positions: HashMap<String, Vec<usize>> = HashMap::new();
    for (pos, entry) in directory.entries.iter().enumerate() {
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
            sheet_name: Some(entry.name.clone()),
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

/// Checks whether a seekable regular file starts with the 8-byte OLE2 magic signature
/// and rewinds it back to byte `0`.
///
/// Accepts a mutable [`std::fs::File`]. Returns `true` when the first 8 bytes match
/// [`OLE_MAGIC`], `false` otherwise. Rewinds the descriptor before returning.
fn starts_with_ole_magic(file: &mut std::fs::File) -> bool {
    use std::io::{Read, Seek, SeekFrom};
    if file.seek(SeekFrom::Start(0)).is_err() {
        return false;
    }
    let mut magic = [0u8; 8];
    let matched = file.read_exact(&mut magic).is_ok() && magic == OLE_MAGIC;
    let _ = file.seek(SeekFrom::Start(0));
    matched
}

/// Maps a bounded directory-inspection error string into an ADR-004 [`TerminalOutcome`].
///
/// Accepts the raw error message from `legacy_office`. Classifies physical, expansion, and
/// entry-count caps as [`TerminalOutcome::ResourceCap`], duplicate/traversal ZIP errors as
/// [`TerminalOutcome::AdmissionRejected`], and structural workbook failures as
/// [`TerminalOutcome::LegacyFailure`]. Performs no I/O and cannot fail.
fn classify_directory_error(error: String) -> TerminalOutcome {
    let sanitized = sanitize_diagnostic_message(&error);
    if error.contains("cap exceeded") || error.contains("size overflow") {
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

/// Maps a pinned [`crate::archive::ArchiveError`] into an ADR-004 [`TerminalOutcome`].
///
/// Accepts [`crate::archive::ArchiveError`]. Returns [`TerminalOutcome::ResourceCap`] or
/// [`TerminalOutcome::AdmissionRejected`] using [`crate::archive::ArchiveError::classify`].
/// Performs no I/O and cannot fail.
fn classify_archive_audit_error(error: crate::archive::ArchiveError) -> TerminalOutcome {
    match error.classify() {
        crate::archive::ArchiveErrorClass::ResourceCap(code) => TerminalOutcome::ResourceCap {
            code,
            message: sanitize_diagnostic_message(&error.to_string()),
        },
        crate::archive::ArchiveErrorClass::AdmissionRejected(code) => {
            TerminalOutcome::AdmissionRejected {
                code,
                message: sanitize_diagnostic_message(&error.to_string()),
            }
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
}
