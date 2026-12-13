//! Module: glassbox-inspect bounded OOXML/ODF modern workbook preview reader.
//! File: spreadsheet.rs.
//! Responsibility: Walk bounded OOXML (XLSX/XLSM) and pinned-descriptor modern workbooks without routing through `anydoc`, enforce the uniform 6-row by 256-column preview ceiling and 200,000-node / 262,144-cell work budgets, and preserve original 1-based sheet ordinals, names, `derived_preview` provenance, and partial coverage.
use crate::{
    InspectOptions, InspectReport,
    archive::Archive,
    office::{self, PKG, R, S},
    office_admission::AdmittedSource,
    profile::{Budget, Grid, WorkBudget, accumulate},
    xml::{self, Node},
};
use std::{
    borrow::Cow,
    collections::HashMap,
    fs::File,
    io::{Read, Seek},
};

/// Highest valid worksheet row (the 1,048,576-row sheet grid limit).
const MAX_ROWS: usize = 1_048_576;
/// Hard ceiling on processed worksheets regardless of the requested page limit.
pub(crate) const WORKBOOK_SHEET_CAP: usize = 4096;
/// Uniform maximum non-empty preview rows retained per worksheet (1 header + up to 5 data rows).
pub(crate) const MAX_PREVIEW_ROWS: usize = 6;
/// Uniform maximum columns retained per worksheet preview row.
#[allow(dead_code)]
pub(crate) const MAX_PREVIEW_COLS: usize = crate::markdown::MAX_PREVIEW_COLS;

const CT_NS: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
const XLSX_MAIN_CT: &str =
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml";
const XLSM_MAIN_CT: &str = "application/vnd.ms-excel.sheet.macroEnabled.main+xml";
const ODS_MIMETYPE: &str = "application/vnd.oasis.opendocument.spreadsheet";

/// Resolves one relationship through a pre-indexed workbook relationship map.
/// Accepts the ID index, source part path, requested relationship ID, and
/// expected type suffix; returns the validated internal target path; rejects
/// missing or duplicate IDs, external or mismatched relationships, missing
/// targets, and package-root escapes exactly like linear relationship lookup.
fn related_indexed(
    relationships: &HashMap<&str, Vec<&Node>>,
    part: &str,
    id: &str,
    kind: &str,
) -> xml::Result<String> {
    let found = relationships
        .get(id)
        .filter(|matches| matches.len() == 1)
        .ok_or("missing or duplicate relationship id")?;
    let rel = found[0];
    if rel
        .attr("TargetMode")
        .is_some_and(|mode| mode != "Internal")
    {
        return Err("external or mismatched package relationship".into());
    }
    let rel_type = rel.attr("Type");
    if kind == "worksheet" && rel_type == Some(&format!("{R}/chartsheet")) {
        return Err("chart sheet omitted from tabular preview".into());
    }
    if rel_type != Some(&format!("{R}/{kind}")) {
        return Err("external or mismatched package relationship".into());
    }
    office::resolve_part(
        part,
        rel.attr("Target").ok_or("relationship missing target")?,
    )
}

/// Resolves the 1-based ordinal of a `<row>` element. Uses the explicit `r`
/// attribute when present, otherwise the lazy successor `previous_row + 1`.
/// Accepts the row element and the previous row's resolved ordinal (0 before
/// the first row). Returns the resolved ordinal, or an error when `r` is not
/// a valid `usize`, the lazy successor would overflow `usize`, or the result
/// falls outside the valid worksheet row range 1..=1048576; every failure
/// closes the sheet instead of panicking or wrapping (W4-SYS-SPREADSHEET-ROWOVERFLOW).
fn row_number(row: &Node, previous_row: usize) -> xml::Result<usize> {
    let number = match row.attr("r") {
        Some(value) => value.parse::<usize>()?,
        None => previous_row
            .checked_add(1)
            .ok_or("worksheet row overflow")?,
    };
    if number == 0 || number > MAX_ROWS {
        return Err("worksheet row out of range 1..=1048576".into());
    }
    Ok(number)
}

/// Extracts plain text from an OOXML shared-string or inline-string XML node.
///
/// Accepts a parsed `<si>` or `<is>` element. Concatenates child `<t>` and `<r>` runs
/// in document order without allocations outside the output buffer. Cannot fail.
fn rich_text(node: &Node) -> String {
    let mut text = String::new();
    for child in node.children() {
        if child.is(S, "t") {
            text.push_str(&child.text());
        } else if child.is(S, "r") {
            text.push_str(&rich_text(child));
        }
    }
    text
}

/// Profiles an OOXML workbook (`.xlsx` or `.xlsm`) directly from an already-opened pinned
/// regular [`File`] descriptor without reopening any pathname.
///
/// Accepts an owned regular [`File`], its verified physical byte length `file_len`, the
/// mutable [`InspectReport`], and [`InspectOptions`]. Opens the ZIP via
/// [`Archive::open_file`] and delegates to [`xlsx_from_opened_archive`]. Returns `Ok(())` on
/// success or an error on archive, content-type, or workbook-level structural failure.
#[allow(dead_code)]
pub(crate) fn xlsx_from_file(
    file: File,
    file_len: u64,
    report: &mut InspectReport,
    options: &InspectOptions,
) -> xml::Result<()> {
    let mut archive = Archive::open_file(file, file_len, report)?;
    xlsx_from_opened_archive(&mut archive, report, options)
}

/// Profiles an OOXML workbook (`.xlsx` or `.xlsm`) from any seekable reader.
///
/// Accepts an owned seekable `reader`, its verified byte length `file_len`, mutable `report`,
/// and `options`. Opens the ZIP via [`Archive::open_reader`] and delegates to
/// [`xlsx_from_opened_archive`]. Returns `Ok(())` or a ZIP/XML/workbook error.
#[allow(dead_code)]
pub(crate) fn xlsx_from_reader<R: Read + Seek>(
    reader: R,
    file_len: u64,
    report: &mut InspectReport,
    options: &InspectOptions,
) -> xml::Result<()> {
    let mut archive = Archive::open_reader(reader, file_len, report)?;
    xlsx_from_opened_archive(&mut archive, report, options)
}

/// Profiles an OOXML workbook (`.xlsx` or `.xlsm`) directly from a borrowed byte slice.
///
/// Accepts raw workbook `bytes`, mutable `report`, and `options`. Opens the ZIP via
/// [`Archive::open_bytes`] and delegates to [`xlsx_from_opened_archive`]. Returns `Ok(())`
/// or a ZIP/XML/workbook error.
#[allow(dead_code)]
pub(crate) fn xlsx_from_bytes(
    bytes: &[u8],
    report: &mut InspectReport,
    options: &InspectOptions,
) -> xml::Result<()> {
    let mut archive = Archive::open_bytes(bytes, report)?;
    xlsx_from_opened_archive(&mut archive, report, options)
}

/// Profiles an OOXML workbook (`.xlsx` or `.xlsm`) from a transport-neutral [`AdmittedSource`]
/// (pinned native file descriptor or borrowed byte slice) without reopening any pathname.
///
/// Accepts an admitted `source`, mutable `report`, and `options`. Revalidates source stability
/// before and after opening/reading via [`AdmittedSource::open_archive`] and delegates to
/// [`xlsx_from_opened_archive`]. Returns `Ok(())` or an admission/ZIP/workbook error.
#[allow(dead_code)]
pub(crate) fn xlsx_from_admitted(
    source: AdmittedSource<'_>,
    report: &mut InspectReport,
    options: &InspectOptions,
) -> xml::Result<()> {
    source
        .verify_source()
        .map_err(|outcome| outcome.to_string())?;
    let mut archive = source.open_archive(report)?;
    xlsx_from_opened_archive(&mut archive, report, options)?;
    source
        .verify_source()
        .map_err(|outcome| outcome.to_string())?;
    Ok(())
}

/// Shared OOXML workbook entry-point operating on any already-opened [`Archive<R>`].
///
/// Accepts a mutable [`Archive<R>`], mutable `report`, and `options`. Verifies
/// `[Content_Types].xml`, resolves the canonical workbook part, records identification and
/// metadata, and delegates to [`xlsx_from_archive`]. Returns `Ok(())` or a structural error.
fn xlsx_from_opened_archive<R: Read + Seek>(
    archive: &mut Archive<R>,
    report: &mut InspectReport,
    options: &InspectOptions,
) -> xml::Result<()> {
    let types = office::read_xml(archive, "[Content_Types].xml")?;
    if !types.is(CT_NS, "Types") {
        return Err("invalid OOXML content types root".into());
    }
    let mut main = None;
    for node in types.children().filter(|n| n.is(CT_NS, "Override")) {
        let content_type = node.attr("ContentType").unwrap_or("");
        let ext = if content_type.eq_ignore_ascii_case(XLSX_MAIN_CT) {
            Some("xlsx")
        } else if content_type.eq_ignore_ascii_case(XLSM_MAIN_CT) {
            Some("xlsm")
        } else {
            None
        };
        if let Some(ext) = ext {
            if main.is_some() {
                return Err("ambiguous OOXML main parts".into());
            }
            let part = node
                .attr("PartName")
                .ok_or("main part has no name")?
                .trim_start_matches('/')
                .to_string();
            main = Some((ext, part));
        }
    }
    let Some((ext, ct_part)) = main else {
        return Err("ZIP package does not declare an XLSX/XLSM workbook main part".into());
    };
    let part = resolve_canonical_ooxml_workbook_part(archive, &ct_part);
    if part.split('/').any(|p| matches!(p, ".." | "." | "")) || part.contains('\\') {
        return Err("unsafe OOXML main part name".into());
    }
    let root = office::read_xml(archive, &part)?;
    if !root.is(S, "workbook") {
        return Err("OOXML main part namespace/root mismatch".into());
    }
    office::identify(
        report,
        ext,
        if ext == "xlsx" {
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        } else {
            "application/vnd.ms-excel.sheet.macroEnabled.12"
        },
        "Excel workbook",
    );
    office::metadata(archive, report);
    xlsx_from_archive(archive, &root, &part, report, options)
}

/// Resolves the canonical OOXML workbook part path uniformly via `_rels/.rels` `officeDocument`
/// relationship first, falling back to the unambiguous `[Content_Types].xml` `<Override>` part.
///
/// Accepts an open `archive` over any seekable reader and the `[Content_Types].xml` override path
/// `ct_part`. Returns the canonical package-relative workbook part path. Cannot fail.
pub(crate) fn resolve_canonical_ooxml_workbook_part<R: Read + Seek>(
    archive: &mut Archive<R>,
    ct_part: &str,
) -> String {
    if archive.names.iter().any(|n| n == "_rels/.rels")
        && let Ok(Some(rels_bytes)) = archive.read("_rels/.rels")
        && let Some(target) = crate::legacy_office::extract_office_document_rel(&rels_bytes)
        && !target.contains('\\')
        && !target.split('/').any(|c| matches!(c, ".." | "." | ""))
        && archive.names.iter().any(|n| n == &target)
    {
        return target;
    }
    ct_part.to_owned()
}

/// Profiles an OpenDocument Spreadsheet (`.ods`) directly from an already-opened pinned
/// regular [`File`] descriptor without reopening any pathname.
///
/// Accepts an owned regular [`File`], its verified physical byte length `file_len`, the
/// mutable [`InspectReport`], and [`InspectOptions`]. Opens the ZIP via
/// [`Archive::open_file`] and delegates to [`ods_from_opened_archive`]. Returns `Ok(())` on
/// success or an error when the archive or mimetype is invalid.
#[allow(dead_code)]
pub(crate) fn ods_from_file(
    file: File,
    file_len: u64,
    report: &mut InspectReport,
    options: &InspectOptions,
) -> xml::Result<()> {
    let mut archive = Archive::open_file(file, file_len, report)?;
    ods_from_opened_archive(&mut archive, report, options)
}

/// Profiles an OpenDocument Spreadsheet (`.ods`) from any seekable reader.
///
/// Accepts an owned seekable `reader`, its verified byte length `file_len`, mutable `report`,
/// and `options`. Opens the ZIP via [`Archive::open_reader`] and delegates to
/// [`ods_from_opened_archive`]. Returns `Ok(())` or a ZIP/mimetype/ODF error.
#[allow(dead_code)]
pub(crate) fn ods_from_reader<R: Read + Seek>(
    reader: R,
    file_len: u64,
    report: &mut InspectReport,
    options: &InspectOptions,
) -> xml::Result<()> {
    let mut archive = Archive::open_reader(reader, file_len, report)?;
    ods_from_opened_archive(&mut archive, report, options)
}

/// Profiles an OpenDocument Spreadsheet (`.ods`) directly from a borrowed byte slice.
///
/// Accepts raw workbook `bytes`, mutable `report`, and `options`. Opens the ZIP via
/// [`Archive::open_bytes`] and delegates to [`ods_from_opened_archive`]. Returns `Ok(())`
/// or a ZIP/mimetype/ODF error.
#[allow(dead_code)]
pub(crate) fn ods_from_bytes(
    bytes: &[u8],
    report: &mut InspectReport,
    options: &InspectOptions,
) -> xml::Result<()> {
    let mut archive = Archive::open_bytes(bytes, report)?;
    ods_from_opened_archive(&mut archive, report, options)
}

/// Profiles an OpenDocument Spreadsheet (`.ods`) from a transport-neutral [`AdmittedSource`]
/// (pinned native file descriptor or borrowed byte slice) without reopening any pathname.
///
/// Accepts an admitted `source`, mutable `report`, and `options`. Revalidates source stability
/// before and after opening/reading via [`AdmittedSource::open_archive`] and delegates to
/// [`ods_from_opened_archive`]. Returns `Ok(())` or an admission/ZIP/ODF error.
#[allow(dead_code)]
pub(crate) fn ods_from_admitted(
    source: AdmittedSource<'_>,
    report: &mut InspectReport,
    options: &InspectOptions,
) -> xml::Result<()> {
    source
        .verify_source()
        .map_err(|outcome| outcome.to_string())?;
    let mut archive = source.open_archive(report)?;
    ods_from_opened_archive(&mut archive, report, options)?;
    source
        .verify_source()
        .map_err(|outcome| outcome.to_string())?;
    Ok(())
}

/// Shared OpenDocument Spreadsheet entry-point operating on any already-opened [`Archive<R>`].
///
/// Accepts a mutable [`Archive<R>`], mutable `report`, and `options`. Verifies the `mimetype`
/// entry matches OpenDocument Spreadsheet and delegates to `odf::inspect_from_archive`. Returns
/// `Ok(())` or a mimetype/ODF error.
fn ods_from_opened_archive<R: Read + Seek>(
    archive: &mut Archive<R>,
    report: &mut InspectReport,
    options: &InspectOptions,
) -> xml::Result<()> {
    let bytes = archive
        .read("mimetype")?
        .ok_or("ODS package missing mimetype entry")?;
    let mime = std::str::from_utf8(&bytes)?.trim();
    if mime != ODS_MIMETYPE {
        return Err("ZIP package mimetype is not OpenDocument spreadsheet".into());
    }
    let handled = crate::odf::inspect_from_archive(archive, report, options)?;
    if !handled {
        return Err("ODS reader did not accept OpenDocument spreadsheet".into());
    }
    Ok(())
}

/// Profiles every worksheet of an OOXML workbook into the report.
///
/// Accepts an open archive over any seekable reader, the parsed workbook root, its part path, the
/// report under construction, and the inspection options. Delegates to [`xlsx_from_archive`].
pub(crate) fn xlsx<R: Read + Seek>(
    archive: &mut Archive<R>,
    root: &Node,
    part: &str,
    report: &mut InspectReport,
    options: &InspectOptions,
) -> xml::Result<()> {
    xlsx_from_archive(archive, root, part, report, options)
}

/// Profiles every worksheet of an OOXML workbook from an open [`Archive<R>`] into the report.
///
/// Accepts the open archive over any seekable reader, the parsed workbook root, its part path, the
/// report under construction, and the inspection options. Enforces the uniform 6 non-empty row by
/// 256-column preview ceiling, preserves original 1-based sheet ordinals and names, omits
/// hidden/veryHidden and chart sheets with explicit diagnostics during canonical selection, and
/// enforces the 262,144-cell work budget. Returns unit on success or an error when workbook-level
/// relationships or shared strings are invalid; per-sheet failures are recorded as `sheet` stage
/// errors with partial coverage flagged.
pub(crate) fn xlsx_from_archive<R: Read + Seek>(
    archive: &mut Archive<R>,
    root: &Node,
    part: &str,
    report: &mut InspectReport,
    options: &InspectOptions,
) -> xml::Result<()> {
    let sheets = root.descendants(S, "sheet");
    report.counts.sheets = Some(sheets.len());
    let selection_plan = match &options.native_selection {
        Some(selection) => {
            if sheets.len() > WORKBOOK_SHEET_CAP {
                return Err("workbook sheet cap exceeded".into());
            }
            Some(crate::selection::begin(
                report,
                selection,
                crate::reports::NativeUnit::Worksheet,
                sheets.len() as u64,
            )?)
        }
        None => None,
    };
    // Legacy previews retain their five-sheet default; v2 selection is resolved
    // against workbook order before any worksheet is decoded.
    let sheet_limit = if selection_plan.is_some() {
        WORKBOOK_SHEET_CAP
    } else {
        options.text_unit_limit().min(WORKBOOK_SHEET_CAP)
    };
    let sheet_capped = selection_plan.is_none() && sheets.len() > sheet_limit;
    let rels = office::relationships(archive, part)?;
    // Index once instead of rescanning every relationship for every sheet.
    // Vectors preserve duplicate-ID detection for each referenced ID.
    let mut relationships: HashMap<&str, Vec<&Node>> = HashMap::new();
    for rel in rels.children().filter(|n| n.is(PKG, "Relationship")) {
        if let Some(id) = rel.attr("Id") {
            relationships.entry(id).or_default().push(rel);
        }
    }
    let string_rels: Vec<_> = rels
        .children()
        .filter(|n| {
            n.is(PKG, "Relationship") && n.attr("Type") == Some(&format!("{R}/sharedStrings"))
        })
        .collect();
    if string_rels.len() > 1 {
        return Err("duplicate shared strings relationship".into());
    }
    let mut strings = vec![];
    for rel in string_rels {
        let target = related_indexed(
            &relationships,
            part,
            rel.attr("Id").ok_or("shared strings missing id")?,
            "sharedStrings",
        )?;
        let root = office::read_xml(archive, &target)?;
        if !root.is(S, "sst") {
            return Err("invalid shared strings root".into());
        }
        strings = root
            .children()
            .filter(|n| n.is(S, "si"))
            .map(rich_text)
            .collect();
    }
    let mut budget = Budget::default();
    let mut work = WorkBudget::default();
    let mut remaining_preview_cells = crate::markdown::MAX_WORKBOOK_PREVIEW_CELLS;
    let mut work_capped = false;
    let mut attempted_sheets = 0usize;
    for (index, sheet) in sheets.iter().take(sheet_limit).enumerate() {
        if selection_plan
            .as_ref()
            .is_some_and(|plan| !plan.contains(index as u64 + 1))
        {
            continue;
        }
        attempted_sheets = index + 1;
        let result = (|| -> xml::Result<()> {
            if selection_plan.is_some() {
                match sheet.attr("state") {
                    Some("hidden") => {
                        return Err("hidden worksheet omitted from preview".into());
                    }
                    Some("veryHidden") => {
                        return Err("veryHidden worksheet omitted from preview".into());
                    }
                    _ => {}
                }
            }
            let target = related_indexed(
                &relationships,
                part,
                sheet.attr_ns(R, "id").ok_or("sheet missing id")?,
                "worksheet",
            )?;
            let root = office::read_xml(archive, &target)?;
            if !root.is(S, "worksheet") {
                return Err("invalid worksheet root".into());
            }
            let mut grid = Grid::new(sheet.attr("name").unwrap_or("").into(), index + 1);
            let mut markdown = crate::markdown::SheetRows::default();
            let mut chars = 0;
            let mut previous_row = 0;
            let mut non_empty_rows = 0usize;
            for row in root.descendants(S, "row") {
                let text_cap = if non_empty_rows < MAX_PREVIEW_ROWS {
                    options.max_chars
                } else {
                    report.text.chars
                };
                // Only previewed rows buffer cell text, bounded by push_bounded_row.
                let previewing = markdown.can_buffer_row();
                let mut row_values: Vec<(usize, Cow<'_, str>)> = Vec::new();
                let row_number = row_number(row, previous_row)?;
                if row_number <= previous_row {
                    return Err("unordered or duplicate worksheet row".into());
                }
                previous_row = row_number;
                let mut col = 0;
                let mut has_row_content = false;
                for cell in row.children().filter(|n| n.is(S, "c")) {
                    let (cell_row, column) = cell
                        .attr("r")
                        .map(crate::profile::position)
                        .transpose()?
                        .unwrap_or((row_number, col + 1));
                    if cell_row != row_number || column <= col {
                        return Err("unordered or duplicate cell coordinate".into());
                    }
                    col = column;
                    let raw = cell
                        .children()
                        .find(|n| n.is(S, "v"))
                        .map(Node::text)
                        .unwrap_or_default();
                    let (value, kind): (Cow<'_, str>, &'static str) =
                        match cell.attr("t").unwrap_or("n") {
                            // Shared strings are borrowed per cell, never cloned whole.
                            "s" => (
                                Cow::Borrowed(
                                    strings
                                        .get(raw.parse::<usize>()?)
                                        .ok_or("shared string index out of bounds")?
                                        .as_str(),
                                ),
                                "string",
                            ),
                            "inlineStr" => (
                                Cow::Owned(
                                    cell.children()
                                        .find(|n| n.is(S, "is"))
                                        .map(rich_text)
                                        .unwrap_or_default(),
                                ),
                                "string",
                            ),
                            "str" => (Cow::Owned(raw), "string"),
                            "b" => (
                                Cow::Borrowed(match raw.as_str() {
                                    "1" => "true",
                                    "0" => "false",
                                    _ => return Err("invalid boolean cell".into()),
                                }),
                                "bool",
                            ),
                            "d" => (Cow::Owned(raw), "date"),
                            "e" => (Cow::Owned(raw), "error"),
                            "n" => {
                                if !raw.is_empty() && !raw.parse::<f64>().is_ok_and(f64::is_finite)
                                {
                                    return Err("invalid numeric cell".into());
                                }
                                (Cow::Owned(raw), "number")
                            }
                            _ => return Err("unsupported cell type".into()),
                        };
                    let formula = cell.children().any(|n| n.is(S, "f"));
                    // Charge every logical cell and full value before Grid's
                    // hash/prose scans, chars().count(), or append_text().
                    work.charge_cells(1)?;
                    work.charge_value_bytes(value.len())?;
                    grid.cell((row_number, col), &value, kind, formula, 1, &mut budget)?;
                    // W3-SYS-SPREADSHEET-WASM32: saturating accounting through
                    // the width-parameterized `accumulate` seam so repeated
                    // shared strings cannot wrap or panic the per-sheet
                    // counter on narrow `usize` targets (wasm32).
                    accumulate(&mut chars, value.chars().count(), 1);
                    if !value.is_empty() || formula {
                        has_row_content = true;
                    }
                    if col > 1 {
                        report.append_text("\t", text_cap);
                    }
                    report.append_text(&value, text_cap);
                    if previewing && col <= crate::markdown::MAX_PREVIEW_COLS {
                        row_values.push((col, value));
                    }
                }
                if has_row_content || non_empty_rows < MAX_PREVIEW_ROWS {
                    report.append_text("\n", text_cap);
                }
                if has_row_content {
                    non_empty_rows = non_empty_rows.saturating_add(1);
                    // Always inform SheetRows: rows skipped past the six-row preview
                    // cutoff must mark more_rows so the sheet reports truncation.
                    markdown.push_bounded_row(row_number, &row_values, 1, options.max_chars);
                }
            }
            for merge in root.descendants(S, "mergeCell") {
                let range = merge.attr("ref").ok_or("merge missing reference")?;
                let (a, b) = range.split_once(':').unwrap_or((range, range));
                crate::profile::position(a)?;
                crate::profile::position(b)?;
                grid.merge(range.into())?;
            }
            office::preflight(
                report,
                "sheet",
                index,
                chars,
                !root.descendants(S, "drawing").is_empty()
                    || !root.descendants(S, "legacyDrawing").is_empty(),
                options,
            );
            let mut sheet = grid.finish();
            let row_numbers =
                markdown.write(&mut sheet, report, options, &mut remaining_preview_cells);
            if selection_plan.is_some() {
                let mut unit = crate::selection::worksheet_unit(
                    index,
                    target.clone(),
                    &mut sheet,
                    row_numbers,
                );
                if !sheet.name.is_empty() {
                    unit.label = Some(sheet.name.clone());
                }
                report.native_units.push(unit);
            }
            report.sheets.push(sheet);
            Ok(())
        })();
        if let Err(error) = result {
            report.error("sheet", format!("sheet {}: {error}", index + 1));
            // A failed sheet leaves the buffered text partial: flag the
            // cutoff so text/Markdown never claim complete output.
            report.text.truncated = true;
            if work.is_exhausted() {
                work_capped = true;
                break;
            }
        }
    }
    if work_capped {
        report.error(
            "sheet",
            format!(
                "workbook work budget exhausted after {attempted_sheets} sheets; {} declared sheets skipped",
                sheets.len().saturating_sub(attempted_sheets)
            ),
        );
        report.text.truncated = true;
    }
    if sheet_capped {
        report.error(
            "sheet",
            format!(
                "workbook sheet cap exceeded: {} sheets declared, processing limited to the first {sheet_limit} sheets",
                sheets.len()
            ),
        );
        report.text.truncated = true;
    }
    finish(report, &budget);
    Ok(())
}

/// Marks the longest profiled worksheet and records any column/hash cardinality cap.
///
/// Accepts the mutable [`InspectReport`] and final [`Budget`]. Returns unit. Performs no I/O
/// and cannot fail.
pub(crate) fn finish(report: &mut InspectReport, budget: &Budget) {
    if let Some(index) = report
        .sheets
        .iter()
        .enumerate()
        .max_by_key(|(i, s)| (s.rows, s.non_empty_cells, std::cmp::Reverse(*i)))
        .map(|(i, _)| i)
    {
        report.sheets[index].is_longest = true;
    }
    if budget.capped {
        report.error("profile", "cardinality capped: 16384 columns or 524288 distinct hashes; distinct counts are lower bounds");
    }
}

#[cfg(test)]
mod bounds_tests {
    use super::*;
    use std::collections::BTreeMap;

    /// Builds a minimal `<row>` node carrying only an optional `r` attribute.
    fn row_node(r: Option<&str>) -> Node {
        let attrs = match r {
            Some(value) => BTreeMap::from([((String::new(), "r".to_string()), value.to_string())]),
            None => BTreeMap::new(),
        };
        Node {
            ns: S.to_string(),
            name: "row".to_string(),
            attrs,
            content: vec![],
        }
    }

    #[test]
    fn chars_accounting_saturates_at_reduced_width_instead_of_wrapping() {
        // W3-SYS-SPREADSHEET-WASM32: the per-sheet preflight counter is
        // charged through the width-parameterized `accumulate` seam; the
        // u32 instantiation proves 32-bit targets (wasm32) saturate where
        // the previous unchecked `chars += value.chars().count()` wrapped
        // or panicked, without any huge fixture allocation.
        let mut total = u32::MAX - 9;
        accumulate(&mut total, 100, 1);
        assert_eq!(total, u32::MAX, "past-cap addition must saturate");
    }

    #[test]
    fn chars_accounting_is_exact_on_wide_targets() {
        // Native 64-bit accounting stays exact for every in-range value.
        let mut total = 4_000_000_000usize;
        accumulate(&mut total, 7, 3);
        assert_eq!(total, 4_000_000_021);
    }

    #[test]
    fn row_number_is_range_checked_and_overflow_free() {
        // W4-SYS-SPREADSHEET-ROWOVERFLOW: explicit, lazy, boundary and
        // overflow cases all resolve or fail closed without panicking.
        assert_eq!(row_number(&row_node(Some("1048576")), 5).unwrap(), MAX_ROWS);
        assert_eq!(row_number(&row_node(None), 5).unwrap(), 6);
        for (row, previous, expected) in [
            (Some("18446744073709551615"), 0usize, "out of range"),
            (Some("0"), 0, "out of range"),
            (Some("1048577"), 0, "out of range"),
            (None, MAX_ROWS, "out of range"),
            (None, usize::MAX, "row overflow"),
        ] {
            let error = row_number(&row_node(row), previous)
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "row {row:?}: {error}");
        }
    }

    #[test]
    fn pinned_xlsx_and_ods_from_file_read_without_path_reopen() {
        use std::io::Write;
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tests/spreadsheet-pinned");
        std::fs::create_dir_all(&dir).unwrap();

        let make_zip = |name: &str, entries: &[(&str, &str)]| -> std::path::PathBuf {
            let path = dir.join(name);
            let file = File::create(&path).unwrap();
            let mut zip = zip::ZipWriter::new(file);
            let opts = zip::write::SimpleFileOptions::default();
            for (entry_name, body) in entries {
                zip.start_file(*entry_name, opts).unwrap();
                zip.write_all(body.as_bytes()).unwrap();
            }
            zip.finish().unwrap();
            path
        };

        let xlsx_path = make_zip(
            "pinned.xlsx",
            &[
                (
                    "[Content_Types].xml",
                    &format!(
                        "<Types xmlns=\"{CT_NS}\"><Override PartName=\"/xl/workbook.xml\" ContentType=\"{XLSX_MAIN_CT}\"/></Types>"
                    ),
                ),
                (
                    "xl/workbook.xml",
                    &format!(
                        "<workbook xmlns=\"{S}\" xmlns:r=\"{R}\"><sheets><sheet name=\"Summary\" sheetId=\"1\" r:id=\"rId1\"/></sheets></workbook>"
                    ),
                ),
                (
                    "xl/_rels/workbook.xml.rels",
                    &format!(
                        "<Relationships xmlns=\"{PKG}\"><Relationship Id=\"rId1\" Type=\"{R}/worksheet\" Target=\"worksheets/sheet1.xml\"/></Relationships>"
                    ),
                ),
                (
                    "xl/worksheets/sheet1.xml",
                    &format!(
                        "<worksheet xmlns=\"{S}\"><sheetData><row r=\"1\"><c r=\"A1\" t=\"inlineStr\"><is><t>Header</t></is></c></row><row r=\"2\"><c r=\"A2\"><v>42</v></c></row></sheetData></worksheet>"
                    ),
                ),
            ],
        );
        let file = File::open(&xlsx_path).unwrap();
        let len = file.metadata().unwrap().len();
        let mut report = InspectReport::default();
        let options = InspectOptions {
            native_selection: Some(crate::reports::NativeSelection::All),
            ..Default::default()
        };
        xlsx_from_file(file, len, &mut report, &options).unwrap();
        assert_eq!(report.native_units.len(), 1);
        assert_eq!(report.native_units[0].unit_index, 1);
        assert_eq!(report.native_units[0].label.as_deref(), Some("Summary"));

        let ods_path = make_zip(
            "pinned.ods",
            &[
                ("mimetype", ODS_MIMETYPE),
                (
                    "content.xml",
                    "<office:document-content xmlns:office=\"urn:oasis:names:tc:opendocument:xmlns:office:1.0\" xmlns:text=\"urn:oasis:names:tc:opendocument:xmlns:text:1.0\" xmlns:table=\"urn:oasis:names:tc:opendocument:xmlns:table:1.0\"><office:body><office:spreadsheet><table:table table:name=\"OdsTab\"><table:table-row><table:table-cell office:value-type=\"string\"><text:p>Col</text:p></table:table-cell></table:table-row><table:table-row><table:table-cell office:value-type=\"float\" office:value=\"7\"><text:p>7</text:p></table:table-cell></table:table-row></table:table></office:spreadsheet></office:body></office:document-content>",
                ),
            ],
        );
        let file = File::open(&ods_path).unwrap();
        let len = file.metadata().unwrap().len();
        let mut ods_report = InspectReport::default();
        ods_from_file(file, len, &mut ods_report, &options).unwrap();
        assert_eq!(ods_report.native_units.len(), 1);
        assert_eq!(ods_report.native_units[0].unit_index, 1);

        let _ = std::fs::remove_file(&xlsx_path);
        let _ = std::fs::remove_file(&ods_path);
        let _ = std::fs::remove_dir(&dir);
    }

    /// V-PWA-04 / V-PWA-05: verifies `xlsx_from_bytes` / `xlsx_from_admitted` and
    /// `ods_from_bytes` / `ods_from_admitted` match `xlsx_from_file` / `ods_from_file` at the
    /// uniform 6 non-empty rows (including header) by 256 columns workbook preview boundary.
    #[test]
    fn xlsx_and_ods_bytes_match_file_at_6_row_by_256_col_preview_bounds() {
        use std::io::{Cursor, Write};
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tests/spreadsheet-bytes-parity");
        std::fs::create_dir_all(&dir).unwrap();

        let make_zip_bytes = |entries: &[(&str, String)]| -> Vec<u8> {
            let mut buf = Vec::new();
            {
                let mut zip = zip::ZipWriter::new(Cursor::new(&mut buf));
                let opts = zip::write::SimpleFileOptions::default();
                for (name, body) in entries {
                    zip.start_file(*name, opts).unwrap();
                    zip.write_all(body.as_bytes()).unwrap();
                }
                zip.finish().unwrap();
            }
            buf
        };

        // Build XLSX with 8 non-empty rows x 260 columns (> 6 rows and > 256 cols).
        let mut xlsx_rows = String::new();
        for r in 1..=8 {
            xlsx_rows.push_str(&format!("<row r=\"{r}\">"));
            for c in 1..=260 {
                let col_ref = crate::profile::column_name(c);
                let val = if r == 1 {
                    format!("H{c}")
                } else {
                    format!("R{r}C{c}")
                };
                xlsx_rows.push_str(&format!(
                    "<c r=\"{col_ref}{r}\" t=\"inlineStr\"><is><t>{val}</t></is></c>"
                ));
            }
            xlsx_rows.push_str("</row>");
        }
        let xlsx_bytes = make_zip_bytes(&[
            (
                "[Content_Types].xml",
                format!(
                    "<Types xmlns=\"{CT_NS}\"><Override PartName=\"/xl/workbook.xml\" ContentType=\"{XLSX_MAIN_CT}\"/></Types>"
                ),
            ),
            (
                "xl/workbook.xml",
                format!(
                    "<workbook xmlns=\"{S}\" xmlns:r=\"{R}\"><sheets><sheet name=\"WideSheet\" sheetId=\"1\" r:id=\"rId1\"/></sheets></workbook>"
                ),
            ),
            (
                "xl/_rels/workbook.xml.rels",
                format!(
                    "<Relationships xmlns=\"{PKG}\"><Relationship Id=\"rId1\" Type=\"{R}/worksheet\" Target=\"worksheets/sheet1.xml\"/></Relationships>"
                ),
            ),
            (
                "xl/worksheets/sheet1.xml",
                format!("<worksheet xmlns=\"{S}\"><sheetData>{xlsx_rows}</sheetData></worksheet>"),
            ),
        ]);
        let xlsx_path = dir.join("wide.xlsx");
        std::fs::write(&xlsx_path, &xlsx_bytes).unwrap();

        let options = InspectOptions {
            native_selection: Some(crate::reports::NativeSelection::All),
            max_chars: 1 << 20,
            ..Default::default()
        };
        let mut xlsx_file_rep = InspectReport::default();
        let file = File::open(&xlsx_path).unwrap();
        xlsx_from_file(file, xlsx_bytes.len() as u64, &mut xlsx_file_rep, &options).unwrap();

        let mut xlsx_bytes_rep = InspectReport::default();
        xlsx_from_bytes(&xlsx_bytes, &mut xlsx_bytes_rep, &options).unwrap();

        let mut xlsx_admitted_rep = InspectReport::default();
        let admitted_xlsx = AdmittedSource::from_bytes(&xlsx_bytes, "wide.xlsx").unwrap();
        xlsx_from_admitted(admitted_xlsx, &mut xlsx_admitted_rep, &options).unwrap();

        for rep in [&xlsx_file_rep, &xlsx_bytes_rep, &xlsx_admitted_rep] {
            assert_eq!(rep.sheets.len(), 1);
            assert_eq!(rep.sheets[0].preview_rows.len(), MAX_PREVIEW_ROWS - 1);
            assert_eq!(rep.sheets[0].preview_rows[0].len(), MAX_PREVIEW_COLS);
            assert!(rep.sheets[0].preview_truncated);
            assert_eq!(rep.native_units.len(), 1);
            assert_eq!(rep.native_units[0].unit_index, 1);
            assert_eq!(rep.native_units[0].label.as_deref(), Some("WideSheet"));
            assert_eq!(rep.native_units[0].rows.len(), MAX_PREVIEW_ROWS);
            assert_eq!(rep.native_units[0].rows[0].values.len(), MAX_PREVIEW_COLS);
            assert_eq!(rep.native_units[0].rows[0].values[0], "H1");
            assert_eq!(rep.native_units[0].rows[5].values[255], "R6C256");
            assert_eq!(
                rep.native_units[0].completeness,
                crate::reports::Completeness::Partial
            );
        }
        assert_eq!(
            xlsx_file_rep.sheets[0].preview_rows,
            xlsx_bytes_rep.sheets[0].preview_rows
        );
        assert_eq!(
            xlsx_file_rep.native_units[0].rows,
            xlsx_admitted_rep.native_units[0].rows
        );

        // Build ODS with 8 non-empty rows x 260 columns (> 6 rows and > 256 cols).
        let mut ods_rows = String::new();
        for r in 1..=8 {
            ods_rows.push_str("<table:table-row>");
            for c in 1..=260 {
                let val = if r == 1 {
                    format!("H{c}")
                } else {
                    format!("R{r}C{c}")
                };
                ods_rows.push_str(&format!(
                    "<table:table-cell office:value-type=\"string\"><text:p>{val}</text:p></table:table-cell>"
                ));
            }
            ods_rows.push_str("</table:table-row>");
        }
        let ods_bytes = make_zip_bytes(&[
            ("mimetype", ODS_MIMETYPE.to_owned()),
            (
                "content.xml",
                format!(
                    "<office:document-content xmlns:office=\"urn:oasis:names:tc:opendocument:xmlns:office:1.0\" xmlns:text=\"urn:oasis:names:tc:opendocument:xmlns:text:1.0\" xmlns:table=\"urn:oasis:names:tc:opendocument:xmlns:table:1.0\"><office:body><office:spreadsheet><table:table table:name=\"OdsWide\">{ods_rows}</table:table></office:spreadsheet></office:body></office:document-content>"
                ),
            ),
        ]);
        let ods_path = dir.join("wide.ods");
        std::fs::write(&ods_path, &ods_bytes).unwrap();

        let mut ods_file_rep = InspectReport::default();
        ods_from_file(
            File::open(&ods_path).unwrap(),
            ods_bytes.len() as u64,
            &mut ods_file_rep,
            &options,
        )
        .unwrap();

        let mut ods_bytes_rep = InspectReport::default();
        ods_from_bytes(&ods_bytes, &mut ods_bytes_rep, &options).unwrap();

        let mut ods_admitted_rep = InspectReport::default();
        let admitted_ods = AdmittedSource::from_bytes(&ods_bytes, "wide.ods").unwrap();
        ods_from_admitted(admitted_ods, &mut ods_admitted_rep, &options).unwrap();

        for rep in [&ods_file_rep, &ods_bytes_rep, &ods_admitted_rep] {
            assert_eq!(rep.sheets.len(), 1);
            assert_eq!(rep.sheets[0].preview_rows.len(), MAX_PREVIEW_ROWS - 1);
            assert_eq!(rep.sheets[0].preview_rows[0].len(), MAX_PREVIEW_COLS);
            assert!(rep.sheets[0].preview_truncated);
            assert_eq!(rep.native_units.len(), 1);
            assert_eq!(rep.native_units[0].unit_index, 1);
            assert_eq!(rep.native_units[0].rows.len(), MAX_PREVIEW_ROWS);
            assert_eq!(rep.native_units[0].rows[0].values.len(), MAX_PREVIEW_COLS);
            assert_eq!(rep.native_units[0].rows[0].values[0], "H1");
            assert_eq!(rep.native_units[0].rows[5].values[255], "R6C256");
        }
        assert_eq!(
            ods_file_rep.sheets[0].preview_rows,
            ods_bytes_rep.sheets[0].preview_rows
        );
        assert_eq!(
            ods_file_rep.native_units[0].rows,
            ods_admitted_rep.native_units[0].rows
        );

        let _ = std::fs::remove_file(&xlsx_path);
        let _ = std::fs::remove_file(&ods_path);
        let _ = std::fs::remove_dir(&dir);
    }
}
