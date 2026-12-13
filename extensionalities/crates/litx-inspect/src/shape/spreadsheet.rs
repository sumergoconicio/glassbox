//! Module: glassbox-inspect streaming XLSX/XLSM and ODS spreadsheet shape profiler.
//! File: shape/spreadsheet.rs.
//! Responsibility: Stream spreadsheet workbooks into bounded zero-content MultiTable ShapeProfiles without loading full worksheets or full shared-string tables into memory.

#![allow(dead_code)] // Wired into metadata.rs in Wave 3 (1.3.1).

use crate::odf::{O as ODF_OFFICE, T as ODF_TEXT, TABLE as ODF_TABLE};
use crate::office::{PKG as OOXML_PKG, R as OOXML_REL, S as OOXML_MAIN, resolve_part};
use crate::profile::column_name;
use crate::reports::Diagnostic;
use crate::shape::ast::{
    CanonicalType, CapHit, ColumnShape, Reservoir64, ShapeProfile, ShapeResult, SheetVisibility,
    TabObjectKind, TabShape, shape_warning,
};
use crate::shape::io::{BoundedReader, is_scan_cap_error, open_regular_readonly};
use quick_xml::events::{BytesRef, BytesStart, Event};
use quick_xml::name::ResolveResult;
use quick_xml::{NsReader, XmlVersion};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::Path;
use zip::ZipArchive;

/// Strict OOXML SpreadsheetML namespace URI.
const OOXML_STRICT_MAIN: &str = "http://purl.oclc.org/ooxml/spreadsheetml/main";
/// Strict OOXML OfficeDocument relationships namespace URI.
const OOXML_STRICT_REL: &str = "http://purl.oclc.org/ooxml/officeDocument/relationships";
/// OOXML Content Types namespace URI.
const OOXML_CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
/// OpenDocument style namespace URI.
const ODF_STYLE: &str = "urn:oasis:names:tc:opendocument:xmlns:style:1.0";

/// Maximum worksheets profiled per workbook.
pub(crate) const MAX_SHEETS: usize = 4_096;
/// Maximum logical cells profiled across one workbook.
pub(crate) const MAX_PROFILED_CELLS: usize = 262_144;
/// Maximum column index profiled per worksheet.
pub(crate) const MAX_COLUMNS: usize = 16_384;
/// Maximum cumulative decompressed XML bytes streamed per workbook (64 MiB).
pub(crate) const MAX_XML_STREAM_BYTES: u64 = 64 << 20;
/// Maximum unique shared-string header indices resolved per XLSX workbook.
const MAX_HEADER_SST_INDICES: usize = 16_384;
/// Maximum cumulative bytes of retained header text across one workbook (1 MiB).
const MAX_HEADER_NAME_BYTES: usize = 1 << 20;
/// Maximum byte length retained for any single column header name.
const MAX_SINGLE_HEADER_BYTES: usize = 4_096;
/// Maximum byte cap for small workbook control parts (`[Content_Types].xml`, `workbook.xml`, rels).
const MAX_CONTROL_PART_BYTES: u64 = 4 << 20;
/// Maximum ZIP central-directory entries accepted when opening a spreadsheet container.
const MAX_ZIP_ENTRIES: usize = 4_096;
/// Maximum XML nesting depth permitted inside streamed workbook parts.
const MAX_XML_DEPTH: usize = 128;
/// Maximum valid spreadsheet row ordinal (Excel/Calc grid limit).
const MAX_WORKSHEET_ROWS: usize = 1_048_576;

/// Structured profiling output returned for an XLSX, XLSM, or ODS workbook.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SpreadsheetShapeOutput {
    pub(crate) shape: ShapeResult,
    pub(crate) sheet_names: Vec<String>,
    pub(crate) sheet_count: u64,
}

/// Configurable workbook safety bounds (pinned to production caps via [`SpreadsheetLimits::DEFAULT`]).
#[derive(Debug, Clone, Copy)]
struct SpreadsheetLimits {
    max_sheets: usize,
    max_profiled_cells: usize,
    max_columns: usize,
    max_xml_stream_bytes: u64,
    max_header_sst_indices: usize,
    max_header_name_bytes: usize,
}

impl SpreadsheetLimits {
    /// Production safety bounds mandated by ADR-003.
    const DEFAULT: Self = Self {
        max_sheets: MAX_SHEETS,
        max_profiled_cells: MAX_PROFILED_CELLS,
        max_columns: MAX_COLUMNS,
        max_xml_stream_bytes: MAX_XML_STREAM_BYTES,
        max_header_sst_indices: MAX_HEADER_SST_INDICES,
        max_header_name_bytes: MAX_HEADER_NAME_BYTES,
    };
}

/// Shared cumulative workbook budget and diagnostic accumulator across all streamed XML parts.
struct WorkbookBudget {
    limits: SpreadsheetLimits,
    xml_bytes_remaining: u64,
    cells_remaining: usize,
    header_bytes_remaining: usize,
    header_budget_exhausted: bool,
    scan_cap_hit: bool,
    metadata_cap_hit: bool,
    emitted_codes: HashSet<(&'static str, &'static str)>,
    diagnostics: Vec<Diagnostic>,
}

impl WorkbookBudget {
    /// Creates a fresh workbook budget from `limits`.
    ///
    /// Accepts explicit [`SpreadsheetLimits`]. Returns an initialized
    /// [`WorkbookBudget`] with zero diagnostics. Performs no I/O and cannot fail.
    fn new(limits: SpreadsheetLimits) -> Self {
        Self {
            limits,
            xml_bytes_remaining: limits.max_xml_stream_bytes,
            cells_remaining: limits.max_profiled_cells,
            header_bytes_remaining: limits.max_header_name_bytes,
            header_budget_exhausted: false,
            scan_cap_hit: false,
            metadata_cap_hit: false,
            emitted_codes: HashSet::new(),
            diagnostics: Vec::new(),
        }
    }

    /// Charges `bytes` decompressed from a streamed XML entry against the cumulative XML budget.
    ///
    /// Accepts `&mut self` and exact bytes delivered by [`BoundedReader`].
    /// Saturates at zero. Cannot fail.
    fn charge_xml_bytes(&mut self, bytes: u64) {
        self.xml_bytes_remaining = self.xml_bytes_remaining.saturating_sub(bytes);
    }

    /// Charges `count` logical cell observations against `cells_remaining`.
    ///
    /// Accepts `&mut self` and the logical cell count. Returns `true` if the
    /// charge fits within the remaining cell budget; otherwise exhausts the
    /// cell budget, records a `metadata_cap_exceeded` warning, and returns `false`.
    fn charge_cells(&mut self, count: usize) -> bool {
        if count <= self.cells_remaining {
            self.cells_remaining -= count;
            true
        } else {
            self.cells_remaining = 0;
            self.record_metadata_cap("spreadsheet workbook profiled cell cap exceeded");
            false
        }
    }

    /// Charges `text.len()` against `header_bytes_remaining` and assigns `slot` if it fits.
    ///
    /// Accepts `&mut self`, a target column header `slot`, and candidate header
    /// `text`. Empty strings are ignored without charging budget and return
    /// `true`. Once any non-empty header exceeds `header_bytes_remaining`,
    /// latches header budget exhaustion, records `metadata_cap_exceeded`,
    /// leaves `slot` unassigned, and returns `false` for this and all
    /// subsequent assignments.
    fn try_assign_header(&mut self, slot: &mut Option<String>, text: Cow<'_, str>) -> bool {
        if text.is_empty() {
            return true;
        }
        if self.header_budget_exhausted || text.len() > self.header_bytes_remaining {
            self.exhaust_header_budget();
            return false;
        }
        self.header_bytes_remaining -= text.len();
        *slot = Some(text.into_owned());
        true
    }

    /// Latches cumulative header byte budget exhaustion and records `metadata_cap_exceeded`.
    ///
    /// Accepts `&mut self`. Zeroes `header_bytes_remaining`, sets
    /// `header_budget_exhausted`, and records a deduplicated
    /// `metadata_cap_exceeded` warning. Cannot fail.
    fn exhaust_header_budget(&mut self) {
        self.header_bytes_remaining = 0;
        self.header_budget_exhausted = true;
        self.record_metadata_cap("spreadsheet header name byte cap exceeded");
    }

    /// Returns `true` when either the cumulative XML byte budget or cell budget is exhausted.
    fn is_work_exhausted(&self) -> bool {
        self.scan_cap_hit || self.cells_remaining == 0 || self.xml_bytes_remaining == 0
    }

    /// Records a scan-byte cap hit (`shape_scan_cap_exceeded`).
    fn record_scan_cap(&mut self) {
        self.scan_cap_hit = true;
        self.push_warning(
            CapHit::ScanBytes.diagnostic_code(),
            CapHit::ScanBytes.diagnostic_message(),
        );
    }

    /// Records a structural metadata cap hit (`metadata_cap_exceeded`) with a static message.
    fn record_metadata_cap(&mut self, message: &'static str) {
        self.metadata_cap_hit = true;
        self.push_warning("metadata_cap_exceeded", message);
    }

    /// Appends one deduplicated content-free warning diagnostic.
    fn push_warning(&mut self, code: &'static str, message: &'static str) {
        if self.emitted_codes.insert((code, message)) {
            self.diagnostics.push(shape_warning(code, message));
        }
    }

    /// Returns `true` if any cap truncated workbook profiling.
    fn truncated(&self) -> bool {
        self.scan_cap_hit || self.metadata_cap_hit
    }
}

/// Mutable per-column accumulator shared by XLSX and ODS worksheet streamers.
struct SheetColumnAcc {
    header: Option<String>,
    canonical_type: Option<CanonicalType>,
    telemetry: Reservoir64,
}

impl SheetColumnAcc {
    /// Creates an empty column accumulator with no header or observed cells.
    fn new() -> Self {
        Self {
            header: None,
            canonical_type: None,
            telemetry: Reservoir64::new(),
        }
    }

    /// Records one non-null typed observation and its raw byte length.
    fn observe_typed(&mut self, kind: CanonicalType, byte_len: u64) {
        self.canonical_type = Some(match self.canonical_type {
            None => kind,
            Some(existing) => CanonicalType::widen_scalar(existing, kind),
        });
        self.telemetry.observe(byte_len);
    }

    /// Records one shared-string data cell observation without loading its text bytes.
    fn observe_shared_string(&mut self) {
        self.canonical_type = Some(match self.canonical_type {
            None => CanonicalType::String,
            Some(existing) => CanonicalType::widen_scalar(existing, CanonicalType::String),
        });
        self.telemetry.observe(0);
    }

    /// Records one explicit empty cell as a null observation.
    fn observe_null(&mut self) {
        self.telemetry.observe_null();
    }

    /// Finalizes this column into a [`ColumnShape`], accounting for sparse omitted rows in O(1).
    fn finalize(self, col_idx: usize, data_rows: u64) -> ColumnShape {
        let mut telemetry = self.telemetry.finalize();
        let missing = data_rows.saturating_sub(telemetry.count);
        telemetry.count = telemetry.count.saturating_add(missing);
        telemetry.null_count = telemetry.null_count.saturating_add(missing);
        let nullable = if data_rows > 0 {
            Some(telemetry.null_count > 0)
        } else {
            None
        };
        let name = self
            .header
            .filter(|h| !h.is_empty())
            .unwrap_or_else(|| column_name(col_idx));
        ColumnShape {
            name,
            canonical_type: self.canonical_type.unwrap_or(CanonicalType::Null),
            physical_type: None,
            logical_type: None,
            nullable,
            telemetry: Some(telemetry),
        }
    }
}

/// Mutable worksheet state accumulated while streaming one XLSX or ODS sheet.
struct SheetAcc {
    name: String,
    visibility: SheetVisibility,
    profiled: bool,
    header_row_seen: bool,
    data_rows: u64,
    columns: BTreeMap<usize, SheetColumnAcc>,
    truncated: bool,
}

impl SheetAcc {
    /// Creates an empty worksheet accumulator for a declared sheet.
    fn new(name: String, visibility: SheetVisibility) -> Self {
        Self {
            name,
            visibility,
            profiled: false,
            header_row_seen: false,
            data_rows: 0,
            columns: BTreeMap::new(),
            truncated: false,
        }
    }

    /// Returns a mutable column accumulator for 1-based `col_idx` within `max_columns`.
    ///
    /// Returns `None` and marks the sheet and workbook budget truncated if
    /// `col_idx` exceeds `max_columns` or `0`.
    fn column_mut(
        &mut self,
        col_idx: usize,
        budget: &mut WorkbookBudget,
    ) -> Option<&mut SheetColumnAcc> {
        if col_idx == 0 || col_idx > budget.limits.max_columns {
            self.truncated = true;
            budget.record_metadata_cap("spreadsheet column cap exceeded");
            return None;
        }
        Some(
            self.columns
                .entry(col_idx)
                .or_insert_with(SheetColumnAcc::new),
        )
    }

    /// Finalizes this worksheet accumulator into a serializable [`TabShape`].
    fn finalize(self) -> TabShape {
        let rows = if self.profiled {
            Some(self.data_rows)
        } else {
            None
        };
        let data_rows = self.data_rows;
        let columns: Vec<ColumnShape> = self
            .columns
            .into_iter()
            .map(|(idx, acc)| acc.finalize(idx, data_rows))
            .collect();
        TabShape {
            name: Some(self.name),
            object_kind: Some(TabObjectKind::Sheet),
            visibility: Some(self.visibility),
            rows,
            row_groups: None,
            column_count: columns.len(),
            columns,
            root: None,
            truncated: self.truncated,
        }
    }
}

/// Opens a ZIP archive from `reader` through the shared [`crate::archive::Archive::audit_reader`]
/// preflight so physical (256 MiB), declared-expansion (256 MiB), entry-count (4,096), EOCD,
/// raw/normalized duplicate-name, and safe-path bounds match identically across file and byte inputs.
///
/// Accepts any seekable [`Read`] stream. Returns the validated [`ZipArchive<R>`] or an error
/// when the archive is malformed, truncated, or exceeds any container safety cap.
fn open_validated_zip<R: Read + Seek>(
    mut reader: R,
) -> Result<ZipArchive<R>, Box<dyn std::error::Error>> {
    let stream_len = reader.seek(SeekFrom::End(0))?;
    reader.seek(SeekFrom::Start(0))?;
    let (archive, _summary) = crate::archive::Archive::audit_reader(reader, stream_len)?;
    Ok(archive.into_inner())
}

/// Checks whether `entry_name` exists in `archive` without decompressing any member.
fn zip_has_entry<R: Read + Seek>(archive: &ZipArchive<R>, entry_name: &str) -> bool {
    archive.index_for_name(entry_name).is_some()
}

/// Resolves a `quick_xml` namespace lookup result into a namespace URI slice.
///
/// Rejects undeclared prefixes cleanly without panicking.
fn resolve_ns<'a>(value: ResolveResult<'a>) -> Result<&'a str, Box<dyn std::error::Error>> {
    match value {
        ResolveResult::Bound(ns) => Ok(ns.0),
        ResolveResult::Unbound => Ok(""),
        ResolveResult::Unknown(_) => Err("undeclared XML namespace prefix".into()),
    }
}

/// Returns `true` when `err` is an I/O error raised by [`BoundedReader`] hitting its byte cap.
fn is_xml_scan_cap_error(err: &quick_xml::Error) -> bool {
    matches!(err, quick_xml::Error::Io(io_err) if is_scan_cap_error(io_err.as_ref()))
}

/// Appends `chunk` to a single-cell candidate header buffer, clipping cleanly
/// at UTF-8 char boundaries to at most [`MAX_SINGLE_HEADER_BYTES`].
///
/// Cumulative workbook header byte budgeting is enforced uniformly at
/// assignment time via [`WorkbookBudget::try_assign_header`] so repeated ODS
/// columns and shared XLSX strings cannot bypass [`MAX_HEADER_NAME_BYTES`].
fn append_single_header(dst: &mut String, chunk: &str) {
    if chunk.is_empty() {
        return;
    }
    let allowed = MAX_SINGLE_HEADER_BYTES.saturating_sub(dst.len());
    if allowed == 0 {
        return;
    }
    let take = if chunk.len() <= allowed {
        chunk.len()
    } else {
        let mut end = allowed;
        while end > 0 && !chunk.is_char_boundary(end) {
            end -= 1;
        }
        end
    };
    dst.push_str(&chunk[..take]);
}

/// Appends one XML general/character entity reference into a single-cell header buffer.
fn append_general_ref_to_single_header(
    dst: &mut String,
    event: &BytesRef<'_>,
    version: XmlVersion,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(ch) = event.resolve_char_ref()? {
        let mut utf8 = [0u8; 4];
        let encoded = ch.encode_utf8(&mut utf8);
        append_single_header(dst, encoded);
        return Ok(());
    }
    let resolved = match event.xml_content(version).as_ref() {
        "amp" => "&",
        "lt" => "<",
        "gt" => ">",
        "quot" => "\"",
        "apos" => "'",
        _ => return Err("unsupported XML entity reference".into()),
    };
    append_single_header(dst, resolved);
    Ok(())
}

/// Parses an OOXML A1-style cell coordinate into 1-based `(row, col)` without
/// capping `col` at [`MAX_COLUMNS`].
///
/// Accepts an ASCII coordinate matching `[A-Za-z]+[1-9][0-9]*`. Returns
/// `Some((row, col))` when syntactically valid and representable in `usize`,
/// or `None` when malformed, zero-rowed, or overflowing `usize`.
fn parse_xlsx_cell_ref(coord: &str) -> Option<(usize, usize)> {
    let bytes = coord.as_bytes();
    let split = bytes.iter().position(|b| !b.is_ascii_alphabetic())?;
    if split == 0 {
        return None;
    }
    let (letters, digits) = bytes.split_at(split);
    if digits.is_empty() || digits[0] == b'0' || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let mut col = 0usize;
    for &b in letters {
        let ordinal = (b.to_ascii_uppercase() - b'A' + 1) as usize;
        col = col.checked_mul(26)?.checked_add(ordinal)?;
    }
    let row = std::str::from_utf8(digits).ok()?.parse::<usize>().ok()?;
    if row == 0 {
        return None;
    }
    Some((row, col))
}

/// Accumulates byte length, non-whitespace presence, and float-marker presence for a data cell without retaining text.
#[derive(Default, Clone, Copy)]
struct DataTextProbe {
    byte_len: u64,
    saw_non_ws: bool,
    saw_float_marker: bool,
}

impl DataTextProbe {
    /// Inspects a text chunk without retaining any bytes.
    fn observe_str(&mut self, chunk: &str) {
        self.byte_len = self.byte_len.saturating_add(chunk.len() as u64);
        if !self.saw_non_ws && chunk.bytes().any(|b| !b.is_ascii_whitespace()) {
            self.saw_non_ws = true;
        }
        if !self.saw_float_marker && chunk.bytes().any(|b| matches!(b, b'.' | b'e' | b'E')) {
            self.saw_float_marker = true;
        }
    }

    /// Inspects one XML entity reference without allocating or retaining text.
    fn observe_general_ref(
        &mut self,
        event: &BytesRef<'_>,
        version: XmlVersion,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if let Some(ch) = event.resolve_char_ref()? {
            self.byte_len = self.byte_len.saturating_add(ch.len_utf8() as u64);
            if !ch.is_ascii_whitespace() {
                self.saw_non_ws = true;
            }
            if matches!(ch, '.' | 'e' | 'E') {
                self.saw_float_marker = true;
            }
            return Ok(());
        }
        match event.xml_content(version).as_ref() {
            "amp" | "lt" | "gt" | "quot" | "apos" => {
                self.byte_len = self.byte_len.saturating_add(1);
                self.saw_non_ws = true;
                Ok(())
            }
            _ => Err("unsupported XML entity reference".into()),
        }
    }

    /// Adds `count` virtual ASCII whitespace bytes (used for ODF `<text:s/>`).
    fn observe_spaces(&mut self, count: u64) {
        self.byte_len = self.byte_len.saturating_add(count);
    }
}

/// Returns `true` if `ns` is Transitional or Strict OOXML SpreadsheetML (or unbound).
fn is_xlsx_main_ns(ns: &str) -> bool {
    ns == OOXML_MAIN || ns == OOXML_STRICT_MAIN || ns.is_empty()
}

/// Returns `true` if `ns` is Transitional or Strict OOXML OfficeDocument relationships.
fn is_xlsx_rel_ns(ns: &str) -> bool {
    ns == OOXML_REL || ns == OOXML_STRICT_REL
}

/// One parsed entry from `xl/_rels/workbook.xml.rels`.
struct XlsxRelationship {
    rel_type: String,
    target: String,
    target_mode: Option<String>,
}

/// Parsed workbook relationships and optional resolved `sharedStrings.xml` path.
struct XlsxRelationships {
    by_id: HashMap<String, XlsxRelationship>,
    shared_strings: Option<String>,
}

/// One declared sheet entry from `xl/workbook.xml`.
struct XlsxSheetDecl {
    name: String,
    visibility: SheetVisibility,
    target: String,
    is_worksheet: bool,
}

/// One cell captured on the first populated (header) row of an XLSX worksheet.
enum XlsxHeaderCell {
    Literal(String),
    SharedString(usize),
    BudgetExceeded,
}

/// Pending shared-string header lookup recorded during worksheet streaming.
struct PendingSstHeader {
    sheet_idx: usize,
    col_idx: usize,
    sst_idx: usize,
}

/// OOXML cell `t` attribute classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum XlsxCellKind {
    SharedString,
    InlineStr,
    FormulaStr,
    Boolean,
    Error,
    Date,
    Numeric,
}

impl XlsxCellKind {
    /// Maps an OOXML `<c t="...">` attribute value into [`XlsxCellKind`].
    fn from_attr(attr: Option<&str>) -> Self {
        match attr {
            Some("s") => Self::SharedString,
            Some("inlineStr") => Self::InlineStr,
            Some("str") => Self::FormulaStr,
            Some("b") => Self::Boolean,
            Some("e") => Self::Error,
            Some("d") => Self::Date,
            _ => Self::Numeric,
        }
    }
}

/// Extracts an unnamespaced attribute value from a `quick_xml` start element.
fn get_plain_attr(
    event: &BytesStart<'_>,
    expected_name: &str,
    version: XmlVersion,
) -> Result<Option<String>, Box<dyn std::error::Error>> {
    for attr in event.attributes() {
        let attr = attr?;
        if attr.key.as_ref() == expected_name {
            return Ok(Some(attr.normalized_value(version)?.into_owned()));
        }
    }
    Ok(None)
}

/// Discovers the main OOXML workbook part path from `[Content_Types].xml`, falling back to `xl/workbook.xml`.
fn discover_xlsx_workbook_part<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    budget: &mut WorkbookBudget,
) -> Result<String, Box<dyn std::error::Error>> {
    if zip_has_entry(archive, "[Content_Types].xml") {
        let limit = budget.xml_bytes_remaining.min(MAX_CONTROL_PART_BYTES);
        let entry = archive.by_name("[Content_Types].xml")?;
        let mut reader = NsReader::from_reader(BufReader::new(BoundedReader::new(entry, limit)));
        reader.config_mut().expand_empty_elements = true;
        let mut buf = Vec::new();
        let mut version = XmlVersion::default();
        let mut depth = 0usize;
        let mut found: Option<String> = None;

        loop {
            buf.clear();
            let event = match reader.read_event_into(&mut buf) {
                Ok(ev) => ev,
                Err(err) => {
                    budget.charge_xml_bytes(reader.get_ref().get_ref().bytes_read());
                    return Err(Box::new(err));
                }
            };
            match event {
                Event::Start(e) => {
                    depth += 1;
                    if depth > MAX_XML_DEPTH {
                        return Err("XML depth cap exceeded".into());
                    }
                    let (ns_res, local) = reader.resolver().resolve_element(e.name());
                    let ns = resolve_ns(ns_res)?;
                    if (ns == OOXML_CT || ns.is_empty()) && local.as_ref() == "Override" {
                        let content_type = get_plain_attr(&e, "ContentType", version)?;
                        let is_workbook = matches!(
                            content_type.as_deref(),
                            Some(
                                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"
                                    | "application/vnd.ms-excel.sheet.macroEnabled.main+xml"
                            )
                        );
                        if is_workbook {
                            let raw_part = get_plain_attr(&e, "PartName", version)?
                                .ok_or("OOXML main part missing PartName")?;
                            let cleaned = raw_part.trim_start_matches('/');
                            if cleaned.split('/').any(|p| matches!(p, ".." | "." | ""))
                                || cleaned.contains('\\')
                            {
                                return Err("unsafe OOXML main part name".into());
                            }
                            let validated = resolve_part("", cleaned)?;
                            if found.replace(validated).is_some() {
                                return Err("ambiguous OOXML main parts".into());
                            }
                        }
                    }
                }
                Event::End(_) => depth = depth.saturating_sub(1),
                Event::Decl(e) => version = e.xml_version()?,
                Event::DocType(_) => return Err("XML DTDs are prohibited".into()),
                Event::Eof => break,
                _ => {}
            }
        }
        budget.charge_xml_bytes(reader.get_ref().get_ref().bytes_read());
        if let Some(part) = found {
            return Ok(part);
        }
    }

    if zip_has_entry(archive, "xl/workbook.xml") {
        return Ok("xl/workbook.xml".to_owned());
    }
    Err("missing OOXML workbook part".into())
}

/// Parses `xl/_rels/workbook.xml.rels` into an ID-indexed relationship table and optional `sharedStrings` target.
fn parse_xlsx_relationships<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    workbook_part: &str,
    budget: &mut WorkbookBudget,
) -> Result<XlsxRelationships, Box<dyn std::error::Error>> {
    let (dir, file) = workbook_part
        .rsplit_once('/')
        .unwrap_or(("", workbook_part));
    let rels_path = if dir.is_empty() {
        format!("_rels/{file}.rels")
    } else {
        format!("{dir}/_rels/{file}.rels")
    };
    if !zip_has_entry(archive, &rels_path) {
        return Err(format!("missing workbook relationships part {rels_path}").into());
    }

    let limit = budget.xml_bytes_remaining.min(MAX_CONTROL_PART_BYTES);
    let entry = archive.by_name(&rels_path)?;
    let mut reader = NsReader::from_reader(BufReader::new(BoundedReader::new(entry, limit)));
    reader.config_mut().expand_empty_elements = true;
    let mut buf = Vec::new();
    let mut version = XmlVersion::default();
    let mut depth = 0usize;
    let mut rels = HashMap::new();
    let mut shared_strings_path: Option<String> = None;

    loop {
        buf.clear();
        let event = match reader.read_event_into(&mut buf) {
            Ok(ev) => ev,
            Err(err) => {
                budget.charge_xml_bytes(reader.get_ref().get_ref().bytes_read());
                return Err(Box::new(err));
            }
        };
        match event {
            Event::Start(e) => {
                depth += 1;
                if depth > MAX_XML_DEPTH {
                    return Err("XML depth cap exceeded".into());
                }
                let (ns_res, local) = reader.resolver().resolve_element(e.name());
                let ns = resolve_ns(ns_res)?;
                if (ns == OOXML_PKG || ns.is_empty()) && local.as_ref() == "Relationship" {
                    let id = get_plain_attr(&e, "Id", version)?.ok_or("relationship missing Id")?;
                    let rel_type = get_plain_attr(&e, "Type", version)?.unwrap_or_default();
                    let target = get_plain_attr(&e, "Target", version)?
                        .ok_or("relationship missing Target")?;
                    let target_mode = get_plain_attr(&e, "TargetMode", version)?;

                    let is_sst = rel_type == format!("{OOXML_REL}/sharedStrings")
                        || rel_type == format!("{OOXML_STRICT_REL}/sharedStrings");
                    if is_sst {
                        if target_mode.as_deref().is_some_and(|m| m != "Internal") {
                            return Err("external sharedStrings relationship is unsupported".into());
                        }
                        let resolved = resolve_part(workbook_part, &target)?;
                        if shared_strings_path.replace(resolved).is_some() {
                            return Err("duplicate sharedStrings relationship".into());
                        }
                    }

                    if rels.len() >= budget.limits.max_sheets.saturating_mul(4).max(64) {
                        return Err("workbook relationship cap exceeded".into());
                    }
                    if rels
                        .insert(
                            id,
                            XlsxRelationship {
                                rel_type,
                                target,
                                target_mode,
                            },
                        )
                        .is_some()
                    {
                        return Err("duplicate workbook relationship id".into());
                    }
                }
            }
            Event::End(_) => depth = depth.saturating_sub(1),
            Event::Decl(e) => version = e.xml_version()?,
            Event::DocType(_) => return Err("XML DTDs are prohibited".into()),
            Event::Eof => break,
            _ => {}
        }
    }
    budget.charge_xml_bytes(reader.get_ref().get_ref().bytes_read());
    drop(reader);

    if shared_strings_path.is_none() && zip_has_entry(archive, "xl/sharedStrings.xml") {
        shared_strings_path = Some("xl/sharedStrings.xml".to_owned());
    }
    Ok(XlsxRelationships {
        by_id: rels,
        shared_strings: shared_strings_path,
    })
}

/// Parses `xl/workbook.xml` to discover sheets in workbook order with visibility and validated targets.
fn parse_xlsx_workbook<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    workbook_part: &str,
    rels: &HashMap<String, XlsxRelationship>,
    budget: &mut WorkbookBudget,
) -> Result<(Vec<XlsxSheetDecl>, u64), Box<dyn std::error::Error>> {
    let limit = budget.xml_bytes_remaining.min(MAX_CONTROL_PART_BYTES);
    let entry = archive.by_name(workbook_part)?;
    let mut reader = NsReader::from_reader(BufReader::new(BoundedReader::new(entry, limit)));
    reader.config_mut().expand_empty_elements = true;
    let mut buf = Vec::new();
    let mut version = XmlVersion::default();
    let mut depth = 0usize;
    let mut sheets = Vec::new();
    let mut declared_count = 0u64;

    loop {
        buf.clear();
        let event = match reader.read_event_into(&mut buf) {
            Ok(ev) => ev,
            Err(err) => {
                budget.charge_xml_bytes(reader.get_ref().get_ref().bytes_read());
                return Err(Box::new(err));
            }
        };
        match event {
            Event::Start(e) => {
                depth += 1;
                if depth > MAX_XML_DEPTH {
                    return Err("XML depth cap exceeded".into());
                }
                let (ns_res, local) = reader.resolver().resolve_element(e.name());
                let ns = resolve_ns(ns_res)?;
                if is_xlsx_main_ns(ns) && local.as_ref() == "sheet" {
                    declared_count = declared_count.saturating_add(1);
                    if sheets.len() >= budget.limits.max_sheets {
                        budget.record_metadata_cap("workbook sheet cap exceeded");
                        continue;
                    }
                    let mut name = String::new();
                    let mut visibility = SheetVisibility::Visible;
                    let mut rel_id: Option<String> = None;

                    for attr in e.attributes() {
                        let attr = attr?;
                        let key_str = attr.key.as_ref();
                        if key_str == "xmlns" || key_str.starts_with("xmlns:") {
                            continue;
                        }
                        let (attr_ns_res, attr_local) =
                            reader.resolver().resolve_attribute(attr.key);
                        let attr_ns = resolve_ns(attr_ns_res)?;
                        let val = attr.normalized_value(version)?;
                        match (attr_ns, attr_local.as_ref()) {
                            ("", "name") => name = val.into_owned(),
                            ("", "state") => {
                                visibility = match val.as_ref() {
                                    "hidden" => SheetVisibility::Hidden,
                                    "veryHidden" => SheetVisibility::VeryHidden,
                                    _ => SheetVisibility::Visible,
                                };
                            }
                            (ns_uri, "id") if is_xlsx_rel_ns(ns_uri) => {
                                rel_id = Some(val.into_owned());
                            }
                            _ => {}
                        }
                    }

                    let id = rel_id.ok_or("worksheet declaration missing r:id")?;
                    let rel = rels.get(&id).ok_or("missing worksheet relationship id")?;
                    if rel.target_mode.as_deref().is_some_and(|m| m != "Internal") {
                        return Err("external worksheet relationship is unsupported".into());
                    }
                    let target = resolve_part(workbook_part, &rel.target)?;
                    let is_worksheet = rel.rel_type == format!("{OOXML_REL}/worksheet")
                        || rel.rel_type == format!("{OOXML_STRICT_REL}/worksheet");
                    let is_other_sheet = rel.rel_type.ends_with("/chartsheet")
                        || rel.rel_type.ends_with("/dialogsheet");
                    if !is_worksheet && !is_other_sheet {
                        return Err("mismatched worksheet relationship type".into());
                    }
                    sheets.push(XlsxSheetDecl {
                        name,
                        visibility,
                        target,
                        is_worksheet,
                    });
                }
            }
            Event::End(_) => depth = depth.saturating_sub(1),
            Event::Decl(e) => version = e.xml_version()?,
            Event::DocType(_) => return Err("XML DTDs are prohibited".into()),
            Event::Eof => break,
            _ => {}
        }
    }
    budget.charge_xml_bytes(reader.get_ref().get_ref().bytes_read());
    Ok((sheets, declared_count))
}

/// Active cell parsing state while streaming an XLSX worksheet XML part.
struct XlsxActiveCell {
    col_idx: usize,
    kind: XlsxCellKind,
    is_header_candidate: bool,
    in_v: bool,
    in_is: bool,
    in_t: bool,
    rph_depth: usize,
    header_buf: String,
    v_int_buf: String,
    data_probe: DataTextProbe,
}

impl XlsxActiveCell {
    /// Creates fresh streaming state for one `<c>` element.
    fn new(col_idx: usize, kind: XlsxCellKind, is_header_candidate: bool) -> Self {
        Self {
            col_idx,
            kind,
            is_header_candidate,
            in_v: false,
            in_is: false,
            in_t: false,
            rph_depth: 0,
            header_buf: String::new(),
            v_int_buf: String::new(),
            data_probe: DataTextProbe::default(),
        }
    }
}

/// Commits one completed `<c>` element on a data row into `sheet` without retaining cell text.
fn finish_xlsx_data_cell(
    cell: XlsxActiveCell,
    sheet: &mut SheetAcc,
    budget: &mut WorkbookBudget,
    row_has_content: &mut bool,
) {
    let Some(col) = sheet.column_mut(cell.col_idx, budget) else {
        return;
    };
    let probe = cell.data_probe;
    match cell.kind {
        XlsxCellKind::SharedString => {
            if !probe.saw_non_ws {
                col.observe_null();
            } else {
                *row_has_content = true;
                col.observe_shared_string();
            }
        }
        XlsxCellKind::InlineStr
        | XlsxCellKind::FormulaStr
        | XlsxCellKind::Error
        | XlsxCellKind::Date => {
            if !probe.saw_non_ws {
                col.observe_null();
            } else {
                *row_has_content = true;
                col.observe_typed(CanonicalType::String, probe.byte_len);
            }
        }
        XlsxCellKind::Boolean => {
            if !probe.saw_non_ws {
                col.observe_null();
            } else {
                *row_has_content = true;
                col.observe_typed(CanonicalType::Boolean, probe.byte_len);
            }
        }
        XlsxCellKind::Numeric => {
            if !probe.saw_non_ws {
                col.observe_null();
            } else {
                *row_has_content = true;
                let canonical = if probe.saw_float_marker {
                    CanonicalType::Float
                } else {
                    CanonicalType::Integer
                };
                col.observe_typed(canonical, probe.byte_len);
            }
        }
    }
}

/// Streams a single XLSX worksheet XML entry, populating column types, telemetry, and header SST indices.
#[allow(clippy::too_many_arguments)]
fn stream_xlsx_worksheet<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    sheet_idx: usize,
    target: &str,
    sheet: &mut SheetAcc,
    pending_sst: &mut Vec<PendingSstHeader>,
    needed_sst: &mut HashSet<usize>,
    budget: &mut WorkbookBudget,
) -> Result<(), Box<dyn std::error::Error>> {
    if !zip_has_entry(archive, target) {
        return Err(format!("missing worksheet part {target}").into());
    }
    if budget.is_work_exhausted() {
        sheet.truncated = true;
        return Ok(());
    }

    sheet.profiled = true;
    let limit = budget.xml_bytes_remaining;
    let entry = archive.by_name(target)?;
    let mut reader = NsReader::from_reader(BufReader::new(BoundedReader::new(entry, limit)));
    reader.config_mut().expand_empty_elements = true;

    let mut buf = Vec::new();
    let mut version = XmlVersion::default();
    let mut depth = 0usize;
    let mut in_row = false;
    let mut prev_row_num = 0usize;
    let mut prev_col_idx = 0usize;
    let mut row_has_content = false;
    let mut header_row_cells: Vec<(usize, XlsxHeaderCell)> = Vec::new();
    let mut row_header_bytes_buffered = 0usize;
    let mut row_header_budget_exceeded = false;
    let mut active_cell: Option<XlsxActiveCell> = None;

    loop {
        buf.clear();
        let event = match reader.read_event_into(&mut buf) {
            Ok(ev) => ev,
            Err(err) => {
                let cap_hit = is_xml_scan_cap_error(&err) || reader.get_ref().get_ref().cap_hit();
                budget.charge_xml_bytes(reader.get_ref().get_ref().bytes_read());
                if cap_hit {
                    budget.record_scan_cap();
                    sheet.truncated = true;
                    return Ok(());
                }
                return Err(Box::new(err));
            }
        };

        match event {
            Event::Start(e) => {
                depth += 1;
                if depth > MAX_XML_DEPTH {
                    budget.charge_xml_bytes(reader.get_ref().get_ref().bytes_read());
                    return Err("XML depth cap exceeded".into());
                }
                let (ns_res, local) = reader.resolver().resolve_element(e.name());
                let ns = resolve_ns(ns_res)?;
                if !is_xlsx_main_ns(ns) {
                    continue;
                }
                match local.as_ref() {
                    "dimension" => {
                        if let Some(dim_ref) = get_plain_attr(&e, "ref", version)? {
                            // Optional dimension hint: validate syntax cleanly without failing on eccentric refs.
                            let (a, b) = dim_ref.split_once(':').unwrap_or((&dim_ref, &dim_ref));
                            let _ = parse_xlsx_cell_ref(a);
                            let _ = parse_xlsx_cell_ref(b);
                        }
                    }
                    "row" => {
                        in_row = true;
                        prev_col_idx = 0;
                        row_has_content = false;
                        header_row_cells.clear();
                        row_header_bytes_buffered = 0;
                        row_header_budget_exceeded = false;
                        prev_row_num = match get_plain_attr(&e, "r", version)? {
                            Some(raw) => raw
                                .parse::<usize>()
                                .ok()
                                .filter(|&n| (1..=MAX_WORKSHEET_ROWS).contains(&n))
                                .unwrap_or_else(|| prev_row_num.saturating_add(1)),
                            None => prev_row_num.saturating_add(1),
                        };
                    }
                    "c" if in_row => {
                        if !budget.charge_cells(1) {
                            sheet.truncated = true;
                            break;
                        }
                        let resolved_col = match get_plain_attr(&e, "r", version)? {
                            Some(coord) => match parse_xlsx_cell_ref(&coord) {
                                Some((_row, col)) => {
                                    prev_col_idx = col;
                                    if col == 0 || col > budget.limits.max_columns {
                                        sheet.truncated = true;
                                        budget
                                            .record_metadata_cap("spreadsheet column cap exceeded");
                                        None
                                    } else {
                                        Some(col)
                                    }
                                }
                                None => {
                                    prev_col_idx = usize::MAX;
                                    sheet.truncated = true;
                                    budget.record_metadata_cap("invalid XLSX cell coordinate");
                                    None
                                }
                            },
                            None => {
                                let next_col = prev_col_idx.saturating_add(1);
                                prev_col_idx = next_col;
                                if next_col == 0 || next_col > budget.limits.max_columns {
                                    sheet.truncated = true;
                                    budget.record_metadata_cap("spreadsheet column cap exceeded");
                                    None
                                } else {
                                    Some(next_col)
                                }
                            }
                        };
                        if let Some(col_idx) = resolved_col {
                            let kind = XlsxCellKind::from_attr(
                                get_plain_attr(&e, "t", version)?.as_deref(),
                            );
                            active_cell =
                                Some(XlsxActiveCell::new(col_idx, kind, !sheet.header_row_seen));
                        } else {
                            active_cell = None;
                        }
                    }
                    "v" => {
                        if let Some(cell) = active_cell.as_mut() {
                            cell.in_v = true;
                        }
                    }
                    "is" => {
                        if let Some(cell) = active_cell.as_mut() {
                            cell.in_is = true;
                        }
                    }
                    "rPh" => {
                        if let Some(cell) = active_cell.as_mut() {
                            cell.rph_depth += 1;
                        }
                    }
                    "t" => {
                        if let Some(cell) = active_cell.as_mut()
                            && cell.in_is
                            && cell.rph_depth == 0
                        {
                            cell.in_t = true;
                        }
                    }
                    _ => {}
                }
            }
            Event::Text(e) => {
                if let Some(cell) = active_cell.as_mut() {
                    let want_text =
                        (cell.in_v && cell.kind != XlsxCellKind::InlineStr) || cell.in_t;
                    if want_text {
                        let text = e.xml_content(version);
                        if cell.is_header_candidate {
                            if cell.kind == XlsxCellKind::SharedString {
                                if cell.v_int_buf.len() < 32 {
                                    cell.v_int_buf.push_str(text.as_ref());
                                }
                            } else {
                                append_single_header(&mut cell.header_buf, text.as_ref());
                            }
                        } else {
                            cell.data_probe.observe_str(text.as_ref());
                        }
                    }
                }
            }
            Event::CData(e) => {
                if let Some(cell) = active_cell.as_mut() {
                    let want_text =
                        (cell.in_v && cell.kind != XlsxCellKind::InlineStr) || cell.in_t;
                    if want_text {
                        let text = e.xml_content(version);
                        if cell.is_header_candidate {
                            if cell.kind == XlsxCellKind::SharedString {
                                if cell.v_int_buf.len() < 32 {
                                    cell.v_int_buf.push_str(text.as_ref());
                                }
                            } else {
                                append_single_header(&mut cell.header_buf, text.as_ref());
                            }
                        } else {
                            cell.data_probe.observe_str(text.as_ref());
                        }
                    }
                }
            }
            Event::GeneralRef(e) => {
                if let Some(cell) = active_cell.as_mut() {
                    let want_text =
                        (cell.in_v && cell.kind != XlsxCellKind::InlineStr) || cell.in_t;
                    if want_text {
                        if cell.is_header_candidate {
                            if cell.kind != XlsxCellKind::SharedString {
                                append_general_ref_to_single_header(
                                    &mut cell.header_buf,
                                    &e,
                                    version,
                                )?;
                            }
                        } else {
                            cell.data_probe.observe_general_ref(&e, version)?;
                        }
                    }
                }
            }
            Event::End(e) => {
                depth = depth.saturating_sub(1);
                let (ns_res, local) = reader.resolver().resolve_element(e.name());
                let ns = resolve_ns(ns_res)?;
                if !is_xlsx_main_ns(ns) {
                    continue;
                }
                match local.as_ref() {
                    "t" => {
                        if let Some(cell) = active_cell.as_mut() {
                            cell.in_t = false;
                        }
                    }
                    "rPh" => {
                        if let Some(cell) = active_cell.as_mut() {
                            cell.rph_depth = cell.rph_depth.saturating_sub(1);
                        }
                    }
                    "is" => {
                        if let Some(cell) = active_cell.as_mut() {
                            cell.in_is = false;
                            cell.in_t = false;
                        }
                    }
                    "v" => {
                        if let Some(cell) = active_cell.as_mut() {
                            cell.in_v = false;
                        }
                    }
                    "c" => {
                        if let Some(cell) = active_cell.take() {
                            if cell.is_header_candidate {
                                match cell.kind {
                                    XlsxCellKind::SharedString => {
                                        if let Ok(sst_idx) = cell.v_int_buf.trim().parse::<usize>()
                                        {
                                            header_row_cells.push((
                                                cell.col_idx,
                                                XlsxHeaderCell::SharedString(sst_idx),
                                            ));
                                        }
                                    }
                                    XlsxCellKind::Boolean => {
                                        let trimmed = cell.header_buf.trim();
                                        if !trimmed.is_empty() {
                                            let label = match trimmed {
                                                "1" => "true".to_owned(),
                                                "0" => "false".to_owned(),
                                                other => other.to_owned(),
                                            };
                                            if budget.header_budget_exhausted
                                                || row_header_budget_exceeded
                                                || row_header_bytes_buffered
                                                    .saturating_add(label.len())
                                                    > budget.header_bytes_remaining
                                            {
                                                row_header_budget_exceeded = true;
                                                header_row_cells.push((
                                                    cell.col_idx,
                                                    XlsxHeaderCell::BudgetExceeded,
                                                ));
                                            } else {
                                                row_header_bytes_buffered =
                                                    row_header_bytes_buffered
                                                        .saturating_add(label.len());
                                                header_row_cells.push((
                                                    cell.col_idx,
                                                    XlsxHeaderCell::Literal(label),
                                                ));
                                            }
                                        }
                                    }
                                    _ => {
                                        if !cell.header_buf.trim().is_empty() {
                                            let len = cell.header_buf.len();
                                            if budget.header_budget_exhausted
                                                || row_header_budget_exceeded
                                                || row_header_bytes_buffered.saturating_add(len)
                                                    > budget.header_bytes_remaining
                                            {
                                                row_header_budget_exceeded = true;
                                                header_row_cells.push((
                                                    cell.col_idx,
                                                    XlsxHeaderCell::BudgetExceeded,
                                                ));
                                            } else {
                                                row_header_bytes_buffered =
                                                    row_header_bytes_buffered.saturating_add(len);
                                                header_row_cells.push((
                                                    cell.col_idx,
                                                    XlsxHeaderCell::Literal(cell.header_buf),
                                                ));
                                            }
                                        }
                                    }
                                }
                            } else {
                                finish_xlsx_data_cell(cell, sheet, budget, &mut row_has_content);
                            }
                        }
                    }
                    "row" => {
                        in_row = false;
                        if !sheet.header_row_seen {
                            if !header_row_cells.is_empty() {
                                sheet.header_row_seen = true;
                                for (col_idx, header_cell) in header_row_cells.drain(..) {
                                    let Some(col) = sheet.column_mut(col_idx, budget) else {
                                        continue;
                                    };
                                    match header_cell {
                                        XlsxHeaderCell::Literal(text) => {
                                            if !budget.try_assign_header(
                                                &mut col.header,
                                                Cow::Owned(text),
                                            ) {
                                                sheet.truncated = true;
                                            }
                                        }
                                        XlsxHeaderCell::BudgetExceeded => {
                                            budget.exhaust_header_budget();
                                            sheet.truncated = true;
                                        }
                                        XlsxHeaderCell::SharedString(sst_idx) => {
                                            if budget.header_budget_exhausted {
                                                budget.exhaust_header_budget();
                                                sheet.truncated = true;
                                            } else if needed_sst.contains(&sst_idx)
                                                || needed_sst.len()
                                                    < budget.limits.max_header_sst_indices
                                            {
                                                needed_sst.insert(sst_idx);
                                                pending_sst.push(PendingSstHeader {
                                                    sheet_idx,
                                                    col_idx,
                                                    sst_idx,
                                                });
                                            } else {
                                                sheet.truncated = true;
                                                budget.record_metadata_cap(
                                                    "XLSX header shared-string index cap exceeded",
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        } else if row_has_content {
                            sheet.data_rows = sheet.data_rows.saturating_add(1);
                        }
                    }
                    _ => {}
                }
            }
            Event::Decl(e) => version = e.xml_version()?,
            Event::DocType(_) => {
                budget.charge_xml_bytes(reader.get_ref().get_ref().bytes_read());
                return Err("XML DTDs are prohibited".into());
            }
            Event::Eof => break,
            _ => {}
        }
    }

    budget.charge_xml_bytes(reader.get_ref().get_ref().bytes_read());
    Ok(())
}

/// Runs a single streaming pass over `xl/sharedStrings.xml`, retaining ONLY `<si>` entries referenced by row-1 headers.
///
/// Discards every non-header `<si>` immediately without allocating or storing
/// body strings, and stops streaming early as soon as all required header
/// indices have been resolved.
fn resolve_xlsx_shared_string_headers<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    sst_path: &str,
    pending_sst: &[PendingSstHeader],
    needed_sst: &HashSet<usize>,
    sheets: &mut [SheetAcc],
    budget: &mut WorkbookBudget,
) -> Result<(), Box<dyn std::error::Error>> {
    if needed_sst.is_empty() || !zip_has_entry(archive, sst_path) {
        return Ok(());
    }
    if budget.header_budget_exhausted {
        for req in pending_sst {
            if let Some(sheet) = sheets.get_mut(req.sheet_idx) {
                sheet.truncated = true;
            }
        }
        return Ok(());
    }
    if budget.xml_bytes_remaining == 0 {
        budget.record_scan_cap();
        for req in pending_sst {
            if let Some(sheet) = sheets.get_mut(req.sheet_idx) {
                sheet.truncated = true;
            }
        }
        return Ok(());
    }

    let limit = budget.xml_bytes_remaining;
    let entry = archive.by_name(sst_path)?;
    let mut reader = NsReader::from_reader(BufReader::new(BoundedReader::new(entry, limit)));
    reader.config_mut().expand_empty_elements = true;

    let mut buf = Vec::new();
    let mut version = XmlVersion::default();
    let mut depth = 0usize;
    let mut si_index = 0usize;
    let mut in_si = false;
    let mut si_needed = false;
    let mut in_t = false;
    let mut rph_depth = 0usize;
    let mut current_header = String::new();
    let mut resolved: HashMap<usize, String> = HashMap::with_capacity(needed_sst.len().min(1024));
    let mut resolved_bytes = 0usize;
    let mut remaining_needed = needed_sst.len();
    let mut sst_resolved_cap_hit = false;
    let mut sst_scan_cap_hit = false;

    loop {
        buf.clear();
        let event = match reader.read_event_into(&mut buf) {
            Ok(ev) => ev,
            Err(err) => {
                let cap_hit = is_xml_scan_cap_error(&err) || reader.get_ref().get_ref().cap_hit();
                budget.charge_xml_bytes(reader.get_ref().get_ref().bytes_read());
                if cap_hit {
                    budget.record_scan_cap();
                    sst_scan_cap_hit = true;
                    break;
                }
                return Err(Box::new(err));
            }
        };

        match event {
            Event::Start(e) => {
                depth += 1;
                if depth > MAX_XML_DEPTH {
                    budget.charge_xml_bytes(reader.get_ref().get_ref().bytes_read());
                    return Err("XML depth cap exceeded".into());
                }
                let (ns_res, local) = reader.resolver().resolve_element(e.name());
                let ns = resolve_ns(ns_res)?;
                if !is_xlsx_main_ns(ns) {
                    continue;
                }
                match local.as_ref() {
                    "si" => {
                        in_si = true;
                        si_needed = needed_sst.contains(&si_index);
                        in_t = false;
                        rph_depth = 0;
                        current_header.clear();
                    }
                    "rPh" if in_si => {
                        rph_depth += 1;
                    }
                    "t" if in_si && si_needed && rph_depth == 0 => {
                        in_t = true;
                    }
                    _ => {}
                }
            }
            Event::Text(e) if si_needed && in_t => {
                let text = e.xml_content(version);
                append_single_header(&mut current_header, text.as_ref());
            }
            Event::CData(e) if si_needed && in_t => {
                let text = e.xml_content(version);
                append_single_header(&mut current_header, text.as_ref());
            }
            Event::GeneralRef(e) if si_needed && in_t => {
                append_general_ref_to_single_header(&mut current_header, &e, version)?;
            }
            Event::End(e) => {
                depth = depth.saturating_sub(1);
                let (ns_res, local) = reader.resolver().resolve_element(e.name());
                let ns = resolve_ns(ns_res)?;
                if !is_xlsx_main_ns(ns) {
                    continue;
                }
                match local.as_ref() {
                    "t" => in_t = false,
                    "rPh" => rph_depth = rph_depth.saturating_sub(1),
                    "si" => {
                        if si_needed {
                            let text = std::mem::take(&mut current_header);
                            if resolved_bytes.saturating_add(text.len())
                                > budget.header_bytes_remaining
                            {
                                sst_resolved_cap_hit = true;
                                break;
                            }
                            resolved_bytes = resolved_bytes.saturating_add(text.len());
                            resolved.insert(si_index, text);
                            remaining_needed = remaining_needed.saturating_sub(1);
                            if remaining_needed == 0 {
                                break;
                            }
                        }
                        si_index = si_index.saturating_add(1);
                        in_si = false;
                        si_needed = false;
                        in_t = false;
                        rph_depth = 0;
                    }
                    _ => {}
                }
            }
            Event::Decl(e) => version = e.xml_version()?,
            Event::DocType(_) => {
                budget.charge_xml_bytes(reader.get_ref().get_ref().bytes_read());
                return Err("XML DTDs are prohibited".into());
            }
            Event::Eof => break,
            _ => {}
        }
    }

    budget.charge_xml_bytes(reader.get_ref().get_ref().bytes_read());

    for req in pending_sst {
        let Some(sheet) = sheets.get_mut(req.sheet_idx) else {
            continue;
        };
        let Some(col) = sheet.columns.get_mut(&req.col_idx) else {
            continue;
        };
        if let Some(text) = resolved.get(&req.sst_idx) {
            if !budget.try_assign_header(&mut col.header, Cow::Borrowed(text.as_str())) {
                sheet.truncated = true;
            }
        } else if sst_resolved_cap_hit {
            budget.exhaust_header_budget();
            sheet.truncated = true;
        } else if sst_scan_cap_hit {
            sheet.truncated = true;
        }
    }
    Ok(())
}

/// Builds the finalized [`SpreadsheetShapeOutput`] from accumulated worksheet states and budget.
fn build_spreadsheet_output(
    sheets: Vec<SheetAcc>,
    declared_sheet_count: u64,
    budget: WorkbookBudget,
) -> SpreadsheetShapeOutput {
    let sheet_names: Vec<String> = sheets.iter().map(|s| s.name.clone()).collect();
    let truncated = budget.truncated() || sheets.iter().any(|s| s.truncated);
    let tables: Vec<TabShape> = sheets.into_iter().map(SheetAcc::finalize).collect();
    let shape = ShapeResult {
        profile: ShapeProfile::MultiTable { tables, truncated },
        truncated,
        scan_cap_hit: budget.scan_cap_hit,
        metadata_cap_hit: budget.metadata_cap_hit,
        diagnostics: budget.diagnostics,
    };
    SpreadsheetShapeOutput {
        shape,
        sheet_names,
        sheet_count: declared_sheet_count,
    }
}

/// Profiles an XLSX or XLSM workbook file at `path` via streaming XML without loading full sheets or shared strings.
///
/// Accepts a regular file path. Opens the file read-only without following
/// symlinks via [`open_regular_readonly`] and delegates to
/// [`profile_xlsx_reader`]. Enforces ADR-003 bounds (`4_096` sheets, `262_144`
/// cells, `16_384` columns, `64 MiB` cumulative XML stream bytes) and rejects
/// path-escaping or external OOXML targets. Never retains body cell values.
pub(crate) fn profile_xlsx_file(
    path: &Path,
) -> Result<SpreadsheetShapeOutput, Box<dyn std::error::Error>> {
    let (file, _) = open_regular_readonly(path)?;
    profile_xlsx_reader(file)
}

/// Profiles an XLSX or XLSM workbook from any seekable [`Read`] stream under default ADR-003 bounds.
///
/// Accepts an owned seekable `reader`. Delegates to [`profile_xlsx_reader_with_limits`] using
/// [`SpreadsheetLimits::DEFAULT`]. Returns [`SpreadsheetShapeOutput`] or a ZIP/XML error.
pub(crate) fn profile_xlsx_reader<R: Read + Seek>(
    reader: R,
) -> Result<SpreadsheetShapeOutput, Box<dyn std::error::Error>> {
    profile_xlsx_reader_with_limits(reader, SpreadsheetLimits::DEFAULT)
}

/// Profiles an XLSX or XLSM workbook directly from a borrowed byte slice under default ADR-003 bounds.
///
/// Accepts raw workbook `bytes`. Delegates to [`profile_xlsx_reader`] over [`Cursor<&[u8]>`].
/// Returns [`SpreadsheetShapeOutput`] or a ZIP/XML error.
pub(crate) fn profile_xlsx_bytes(
    bytes: &[u8],
) -> Result<SpreadsheetShapeOutput, Box<dyn std::error::Error>> {
    profile_xlsx_reader(Cursor::new(bytes))
}

/// Internal XLSX streaming implementation parameterized by explicit [`SpreadsheetLimits`] for deterministic testing.
fn profile_xlsx_reader_with_limits<R: Read + Seek>(
    reader: R,
    limits: SpreadsheetLimits,
) -> Result<SpreadsheetShapeOutput, Box<dyn std::error::Error>> {
    let mut archive = open_validated_zip(reader)?;
    let mut budget = WorkbookBudget::new(limits);

    let workbook_part = discover_xlsx_workbook_part(&mut archive, &mut budget)?;
    let relationships = parse_xlsx_relationships(&mut archive, &workbook_part, &mut budget)?;
    let (sheet_decls, declared_sheet_count) = parse_xlsx_workbook(
        &mut archive,
        &workbook_part,
        &relationships.by_id,
        &mut budget,
    )?;

    let mut sheets: Vec<SheetAcc> = sheet_decls
        .iter()
        .map(|decl| SheetAcc::new(decl.name.clone(), decl.visibility))
        .collect();
    let mut pending_sst: Vec<PendingSstHeader> = Vec::new();
    let mut needed_sst: HashSet<usize> = HashSet::new();

    for (idx, decl) in sheet_decls.iter().enumerate() {
        if !decl.is_worksheet {
            sheets[idx].profiled = true;
            continue;
        }
        if budget.is_work_exhausted() {
            sheets[idx].truncated = true;
            continue;
        }
        stream_xlsx_worksheet(
            &mut archive,
            idx,
            &decl.target,
            &mut sheets[idx],
            &mut pending_sst,
            &mut needed_sst,
            &mut budget,
        )?;
    }

    if let Some(sst_path) = relationships.shared_strings.as_deref() {
        resolve_xlsx_shared_string_headers(
            &mut archive,
            sst_path,
            &pending_sst,
            &needed_sst,
            &mut sheets,
            &mut budget,
        )?;
    }

    Ok(build_spreadsheet_output(
        sheets,
        declared_sheet_count,
        budget,
    ))
}

/// ODS `office:value-type` classification captured from `<table:table-cell>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OdsValueKind {
    Numeric,
    Boolean,
    StringLike,
    Unspecified,
}

/// Active ODS `<table:table-cell>` streaming state.
struct OdsActiveCell {
    repeat_cols: usize,
    value_kind: OdsValueKind,
    typed_probe: DataTextProbe,
    has_typed_attr: bool,
    has_formula: bool,
    is_header_candidate: bool,
    in_paragraph: bool,
    paragraph_count: usize,
    header_buf: String,
    text_probe: DataTextProbe,
}

impl OdsActiveCell {
    /// Creates fresh streaming state for one ODS `<table:table-cell>`.
    fn new(
        repeat_cols: usize,
        value_kind: OdsValueKind,
        typed_probe: DataTextProbe,
        has_typed_attr: bool,
        has_formula: bool,
        is_header_candidate: bool,
    ) -> Self {
        Self {
            repeat_cols,
            value_kind,
            typed_probe,
            has_typed_attr,
            has_formula,
            is_header_candidate,
            in_paragraph: false,
            paragraph_count: 0,
            header_buf: String::new(),
            text_probe: DataTextProbe::default(),
        }
    }

    /// Returns `true` when this cell carries no typed value, no text, and no formula.
    fn is_empty(&self) -> bool {
        !self.has_typed_attr
            && !self.has_formula
            && !self.text_probe.saw_non_ws
            && self.header_buf.trim().is_empty()
    }

    /// Infers the canonical type and byte length for a data-row cell without retaining text.
    fn classify_data_cell(&self) -> Option<(CanonicalType, u64)> {
        match self.value_kind {
            OdsValueKind::Numeric => {
                let probe = if self.has_typed_attr && self.typed_probe.saw_non_ws {
                    self.typed_probe
                } else {
                    self.text_probe
                };
                if !probe.saw_non_ws {
                    return None;
                }
                let ty = if probe.saw_float_marker {
                    CanonicalType::Float
                } else {
                    CanonicalType::Integer
                };
                Some((ty, probe.byte_len))
            }
            OdsValueKind::Boolean => {
                let probe = if self.has_typed_attr && self.typed_probe.saw_non_ws {
                    self.typed_probe
                } else {
                    self.text_probe
                };
                if !probe.saw_non_ws {
                    return None;
                }
                Some((CanonicalType::Boolean, probe.byte_len))
            }
            OdsValueKind::StringLike => {
                let probe = if self.has_typed_attr && self.typed_probe.saw_non_ws {
                    self.typed_probe
                } else {
                    self.text_probe
                };
                if !probe.saw_non_ws {
                    return None;
                }
                Some((CanonicalType::String, probe.byte_len))
            }
            OdsValueKind::Unspecified => {
                if !self.text_probe.saw_non_ws {
                    return None;
                }
                Some((CanonicalType::String, self.text_probe.byte_len))
            }
        }
    }
}

/// One non-empty cell buffered during an ODS candidate header row.
struct OdsHeaderRun {
    col_start: usize,
    repeat_cols: usize,
    label: String,
    label_budget_exceeded: bool,
    data_fallback: Option<(CanonicalType, u64)>,
}

/// Parses a positive ODS repeat count (`1..=cap`), defaulting to `1` when absent.
fn parse_ods_repeat(raw: Option<&str>, cap: usize) -> usize {
    raw.and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .map_or(1, |n| n.min(cap))
}

/// Profiles an OpenDocument Spreadsheet (`.ods`) regular file at `path` via streaming `content.xml`.
///
/// Accepts a regular file path. Opens the file read-only without following
/// symlinks via [`open_regular_readonly`] and delegates to
/// [`profile_ods_reader`]. Enforces ADR-003 bounds (`4_096` sheets, `262_144`
/// cells, `16_384` columns, `64 MiB` cumulative XML stream bytes) and caps
/// trailing empty repeats in O(1). Never retains body cell values.
pub(crate) fn profile_ods_file(
    path: &Path,
) -> Result<SpreadsheetShapeOutput, Box<dyn std::error::Error>> {
    let (file, _) = open_regular_readonly(path)?;
    profile_ods_reader(file)
}

/// Profiles an ODS workbook from any seekable [`Read`] stream under default ADR-003 bounds.
///
/// Accepts an owned seekable `reader`. Delegates to [`profile_ods_reader_with_limits`] using
/// [`SpreadsheetLimits::DEFAULT`]. Returns [`SpreadsheetShapeOutput`] or a ZIP/XML error.
pub(crate) fn profile_ods_reader<R: Read + Seek>(
    reader: R,
) -> Result<SpreadsheetShapeOutput, Box<dyn std::error::Error>> {
    profile_ods_reader_with_limits(reader, SpreadsheetLimits::DEFAULT)
}

/// Profiles an ODS workbook directly from a borrowed byte slice under default ADR-003 bounds.
///
/// Accepts raw workbook `bytes`. Delegates to [`profile_ods_reader`] over [`Cursor<&[u8]>`].
/// Returns [`SpreadsheetShapeOutput`] or a ZIP/XML error.
pub(crate) fn profile_ods_bytes(
    bytes: &[u8],
) -> Result<SpreadsheetShapeOutput, Box<dyn std::error::Error>> {
    profile_ods_reader(Cursor::new(bytes))
}

/// Internal ODS streaming implementation parameterized by explicit [`SpreadsheetLimits`].
fn profile_ods_reader_with_limits<R: Read + Seek>(
    reader: R,
    limits: SpreadsheetLimits,
) -> Result<SpreadsheetShapeOutput, Box<dyn std::error::Error>> {
    let mut archive = open_validated_zip(reader)?;
    let mut budget = WorkbookBudget::new(limits);

    if !zip_has_entry(&archive, "content.xml") {
        return Err("missing ODS content.xml".into());
    }

    let limit = budget.xml_bytes_remaining;
    let entry = archive.by_name("content.xml")?;
    let mut xml_reader = NsReader::from_reader(BufReader::new(BoundedReader::new(entry, limit)));
    xml_reader.config_mut().expand_empty_elements = true;

    let mut buf = Vec::new();
    let mut version = XmlVersion::default();
    let mut depth = 0usize;

    let mut current_table_style: Option<String> = None;
    let mut hidden_table_styles: HashSet<String> = HashSet::new();
    let mut in_spreadsheet = false;
    let mut table_depth = 0usize;

    let mut sheets: Vec<SheetAcc> = Vec::new();
    let mut declared_sheet_count = 0u64;
    let mut current_sheet: Option<SheetAcc> = None;
    let mut in_row = false;
    let mut row_repeat = 1usize;
    let mut row_col_cursor = 1usize;
    let mut row_has_content = false;
    let mut header_runs: Vec<OdsHeaderRun> = Vec::new();
    let mut row_header_bytes_buffered = 0usize;
    let mut row_header_budget_exceeded = false;
    let mut active_cell: Option<OdsActiveCell> = None;
    let mut stop_due_to_cell_cap = false;

    loop {
        buf.clear();
        let event = match xml_reader.read_event_into(&mut buf) {
            Ok(ev) => ev,
            Err(err) => {
                let cap_hit =
                    is_xml_scan_cap_error(&err) || xml_reader.get_ref().get_ref().cap_hit();
                budget.charge_xml_bytes(xml_reader.get_ref().get_ref().bytes_read());
                if cap_hit {
                    budget.record_scan_cap();
                    if let Some(mut sheet) = current_sheet.take() {
                        sheet.truncated = true;
                        sheets.push(sheet);
                    }
                    break;
                }
                return Err(Box::new(err));
            }
        };

        match event {
            Event::Start(e) => {
                depth += 1;
                if depth > MAX_XML_DEPTH {
                    budget.charge_xml_bytes(xml_reader.get_ref().get_ref().bytes_read());
                    return Err("XML depth cap exceeded".into());
                }
                let (ns_res, local) = xml_reader.resolver().resolve_element(e.name());
                let ns = resolve_ns(ns_res)?;
                let local_name = local.as_ref();

                // Track table display styles from <office:automatic-styles>.
                if ns == ODF_STYLE && local_name == "style" {
                    let mut style_name = None;
                    let mut is_table_family = false;
                    for attr in e.attributes() {
                        let attr = attr?;
                        let key_str = attr.key.as_ref();
                        if key_str == "xmlns" || key_str.starts_with("xmlns:") {
                            continue;
                        }
                        let (a_ns_res, a_local) = xml_reader.resolver().resolve_attribute(attr.key);
                        let a_ns = resolve_ns(a_ns_res)?;
                        let val = attr.normalized_value(version)?;
                        if a_ns == ODF_STYLE && a_local.as_ref() == "name" {
                            style_name = Some(val.into_owned());
                        } else if a_ns == ODF_STYLE
                            && a_local.as_ref() == "family"
                            && val.as_ref() == "table"
                        {
                            is_table_family = true;
                        }
                    }
                    current_table_style = if is_table_family { style_name } else { None };
                    continue;
                }

                if ns == ODF_STYLE
                    && local_name == "table-properties"
                    && let Some(style_name) = current_table_style.as_ref()
                {
                    for attr in e.attributes() {
                        let attr = attr?;
                        let key_str = attr.key.as_ref();
                        if key_str == "xmlns" || key_str.starts_with("xmlns:") {
                            continue;
                        }
                        let (a_ns_res, a_local) = xml_reader.resolver().resolve_attribute(attr.key);
                        let a_ns = resolve_ns(a_ns_res)?;
                        if a_ns == ODF_TABLE && a_local.as_ref() == "display" {
                            let val = attr.normalized_value(version)?;
                            if val.as_ref() == "false" && hidden_table_styles.len() < 16_384 {
                                hidden_table_styles.insert(style_name.clone());
                            }
                        }
                    }
                    continue;
                }

                if ns == ODF_OFFICE && local_name == "spreadsheet" {
                    in_spreadsheet = true;
                    continue;
                }

                if !in_spreadsheet {
                    continue;
                }

                if ns == ODF_TABLE && local_name == "table" {
                    table_depth += 1;
                    if table_depth == 1 {
                        declared_sheet_count = declared_sheet_count.saturating_add(1);
                        if sheets.len() >= budget.limits.max_sheets {
                            budget.record_metadata_cap("workbook sheet cap exceeded");
                            continue;
                        }
                        let mut sheet_name = String::new();
                        let mut style_name = None;
                        let mut inline_hidden = false;
                        for attr in e.attributes() {
                            let attr = attr?;
                            let key_str = attr.key.as_ref();
                            if key_str == "xmlns" || key_str.starts_with("xmlns:") {
                                continue;
                            }
                            let (a_ns_res, a_local) =
                                xml_reader.resolver().resolve_attribute(attr.key);
                            let a_ns = resolve_ns(a_ns_res)?;
                            let val = attr.normalized_value(version)?;
                            if a_ns == ODF_TABLE && a_local.as_ref() == "name" {
                                sheet_name = val.into_owned();
                            } else if a_ns == ODF_TABLE && a_local.as_ref() == "style-name" {
                                style_name = Some(val.into_owned());
                            } else if a_ns == ODF_TABLE
                                && a_local.as_ref() == "display"
                                && val.as_ref() == "false"
                            {
                                inline_hidden = true;
                            }
                        }
                        let is_hidden = inline_hidden
                            || style_name
                                .as_deref()
                                .is_some_and(|s| hidden_table_styles.contains(s));
                        let visibility = if is_hidden {
                            SheetVisibility::Hidden
                        } else {
                            SheetVisibility::Visible
                        };
                        let mut sheet = SheetAcc::new(sheet_name, visibility);
                        if stop_due_to_cell_cap {
                            sheet.truncated = true;
                        } else {
                            sheet.profiled = true;
                        }
                        current_sheet = Some(sheet);
                    }
                    continue;
                }

                if table_depth != 1 || stop_due_to_cell_cap {
                    continue;
                }

                if ns == ODF_TABLE && local_name == "table-row" && current_sheet.is_some() {
                    in_row = true;
                    row_col_cursor = 1;
                    row_has_content = false;
                    header_runs.clear();
                    row_header_bytes_buffered = 0;
                    row_header_budget_exceeded = false;
                    row_repeat = 1;
                    for attr in e.attributes() {
                        let attr = attr?;
                        let key_str = attr.key.as_ref();
                        if key_str == "xmlns" || key_str.starts_with("xmlns:") {
                            continue;
                        }
                        let (a_ns_res, a_local) = xml_reader.resolver().resolve_attribute(attr.key);
                        let a_ns = resolve_ns(a_ns_res)?;
                        if a_ns == ODF_TABLE && a_local.as_ref() == "number-rows-repeated" {
                            let val = attr.normalized_value(version)?;
                            row_repeat = parse_ods_repeat(Some(val.as_ref()), MAX_WORKSHEET_ROWS);
                        }
                    }
                    continue;
                }

                if ns == ODF_TABLE
                    && (local_name == "table-cell" || local_name == "covered-table-cell")
                    && in_row
                    && let Some(sheet) = current_sheet.as_ref()
                {
                    let mut repeat_cols = 1usize;
                    let mut value_kind = OdsValueKind::Unspecified;
                    let mut typed_probe = DataTextProbe::default();
                    let mut has_typed_attr = false;
                    let mut has_formula = false;
                    let mut header_attr_fallback = String::new();

                    for attr in e.attributes() {
                        let attr = attr?;
                        let key_str = attr.key.as_ref();
                        if key_str == "xmlns" || key_str.starts_with("xmlns:") {
                            continue;
                        }
                        let (a_ns_res, a_local) = xml_reader.resolver().resolve_attribute(attr.key);
                        let a_ns = resolve_ns(a_ns_res)?;
                        let val = attr.normalized_value(version)?;
                        match (a_ns, a_local.as_ref()) {
                            (ns_t, "number-columns-repeated") if ns_t == ODF_TABLE => {
                                repeat_cols =
                                    parse_ods_repeat(Some(val.as_ref()), MAX_WORKSHEET_ROWS);
                            }
                            (ns_t, "formula") if ns_t == ODF_TABLE => {
                                has_formula = true;
                            }
                            (ns_o, "value-type") if ns_o == ODF_OFFICE => {
                                value_kind = match val.as_ref() {
                                    "float" | "percentage" | "currency" => OdsValueKind::Numeric,
                                    "boolean" => OdsValueKind::Boolean,
                                    "string" | "date" | "time" => OdsValueKind::StringLike,
                                    _ => OdsValueKind::Unspecified,
                                };
                            }
                            (
                                ns_o,
                                "value" | "boolean-value" | "date-value" | "time-value"
                                | "string-value",
                            ) if ns_o == ODF_OFFICE => {
                                has_typed_attr = true;
                                typed_probe.observe_str(val.as_ref());
                                if !sheet.header_row_seen && header_attr_fallback.is_empty() {
                                    append_single_header(&mut header_attr_fallback, val.as_ref());
                                }
                            }
                            _ => {}
                        }
                    }

                    let mut cell = OdsActiveCell::new(
                        repeat_cols,
                        value_kind,
                        typed_probe,
                        has_typed_attr,
                        has_formula,
                        !sheet.header_row_seen,
                    );
                    if !sheet.header_row_seen && !header_attr_fallback.is_empty() {
                        cell.header_buf = header_attr_fallback;
                    }
                    active_cell = Some(cell);
                    continue;
                }

                if let Some(cell) = active_cell.as_mut()
                    && ns == ODF_TEXT
                {
                    match local_name {
                        "p" => {
                            cell.in_paragraph = true;
                            if cell.is_header_candidate {
                                if cell.paragraph_count == 0 {
                                    // Prefer `<text:p>` display text over typed attribute fallback for row-1 headers.
                                    cell.header_buf.clear();
                                } else {
                                    append_single_header(&mut cell.header_buf, "\n");
                                }
                            } else if cell.paragraph_count > 0 {
                                cell.text_probe.observe_spaces(1);
                            }
                            cell.paragraph_count += 1;
                        }
                        "s" if cell.in_paragraph => {
                            let mut count = 1usize;
                            for attr in e.attributes() {
                                let attr = attr?;
                                let key_str = attr.key.as_ref();
                                if key_str == "xmlns" || key_str.starts_with("xmlns:") {
                                    continue;
                                }
                                let (a_ns_res, a_local) =
                                    xml_reader.resolver().resolve_attribute(attr.key);
                                let a_ns = resolve_ns(a_ns_res)?;
                                if a_ns == ODF_TEXT && a_local.as_ref() == "c" {
                                    let val = attr.normalized_value(version)?;
                                    count = parse_ods_repeat(Some(val.as_ref()), 16_384);
                                }
                            }
                            if cell.is_header_candidate {
                                let spaces = " ".repeat(count.min(256));
                                append_single_header(&mut cell.header_buf, &spaces);
                            } else {
                                cell.text_probe.observe_spaces(count as u64);
                            }
                        }
                        "tab" if cell.in_paragraph => {
                            if cell.is_header_candidate {
                                append_single_header(&mut cell.header_buf, "\t");
                            } else {
                                cell.text_probe.observe_spaces(1);
                            }
                        }
                        "line-break" if cell.in_paragraph => {
                            if cell.is_header_candidate {
                                append_single_header(&mut cell.header_buf, "\n");
                            } else {
                                cell.text_probe.observe_spaces(1);
                            }
                        }
                        _ => {}
                    }
                }
            }
            Event::Text(e) => {
                if let Some(cell) = active_cell.as_mut()
                    && cell.in_paragraph
                {
                    let text = e.xml_content(version);
                    if cell.is_header_candidate {
                        append_single_header(&mut cell.header_buf, text.as_ref());
                    }
                    cell.text_probe.observe_str(text.as_ref());
                }
            }
            Event::CData(e) => {
                if let Some(cell) = active_cell.as_mut()
                    && cell.in_paragraph
                {
                    let text = e.xml_content(version);
                    if cell.is_header_candidate {
                        append_single_header(&mut cell.header_buf, text.as_ref());
                    }
                    cell.text_probe.observe_str(text.as_ref());
                }
            }
            Event::GeneralRef(e) => {
                if let Some(cell) = active_cell.as_mut()
                    && cell.in_paragraph
                {
                    if cell.is_header_candidate {
                        append_general_ref_to_single_header(&mut cell.header_buf, &e, version)?;
                    }
                    cell.text_probe.observe_general_ref(&e, version)?;
                }
            }
            Event::End(e) => {
                depth = depth.saturating_sub(1);
                let (ns_res, local) = xml_reader.resolver().resolve_element(e.name());
                let ns = resolve_ns(ns_res)?;
                let local_name = local.as_ref();

                if ns == ODF_STYLE && local_name == "style" {
                    current_table_style = None;
                    continue;
                }
                if ns == ODF_OFFICE && local_name == "spreadsheet" {
                    in_spreadsheet = false;
                    continue;
                }
                if ns == ODF_TABLE && local_name == "table" && in_spreadsheet {
                    if table_depth == 1
                        && let Some(sheet) = current_sheet.take()
                    {
                        sheets.push(sheet);
                    }
                    table_depth = table_depth.saturating_sub(1);
                    continue;
                }
                if table_depth != 1 {
                    continue;
                }
                if ns == ODF_TEXT && local_name == "p" {
                    if let Some(cell) = active_cell.as_mut() {
                        cell.in_paragraph = false;
                    }
                    continue;
                }
                if ns == ODF_TABLE
                    && (local_name == "table-cell" || local_name == "covered-table-cell")
                {
                    if let Some(cell) = active_cell.take() {
                        let col_start = row_col_cursor;
                        row_col_cursor = row_col_cursor.saturating_add(cell.repeat_cols);
                        // Empty trailing/spacer repeats advance col_cursor in O(1) without blowing caps.
                        if cell.is_empty() {
                            continue;
                        }
                        let Some(sheet) = current_sheet.as_mut() else {
                            continue;
                        };
                        if col_start > budget.limits.max_columns {
                            sheet.truncated = true;
                            budget.record_metadata_cap("spreadsheet column cap exceeded");
                            continue;
                        }
                        let max_allowed_cols = budget
                            .limits
                            .max_columns
                            .saturating_sub(col_start)
                            .saturating_add(1);
                        let effective_cols = cell.repeat_cols.min(max_allowed_cols);
                        if effective_cols < cell.repeat_cols {
                            sheet.truncated = true;
                            budget.record_metadata_cap("spreadsheet column cap exceeded");
                        }

                        if cell.is_header_candidate {
                            if !budget.charge_cells(effective_cols) {
                                sheet.truncated = true;
                                stop_due_to_cell_cap = true;
                                continue;
                            }
                            let data_fallback = cell.classify_data_cell();
                            let label_len = cell.header_buf.len();
                            let (label, label_budget_exceeded) = if label_len == 0 {
                                (String::new(), false)
                            } else if budget.header_budget_exhausted
                                || row_header_budget_exceeded
                                || row_header_bytes_buffered.saturating_add(label_len)
                                    > budget.header_bytes_remaining
                            {
                                row_header_budget_exceeded = true;
                                (String::new(), true)
                            } else {
                                row_header_bytes_buffered = row_header_bytes_buffered
                                    .saturating_add(label_len.saturating_mul(effective_cols));
                                (cell.header_buf, false)
                            };
                            header_runs.push(OdsHeaderRun {
                                col_start,
                                repeat_cols: effective_cols,
                                label,
                                label_budget_exceeded,
                                data_fallback,
                            });
                        } else if let Some((canonical, byte_len)) = cell.classify_data_cell() {
                            let weight = effective_cols.saturating_mul(row_repeat);
                            if !budget.charge_cells(weight) {
                                sheet.truncated = true;
                                stop_due_to_cell_cap = true;
                                continue;
                            }
                            row_has_content = true;
                            for col_idx in col_start..col_start + effective_cols {
                                if let Some(col) = sheet.column_mut(col_idx, &mut budget) {
                                    for _ in 0..row_repeat {
                                        col.observe_typed(canonical, byte_len);
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
                if ns == ODF_TABLE && local_name == "table-row" {
                    in_row = false;
                    if let Some(sheet) = current_sheet.as_mut() {
                        if !sheet.header_row_seen {
                            if !header_runs.is_empty() {
                                sheet.header_row_seen = true;
                                let extra_data_rows = row_repeat.saturating_sub(1);
                                for run in header_runs.drain(..) {
                                    for col_idx in run.col_start..run.col_start + run.repeat_cols {
                                        if let Some(col) = sheet.column_mut(col_idx, &mut budget) {
                                            if run.label_budget_exceeded {
                                                budget.exhaust_header_budget();
                                                sheet.truncated = true;
                                            } else if !budget.try_assign_header(
                                                &mut col.header,
                                                Cow::Borrowed(run.label.as_str()),
                                            ) {
                                                sheet.truncated = true;
                                            }
                                        }
                                    }
                                    if extra_data_rows > 0
                                        && let Some((canonical, byte_len)) = run.data_fallback
                                    {
                                        let weight =
                                            run.repeat_cols.saturating_mul(extra_data_rows);
                                        if budget.charge_cells(weight) {
                                            for col_idx in
                                                run.col_start..run.col_start + run.repeat_cols
                                            {
                                                if let Some(col) =
                                                    sheet.column_mut(col_idx, &mut budget)
                                                {
                                                    for _ in 0..extra_data_rows {
                                                        col.observe_typed(canonical, byte_len);
                                                    }
                                                }
                                            }
                                        } else {
                                            sheet.truncated = true;
                                            stop_due_to_cell_cap = true;
                                        }
                                    }
                                }
                                if extra_data_rows > 0 && !stop_due_to_cell_cap {
                                    sheet.data_rows =
                                        sheet.data_rows.saturating_add(extra_data_rows as u64);
                                }
                            }
                        } else if row_has_content {
                            sheet.data_rows = sheet.data_rows.saturating_add(row_repeat as u64);
                        }
                    }
                }
            }
            Event::Decl(e) => version = e.xml_version()?,
            Event::DocType(_) => {
                budget.charge_xml_bytes(xml_reader.get_ref().get_ref().bytes_read());
                return Err("XML DTDs are prohibited".into());
            }
            Event::Eof => break,
            _ => {}
        }
    }

    budget.charge_xml_bytes(xml_reader.get_ref().get_ref().bytes_read());
    Ok(build_spreadsheet_output(
        sheets,
        declared_sheet_count,
        budget,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Cursor, Write};
    use zip::ZipWriter;
    use zip::write::SimpleFileOptions;

    /// Builds an in-memory ZIP archive from `(entry_name, content_bytes)` pairs.
    fn build_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut writer = ZipWriter::new(&mut cursor);
            let options = SimpleFileOptions::default();
            for (name, data) in entries {
                writer.start_file(*name, options).unwrap();
                writer.write_all(data).unwrap();
            }
            writer.finish().unwrap();
        }
        cursor.into_inner()
    }

    /// Verifies multi-tab XLSX profiling with visible/hidden/veryHidden sheets,
    /// header-only sharedStrings resolution, numeric int/float/bool/string types,
    /// sparse nulls, and zero leakage of secret shared-string or inline body values.
    #[test]
    fn xlsx_profiles_multitab_visibility_types_and_header_only_sst_with_zero_leak() {
        let secret_body_sst = "SECRET_SHARED_STRING_BODY_VALUE_42";
        let secret_inline_body = "SECRET_INLINE_CELL_BODY_VALUE_99";

        let content_types = br#"<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
</Types>"#;

        let workbook_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
          xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="Summary" sheetId="1" r:id="rId1"/>
    <sheet name="HiddenCalc" sheetId="2" state="hidden" r:id="rId2"/>
    <sheet name="SecretAudit" sheetId="3" state="veryHidden" r:id="rId3"/>
  </sheets>
</workbook>"#;

        let rels_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet3.xml"/>
  <Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>
</Relationships>"#;

        let sst_xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="6" uniqueCount="6">
  <si><t>id</t></si>
  <si><t>amount</t></si>
  <si><t>active</t></si>
  <si><t>notes</t></si>
  <si><t>{secret_body_sst}</t></si>
  <si><t>metric</t></si>
</sst>"#
        );

        let sheet1_xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <dimension ref="A1:E4"/>
  <sheetData>
    <row r="1">
      <c r="A1" t="s"><v>0</v></c>
      <c r="B1" t="s"><v>1</v></c>
      <c r="C1" t="s"><v>2</v></c>
      <c r="D1" t="s"><v>3</v></c>
      <c r="E1" t="inlineStr"><is><t>inline_col</t></is></c>
    </row>
    <row r="2">
      <c r="A2"><v>1</v></c>
      <c r="B2"><v>10</v></c>
      <c r="C2" t="b"><v>1</v></c>
      <c r="D2" t="s"><v>4</v></c>
      <c r="E2" t="inlineStr"><is><t>{secret_inline_body}</t></is></c>
    </row>
    <row r="3">
      <c r="A3"><v>2</v></c>
      <c r="B3"><v>12.5</v></c>
      <c r="C3" t="b"><v>0</v></c>
      <c r="E3" t="inlineStr"><is><t>ok</t></is></c>
    </row>
    <row r="4">
      <c r="A4"><v>3</v></c>
      <c r="B4"><v>1e2</v></c>
      <c r="C4" t="b"><v>1</v></c>
      <c r="D4" t="s"><v>4</v></c>
    </row>
  </sheetData>
</worksheet>"#
        );

        let sheet2_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1"><c r="A1" t="s"><v>5</v></c></row>
    <row r="2"><c r="A2"><v>42</v></c></row>
  </sheetData>
</worksheet>"#;

        // Empty veryHidden worksheet.
        let sheet3_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData/>
</worksheet>"#;

        let zip_bytes = build_zip(&[
            ("[Content_Types].xml", content_types),
            ("xl/workbook.xml", workbook_xml),
            ("xl/_rels/workbook.xml.rels", rels_xml),
            ("xl/sharedStrings.xml", sst_xml.as_bytes()),
            ("xl/worksheets/sheet1.xml", sheet1_xml.as_bytes()),
            ("xl/worksheets/sheet2.xml", sheet2_xml),
            ("xl/worksheets/sheet3.xml", sheet3_xml),
        ]);

        let out = profile_xlsx_reader(Cursor::new(zip_bytes)).unwrap();
        assert_eq!(out.sheet_count, 3);
        assert_eq!(
            out.sheet_names,
            vec!["Summary", "HiddenCalc", "SecretAudit"]
        );
        assert!(!out.shape.truncated);
        assert!(!out.shape.scan_cap_hit);
        assert!(!out.shape.metadata_cap_hit);

        let ShapeProfile::MultiTable { tables, truncated } = &out.shape.profile else {
            panic!("expected MultiTable");
        };
        assert!(!truncated);
        assert_eq!(tables.len(), 3);

        // Sheet 1: Summary (visible)
        let s1 = &tables[0];
        assert_eq!(s1.name.as_deref(), Some("Summary"));
        assert_eq!(s1.object_kind, Some(TabObjectKind::Sheet));
        assert_eq!(s1.visibility, Some(SheetVisibility::Visible));
        assert_eq!(s1.rows, Some(3));
        assert_eq!(s1.column_count, 5);
        assert_eq!(s1.columns[0].name, "id");
        assert_eq!(s1.columns[0].canonical_type, CanonicalType::Integer);
        assert_eq!(s1.columns[0].nullable, Some(false));
        assert_eq!(s1.columns[1].name, "amount");
        assert_eq!(s1.columns[1].canonical_type, CanonicalType::Float); // 10 + 12.5 + 1e2
        assert_eq!(s1.columns[2].name, "active");
        assert_eq!(s1.columns[2].canonical_type, CanonicalType::Boolean);
        assert_eq!(s1.columns[3].name, "notes");
        assert_eq!(s1.columns[3].canonical_type, CanonicalType::String);
        assert_eq!(s1.columns[3].nullable, Some(true)); // omitted on row 3
        assert_eq!(s1.columns[3].telemetry.as_ref().unwrap().count, 3);
        assert_eq!(s1.columns[3].telemetry.as_ref().unwrap().null_count, 1);
        assert_eq!(s1.columns[4].name, "inline_col");
        assert_eq!(s1.columns[4].canonical_type, CanonicalType::String);
        assert_eq!(
            s1.columns[4].telemetry.as_ref().unwrap().max_bytes,
            secret_inline_body.len() as u64
        );

        // Sheet 2: HiddenCalc (hidden)
        let s2 = &tables[1];
        assert_eq!(s2.name.as_deref(), Some("HiddenCalc"));
        assert_eq!(s2.visibility, Some(SheetVisibility::Hidden));
        assert_eq!(s2.rows, Some(1));
        assert_eq!(s2.columns[0].name, "metric");
        assert_eq!(s2.columns[0].canonical_type, CanonicalType::Integer);

        // Sheet 3: SecretAudit (veryHidden, empty)
        let s3 = &tables[2];
        assert_eq!(s3.name.as_deref(), Some("SecretAudit"));
        assert_eq!(s3.visibility, Some(SheetVisibility::VeryHidden));
        assert_eq!(s3.rows, Some(0));
        assert_eq!(s3.column_count, 0);

        // Zero body cell values leaked anywhere in serialized JSON.
        let serialized = serde_json::to_string(&out.shape.profile).unwrap();
        assert!(!serialized.contains(secret_body_sst));
        assert!(!serialized.contains(secret_inline_body));
    }

    /// Verifies XLSX workbook without `xl/sharedStrings.xml` (inline strings + numbers only)
    /// profiles cleanly, and path-escaping relationship targets are rejected.
    #[test]
    fn xlsx_without_shared_strings_and_rejects_path_escape() {
        let workbook_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
          xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="InlineOnly" sheetId="1" r:id="rId1"/>
  </sheets>
</workbook>"#;

        let rels_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
</Relationships>"#;

        let sheet_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1">
      <c r="A1" t="inlineStr"><is><t>k</t></is></c>
      <c r="B1" t="inlineStr"><is><t>v</t></is></c>
    </row>
    <row r="2">
      <c r="A2"><v>7</v></c>
      <c r="B2" t="str"><v>FORMULA_RESULT_SECRET</v></c>
    </row>
  </sheetData>
</worksheet>"#;

        let zip_bytes = build_zip(&[
            ("xl/workbook.xml", workbook_xml),
            ("xl/_rels/workbook.xml.rels", rels_xml),
            ("xl/worksheets/sheet1.xml", sheet_xml),
        ]);
        let out = profile_xlsx_reader(Cursor::new(zip_bytes)).unwrap();
        assert_eq!(out.sheet_count, 1);
        let ShapeProfile::MultiTable { tables, .. } = &out.shape.profile else {
            panic!("expected MultiTable");
        };
        assert_eq!(tables[0].columns[0].name, "k");
        assert_eq!(tables[0].columns[0].canonical_type, CanonicalType::Integer);
        assert_eq!(tables[0].columns[1].name, "v");
        assert_eq!(tables[0].columns[1].canonical_type, CanonicalType::String);
        let json = serde_json::to_string(&out.shape.profile).unwrap();
        assert!(!json.contains("FORMULA_RESULT_SECRET"));

        // Path-escaping relationship target (`../../etc/passwd`) must be rejected.
        let bad_rels = br#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="../../etc/passwd"/>
</Relationships>"#;
        let bad_zip = build_zip(&[
            ("xl/workbook.xml", workbook_xml),
            ("xl/_rels/workbook.xml.rels", bad_rels),
        ]);
        let err = profile_xlsx_reader(Cursor::new(bad_zip)).unwrap_err();
        assert!(err.to_string().contains("escapes package root"), "{err}");
    }

    /// Verifies multi-tab ODS profiling with visible + hidden sheet styles,
    /// `office:value-type`, `table:number-columns-repeated`, 1M empty trailing rows,
    /// and zero cell-value leakage.
    #[test]
    fn ods_profiles_multitab_visibility_repeats_types_and_zero_leak() {
        let secret_body = "ODS_SECRET_BODY_CELL_TOKEN_777";
        let content_xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content
    xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
    xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
    xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"
    xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0">
  <office:automatic-styles>
    <style:style style:name="ta_vis" style:family="table">
      <style:table-properties table:display="true"/>
    </style:style>
    <style:style style:name="ta_hid" style:family="table">
      <style:table-properties table:display="false"/>
    </style:style>
  </office:automatic-styles>
  <office:body>
    <office:spreadsheet>
      <table:table table:name="MainSheet" table:style-name="ta_vis">
        <table:table-row>
          <table:table-cell office:value-type="string"><text:p>id</text:p></table:table-cell>
          <table:table-cell office:value-type="string"><text:p>price</text:p></table:table-cell>
          <table:table-cell office:value-type="string"><text:p>flag</text:p></table:table-cell>
          <table:table-cell office:value-type="string"><text:p>note</text:p></table:table-cell>
          <table:table-cell table:number-columns-repeated="1020"/>
        </table:table-row>
        <table:table-row>
          <table:table-cell office:value-type="float" office:value="10"><text:p>10</text:p></table:table-cell>
          <table:table-cell office:value-type="currency" office:value="19.99"><text:p>$19.99</text:p></table:table-cell>
          <table:table-cell office:value-type="boolean" office:boolean-value="true"><text:p>TRUE</text:p></table:table-cell>
          <table:table-cell office:value-type="string"><text:p>{secret_body}</text:p></table:table-cell>
        </table:table-row>
        <table:table-row table:number-rows-repeated="2">
          <table:table-cell office:value-type="float" office:value="20"><text:p>20</text:p></table:table-cell>
          <table:table-cell office:value-type="float" office:value="5"><text:p>5</text:p></table:table-cell>
          <table:table-cell table:number-columns-repeated="1"/>
          <table:table-cell office:value-type="date" office:date-value="2026-11-28"><text:p>2026-11-28</text:p></table:table-cell>
        </table:table-row>
        <table:table-row table:number-rows-repeated="1048570">
          <table:table-cell table:number-columns-repeated="1024"/>
        </table:table-row>
      </table:table>
      <table:table table:name="HiddenSheet" table:style-name="ta_hid">
        <table:table-row>
          <table:table-cell office:value-type="string" table:number-columns-repeated="2"><text:p>col</text:p></table:table-cell>
        </table:table-row>
        <table:table-row>
          <table:table-cell office:value-type="float" office:value="1" table:number-columns-repeated="2"><text:p>1</text:p></table:table-cell>
        </table:table-row>
      </table:table>
    </office:spreadsheet>
  </office:body>
</office:document-content>"#
        );

        let zip_bytes = build_zip(&[
            (
                "mimetype",
                b"application/vnd.oasis.opendocument.spreadsheet",
            ),
            ("content.xml", content_xml.as_bytes()),
        ]);

        let out = profile_ods_reader(Cursor::new(zip_bytes)).unwrap();
        assert_eq!(out.sheet_count, 2);
        assert_eq!(out.sheet_names, vec!["MainSheet", "HiddenSheet"]);
        assert!(!out.shape.truncated);
        assert!(!out.shape.scan_cap_hit);
        assert!(!out.shape.metadata_cap_hit);

        let ShapeProfile::MultiTable { tables, truncated } = &out.shape.profile else {
            panic!("expected MultiTable");
        };
        assert!(!truncated);
        assert_eq!(tables.len(), 2);

        // MainSheet (visible, 3 data rows: 1 + 2 repeated; trailing 1,048,570 empty rows skipped cleanly!)
        let t1 = &tables[0];
        assert_eq!(t1.name.as_deref(), Some("MainSheet"));
        assert_eq!(t1.visibility, Some(SheetVisibility::Visible));
        assert_eq!(t1.rows, Some(3));
        assert_eq!(t1.column_count, 4);
        assert_eq!(t1.columns[0].name, "id");
        assert_eq!(t1.columns[0].canonical_type, CanonicalType::Integer);
        assert_eq!(t1.columns[1].name, "price");
        assert_eq!(t1.columns[1].canonical_type, CanonicalType::Float);
        assert_eq!(t1.columns[2].name, "flag");
        assert_eq!(t1.columns[2].canonical_type, CanonicalType::Boolean);
        assert_eq!(t1.columns[2].nullable, Some(true));
        assert_eq!(t1.columns[2].telemetry.as_ref().unwrap().null_count, 2);
        assert_eq!(t1.columns[3].name, "note");
        assert_eq!(t1.columns[3].canonical_type, CanonicalType::String);
        assert_eq!(
            t1.columns[3].telemetry.as_ref().unwrap().max_bytes,
            secret_body.len() as u64
        );

        // HiddenSheet (hidden, repeated column cells)
        let t2 = &tables[1];
        assert_eq!(t2.name.as_deref(), Some("HiddenSheet"));
        assert_eq!(t2.visibility, Some(SheetVisibility::Hidden));
        assert_eq!(t2.rows, Some(1));
        assert_eq!(t2.column_count, 2);
        assert_eq!(t2.columns[0].canonical_type, CanonicalType::Integer);
        assert_eq!(t2.columns[1].canonical_type, CanonicalType::Integer);

        // Zero cell values leaked anywhere in serialized JSON.
        let serialized = serde_json::to_string(&out.shape.profile).unwrap();
        assert!(!serialized.contains(secret_body));
        assert!(!serialized.contains("2026-11-28"));
    }

    /// Verifies reduced cell cap marks XLSX/ODS workbooks partial with `metadata_cap_exceeded`.
    #[test]
    fn reduced_cell_cap_marks_workbook_partial_cleanly() {
        let workbook_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
          xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets><sheet name="Big" sheetId="1" r:id="rId1"/></sheets>
</workbook>"#;
        let rels_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
</Relationships>"#;
        let mut sheet = String::from(
            r#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>n</t></is></c></row>"#,
        );
        for r in 2..=30 {
            sheet.push_str(&format!(r#"<row r="{r}"><c r="A{r}"><v>{r}</v></c></row>"#));
        }
        sheet.push_str("</sheetData></worksheet>");

        let zip_bytes = build_zip(&[
            ("xl/workbook.xml", workbook_xml),
            ("xl/_rels/workbook.xml.rels", rels_xml),
            ("xl/worksheets/sheet1.xml", sheet.as_bytes()),
        ]);

        let tight_limits = SpreadsheetLimits {
            max_profiled_cells: 5,
            ..SpreadsheetLimits::DEFAULT
        };
        let out =
            profile_xlsx_reader_with_limits(Cursor::new(zip_bytes.clone()), tight_limits).unwrap();
        assert!(out.shape.truncated);
        assert!(out.shape.metadata_cap_hit);
        assert!(!out.shape.scan_cap_hit);
        assert!(
            out.shape
                .diagnostics
                .iter()
                .any(|d| d.code == "metadata_cap_exceeded")
        );

        // Tight XML stream byte cap marks XLSX partial with `shape_scan_cap_exceeded`.
        let tight_xml_limits = SpreadsheetLimits {
            max_xml_stream_bytes: (workbook_xml.len() + rels_xml.len() + 200) as u64,
            ..SpreadsheetLimits::DEFAULT
        };
        let xml_capped =
            profile_xlsx_reader_with_limits(Cursor::new(zip_bytes), tight_xml_limits).unwrap();
        assert!(xml_capped.shape.truncated);
        assert!(xml_capped.shape.scan_cap_hit);
        assert!(
            xml_capped
                .shape
                .diagnostics
                .iter()
                .any(|d| d.code == "shape_scan_cap_exceeded")
        );

        // Tight XML stream byte cap and cell cap on ODS.
        let mut ods_xml = String::from(
            r#"<?xml version="1.0" encoding="UTF-8"?><office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:spreadsheet><table:table table:name="BigOds"><table:table-row><table:table-cell office:value-type="string"><text:p>k</text:p></table:table-cell></table:table-row>"#,
        );
        for r in 2..=30 {
            ods_xml.push_str(&format!(
                r#"<table:table-row><table:table-cell office:value-type="float" office:value="{r}"><text:p>{r}</text:p></table:table-cell></table:table-row>"#
            ));
        }
        ods_xml.push_str(
            "</table:table></office:spreadsheet></office:body></office:document-content>",
        );
        let ods_zip = build_zip(&[("content.xml", ods_xml.as_bytes())]);

        let ods_cell_capped =
            profile_ods_reader_with_limits(Cursor::new(ods_zip.clone()), tight_limits).unwrap();
        assert!(ods_cell_capped.shape.truncated);
        assert!(ods_cell_capped.shape.metadata_cap_hit);
        assert!(
            ods_cell_capped
                .shape
                .diagnostics
                .iter()
                .any(|d| d.code == "metadata_cap_exceeded")
        );

        let ods_xml_capped = profile_ods_reader_with_limits(
            Cursor::new(ods_zip),
            SpreadsheetLimits {
                max_xml_stream_bytes: 512,
                ..SpreadsheetLimits::DEFAULT
            },
        )
        .unwrap();
        assert!(ods_xml_capped.shape.truncated);
        assert!(ods_xml_capped.shape.scan_cap_hit);
        assert!(
            ods_xml_capped
                .shape
                .diagnostics
                .iter()
                .any(|d| d.code == "shape_scan_cap_exceeded")
        );
    }

    /// Verifies `profile_xlsx_file` and `profile_ods_file` read regular files from disk cleanly.
    #[test]
    fn file_entrypoints_read_regular_xlsx_and_ods_files() {
        let dir = crate::shape::io::canonical_temp_dir().join(format!(
            "glassbox_spreadsheet_shape_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let xlsx_bytes = build_zip(&[
            (
                "xl/workbook.xml",
                br#"<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="S1" sheetId="1" r:id="rId1"/></sheets></workbook>"#,
            ),
            (
                "xl/_rels/workbook.xml.rels",
                br#"<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>"#,
            ),
            (
                "xl/worksheets/sheet1.xml",
                br#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>x</t></is></c></row><row r="2"><c r="A2"><v>1</v></c></row></sheetData></worksheet>"#,
            ),
        ]);
        let xlsx_path = dir.join("sample.xlsx");
        std::fs::write(&xlsx_path, &xlsx_bytes).unwrap();
        let xlsx_out = profile_xlsx_file(&xlsx_path).unwrap();
        assert_eq!(xlsx_out.sheet_count, 1);
        assert_eq!(xlsx_out.sheet_names, vec!["S1"]);

        let ods_bytes = build_zip(&[(
            "content.xml",
            br#"<?xml version="1.0" encoding="UTF-8"?><office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:spreadsheet><table:table table:name="O1"><table:table-row><table:table-cell office:value-type="string"><text:p>h</text:p></table:table-cell></table:table-row><table:table-row><table:table-cell office:value-type="float" office:value="5"><text:p>5</text:p></table:table-cell></table:table-row></table:table></office:spreadsheet></office:body></office:document-content>"#,
        )]);
        let ods_path = dir.join("sample.ods");
        std::fs::write(&ods_path, &ods_bytes).unwrap();
        let ods_out = profile_ods_file(&ods_path).unwrap();
        assert_eq!(ods_out.sheet_count, 1);
        assert_eq!(ods_out.sheet_names, vec!["O1"]);

        let _ = std::fs::remove_file(&xlsx_path);
        let _ = std::fs::remove_file(&ods_path);
        let _ = std::fs::remove_dir(&dir);
    }

    /// Verifies ODS `table:number-columns-repeated` header cloning across 4 sheets x 16,384 columns
    /// strictly enforces the cumulative 1 MiB `MAX_HEADER_NAME_BYTES` budget, falls back to synthetic
    /// column names once exhausted, and marks the workbook partial with `metadata_cap_exceeded`.
    #[test]
    fn ods_repeated_headers_respect_1mib_cumulative_budget() {
        let header_text = "H".repeat(4_000);
        let mut content_xml = String::from(
            r#"<?xml version="1.0" encoding="UTF-8"?><office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:spreadsheet>"#,
        );
        for sheet_idx in 1..=4 {
            content_xml.push_str(&format!(
                r#"<table:table table:name="Sheet{sheet_idx}"><table:table-row><table:table-cell office:value-type="string" table:number-columns-repeated="16384"><text:p>{header_text}</text:p></table:table-cell></table:table-row></table:table>"#
            ));
        }
        content_xml.push_str("</office:spreadsheet></office:body></office:document-content>");

        let zip_bytes = build_zip(&[
            (
                "mimetype",
                b"application/vnd.oasis.opendocument.spreadsheet",
            ),
            ("content.xml", content_xml.as_bytes()),
        ]);

        let out = profile_ods_reader(Cursor::new(zip_bytes)).unwrap();
        assert!(out.shape.truncated);
        assert!(out.shape.metadata_cap_hit);
        assert!(
            out.shape
                .diagnostics
                .iter()
                .any(|d| d.code == "metadata_cap_exceeded")
        );

        let ShapeProfile::MultiTable { tables, truncated } = &out.shape.profile else {
            panic!("expected MultiTable");
        };
        assert!(*truncated);
        assert_eq!(tables.len(), 4);

        let mut real_header_bytes = 0usize;
        let mut real_header_count = 0usize;
        for table in tables {
            assert!(table.truncated);
            assert_eq!(table.column_count, MAX_COLUMNS);
            for (idx, col) in table.columns.iter().enumerate() {
                if col.name == header_text {
                    real_header_bytes += col.name.len();
                    real_header_count += 1;
                } else {
                    assert_eq!(col.name, column_name(idx + 1));
                }
            }
        }
        assert!(real_header_bytes <= MAX_HEADER_NAME_BYTES);
        assert_eq!(real_header_count, MAX_HEADER_NAME_BYTES / header_text.len());
        assert_eq!(tables[0].columns[real_header_count - 1].name, header_text);
        assert_eq!(
            tables[0].columns[real_header_count].name,
            column_name(real_header_count + 1)
        );
        assert_eq!(tables[1].columns[0].name, "A");

        let serialized = serde_json::to_string(&out.shape.profile).unwrap();
        assert!(
            serialized.len() < 16 << 20,
            "JSON output unexpectedly large: {} bytes",
            serialized.len()
        );
    }

    /// Verifies XLSX `sharedStrings.xml` header cloning across 4 sheets strictly enforces the
    /// cumulative 1 MiB `MAX_HEADER_NAME_BYTES` budget, leaves overflow columns with synthetic
    /// column names, and marks the workbook partial with `metadata_cap_exceeded`.
    #[test]
    fn xlsx_shared_string_headers_respect_1mib_cumulative_budget() {
        let header_text = "S".repeat(4_000);
        let cols_per_sheet = 100usize; // 4 sheets * 100 cols * 4,000 B = 1.6 MiB > 1 MiB

        let workbook_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
          xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="S1" sheetId="1" r:id="rId1"/>
    <sheet name="S2" sheetId="2" r:id="rId2"/>
    <sheet name="S3" sheetId="3" r:id="rId3"/>
    <sheet name="S4" sheetId="4" r:id="rId4"/>
  </sheets>
</workbook>"#;

        let rels_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet3.xml"/>
  <Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet4.xml"/>
  <Relationship Id="rId5" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>
</Relationships>"#;

        let sst_xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?><sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="1" uniqueCount="1"><si><t>{header_text}</t></si></sst>"#
        );

        let mut sheet_xml = String::from(
            r#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1">"#,
        );
        for col_idx in 1..=cols_per_sheet {
            let col_ref = column_name(col_idx);
            sheet_xml.push_str(&format!(r#"<c r="{col_ref}1" t="s"><v>0</v></c>"#));
        }
        sheet_xml.push_str("</row></sheetData></worksheet>");

        let zip_bytes = build_zip(&[
            ("xl/workbook.xml", workbook_xml),
            ("xl/_rels/workbook.xml.rels", rels_xml),
            ("xl/sharedStrings.xml", sst_xml.as_bytes()),
            ("xl/worksheets/sheet1.xml", sheet_xml.as_bytes()),
            ("xl/worksheets/sheet2.xml", sheet_xml.as_bytes()),
            ("xl/worksheets/sheet3.xml", sheet_xml.as_bytes()),
            ("xl/worksheets/sheet4.xml", sheet_xml.as_bytes()),
        ]);

        let out = profile_xlsx_reader(Cursor::new(zip_bytes)).unwrap();
        assert!(out.shape.truncated);
        assert!(out.shape.metadata_cap_hit);
        assert!(
            out.shape
                .diagnostics
                .iter()
                .any(|d| d.code == "metadata_cap_exceeded")
        );

        let ShapeProfile::MultiTable { tables, truncated } = &out.shape.profile else {
            panic!("expected MultiTable");
        };
        assert!(*truncated);
        assert_eq!(tables.len(), 4);

        let mut real_header_bytes = 0usize;
        let mut real_header_count = 0usize;
        for table in tables {
            assert_eq!(table.column_count, cols_per_sheet);
            for (idx, col) in table.columns.iter().enumerate() {
                if col.name == header_text {
                    real_header_bytes += col.name.len();
                    real_header_count += 1;
                } else {
                    assert_eq!(col.name, column_name(idx + 1));
                }
            }
        }
        assert!(real_header_bytes <= MAX_HEADER_NAME_BYTES);
        assert_eq!(real_header_count, MAX_HEADER_NAME_BYTES / header_text.len());
        assert!(!tables[0].truncated);
        assert!(!tables[1].truncated);
        assert!(tables[2].truncated);
        assert!(tables[3].truncated);
        assert_eq!(tables[3].columns[0].name, "A");
    }

    /// Verifies an XLSX cell with `col > MAX_COLUMNS` (e.g. `ZZZ2`, column 18,278) truncates the
    /// sheet cleanly with `metadata_cap_exceeded` without aliasing to `prev_col_idx + 1` (column C).
    #[test]
    fn xlsx_out_of_range_column_zzz2_truncates_without_aliasing_column_c() {
        assert_eq!(parse_xlsx_cell_ref("A1"), Some((1, 1)));
        assert_eq!(parse_xlsx_cell_ref("XFD1048576"), Some((1_048_576, 16_384)));
        assert_eq!(parse_xlsx_cell_ref("ZZZ2"), Some((2, 18_278)));
        assert_eq!(parse_xlsx_cell_ref("zzz2"), Some((2, 18_278)));
        assert_eq!(parse_xlsx_cell_ref(""), None);
        assert_eq!(parse_xlsx_cell_ref("A0"), None);
        assert_eq!(parse_xlsx_cell_ref("A01"), None);
        assert_eq!(parse_xlsx_cell_ref("123"), None);
        assert_eq!(parse_xlsx_cell_ref("A"), None);
        assert_eq!(parse_xlsx_cell_ref("A1B"), None);
        assert_eq!(parse_xlsx_cell_ref("AAAAAAAAAAAAAAAAAAAAAAAAA1"), None);

        let workbook_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
          xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets><sheet name="Coords" sheetId="1" r:id="rId1"/></sheets>
</workbook>"#;

        let rels_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
</Relationships>"#;

        let sheet_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1">
      <c r="A1" t="inlineStr"><is><t>a</t></is></c>
      <c r="B1" t="inlineStr"><is><t>b</t></is></c>
      <c r="C1" t="inlineStr"><is><t>c</t></is></c>
    </row>
    <row r="2">
      <c r="A2"><v>1</v></c>
      <c r="B2"><v>2</v></c>
      <c r="ZZZ2" t="inlineStr"><is><t>OUT_OF_RANGE_STRING_SECRET</t></is></c>
      <c r="C2"><v>3</v></c>
    </row>
    <row r="3">
      <c r="A3"><v>4</v></c>
      <c r="B3"><v>5</v></c>
      <c r="C3"><v>6</v></c>
    </row>
  </sheetData>
</worksheet>"#;

        let zip_bytes = build_zip(&[
            ("xl/workbook.xml", workbook_xml),
            ("xl/_rels/workbook.xml.rels", rels_xml),
            ("xl/worksheets/sheet1.xml", sheet_xml),
        ]);

        let out = profile_xlsx_reader(Cursor::new(zip_bytes)).unwrap();
        assert!(out.shape.truncated);
        assert!(out.shape.metadata_cap_hit);
        assert!(
            out.shape
                .diagnostics
                .iter()
                .any(|d| d.code == "metadata_cap_exceeded")
        );

        let ShapeProfile::MultiTable { tables, truncated } = &out.shape.profile else {
            panic!("expected MultiTable");
        };
        assert!(*truncated);
        assert_eq!(tables.len(), 1);
        let sheet = &tables[0];
        assert!(sheet.truncated);
        assert_eq!(sheet.column_count, 3);
        assert_eq!(sheet.columns[0].name, "a");
        assert_eq!(sheet.columns[1].name, "b");
        assert_eq!(sheet.columns[2].name, "c");
        assert_eq!(sheet.columns[2].canonical_type, CanonicalType::Integer);

        let serialized = serde_json::to_string(&out.shape.profile).unwrap();
        assert!(!serialized.contains("OUT_OF_RANGE_STRING_SECRET"));
    }
}
