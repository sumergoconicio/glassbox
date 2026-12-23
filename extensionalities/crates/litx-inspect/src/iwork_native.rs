//! Module: glassbox-inspect pure-Rust native Apple iWork (.pages, .numbers, .key) IWA decoder.
//! File: iwork_native.rs.
//! Responsibility: Decompress Apple Snappy-framed `.iwa` streams inside modern iWork (2013+)
//! ZIP packages (both direct `Index/*.iwa` and nested `Index.zip`), decode Pages prose/metadata,
//! Keynote per-slide text/notes, and full structured Numbers `TST.Tile` cell grids (v5 & v1–v4
//! pre-BNC: Decimal128, double, date, boolean, duration, string, rich text).
//!
//! Provenance: Ported and adapted from `xberg-io/xberg` (MIT License, commit
//! `98d80248dad19d42c9fdcc3394ed67417046ae25`, `crates/xberg/src/extractors/iwork/{mod,pages,keynote,numbers}.rs`).

use crate::archive::Archive;
use crate::markup::emit_gfm_table_into;
use crate::opml::truncate_chars;
use crate::reports::{
    Completeness, ContentOrigin, ContentRow, Diagnostic, DiagnosticSeverity, DiagnosticStage,
    FactSource, NativeUnit,
};
use crate::{InspectOptions, InspectReport, Sheet};
use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek};

/// Maximum decompressed bytes per single `.iwa` member (16 MiB).
const MAX_IWA_MEMBER_BYTES: usize = 16 << 20;
/// Maximum cumulative decompressed `.iwa` bytes across an entire iWork package (64 MiB).
const MAX_IWA_TOTAL_BYTES: usize = 64 << 20;
/// Maximum `.iwa` members decoded per package.
const MAX_IWA_MEMBERS: usize = 512;
/// Maximum protobuf parsing steps per package to prevent adversarial DoS.
const MAX_PROTO_STEPS: usize = 500_000;
/// Maximum protobuf recursion depth.
const MAX_PROTO_DEPTH: usize = 64;
/// Maximum total cells allocated across all Numbers tables (matches Glassbox spreadsheet cap).
const MAX_NUMBERS_TOTAL_CELLS: usize = 1_048_576;
/// Defense-in-depth cap on pre-allocated dense cells in a single Numbers table.
const MAX_NUMBERS_TABLE_PREALLOC_CELLS: usize = 250_000;
/// Maximum paragraphs/blocks emitted for Pages or slides for Keynote.
const MAX_IWORK_UNITS: usize = 4_096;
/// Maximum Unicode scalar characters retained per emitted unit.
const MAX_IWORK_UNIT_CHARS: usize = 65_536;
/// Numbers Markdown preview row ceiling (matches xlsx/xlsm/ods/xls/xlsb: 1 header + 5 data).
const NUMBERS_MAX_PREVIEW_ROWS: usize = 6;
/// Numbers Markdown preview column ceiling (matches xlsx/xlsm/ods/xls/xlsb).
const NUMBERS_MAX_PREVIEW_COLS: usize = 256;

// Stable Apple iWork TSP archive object type identifiers.
const DOCUMENT_ARCHIVE_TYPE: u32 = 1;
const SHEET_ARCHIVE_TYPE: u32 = 2;
const TABLE_INFO_ARCHIVE_TYPE: u32 = 6000;
const TABLE_MODEL_ARCHIVE_TYPE: u32 = 6001;
const TILE_ARCHIVE_TYPE: u32 = 6002;
const TABLE_DATA_LIST_TYPES: &[u32] = &[6005, 6201];
const RICH_TEXT_PAYLOAD_ARCHIVE_TYPE: u32 = 6218;
const TEXT_STORAGE_ARCHIVE_TYPE: u32 = 2001;

// Numbers v5 cell storage constants.
const CELL_STORAGE_VERSION: u8 = 5;
const EMPTY_CELL_TYPE: u8 = 0;
const NUMBER_CELL_TYPE: u8 = 2;
const TEXT_CELL_TYPE: u8 = 3;
const DATE_CELL_TYPE: u8 = 5;
const BOOLEAN_CELL_TYPE: u8 = 6;
const DURATION_CELL_TYPE: u8 = 7;
const ERROR_CELL_TYPE: u8 = 8;
const RICH_TEXT_CELL_TYPE: u8 = 9;
const CURRENCY_CELL_TYPE: u8 = 10;
const CELL_HEADER_LENGTH: usize = 12;
const CELL_DECIMAL_FLAG: u32 = 0x1;
const CELL_DOUBLE_FLAG: u32 = 0x2;
const CELL_DATE_FLAG: u32 = 0x4;
const CELL_STRING_FLAG: u32 = 0x8;
const CELL_RICH_TEXT_FLAG: u32 = 0x10;
const DECIMAL_VALUE_LENGTH: usize = 16;
const SCALAR_VALUE_LENGTH: usize = 8;
const STRING_KEY_LENGTH: usize = 4;
const OFFSET_ENTRY_LENGTH: usize = 2;
const DEFAULT_TILE_SIZE: usize = 256;
const WIDE_OFFSET_SCALE: usize = 4;
const DECIMAL128_EXPONENT_BIAS: i32 = 0x1820;
const IWORK_EPOCH_TO_UNIX_SECONDS: i64 = 978_307_200;
const SECONDS_PER_DAY: i64 = 86_400;

// Numbers pre-BNC legacy cell storage constants (versions 1..=4).
const OLD_V1_MAX_VERSION: u8 = 1;
const OLD_V3_MAX_VERSION: u8 = 3;
const OLD_V1_HEADER_LENGTH: usize = 8;
const OLD_CELL_TYPE_V1_V3_OFFSET: usize = 2;
const OLD_CELL_TYPE_V4_OFFSET: usize = 1;
const OLD_FLAGS_OFFSET: usize = 4;
const OLD_STRING_FLAG: u32 = 0x10;
const OLD_DOUBLE_FLAG: u32 = 0x20;
const OLD_DATE_FLAG: u32 = 0x40;
const OLD_RICH_TEXT_FLAG: u32 = 0x200;
const OLD_CELL_STYLE_FLAG: u32 = 0x2;
const OLD_TEXT_STYLE_FLAG: u32 = 0x80;
const OLD_CONDITIONAL_STYLE_FLAG: u32 = 0x400;
const OLD_CONDITIONAL_RULE_FLAG: u32 = 0x800;
const OLD_CURRENT_FORMAT_FLAG: u32 = 0x4;
const OLD_FORMULA_FLAG: u32 = 0x8;
const OLD_FORMULA_ERROR_FLAG: u32 = 0x100;
const OLD_COMMENT_FLAG: u32 = 0x1000;
const OLD_IMPORT_WARNING_FLAG: u32 = 0x2000;
const OLD_NUMBER_FORMAT_FLAG: u32 = 0x10000;
const OLD_CURRENCY_FORMAT_FLAG: u32 = 0x80000;
const OLD_DATE_FORMAT_FLAG: u32 = 0x20000;
const OLD_DURATION_FORMAT_FLAG: u32 = 0x40000;
const OLD_CONTROL_FORMAT_FLAG: u32 = 0x100000;
const OLD_CUSTOM_FORMAT_FLAG: u32 = 0x200000;
const OLD_BASE_FORMAT_FLAG: u32 = 0x400000;
const OLD_CHOICE_FORMAT_FLAG: u32 = 0x800000;

mod field {
    pub(super) const ARCHIVE_IDENTIFIER: u32 = 1;
    pub(super) const ARCHIVE_MESSAGE_INFO: u32 = 2;
    pub(super) const ARCHIVE_SHOULD_MERGE: u32 = 3;
    pub(super) const MESSAGE_TYPE: u32 = 1;
    pub(super) const MESSAGE_LENGTH: u32 = 3;
    pub(super) const MESSAGE_BASE_INDEX: u32 = 7;
    pub(super) const DOCUMENT_SHEET: u32 = 1;
    pub(super) const SHEET_NAME: u32 = 1;
    pub(super) const SHEET_DRAWABLE: u32 = 2;
    pub(super) const TABLE_INFO_MODEL: u32 = 2;
    pub(super) const TABLE_DATA_STORE: u32 = 4;
    pub(super) const TABLE_ROWS: u32 = 6;
    pub(super) const TABLE_COLUMNS: u32 = 7;
    pub(super) const TABLE_NAME: u32 = 8;
    pub(super) const DATA_STORE_TILES: u32 = 3;
    pub(super) const DATA_STORE_STRINGS: u32 = 4;
    pub(super) const DATA_STORE_RICH_TEXT: u32 = 17;
    pub(super) const DATA_LIST_ENTRY: u32 = 3;
    pub(super) const DATA_LIST_ENTRY_KEY: u32 = 1;
    pub(super) const DATA_LIST_ENTRY_STRING: u32 = 3;
    pub(super) const DATA_LIST_ENTRY_RICH_TEXT: u32 = 9;
    pub(super) const RICH_TEXT_STORAGE: u32 = 1;
    pub(super) const TEXT_STORAGE_TEXT: u32 = 3;
    pub(super) const TILE_STORAGE_TILE: u32 = 1;
    pub(super) const TILE_STORAGE_SIZE: u32 = 2;
    pub(super) const TILE_INDEX: u32 = 1;
    pub(super) const TILE_REFERENCE: u32 = 2;
    pub(super) const TILE_ROW_INFO: u32 = 5;
    pub(super) const ROW_INDEX: u32 = 1;
    pub(super) const ROW_CELL_STORAGE: u32 = 6;
    pub(super) const ROW_CELL_OFFSETS: u32 = 7;
    pub(super) const ROW_CELL_STORAGE_PRE_BNC: u32 = 3;
    pub(super) const ROW_CELL_OFFSETS_PRE_BNC: u32 = 4;
    pub(super) const ROW_HAS_WIDE_OFFSETS: u32 = 8;
}

mod wire {
    pub(super) const VARINT: u64 = 0;
    pub(super) const FIXED64: u64 = 1;
    pub(super) const LENGTH_DELIMITED: u64 = 2;
    pub(super) const FIXED32: u64 = 5;
    pub(super) const FIELD_NUMBER_SHIFT: u32 = 3;
    pub(super) const TYPE_MASK: u64 = 0x7;
    pub(super) const REFERENCE_TAG: u64 = 8;
    pub(super) const FIXED64_LENGTH: u64 = 8;
    pub(super) const FIXED32_LENGTH: u64 = 4;
}

/// One full decoded Apple Numbers table (sheet name, table name, and full row grid).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NumbersTable {
    pub(crate) sheet_name: Option<String>,
    pub(crate) table_name: String,
    pub(crate) rows: Vec<Vec<String>>,
}

impl NumbersTable {
    /// Display name combining sheet and table names when both are distinct.
    pub(crate) fn display_name(&self) -> String {
        match &self.sheet_name {
            Some(sheet) if !sheet.is_empty() && sheet != &self.table_name => {
                if self.table_name.is_empty() || self.table_name == "Table 1" {
                    sheet.clone()
                } else {
                    format!("{sheet} - {}", self.table_name)
                }
            }
            Some(sheet) if !sheet.is_empty() => sheet.clone(),
            _ => self.table_name.clone(),
        }
    }
}

/// Reports whether an archive entry path refers to a nested iWork `Index.zip` container
/// (matching both top-level `Index.zip` and nested `.../Index.zip` case-insensitively).
fn is_nested_index_zip(name: &str) -> bool {
    name.rsplit('/')
        .next()
        .is_some_and(|leaf| leaf.eq_ignore_ascii_case("index.zip"))
}

/// Reports whether a ZIP central directory contains modern iWork `.iwa` streams (directly or in `Index.zip`).
pub(crate) fn has_native_iwa_entries(names: &[String]) -> bool {
    names.iter().any(|name| {
        is_nested_index_zip(name)
            || (name.starts_with("Index/") && name.ends_with(".iwa"))
            || name.ends_with(".iwa")
    })
}

/// Bounded work budget shared across protobuf field/step/cell parsing for one iWork package.
struct IwaBudget {
    steps: usize,
    depth: usize,
    cells: usize,
    text_bytes: usize,
    truncated: bool,
}

impl IwaBudget {
    fn new() -> Self {
        Self {
            steps: 0,
            depth: 0,
            cells: 0,
            text_bytes: 0,
            truncated: false,
        }
    }

    fn step(&mut self) -> Result<(), String> {
        self.steps += 1;
        if self.steps > MAX_PROTO_STEPS {
            self.truncated = true;
            return Err("iWork protobuf step cap exceeded".into());
        }
        Ok(())
    }

    fn add_cells(&mut self, count: usize) -> Result<(), String> {
        self.cells = self.cells.checked_add(count).ok_or_else(|| {
            self.truncated = true;
            "iWork cell count overflow".to_owned()
        })?;
        if self.cells > MAX_NUMBERS_TOTAL_CELLS {
            self.truncated = true;
            return Err("iWork table cell budget exceeded".into());
        }
        Ok(())
    }

    fn account_text(&mut self, len: usize) -> Result<(), String> {
        self.text_bytes = self.text_bytes.saturating_add(len);
        if self.text_bytes > MAX_IWA_TOTAL_BYTES {
            self.truncated = true;
            return Err("iWork text byte budget exceeded".into());
        }
        Ok(())
    }
}

/// RAII recursion-depth guard enforcing [`MAX_PROTO_DEPTH`] before incrementing and always
/// restoring `budget.depth` on drop (including early `?` returns or panics).
struct DepthGuard<'a> {
    budget: &'a mut IwaBudget,
}

impl<'a> DepthGuard<'a> {
    fn enter(budget: &'a mut IwaBudget) -> Result<Self, String> {
        if budget.depth >= MAX_PROTO_DEPTH {
            budget.truncated = true;
            return Err("iWork protobuf nesting depth cap exceeded".into());
        }
        budget.depth += 1;
        Ok(Self { budget })
    }
}

impl Drop for DepthGuard<'_> {
    fn drop(&mut self) {
        self.budget.depth = self.budget.depth.saturating_sub(1);
    }
}

/// Collects and decompresses all `.iwa` members (direct or inside `Index.zip`) within caps.
type IwaMembersResult = (Vec<(String, Vec<u8>)>, Vec<String>, bool);
type NamedGrid = (String, Vec<Vec<String>>);

/// Decompresses up to `MAX_IWA_MEMBERS` `.iwa` entries from `archive` within the
/// cumulative `MAX_IWA_TOTAL_BYTES` budget, recording warnings and setting `truncated`
/// whenever either cap is hit or a member fails to read/decode.
fn collect_iwa_from_archive<R: Read + Seek>(
    archive: &mut Archive<R>,
    nested: bool,
    members: &mut Vec<(String, Vec<u8>)>,
    warnings: &mut Vec<String>,
    total_expanded: &mut usize,
    truncated: &mut bool,
) {
    let mut iwa_names: Vec<String> = archive
        .names
        .iter()
        .filter(|n| n.ends_with(".iwa"))
        .cloned()
        .collect();
    iwa_names.sort();

    let member_slots = MAX_IWA_MEMBERS.saturating_sub(members.len());
    if iwa_names.len() > member_slots {
        warnings.push(format!(
            "iWork archive contains {} .iwa members, exceeding the {MAX_IWA_MEMBERS}-member cap; output is partial",
            iwa_names.len()
        ));
        *truncated = true;
    }

    let scope = if nested { "nested iWork" } else { "iWork" };
    for name in iwa_names.into_iter().take(member_slots) {
        let remaining = MAX_IWA_TOTAL_BYTES.saturating_sub(*total_expanded);
        if remaining == 0 {
            warnings.push(format!(
                "iWork cumulative decompressed byte cap ({MAX_IWA_TOTAL_BYTES} bytes) exceeded before `{name}`; output is partial"
            ));
            *truncated = true;
            break;
        }
        match archive.read(&name) {
            Ok(Some(raw)) => {
                let member_cap = remaining.min(MAX_IWA_MEMBER_BYTES);
                let (decoded_res, attempted) = decode_iwa_stream_accounted(&raw, member_cap);
                *total_expanded = total_expanded.saturating_add(attempted);
                match decoded_res {
                    Ok(decompressed) => {
                        members.push((name, decompressed));
                    }
                    Err(err) => {
                        warnings.push(format!("failed to decode {scope} member `{name}` ({err})"));
                        *truncated = true;
                        if *total_expanded >= MAX_IWA_TOTAL_BYTES {
                            warnings.push(format!(
                                "iWork cumulative decompressed byte cap ({MAX_IWA_TOTAL_BYTES} bytes) exceeded while decoding `{name}`; output is partial"
                            ));
                            break;
                        }
                    }
                }
            }
            Ok(None) => {}
            Err(err) => {
                warnings.push(format!("failed to read {scope} member `{name}` ({err})"));
                *truncated = true;
            }
        }
    }
}

/// Collects and decompresses all `.iwa` members (direct or inside case-insensitive `Index.zip`) within caps.
fn collect_decompressed_iwa_members<R: Read + Seek>(archive: &mut Archive<R>) -> IwaMembersResult {
    let mut members: Vec<(String, Vec<u8>)> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut total_expanded = 0usize;
    let mut truncated = false;

    collect_iwa_from_archive(
        archive,
        false,
        &mut members,
        &mut warnings,
        &mut total_expanded,
        &mut truncated,
    );

    // Modern single-file iWork bundles can store `.iwa` streams inside a nested `Index.zip`.
    if members.is_empty()
        && let Some(index_zip_name) = archive
            .names
            .iter()
            .find(|n| is_nested_index_zip(n))
            .cloned()
    {
        match archive.read(&index_zip_name) {
            Ok(Some(index_zip_bytes)) => {
                let mut inner_shell = InspectReport::default();
                match Archive::open_bytes(&index_zip_bytes, &mut inner_shell) {
                    Ok(mut inner) => {
                        collect_iwa_from_archive(
                            &mut inner,
                            true,
                            &mut members,
                            &mut warnings,
                            &mut total_expanded,
                            &mut truncated,
                        );
                    }
                    Err(err) => {
                        warnings.push(format!(
                            "failed to open nested iWork archive `{index_zip_name}` ({err})"
                        ));
                        truncated = true;
                    }
                }
            }
            Ok(None) => {}
            Err(err) => {
                warnings.push(format!(
                    "failed to read nested iWork archive `{index_zip_name}` ({err})"
                ));
                truncated = true;
            }
        }
    }

    (members, warnings, truncated)
}

/// Decodes an Apple Snappy-framed `.iwa` byte stream (`[type: u8][len: u24le][payload]`) via `snap`.
#[cfg(test)]
pub(crate) fn decode_iwa_stream(data: &[u8], max_output: usize) -> Result<Vec<u8>, String> {
    decode_iwa_stream_accounted(data, max_output).0
}

/// Decodes an Apple Snappy-framed `.iwa` byte stream while returning the cumulative expanded
/// or attempted byte count even when a later chunk fails, so callers can charge failed
/// expansions against [`MAX_IWA_TOTAL_BYTES`].
fn decode_iwa_stream_accounted(data: &[u8], max_output: usize) -> (Result<Vec<u8>, String>, usize) {
    let mut decoder = snap::raw::Decoder::new();
    let mut output = Vec::new();
    let mut attempted_bytes = 0usize;
    let mut i = 0usize;

    while data.len().saturating_sub(i) >= 4 {
        let chunk_type = data[i];
        let chunk_len =
            (data[i + 1] as usize) | ((data[i + 2] as usize) << 8) | ((data[i + 3] as usize) << 16);
        let payload_start = i + 4;
        let Some(end) = payload_start.checked_add(chunk_len) else {
            return (
                Err("IWA chunk offset overflow".to_owned()),
                attempted_bytes.max(data.len().min(max_output)),
            );
        };
        if end > data.len() {
            return (
                Err("IWA chunk out of bounds".into()),
                attempted_bytes.max(data.len().min(max_output)),
            );
        }
        let payload = &data[payload_start..end];
        i = end;

        match chunk_type {
            0x00 => {
                let expanded_len = match snap::raw::decompress_len(payload) {
                    Ok(len) => len,
                    Err(e) => {
                        attempted_bytes = attempted_bytes.saturating_add(payload.len());
                        return (
                            Err(format!("Snappy length preflight failed: {e}")),
                            attempted_bytes,
                        );
                    }
                };
                attempted_bytes = attempted_bytes.saturating_add(expanded_len);
                if output.len().saturating_add(expanded_len) > max_output {
                    return (
                        Err("IWA decompressed member size cap exceeded".into()),
                        attempted_bytes,
                    );
                }
                let decompressed = match decoder.decompress_vec(payload) {
                    Ok(buf) => buf,
                    Err(e) => {
                        return (
                            Err(format!("Snappy decompression failed: {e}")),
                            attempted_bytes,
                        );
                    }
                };
                output.extend_from_slice(&decompressed);
            }
            0x01 => {
                attempted_bytes = attempted_bytes.saturating_add(payload.len());
                if output.len().saturating_add(payload.len()) > max_output {
                    return (
                        Err("IWA decompressed member size cap exceeded".into()),
                        attempted_bytes,
                    );
                }
                output.extend_from_slice(payload);
            }
            other => {
                attempted_bytes = attempted_bytes.saturating_add(payload.len());
                return (
                    Err(format!("unknown IWA chunk type 0x{other:02x}")),
                    attempted_bytes,
                );
            }
        }
    }

    if i != data.len() {
        let trailing = data.len() - i;
        attempted_bytes = attempted_bytes.saturating_add(trailing);
        return (
            Err(format!("IWA stream has {trailing} trailing framing bytes")),
            attempted_bytes,
        );
    }
    (Ok(output), attempted_bytes)
}

/// Extracts full Apple Numbers tables (`sheet_name`, `table_name`, full row/column grid)
/// from an already-audited iWork ZIP archive, for both Markdown previews and full CSV export.
pub(crate) fn extract_numbers_full_tables<R: Read + Seek>(
    archive: &mut Archive<R>,
) -> Result<(Vec<NumbersTable>, Vec<String>, bool), String> {
    let (members, mut warnings, mut truncated) = collect_decompressed_iwa_members(archive);
    if members.is_empty() {
        return Err("Numbers archive contains no readable .iwa members".into());
    }

    let mut budget = IwaBudget::new();
    match parse_numbers_structured(&members, &mut budget, &mut warnings) {
        Ok(tables) if !tables.is_empty() => Ok((tables, warnings, truncated || budget.truncated)),
        other => {
            let reason = match other {
                Err(err) => err,
                Ok(_) => "Numbers archive contains no structured TST.Tile tables".to_owned(),
            };
            warnings.push(format!(
                "structured Numbers grid decoding degraded to fallback text extraction ({reason}); table layout may be partial"
            ));
            truncated = true;
            // Fallback for minimal/legacy/merge-patch Numbers archives lacking a full DocumentArchive graph.
            let mut fallback_budget = IwaBudget::new();
            let tables = parse_numbers_legacy(&members, &mut fallback_budget, &mut truncated);
            Ok((tables, warnings, truncated || fallback_budget.truncated))
        }
    }
}

/// Attempts native pure-Rust `.iwa` extraction for `.pages`, `.numbers`, and `.key` packages.
///
/// Returns `true` when modern `.iwa` streams were found and handled (populating `report`),
/// or `false` when the archive contains no `.iwa` streams so callers fall back to QuickLook.
pub(crate) fn extract_native_iwa<R: Read + Seek>(
    archive: &mut Archive<R>,
    report: &mut InspectReport,
    options: &InspectOptions,
) -> bool {
    let ext = report.format.extension.as_str();
    if !matches!(ext, "pages" | "numbers" | "key") || !has_native_iwa_entries(&archive.names) {
        return false;
    }

    let (members, warnings, truncated) = collect_decompressed_iwa_members(archive);
    for msg in warnings {
        report.structured_diagnostics.push(Diagnostic {
            stage: DiagnosticStage::Extraction,
            severity: DiagnosticSeverity::Warning,
            code: "iwork_iwa_member_unreadable".into(),
            message: msg,
            unit_index: None,
        });
    }
    if members.is_empty() {
        return false;
    }

    match ext {
        "pages" => extract_pages(&members, truncated, report, options),
        "key" => extract_keynote(&members, truncated, report, options),
        "numbers" => extract_numbers_preview(&members, truncated, report, options),
        _ => return false,
    }
    true
}

/// Extracts Apple Pages prose prioritizing `Document*`/`Section*`/`Text*` IWA members with dedup.
fn extract_pages(
    members: &[(String, Vec<u8>)],
    mut truncated: bool,
    report: &mut InspectReport,
    options: &InspectOptions,
) {
    let mut budget = IwaBudget::new();
    let mut doc_members = Vec::new();
    let mut other_members = Vec::new();
    for (path, data) in members {
        let filename = path.rsplit('/').next().unwrap_or(path);
        if filename.starts_with("Document")
            || filename.starts_with("Section")
            || filename.starts_with("Text")
        {
            doc_members.push(data.as_slice());
        } else {
            other_members.push(data.as_slice());
        }
    }
    if doc_members.is_empty() {
        doc_members = members.iter().map(|(_, d)| d.as_slice()).collect();
        other_members.clear();
    }

    let mut doc_raw = Vec::new();
    for data in doc_members {
        match extract_text_from_iwa_member(data, &mut budget) {
            Ok(texts) => doc_raw.extend(texts),
            Err(_) => truncated = true,
        }
    }
    let mut other_raw = Vec::new();
    for data in other_members {
        match extract_text_from_iwa_member(data, &mut budget) {
            Ok(texts) => other_raw.extend(texts),
            Err(_) => truncated = true,
        }
    }
    truncated |= budget.truncated;

    let doc_dedup = dedup_text(doc_raw);
    let seen: HashSet<String> = doc_dedup.iter().cloned().collect();
    let mut paragraphs = Vec::new();
    for text in doc_dedup {
        for para in split_iwork_paragraphs(&text) {
            if paragraphs.len() >= MAX_IWORK_UNITS {
                truncated = true;
                break;
            }
            paragraphs.push(truncate_chars(&para, MAX_IWORK_UNIT_CHARS));
        }
    }
    for text in dedup_text(other_raw) {
        if seen.contains(&text) {
            continue;
        }
        for para in split_iwork_paragraphs(&text) {
            if paragraphs.len() >= MAX_IWORK_UNITS {
                truncated = true;
                break;
            }
            paragraphs.push(truncate_chars(&para, MAX_IWORK_UNIT_CHARS));
        }
    }

    if truncated {
        report.structured_diagnostics.push(Diagnostic {
            stage: DiagnosticStage::Extraction,
            severity: DiagnosticSeverity::Warning,
            code: "iwork_iwa_truncated".into(),
            message: "iWork native extraction was truncated due to incomplete or capped IWA data"
                .into(),
            unit_index: None,
        });
    }

    report.counts.paragraphs = Some(paragraphs.len());
    if let Some(selection) = &options.native_selection {
        let plan = match crate::selection::begin(
            report,
            selection,
            NativeUnit::Paragraph,
            paragraphs.len() as u64,
        ) {
            Ok(p) => p,
            Err(_) => return,
        };
        if truncated {
            report.native_available.completeness = Completeness::Partial;
            report.text.truncated = true;
        }
        let mut remaining = options.max_chars;
        for (idx, para) in paragraphs.into_iter().enumerate() {
            let number = idx as u64 + 1;
            if !plan.contains(number) {
                continue;
            }
            if remaining == 0 {
                report.text.truncated = true;
                break;
            }
            let len = para.chars().count();
            let text = if len > remaining {
                report.text.truncated = true;
                truncate_chars(&para, remaining)
            } else {
                para
            };
            remaining = remaining.saturating_sub(text.chars().count());
            report.native_units.push(crate::selection::text_unit(
                number,
                NativeUnit::Paragraph,
                None,
                text,
                ContentOrigin::Native,
            ));
        }
    } else {
        let joined = paragraphs.join("\n\n");
        report.append_text(&joined, options.max_chars);
        if truncated {
            report.text.truncated = true;
        }
    }
}

/// Extracts a natural sort key `(bucket, numeric_index, path)` for Keynote `Slide*.iwa` members.
///
/// Parses the leading decimal slide index after `"Slide"` (skipping optional `-` or `_`
/// separators) so `Slide.iwa` < `Slide-1.iwa` < `Slide-2.iwa` < `Slide-10.iwa`, falling back
/// to lexicographical ordering on the full archive path for non-numeric or tied suffixes.
fn keynote_slide_sort_key(path: &str) -> (u8, u64, &str) {
    let filename = path.rsplit('/').next().unwrap_or(path);
    let stem = filename.strip_suffix(".iwa").unwrap_or(filename);
    let rest = stem
        .strip_prefix("Slide")
        .unwrap_or(stem)
        .trim_start_matches(['-', '_']);
    if rest.is_empty() {
        return (0, 0, path);
    }
    let digit_end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    if digit_end > 0
        && let Ok(num) = rest[..digit_end].parse::<u64>()
    {
        (0, num, path)
    } else {
        (1, 0, path)
    }
}

/// Extracts Apple Keynote per-slide text (with per-slide dedup preserving repeated headers/footers)
/// plus unique speaker notes / supplementary non-slide text.
fn extract_keynote(
    members: &[(String, Vec<u8>)],
    mut truncated: bool,
    report: &mut InspectReport,
    options: &InspectOptions,
) {
    let mut budget = IwaBudget::new();
    let mut slide_members: Vec<&(String, Vec<u8>)> = members
        .iter()
        .filter(|(p, _)| {
            let filename = p.rsplit('/').next().unwrap_or(p);
            filename.starts_with("Slide") && !filename.starts_with("MasterSlide")
        })
        .collect();
    slide_members.sort_by(|a, b| keynote_slide_sort_key(&a.0).cmp(&keynote_slide_sort_key(&b.0)));

    let other_members: Vec<&(String, Vec<u8>)> = members
        .iter()
        .filter(|(p, _)| {
            let filename = p.rsplit('/').next().unwrap_or(p);
            !filename.starts_with("Slide") || filename.starts_with("MasterSlide")
        })
        .collect();

    let mut slides: Vec<String> = Vec::new();
    let mut seen_in_slides: HashSet<String> = HashSet::new();

    for (_, data) in slide_members {
        match extract_text_from_iwa_member(data, &mut budget) {
            Ok(texts) => {
                let deduped = dedup_text(texts);
                let mut lines = Vec::new();
                for t in deduped {
                    seen_in_slides.insert(t.clone());
                    lines.extend(split_iwork_paragraphs(&t));
                }
                if !lines.is_empty() {
                    if slides.len() < MAX_IWORK_UNITS {
                        slides.push(truncate_chars(&lines.join("\n\n"), MAX_IWORK_UNIT_CHARS));
                    } else {
                        truncated = true;
                    }
                }
            }
            Err(_) => truncated = true,
        }
    }

    let mut other_raw = Vec::new();
    for (_, data) in other_members {
        match extract_text_from_iwa_member(data, &mut budget) {
            Ok(texts) => other_raw.extend(texts),
            Err(_) => truncated = true,
        }
    }
    truncated |= budget.truncated;
    let extra_lines: Vec<String> = dedup_text(other_raw)
        .into_iter()
        .filter(|t| seen_in_slides.insert(t.clone()))
        .flat_map(|t| split_iwork_paragraphs(&t))
        .collect();
    if !extra_lines.is_empty() && slides.len() < MAX_IWORK_UNITS {
        slides.push(truncate_chars(
            &extra_lines.join("\n\n"),
            MAX_IWORK_UNIT_CHARS,
        ));
    }

    if truncated {
        report.structured_diagnostics.push(Diagnostic {
            stage: DiagnosticStage::Extraction,
            severity: DiagnosticSeverity::Warning,
            code: "iwork_iwa_truncated".into(),
            message: "iWork native extraction was truncated due to incomplete or capped IWA data"
                .into(),
            unit_index: None,
        });
    }

    report.counts.slides = Some(slides.len());
    if let Some(selection) = &options.native_selection {
        let plan = match crate::selection::begin(
            report,
            selection,
            NativeUnit::Slide,
            slides.len() as u64,
        ) {
            Ok(p) => p,
            Err(_) => return,
        };
        if truncated {
            report.native_available.completeness = Completeness::Partial;
            report.text.truncated = true;
        }
        let mut remaining = options.max_chars;
        for (idx, slide) in slides.into_iter().enumerate() {
            let number = idx as u64 + 1;
            if !plan.contains(number) {
                continue;
            }
            if remaining == 0 {
                report.text.truncated = true;
                break;
            }
            let len = slide.chars().count();
            let text = if len > remaining {
                report.text.truncated = true;
                truncate_chars(&slide, remaining)
            } else {
                slide
            };
            remaining = remaining.saturating_sub(text.chars().count());
            report.native_units.push(crate::selection::text_unit(
                number,
                NativeUnit::Slide,
                None,
                text,
                ContentOrigin::Native,
            ));
        }
    } else {
        let joined = slides.join("\n\n---\n\n");
        report.append_text(&joined, options.max_chars);
        if truncated {
            report.text.truncated = true;
        }
    }
}

/// Extracts Apple Numbers tables for `glassbox extract` Markdown/JSON under Glassbox's
/// uniform 6-row x 256-column bounded preview ceiling (`origin: DerivedPreview`).
fn extract_numbers_preview(
    members: &[(String, Vec<u8>)],
    mut truncated: bool,
    report: &mut InspectReport,
    options: &InspectOptions,
) {
    let mut warnings = Vec::new();
    let mut budget = IwaBudget::new();
    let mut degraded_fallback = false;
    let tables = match parse_numbers_structured(members, &mut budget, &mut warnings) {
        Ok(tables) if !tables.is_empty() => tables,
        other => {
            let reason = match other {
                Err(err) => err,
                Ok(_) => "Numbers archive contains no structured TST.Tile tables".to_owned(),
            };
            warnings.push(format!(
                "structured Numbers grid decoding degraded to fallback text extraction ({reason}); table layout may be partial"
            ));
            truncated = true;
            degraded_fallback = true;
            let mut fallback_budget = IwaBudget::new();
            parse_numbers_legacy(members, &mut fallback_budget, &mut truncated)
        }
    };
    for msg in warnings {
        report.structured_diagnostics.push(Diagnostic {
            stage: DiagnosticStage::Extraction,
            severity: DiagnosticSeverity::Warning,
            code: "iwork_numbers_warning".into(),
            message: msg,
            unit_index: None,
        });
    }

    report.counts.sheets = Some(tables.len());
    let available = tables.len() as u64;
    if let Some(selection) = &options.native_selection {
        let plan =
            match crate::selection::begin(report, selection, NativeUnit::Worksheet, available) {
                Ok(p) => p,
                Err(_) => return,
            };
        report.native_available.source = FactSource::DerivedPreview;
        let mut any_preview_truncated = truncated;
        for (idx, table) in tables.into_iter().enumerate() {
            let number = idx as u64 + 1;
            if !plan.contains(number) {
                continue;
            }
            let display_name = table.display_name();
            let all_rows = table.rows;
            let total_rows = all_rows.len();
            let row_truncated = total_rows > NUMBERS_MAX_PREVIEW_ROWS;
            let mut col_truncated = false;
            let mut bounded_rows: Vec<Vec<String>> = Vec::new();
            for row in all_rows.into_iter().take(NUMBERS_MAX_PREVIEW_ROWS) {
                if row.len() > NUMBERS_MAX_PREVIEW_COLS {
                    col_truncated = true;
                }
                bounded_rows.push(row.into_iter().take(NUMBERS_MAX_PREVIEW_COLS).collect());
            }
            let sheet_truncated = row_truncated || col_truncated;
            any_preview_truncated |= sheet_truncated;

            let max_cols = bounded_rows.iter().map(Vec::len).max().unwrap_or(0);
            let preview_rows: Vec<ContentRow> = bounded_rows
                .iter()
                .enumerate()
                .map(|(r, cells)| ContentRow {
                    row_index: r as u64 + 1,
                    values: cells.clone(),
                })
                .collect();

            let mut md = String::new();
            emit_gfm_table_into(&bounded_rows, &mut md);

            let non_empty_cells = bounded_rows
                .iter()
                .flat_map(|r| r.iter())
                .filter(|c| !c.trim().is_empty())
                .count();
            let first_row = bounded_rows.first().cloned();
            let headers_preview = first_row
                .as_ref()
                .map(|row| row.iter().map(|c| Some(c.clone())).collect())
                .unwrap_or_default();
            report.sheets.push(Sheet {
                first_row,
                first_row_truncated: col_truncated,
                preview_rows: bounded_rows,
                preview_truncated: sheet_truncated,
                headers_preview,
                name: display_name.clone(),
                index: idx + 1,
                used_range: None,
                rows: total_rows,
                cols: max_cols,
                cell_count: total_rows.saturating_mul(max_cols),
                non_empty_cells,
                formula_count: 0,
                merged_ranges: Vec::new(),
                is_longest: false,
                columns: Vec::new(),
            });

            let mut unit = crate::selection::text_unit(
                number,
                NativeUnit::Worksheet,
                Some(display_name),
                md.trim().to_owned(),
                ContentOrigin::DerivedPreview,
            );
            unit.rows = preview_rows;
            unit.completeness = if sheet_truncated || degraded_fallback || truncated {
                Completeness::Partial
            } else {
                Completeness::Exact
            };
            report.native_units.push(unit);
        }
        if any_preview_truncated {
            report.native_available.completeness = Completeness::Partial;
            report.text.truncated = true;
            truncated = true;
        }
    } else {
        let mut md = String::new();
        for table in tables {
            let name = table.display_name();
            if table.rows.len() > NUMBERS_MAX_PREVIEW_ROWS {
                truncated = true;
            }
            let bounded: Vec<Vec<String>> = table
                .rows
                .into_iter()
                .take(NUMBERS_MAX_PREVIEW_ROWS)
                .map(|r| r.into_iter().take(NUMBERS_MAX_PREVIEW_COLS).collect())
                .collect();
            md.push_str(&format!("## {name}\n\n"));
            emit_gfm_table_into(&bounded, &mut md);
        }
        report.append_text(&md, options.max_chars);
    }
    if truncated {
        report.text.truncated = true;
    }
}

// ---------------------------------------------------------------------------
// Ported Xberg structured Numbers TST.Tile + IWA protobuf decoder (MIT)
// ---------------------------------------------------------------------------

struct IwaObject {
    object_type: u32,
    payload: Vec<u8>,
    is_merge_patch: bool,
}

type IwaObjects = HashMap<u64, Vec<IwaObject>>;

#[derive(Clone, Copy)]
enum ProtoValue<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
}

#[derive(Clone, Copy)]
struct ProtoField<'a> {
    number: u32,
    value: ProtoValue<'a>,
}

#[derive(Clone, Copy)]
struct IwaMessageInfo {
    object_type: u32,
    payload_length: u64,
    base_index: Option<usize>,
}

fn parse_numbers_structured(
    members: &[(String, Vec<u8>)],
    budget: &mut IwaBudget,
    warnings: &mut Vec<String>,
) -> Result<Vec<NumbersTable>, String> {
    let mut objects: IwaObjects = HashMap::new();
    for (path, decompressed) in members {
        budget.step()?;
        let mut member_objects = HashMap::new();
        if let Err(err) = parse_iwa_segments(decompressed, budget, &mut member_objects) {
            warnings.push(format!("skipping malformed iWork member `{path}` ({err})"));
            continue;
        }
        for (id, mut msgs) in member_objects {
            objects.entry(id).or_default().append(&mut msgs);
        }
    }
    if objects.values().flatten().any(|o| o.is_merge_patch) {
        return Err("Numbers archive uses merge patches requiring full schema diffing".into());
    }

    let document = objects
        .values()
        .find_map(|msgs| {
            msgs.iter()
                .rev()
                .find(|o| o.object_type == DOCUMENT_ARCHIVE_TYPE && !o.is_merge_patch)
        })
        .ok_or_else(|| "Numbers document archive is missing".to_owned())?;
    let document_fields = parse_proto_fields(&document.payload, budget)?;
    let mut tables = Vec::new();

    for sheet_ref in field_bytes(&document_fields, field::DOCUMENT_SHEET) {
        let Some(sheet_id) = reference_identifier(sheet_ref) else {
            continue;
        };
        let Some(sheet) = object_for_type(&objects, sheet_id, SHEET_ARCHIVE_TYPE) else {
            continue;
        };
        let sheet_fields = parse_proto_fields(&sheet.payload, budget)?;
        let sheet_name = field_bytes(&sheet_fields, field::SHEET_NAME)
            .next()
            .and_then(|v| std::str::from_utf8(v).ok())
            .unwrap_or("Sheet")
            .to_owned();
        let sheet_name_opt = (!sheet_name.is_empty()).then_some(sheet_name);

        for drawable in field_bytes(&sheet_fields, field::SHEET_DRAWABLE) {
            let Some(drawable_id) = reference_identifier(drawable) else {
                continue;
            };
            let Some(table_info) = object_for_type(&objects, drawable_id, TABLE_INFO_ARCHIVE_TYPE)
            else {
                continue;
            };
            let ti_fields = parse_proto_fields(&table_info.payload, budget)?;
            let Some(table_id) = field_bytes(&ti_fields, field::TABLE_INFO_MODEL)
                .next()
                .and_then(reference_identifier)
            else {
                continue;
            };
            if let Some((table_name, rows)) =
                parse_numbers_table(table_id, &objects, budget, warnings)?
            {
                tables.push(NumbersTable {
                    sheet_name: sheet_name_opt.clone(),
                    table_name,
                    rows,
                });
            }
        }
    }
    Ok(tables)
}

fn parse_numbers_legacy(
    members: &[(String, Vec<u8>)],
    budget: &mut IwaBudget,
    truncated: &mut bool,
) -> Vec<NumbersTable> {
    let mut table_rows = Vec::new();
    let mut seen = HashSet::new();
    let mut sheet_name: Option<String> = None;

    for (_, data) in members {
        // Check if any SheetArchive names exist in minimal synthetic packages.
        let mut objs = HashMap::new();
        if parse_iwa_segments(data, budget, &mut objs).is_ok() {
            for msg in objs.values().flatten() {
                if msg.object_type == SHEET_ARCHIVE_TYPE
                    && let Ok(fields) = parse_proto_fields(&msg.payload, budget)
                    && let Some(name) = field_bytes(&fields, field::SHEET_NAME)
                        .next()
                        .and_then(|v| std::str::from_utf8(v).ok())
                    && !name.is_empty()
                {
                    sheet_name = Some(name.to_owned());
                }
            }
        }
        match extract_text_from_iwa_member(data, budget) {
            Ok(texts) => {
                for raw in texts {
                    for line in split_iwork_paragraphs(&raw) {
                        if sheet_name.as_deref() == Some(line.as_str()) {
                            continue;
                        }
                        if !line.chars().any(char::is_alphanumeric) || !seen.insert(line.clone()) {
                            continue;
                        }
                        if budget.add_cells(1).is_err() {
                            *truncated = true;
                            break;
                        }
                        table_rows.push(vec![line]);
                    }
                }
            }
            Err(_) => *truncated = true,
        }
    }

    if table_rows.is_empty() {
        return Vec::new();
    }
    vec![NumbersTable {
        sheet_name: sheet_name.clone(),
        table_name: sheet_name.unwrap_or_else(|| "Sheet 1".to_owned()),
        rows: table_rows,
    }]
}

fn parse_iwa_segments(
    data: &[u8],
    budget: &mut IwaBudget,
    objects: &mut IwaObjects,
) -> Result<(), String> {
    let mut pos = 0usize;
    while pos < data.len() {
        budget.step()?;
        let (header_len, prefix_len) = read_varint_at(data, pos)?;
        pos = pos
            .checked_add(prefix_len)
            .ok_or_else(|| "IWA header offset overflow".to_owned())?;
        let header_end = checked_end(pos, header_len, data.len(), "IWA header")?;
        let header_fields = parse_proto_fields(&data[pos..header_end], budget)?;
        pos = header_end;

        let identifier = field_varint(&header_fields, field::ARCHIVE_IDENTIFIER)
            .ok_or_else(|| "IWA ArchiveInfo missing identifier".to_owned())?;
        let should_merge =
            field_varint(&header_fields, field::ARCHIVE_SHOULD_MERGE).is_some_and(|v| v != 0);

        let mut msg_infos = Vec::new();
        for msg_bytes in field_bytes(&header_fields, field::ARCHIVE_MESSAGE_INFO) {
            let mf = parse_proto_fields(msg_bytes, budget)?;
            let object_type = field_varint(&mf, field::MESSAGE_TYPE)
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| "IWA MessageInfo missing type".to_owned())?;
            let payload_length = field_varint(&mf, field::MESSAGE_LENGTH)
                .ok_or_else(|| "IWA MessageInfo missing length".to_owned())?;
            let base_index = field_usize(&mf, field::MESSAGE_BASE_INDEX);
            msg_infos.push(IwaMessageInfo {
                object_type,
                payload_length,
                base_index,
            });
        }

        for msg in &msg_infos {
            let payload_end = checked_end(pos, msg.payload_length, data.len(), "IWA payload")?;
            let is_merge_patch = should_merge && msg.object_type == 0;
            let effective_type = if is_merge_patch {
                msg.base_index
                    .and_then(|idx| msg_infos.get(idx))
                    .map_or(0, |base| base.object_type)
            } else {
                msg.object_type
            };
            if is_required_object_type(effective_type) {
                objects.entry(identifier).or_default().push(IwaObject {
                    object_type: effective_type,
                    payload: data[pos..payload_end].to_vec(),
                    is_merge_patch,
                });
            }
            pos = payload_end;
        }
    }
    Ok(())
}

fn is_required_object_type(object_type: u32) -> bool {
    matches!(
        object_type,
        DOCUMENT_ARCHIVE_TYPE
            | SHEET_ARCHIVE_TYPE
            | TABLE_INFO_ARCHIVE_TYPE
            | TABLE_MODEL_ARCHIVE_TYPE
            | TILE_ARCHIVE_TYPE
            | RICH_TEXT_PAYLOAD_ARCHIVE_TYPE
            | TEXT_STORAGE_ARCHIVE_TYPE
    ) || TABLE_DATA_LIST_TYPES.contains(&object_type)
}

fn object_for_type(objects: &IwaObjects, identifier: u64, object_type: u32) -> Option<&IwaObject> {
    objects
        .get(&identifier)?
        .iter()
        .rev()
        .find(|o| o.object_type == object_type && !o.is_merge_patch)
}

fn parse_numbers_table(
    table_id: u64,
    objects: &IwaObjects,
    budget: &mut IwaBudget,
    warnings: &mut Vec<String>,
) -> Result<Option<NamedGrid>, String> {
    let Some(model) = object_for_type(objects, table_id, TABLE_MODEL_ARCHIVE_TYPE) else {
        return Ok(None);
    };
    let fields = parse_proto_fields(&model.payload, budget)?;
    let name = field_bytes(&fields, field::TABLE_NAME)
        .next()
        .and_then(|v| std::str::from_utf8(v).ok())
        .unwrap_or("Table")
        .to_owned();
    let rows = field_usize(&fields, field::TABLE_ROWS).unwrap_or(0);
    let cols = field_usize(&fields, field::TABLE_COLUMNS).unwrap_or(0);
    if rows == 0 || cols == 0 {
        return Ok(None);
    }
    let cell_count = rows
        .checked_mul(cols)
        .ok_or_else(|| "Numbers table dimensions overflow".to_owned())?;
    if cell_count > MAX_NUMBERS_TABLE_PREALLOC_CELLS {
        return Err(format!(
            "Numbers table '{name}' dimensions ({rows}x{cols} = {cell_count} cells) exceed dense pre-allocation cap ({MAX_NUMBERS_TABLE_PREALLOC_CELLS})"
        ));
    }
    budget.add_cells(cell_count)?;

    let Some(data_store) = field_bytes(&fields, field::TABLE_DATA_STORE).next() else {
        return Ok(None);
    };
    let ds_fields = parse_proto_fields(data_store, budget)?;
    let strings = field_bytes(&ds_fields, field::DATA_STORE_STRINGS)
        .next()
        .and_then(reference_identifier)
        .and_then(|id| {
            TABLE_DATA_LIST_TYPES
                .iter()
                .find_map(|t| object_for_type(objects, id, *t))
        })
        .map(|obj| parse_string_table(&obj.payload, budget))
        .transpose()?
        .unwrap_or_default();
    let rich_strings = field_bytes(&ds_fields, field::DATA_STORE_RICH_TEXT)
        .next()
        .and_then(reference_identifier)
        .and_then(|id| {
            TABLE_DATA_LIST_TYPES
                .iter()
                .find_map(|t| object_for_type(objects, id, *t))
        })
        .map(|obj| parse_rich_text_table(&obj.payload, objects, budget))
        .transpose()?
        .unwrap_or_default();

    let mut cells = vec![vec![String::new(); cols]; rows];
    if let Some(tile_storage) = field_bytes(&ds_fields, field::DATA_STORE_TILES).next() {
        let storage_fields = parse_proto_fields(tile_storage, budget)?;
        let tile_size =
            field_usize(&storage_fields, field::TILE_STORAGE_SIZE).unwrap_or(DEFAULT_TILE_SIZE);
        for tile_entry in field_bytes(&storage_fields, field::TILE_STORAGE_TILE) {
            let tf = parse_proto_fields(tile_entry, budget)?;
            let tile_index = field_usize(&tf, field::TILE_INDEX).unwrap_or(0);
            let Some(tile_id) = field_bytes(&tf, field::TILE_REFERENCE)
                .next()
                .and_then(reference_identifier)
            else {
                continue;
            };
            let Some(tile) = object_for_type(objects, tile_id, TILE_ARCHIVE_TYPE) else {
                continue;
            };
            let row_offset = tile_index
                .checked_mul(tile_size)
                .ok_or_else(|| "Numbers tile row offset overflow".to_owned())?;
            fill_tile(
                &tile.payload,
                row_offset,
                &mut cells,
                &strings,
                &rich_strings,
                budget,
                &name,
                warnings,
            )?;
        }
    }
    Ok(Some((name, cells)))
}

fn parse_string_table(
    payload: &[u8],
    budget: &mut IwaBudget,
) -> Result<HashMap<i32, String>, String> {
    let fields = parse_proto_fields(payload, budget)?;
    let mut strings = HashMap::new();
    for entry in field_bytes(&fields, field::DATA_LIST_ENTRY) {
        let ef = parse_proto_fields(entry, budget)?;
        let Some(key) =
            field_varint(&ef, field::DATA_LIST_ENTRY_KEY).and_then(|v| i32::try_from(v).ok())
        else {
            continue;
        };
        let Some(val) = field_bytes(&ef, field::DATA_LIST_ENTRY_STRING)
            .next()
            .and_then(|b| std::str::from_utf8(b).ok())
        else {
            continue;
        };
        budget.account_text(val.len())?;
        strings.insert(key, val.to_owned());
    }
    Ok(strings)
}

fn parse_rich_text_table(
    payload: &[u8],
    objects: &IwaObjects,
    budget: &mut IwaBudget,
) -> Result<HashMap<i32, String>, String> {
    let fields = parse_proto_fields(payload, budget)?;
    let mut strings = HashMap::new();
    for entry in field_bytes(&fields, field::DATA_LIST_ENTRY) {
        let ef = parse_proto_fields(entry, budget)?;
        let Some(key) =
            field_varint(&ef, field::DATA_LIST_ENTRY_KEY).and_then(|v| i32::try_from(v).ok())
        else {
            continue;
        };
        let Some(payload_id) = field_bytes(&ef, field::DATA_LIST_ENTRY_RICH_TEXT)
            .next()
            .and_then(reference_identifier)
        else {
            continue;
        };
        let Some(rich_payload) =
            object_for_type(objects, payload_id, RICH_TEXT_PAYLOAD_ARCHIVE_TYPE)
        else {
            continue;
        };
        let rf = parse_proto_fields(&rich_payload.payload, budget)?;
        let Some(storage_id) = field_bytes(&rf, field::RICH_TEXT_STORAGE)
            .next()
            .and_then(reference_identifier)
        else {
            continue;
        };
        let Some(storage) = object_for_type(objects, storage_id, TEXT_STORAGE_ARCHIVE_TYPE) else {
            continue;
        };
        let sf = parse_proto_fields(&storage.payload, budget)?;
        let value: String = field_bytes(&sf, field::TEXT_STORAGE_TEXT)
            .filter_map(|b| std::str::from_utf8(b).ok())
            .collect();
        if !value.is_empty() {
            budget.account_text(value.len())?;
            strings.insert(key, value);
        }
    }
    Ok(strings)
}

#[allow(clippy::too_many_arguments)]
fn fill_tile(
    payload: &[u8],
    row_offset: usize,
    cells: &mut [Vec<String>],
    strings: &HashMap<i32, String>,
    rich_strings: &HashMap<i32, String>,
    budget: &mut IwaBudget,
    table_name: &str,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    let fields = parse_proto_fields(payload, budget)?;
    for row_info in field_bytes(&fields, field::TILE_ROW_INFO) {
        let rf = parse_proto_fields(row_info, budget)?;
        let Some(row_idx) =
            field_usize(&rf, field::ROW_INDEX).and_then(|idx| row_offset.checked_add(idx))
        else {
            continue;
        };
        let Some(row) = cells.get_mut(row_idx) else {
            continue;
        };
        let modern_storage = field_bytes(&rf, field::ROW_CELL_STORAGE).next();
        let modern_offsets = field_bytes(&rf, field::ROW_CELL_OFFSETS).next();
        let (storage, offsets, wide_offsets) = match (modern_storage, modern_offsets) {
            (Some(s), Some(o)) if !s.is_empty() || !o.is_empty() => (
                s,
                o,
                field_varint(&rf, field::ROW_HAS_WIDE_OFFSETS).is_some_and(|v| v != 0),
            ),
            _ => (
                field_bytes(&rf, field::ROW_CELL_STORAGE_PRE_BNC)
                    .next()
                    .unwrap_or_default(),
                field_bytes(&rf, field::ROW_CELL_OFFSETS_PRE_BNC)
                    .next()
                    .unwrap_or_default(),
                false,
            ),
        };
        let parsed_offsets = parse_cell_offsets(offsets, row.len(), wide_offsets)?;
        // Numbers `TST.Tile` row storage can append edited cells out of column order, so
        // derive each cell's slice end from the next strictly higher offset in sorted order.
        let mut sorted_offsets: Vec<usize> = parsed_offsets.iter().flatten().copied().collect();
        sorted_offsets.sort_unstable();
        sorted_offsets.dedup();
        for (col, start) in parsed_offsets.iter().copied().enumerate() {
            let Some(start) = start else {
                continue;
            };
            if start >= storage.len() {
                return Err("Numbers cell storage offset out of bounds".into());
            }
            let next_pos = sorted_offsets.partition_point(|&off| off <= start);
            let end = sorted_offsets
                .get(next_pos)
                .copied()
                .unwrap_or(storage.len());
            if start > end || end > storage.len() {
                return Err("Numbers cell storage offset out of bounds".into());
            }
            if let Some(val) = parse_cell_value(
                &storage[start..end],
                strings,
                rich_strings,
                table_name,
                warnings,
            )? {
                budget.account_text(val.len())?;
                row[col] = val;
            }
        }
    }
    Ok(())
}

fn parse_cell_offsets(
    offsets: &[u8],
    column_count: usize,
    wide_offsets: bool,
) -> Result<Vec<Option<usize>>, String> {
    offsets
        .as_chunks::<OFFSET_ENTRY_LENGTH>()
        .0
        .iter()
        .take(column_count)
        .map(|b| {
            let off = u16::from_le_bytes([b[0], b[1]]);
            if off == u16::MAX {
                Ok(None)
            } else {
                let scale = if wide_offsets { WIDE_OFFSET_SCALE } else { 1 };
                usize::from(off)
                    .checked_mul(scale)
                    .map(Some)
                    .ok_or_else(|| "Numbers cell offset overflow".to_owned())
            }
        })
        .collect()
}

fn parse_cell_value(
    storage: &[u8],
    strings: &HashMap<i32, String>,
    rich_strings: &HashMap<i32, String>,
    table_name: &str,
    warnings: &mut Vec<String>,
) -> Result<Option<String>, String> {
    let Some(version) = storage.first().copied() else {
        return Err("Numbers cell storage is truncated".into());
    };
    if version == CELL_STORAGE_VERSION {
        parse_v5_cell(storage, strings, rich_strings)
    } else if version <= 4 {
        parse_old_cell(storage, strings, rich_strings, table_name, warnings)
    } else {
        Ok(None)
    }
}

fn parse_v5_cell(
    storage: &[u8],
    strings: &HashMap<i32, String>,
    rich_strings: &HashMap<i32, String>,
) -> Result<Option<String>, String> {
    if storage.len() < CELL_HEADER_LENGTH {
        return Err("Numbers v5 cell storage is truncated".into());
    }
    let cell_type = storage[1];
    let flags = u32::from_le_bytes([storage[8], storage[9], storage[10], storage[11]]);
    let mut cursor = CELL_HEADER_LENGTH;
    let decimal = take_flagged(
        storage,
        &mut cursor,
        flags,
        CELL_DECIMAL_FLAG,
        DECIMAL_VALUE_LENGTH,
    )?
    .map(decode_decimal128);
    let double = take_flagged(
        storage,
        &mut cursor,
        flags,
        CELL_DOUBLE_FLAG,
        SCALAR_VALUE_LENGTH,
    )?
    .map(decode_f64);
    let seconds = take_flagged(
        storage,
        &mut cursor,
        flags,
        CELL_DATE_FLAG,
        SCALAR_VALUE_LENGTH,
    )?
    .map(decode_f64);
    let string_key = take_flagged(
        storage,
        &mut cursor,
        flags,
        CELL_STRING_FLAG,
        STRING_KEY_LENGTH,
    )?
    .map(decode_i32);
    let rich_key = take_flagged(
        storage,
        &mut cursor,
        flags,
        CELL_RICH_TEXT_FLAG,
        STRING_KEY_LENGTH,
    )?
    .map(decode_i32);

    Ok(match cell_type {
        EMPTY_CELL_TYPE | ERROR_CELL_TYPE => None,
        NUMBER_CELL_TYPE | CURRENCY_CELL_TYPE => decimal.or_else(|| double.map(format_scalar)),
        TEXT_CELL_TYPE => string_key.and_then(|k| strings.get(&k).cloned()),
        DATE_CELL_TYPE => seconds.map(format_iwork_date),
        BOOLEAN_CELL_TYPE => double.map(|v| (v > 0.0).to_string()),
        DURATION_CELL_TYPE => double.map(|v| format!("{}s", format_scalar(v))),
        RICH_TEXT_CELL_TYPE => rich_key.and_then(|k| rich_strings.get(&k).cloned()),
        _ => None,
    })
}

fn parse_old_cell(
    storage: &[u8],
    strings: &HashMap<i32, String>,
    rich_strings: &HashMap<i32, String>,
    table_name: &str,
    warnings: &mut Vec<String>,
) -> Result<Option<String>, String> {
    const FIELD_LAYOUT: &[(u32, usize)] = &[
        (OLD_CELL_STYLE_FLAG, STRING_KEY_LENGTH),
        (OLD_TEXT_STYLE_FLAG, STRING_KEY_LENGTH),
        (OLD_CONDITIONAL_STYLE_FLAG, STRING_KEY_LENGTH),
        (OLD_CONDITIONAL_RULE_FLAG, STRING_KEY_LENGTH),
        (OLD_CURRENT_FORMAT_FLAG, STRING_KEY_LENGTH),
        (OLD_FORMULA_FLAG, STRING_KEY_LENGTH),
        (OLD_FORMULA_ERROR_FLAG, STRING_KEY_LENGTH),
        (OLD_RICH_TEXT_FLAG, STRING_KEY_LENGTH),
        (OLD_COMMENT_FLAG, STRING_KEY_LENGTH),
        (OLD_IMPORT_WARNING_FLAG, STRING_KEY_LENGTH),
        (OLD_STRING_FLAG, STRING_KEY_LENGTH),
        (OLD_DOUBLE_FLAG, SCALAR_VALUE_LENGTH),
        (OLD_DATE_FLAG, SCALAR_VALUE_LENGTH),
        (OLD_NUMBER_FORMAT_FLAG, STRING_KEY_LENGTH),
        (OLD_CURRENCY_FORMAT_FLAG, STRING_KEY_LENGTH),
        (OLD_DATE_FORMAT_FLAG, STRING_KEY_LENGTH),
        (OLD_DURATION_FORMAT_FLAG, STRING_KEY_LENGTH),
        (OLD_CONTROL_FORMAT_FLAG, STRING_KEY_LENGTH),
        (OLD_CUSTOM_FORMAT_FLAG, STRING_KEY_LENGTH),
        (OLD_BASE_FORMAT_FLAG, STRING_KEY_LENGTH),
        (OLD_CHOICE_FORMAT_FLAG, STRING_KEY_LENGTH),
    ];

    let version = storage[0];
    let header_len = if version <= OLD_V1_MAX_VERSION {
        OLD_V1_HEADER_LENGTH
    } else {
        CELL_HEADER_LENGTH
    };
    if storage.len() < header_len {
        return Err("Numbers legacy cell storage is truncated".into());
    }
    let cell_type = if version <= OLD_V3_MAX_VERSION {
        storage[OLD_CELL_TYPE_V1_V3_OFFSET]
    } else {
        storage[OLD_CELL_TYPE_V4_OFFSET]
    };
    let flags = if version <= OLD_V1_MAX_VERSION {
        u32::from(u16::from_le_bytes([
            storage[OLD_FLAGS_OFFSET],
            storage[OLD_FLAGS_OFFSET + 1],
        ]))
    } else {
        u32::from_le_bytes([
            storage[OLD_FLAGS_OFFSET],
            storage[OLD_FLAGS_OFFSET + 1],
            storage[OLD_FLAGS_OFFSET + 2],
            storage[OLD_FLAGS_OFFSET + 3],
        ])
    };

    let mut cursor = header_len;
    let mut string_key = None;
    let mut rich_key = None;
    let mut double = None;
    let mut seconds = None;
    let mut has_formula = false;
    for &(flag, len) in FIELD_LAYOUT {
        let Some(bytes) = take_flagged(storage, &mut cursor, flags, flag, len)? else {
            continue;
        };
        match flag {
            OLD_STRING_FLAG => string_key = Some(decode_i32(bytes)),
            OLD_RICH_TEXT_FLAG => rich_key = Some(decode_i32(bytes)),
            OLD_DOUBLE_FLAG => double = Some(decode_f64(bytes)),
            OLD_DATE_FLAG => seconds = Some(decode_f64(bytes)),
            OLD_FORMULA_FLAG => has_formula = true,
            _ => {}
        }
    }
    if has_formula {
        let msg = format!(
            "Table '{table_name}' contains legacy formula cells; cached values extracted without formula source"
        );
        if !warnings.contains(&msg) {
            warnings.push(msg);
        }
    }

    Ok(match cell_type {
        EMPTY_CELL_TYPE | ERROR_CELL_TYPE => None,
        NUMBER_CELL_TYPE | CURRENCY_CELL_TYPE => double.map(format_scalar),
        TEXT_CELL_TYPE => string_key.and_then(|k| strings.get(&k).cloned()),
        DATE_CELL_TYPE => seconds.map(format_iwork_date),
        BOOLEAN_CELL_TYPE => double.map(|v| (v > 0.0).to_string()),
        DURATION_CELL_TYPE => double.map(|v| format!("{}s", format_scalar(v))),
        RICH_TEXT_CELL_TYPE => rich_key.and_then(|k| rich_strings.get(&k).cloned()),
        _ => None,
    })
}

fn take_flagged<'a>(
    storage: &'a [u8],
    cursor: &mut usize,
    flags: u32,
    flag: u32,
    length: usize,
) -> Result<Option<&'a [u8]>, String> {
    if flags & flag == 0 {
        return Ok(None);
    }
    let end = cursor
        .checked_add(length)
        .ok_or_else(|| "Numbers cell field offset overflow".to_owned())?;
    let val = storage
        .get(*cursor..end)
        .ok_or_else(|| "Numbers cell field is truncated".to_owned())?;
    *cursor = end;
    Ok(Some(val))
}

fn decode_i32(bytes: &[u8]) -> i32 {
    i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn decode_f64(bytes: &[u8]) -> f64 {
    f64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

/// Decodes an IEEE 754-2008 BID `Decimal128` 16-byte little-endian payload into an
/// exact base-10 string without binary floating-point rounding.
///
/// Accepts a 16-byte BID `Decimal128` slice. Returns `"0"` for zero (ignoring sign)
/// or non-canonical BID payloads, `"NaN"`, `"Inf"`, or `"-Inf"` for non-finite values,
/// plain decimal notation for moderate exponents, and scientific notation when plain
/// expansion would require more than 20 padding zeros. Performs no I/O and cannot fail.
fn decode_decimal128(bytes: &[u8]) -> String {
    let negative = bytes[15] & 0x80 != 0;
    // IEEE 754-2008 BID special-value encoding in combination bits G0..G4 (bits 126..122).
    if (bytes[15] & 0x78) == 0x78 {
        return if (bytes[15] & 0x04) != 0 {
            "NaN".to_owned()
        } else if negative {
            "-Inf".to_owned()
        } else {
            "Inf".to_owned()
        };
    }
    // Non-canonical BID large-significand prefix (G0..G1 == 0b11, not Inf/NaN) evaluates to 0.
    if (bytes[15] & 0x60) == 0x60 {
        return "0".to_owned();
    }

    let mut mantissa_bytes = [0u8; 16];
    mantissa_bytes[..14].copy_from_slice(&bytes[..14]);
    mantissa_bytes[14] = bytes[14] & 1;
    let significand = u128::from_le_bytes(mantissa_bytes);
    let biased_exponent = (i32::from(bytes[15] & 0x7f) << 7) | i32::from(bytes[14] >> 1);
    let exponent = biased_exponent - DECIMAL128_EXPONENT_BIAS;
    format_decimal128(negative, significand, exponent)
}

/// Formats a finite base-10 decimal `(negative, significand * 10^exponent)` exactly,
/// trimming unnecessary trailing fractional zeros and bounding padding with scientific notation.
fn format_decimal128(negative: bool, significand: u128, exponent: i32) -> String {
    if significand == 0 {
        return "0".to_owned();
    }
    let digits = significand.to_string();
    let sign = if negative { "-" } else { "" };

    if exponent >= 0 {
        let zeros = exponent as usize;
        if zeros > 20 {
            return format_decimal_scientific(sign, &digits, exponent);
        }
        let mut out = String::with_capacity(sign.len() + digits.len() + zeros);
        out.push_str(sign);
        out.push_str(&digits);
        for _ in 0..zeros {
            out.push('0');
        }
        return out;
    }

    let frac_len = exponent.unsigned_abs() as usize;
    if frac_len < digits.len() {
        let split = digits.len() - frac_len;
        let int_part = &digits[..split];
        let frac_part = digits[split..].trim_end_matches('0');
        if frac_part.is_empty() {
            format!("{sign}{int_part}")
        } else {
            format!("{sign}{int_part}.{frac_part}")
        }
    } else {
        let lead_zeros = frac_len - digits.len();
        if lead_zeros > 20 {
            return format_decimal_scientific(sign, &digits, exponent);
        }
        let frac_digits = digits.trim_end_matches('0');
        let mut out = String::with_capacity(sign.len() + 2 + lead_zeros + frac_digits.len());
        out.push_str(sign);
        out.push_str("0.");
        for _ in 0..lead_zeros {
            out.push('0');
        }
        out.push_str(frac_digits);
        out
    }
}

/// Formats a non-zero decimal digit string in normalized scientific notation (`d.dddde±N`).
fn format_decimal_scientific(sign: &str, digits: &str, exponent: i32) -> String {
    let sci_exp = i64::from(exponent) + (digits.len() as i64 - 1);
    let trimmed = digits.trim_end_matches('0');
    if trimmed.len() <= 1 {
        format!("{sign}{trimmed}e{sci_exp}")
    } else {
        format!("{sign}{}.{}e{sci_exp}", &trimmed[..1], &trimmed[1..])
    }
}

fn format_scalar(value: f64) -> String {
    if value.is_finite() && value.fract() == 0.0 {
        format!("{value:.0}")
    } else {
        value.to_string()
    }
}

fn format_iwork_date(seconds: f64) -> String {
    if !seconds.is_finite() || seconds < i64::MIN as f64 || seconds > i64::MAX as f64 {
        return format_scalar(seconds);
    }
    let unix_seconds = (seconds as i64).saturating_add(IWORK_EPOCH_TO_UNIX_SECONDS);
    let days = unix_seconds.div_euclid(SECONDS_PER_DAY);
    let day_seconds = unix_seconds.rem_euclid(SECONDS_PER_DAY);
    let adjusted = days + 719_468;
    let era = adjusted.div_euclid(146_097);
    let day_of_era = adjusted - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let mut year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_prime + 2) / 5 + 1;
    let month = month_prime + if month_prime < 10 { 3 } else { -9 };
    year += i64::from(month <= 2);
    let hour = day_seconds / 3_600;
    let minute = day_seconds % 3_600 / 60;
    let second = day_seconds % 60;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Extracts UTF-8 text from an Apple `.iwa` decompressed member by first walking proper
/// `[varint header_len][TSP.ArchiveInfo][message payloads...]` framing (prioritizing
/// `TSWP.StorageArchive` field 3 text and scanning other message payloads), and falling back
/// to raw protobuf wire scanning only if framing is non-standard.
fn extract_text_from_iwa_member(
    data: &[u8],
    budget: &mut IwaBudget,
) -> Result<Vec<String>, String> {
    let mut texts = Vec::new();
    let mut pos = 0usize;
    let mut parsed_any_segment = false;

    while pos < data.len() {
        budget.step()?;
        let Ok((header_len, prefix_len)) = read_varint_at(data, pos) else {
            if parsed_any_segment {
                budget.truncated = true;
            }
            break;
        };
        let Some(header_start) = pos.checked_add(prefix_len) else {
            if parsed_any_segment {
                budget.truncated = true;
            }
            break;
        };
        let Ok(header_end) = checked_end(header_start, header_len, data.len(), "IWA header") else {
            if parsed_any_segment {
                budget.truncated = true;
            }
            break;
        };
        let header_fields = match parse_proto_fields(&data[header_start..header_end], budget) {
            Ok(fields) => fields,
            Err(err) if budget.truncated => return Err(err),
            Err(_) => {
                if parsed_any_segment {
                    budget.truncated = true;
                }
                break;
            }
        };
        if field_varint(&header_fields, field::ARCHIVE_IDENTIFIER).is_none() {
            if parsed_any_segment {
                budget.truncated = true;
            }
            break;
        }

        let mut msg_infos = Vec::new();
        let mut ok_header = true;
        for msg_bytes in field_bytes(&header_fields, field::ARCHIVE_MESSAGE_INFO) {
            let mf = match parse_proto_fields(msg_bytes, budget) {
                Ok(mf) => mf,
                Err(err) if budget.truncated => return Err(err),
                Err(_) => {
                    ok_header = false;
                    break;
                }
            };
            let Some(object_type) =
                field_varint(&mf, field::MESSAGE_TYPE).and_then(|v| u32::try_from(v).ok())
            else {
                ok_header = false;
                break;
            };
            let Some(payload_length) = field_varint(&mf, field::MESSAGE_LENGTH) else {
                ok_header = false;
                break;
            };
            msg_infos.push((object_type, payload_length));
        }
        if !ok_header {
            if parsed_any_segment {
                budget.truncated = true;
            }
            break;
        }

        pos = header_end;
        parsed_any_segment = true;
        for (object_type, payload_length) in msg_infos {
            let Ok(payload_end) = checked_end(pos, payload_length, data.len(), "IWA payload")
            else {
                budget.truncated = true;
                return Ok(texts);
            };
            let payload = &data[pos..payload_end];
            pos = payload_end;

            if object_type == TEXT_STORAGE_ARCHIVE_TYPE {
                match parse_proto_fields(payload, budget) {
                    Ok(fields) => {
                        for raw in field_bytes(&fields, field::TEXT_STORAGE_TEXT) {
                            if let Ok(text) = std::str::from_utf8(raw) {
                                let trimmed = text.trim();
                                if trimmed.chars().any(char::is_alphanumeric) {
                                    budget.account_text(trimmed.len())?;
                                    texts.push(trimmed.to_owned());
                                }
                            }
                        }
                    }
                    Err(err) if budget.truncated => return Err(err),
                    Err(_) => {}
                }
            } else if object_type != SHEET_ARCHIVE_TYPE && object_type != DOCUMENT_ARCHIVE_TYPE {
                match extract_text_from_proto(payload, budget) {
                    Ok(nested) => texts.extend(nested),
                    Err(err) if budget.truncated => return Err(err),
                    Err(_) => {}
                }
            }
        }
    }

    if parsed_any_segment {
        Ok(texts)
    } else {
        extract_text_from_proto(data, budget)
    }
}

/// Wire-format recursive UTF-8 text extractor for Pages & Keynote `.iwa` streams.
fn extract_text_from_proto(data: &[u8], budget: &mut IwaBudget) -> Result<Vec<String>, String> {
    let guard = DepthGuard::enter(budget)?;
    extract_text_from_proto_inner(data, guard.budget)
}

fn extract_text_from_proto_inner(
    data: &[u8],
    budget: &mut IwaBudget,
) -> Result<Vec<String>, String> {
    let mut texts = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        budget.step()?;
        let Ok((tag, tlen)) = read_varint_at(data, pos) else {
            break;
        };
        pos += tlen;
        match tag & wire::TYPE_MASK {
            wire::VARINT => {
                let Ok((_, vlen)) = read_varint_at(data, pos) else {
                    break;
                };
                pos += vlen;
            }
            wire::FIXED64 => pos = pos.saturating_add(8),
            wire::LENGTH_DELIMITED => {
                let Ok((len, llen)) = read_varint_at(data, pos) else {
                    break;
                };
                pos += llen;
                let Ok(len) = usize::try_from(len) else {
                    break;
                };
                let Some(end) = pos.checked_add(len) else {
                    break;
                };
                if end > data.len() {
                    break;
                }
                let payload = &data[pos..end];
                pos = end;
                if let Ok(text) = std::str::from_utf8(payload) {
                    let trimmed = text.trim();
                    if trimmed.chars().any(char::is_alphanumeric) {
                        budget.account_text(trimmed.len())?;
                        texts.push(trimmed.to_owned());
                    }
                }
                match extract_text_from_proto(payload, budget) {
                    Ok(nested) => texts.extend(nested),
                    Err(err) if budget.truncated => return Err(err),
                    Err(_) => {}
                }
            }
            wire::FIXED32 => pos = pos.saturating_add(4),
            _ => break,
        }
    }
    Ok(texts)
}

fn dedup_text(texts: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for t in texts {
        if seen.insert(t.clone()) {
            out.push(t);
        }
    }
    out
}

/// Parses top-level protobuf wire fields from `data` under `budget`,
/// guaranteeing `budget.depth` is decremented on every exit path.
fn parse_proto_fields<'a>(
    data: &'a [u8],
    budget: &mut IwaBudget,
) -> Result<Vec<ProtoField<'a>>, String> {
    let guard = DepthGuard::enter(budget)?;
    parse_proto_fields_inner(data, guard.budget)
}

/// Inner protobuf wire-field parser invoked under [`parse_proto_fields`]'s depth guard.
fn parse_proto_fields_inner<'a>(
    data: &'a [u8],
    budget: &mut IwaBudget,
) -> Result<Vec<ProtoField<'a>>, String> {
    let mut fields = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        budget.step()?;
        let (tag, tlen) = read_varint_at(data, pos)?;
        pos = pos
            .checked_add(tlen)
            .ok_or_else(|| "protobuf tag offset overflow".to_owned())?;
        let number =
            u32::try_from(tag >> wire::FIELD_NUMBER_SHIFT).map_err(|_| "field overflow")?;
        match tag & wire::TYPE_MASK {
            wire::VARINT => {
                let (v, vlen) = read_varint_at(data, pos)?;
                pos = pos
                    .checked_add(vlen)
                    .ok_or_else(|| "varint offset overflow".to_owned())?;
                fields.push(ProtoField {
                    number,
                    value: ProtoValue::Varint(v),
                });
            }
            wire::FIXED64 => {
                pos = checked_end(pos, wire::FIXED64_LENGTH, data.len(), "fixed64")?;
            }
            wire::LENGTH_DELIMITED => {
                let (len, llen) = read_varint_at(data, pos)?;
                pos = pos
                    .checked_add(llen)
                    .ok_or_else(|| "length offset overflow".to_owned())?;
                let end = checked_end(pos, len, data.len(), "length-delimited")?;
                fields.push(ProtoField {
                    number,
                    value: ProtoValue::Bytes(&data[pos..end]),
                });
                pos = end;
            }
            wire::FIXED32 => {
                pos = checked_end(pos, wire::FIXED32_LENGTH, data.len(), "fixed32")?;
            }
            other => {
                return Err(format!("unsupported protobuf wire type {other}"));
            }
        }
    }
    Ok(fields)
}

fn read_varint_at(data: &[u8], position: usize) -> Result<(u64, usize), String> {
    let mut value = 0u64;
    let mut shift = 0u32;
    let mut cursor = position;
    loop {
        let byte = *data
            .get(cursor)
            .ok_or_else(|| "truncated protobuf varint".to_owned())?;
        cursor += 1;
        if shift == 63 && byte > 1 {
            return Err("protobuf varint exceeds 64 bits".into());
        }
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok((value, cursor - position));
        }
        shift += 7;
        if shift >= 64 {
            return Err("protobuf varint exceeds 64 bits".into());
        }
    }
}

fn checked_end(position: usize, length: u64, total: usize, desc: &str) -> Result<usize, String> {
    let len = usize::try_from(length).map_err(|_| format!("{desc} length overflow"))?;
    let end = position
        .checked_add(len)
        .ok_or_else(|| format!("{desc} offset overflow"))?;
    if end > total {
        return Err(format!("{desc} is truncated"));
    }
    Ok(end)
}

fn field_varint(fields: &[ProtoField<'_>], number: u32) -> Option<u64> {
    fields.iter().find_map(|f| match f {
        ProtoField {
            number: n,
            value: ProtoValue::Varint(v),
        } if *n == number => Some(*v),
        _ => None,
    })
}

fn field_usize(fields: &[ProtoField<'_>], number: u32) -> Option<usize> {
    field_varint(fields, number).and_then(|v| usize::try_from(v).ok())
}

fn field_bytes<'data, 'fields>(
    fields: &'fields [ProtoField<'data>],
    number: u32,
) -> impl Iterator<Item = &'data [u8]> + 'fields
where
    'data: 'fields,
{
    fields.iter().filter_map(move |f| match f {
        ProtoField {
            number: n,
            value: ProtoValue::Bytes(b),
        } if *n == number => Some(*b),
        _ => None,
    })
}

fn reference_identifier(data: &[u8]) -> Option<u64> {
    let (tag, tlen) = read_varint_at(data, 0).ok()?;
    if tag != wire::REFERENCE_TAG {
        return None;
    }
    read_varint_at(data, tlen).ok().map(|(v, _)| v)
}

/// Splits raw iWork text on paragraph/line separators while removing inline control scalars.
fn split_iwork_paragraphs(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for ch in raw.chars() {
        match ch {
            '\n' | '\r' | '\u{2028}' | '\u{2029}' | '\x0B' | '\x0C' => {
                let trimmed = current.trim();
                if !trimmed.is_empty() {
                    out.push(trimmed.to_owned());
                }
                current.clear();
            }
            '\u{FFFC}' | '\x00'..='\x08' | '\x0E'..='\x1F' => {}
            _ => current.push(ch),
        }
    }
    let trimmed = current.trim();
    if !trimmed.is_empty() {
        out.push(trimmed.to_owned());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_bid_decimal128(negative: bool, significand: u128, exponent: i32) -> [u8; 16] {
        let mut dec = significand.to_le_bytes();
        let biased = (DECIMAL128_EXPONENT_BIAS + exponent) as u16;
        dec[14] = (dec[14] & 1) | (((biased & 0x7f) as u8) << 1);
        dec[15] = ((biased >> 7) & 0x7f) as u8;
        if negative {
            dec[15] |= 0x80;
        }
        dec
    }

    #[test]
    fn snappy_via_snap_crate_and_exact_decimal128_decode() {
        let payload = b"hello hello hello hello";
        let compressed = snap::raw::Encoder::new().compress_vec(payload).unwrap();
        let mut frame = vec![0x00, 0, 0, 0];
        let len = compressed.len();
        frame[1] = (len & 0xff) as u8;
        frame[2] = ((len >> 8) & 0xff) as u8;
        frame[3] = ((len >> 16) & 0xff) as u8;
        frame.extend_from_slice(&compressed);
        let decoded = decode_iwa_stream(&frame, 4096).unwrap();
        assert_eq!(decoded, payload);

        assert_eq!(
            decode_decimal128(&encode_bid_decimal128(false, 425, -1)),
            "42.5"
        );
        assert_eq!(
            decode_decimal128(&encode_bid_decimal128(false, 1999, -2)),
            "19.99"
        );
        assert_eq!(
            decode_decimal128(&encode_bid_decimal128(true, 1999, -2)),
            "-19.99"
        );
        assert_eq!(
            decode_decimal128(&encode_bid_decimal128(false, 10000, -2)),
            "100"
        );
        assert_eq!(
            decode_decimal128(&encode_bid_decimal128(false, 5, -2)),
            "0.05"
        );
        assert_eq!(decode_decimal128(&encode_bid_decimal128(true, 0, -2)), "0");
        assert_eq!(
            decode_decimal128(&encode_bid_decimal128(false, 123, 25)),
            "1.23e27"
        );
        assert_eq!(
            decode_decimal128(&encode_bid_decimal128(false, 1230, -30)),
            "1.23e-27"
        );

        // Special IEEE 754 BID encodings: +Inf, -Inf, NaN.
        let mut pos_inf = [0u8; 16];
        pos_inf[15] = 0x78;
        assert_eq!(decode_decimal128(&pos_inf), "Inf");
        let mut neg_inf = [0u8; 16];
        neg_inf[15] = 0xF8;
        assert_eq!(decode_decimal128(&neg_inf), "-Inf");
        let mut nan = [0u8; 16];
        nan[15] = 0x7C;
        assert_eq!(decode_decimal128(&nan), "NaN");
    }

    #[test]
    fn keynote_slide_sort_key_orders_numerically() {
        let mut paths = [
            "Index/Slide-10.iwa",
            "Index/Slide-2.iwa",
            "Index/Slide-1.iwa",
            "Index/Slide.iwa",
            "Index/Slide-notes.iwa",
        ];
        paths.sort_by(|a, b| keynote_slide_sort_key(a).cmp(&keynote_slide_sort_key(b)));
        assert_eq!(
            paths,
            [
                "Index/Slide.iwa",
                "Index/Slide-1.iwa",
                "Index/Slide-2.iwa",
                "Index/Slide-10.iwa",
                "Index/Slide-notes.iwa",
            ]
        );
    }

    #[test]
    fn parse_proto_fields_restores_depth_on_early_error() {
        let mut budget = IwaBudget::new();
        // Truncated varint triggers early Err via `?` inside parse_proto_fields_inner.
        for _ in 0..(MAX_PROTO_DEPTH + 10) {
            assert!(parse_proto_fields(&[0x80], &mut budget).is_err());
            assert_eq!(budget.depth, 0);
        }
    }

    #[test]
    fn is_nested_index_zip_matches_case_insensitively() {
        assert!(is_nested_index_zip("Index.zip"));
        assert!(is_nested_index_zip("index.zip"));
        assert!(is_nested_index_zip("Bundle.pages/INDEX.ZIP"));
        assert!(!is_nested_index_zip("Index/Document.iwa"));
    }

    fn encode_varint(mut value: usize, out: &mut Vec<u8>) {
        loop {
            let mut byte = (value & 0x7f) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if value == 0 {
                break;
            }
        }
    }

    #[test]
    fn deep_nested_iwa_restores_depth_and_marks_truncated() {
        // Wrap a length-delimited field (tag 0x0A = field 1, wire type 2) MAX_PROTO_DEPTH + 4 times.
        let mut payload = b"deep leaf text".to_vec();
        for _ in 0..(MAX_PROTO_DEPTH + 4) {
            let mut wrapped = Vec::with_capacity(payload.len() + 4);
            wrapped.push(0x0A);
            encode_varint(payload.len(), &mut wrapped);
            wrapped.extend_from_slice(&payload);
            payload = wrapped;
        }

        let mut budget = IwaBudget::new();
        let res = extract_text_from_proto(&payload, &mut budget);
        assert!(res.is_err(), "exceeding MAX_PROTO_DEPTH must return Err");
        assert_eq!(budget.depth, 0, "DepthGuard must restore depth to 0 on Err");
        assert!(
            budget.truncated,
            "exceeding MAX_PROTO_DEPTH must mark budget.truncated = true"
        );
    }

    #[test]
    fn repeated_failing_iwa_expansions_exhaust_cumulative_budget() {
        use std::io::Write;
        use zip::write::SimpleFileOptions;

        // Build one failing .iwa stream: a valid Snappy chunk expanding to 10 MiB of zeros,
        // followed by a corrupt Snappy chunk so decode_iwa_stream_accounted returns Err after
        // expanding 10 MiB.
        let chunk_plain = vec![0u8; 10 << 20];
        let compressed = snap::raw::Encoder::new()
            .compress_vec(&chunk_plain)
            .expect("compress snappy chunk");
        let mut failing_iwa = Vec::new();
        let clen = compressed.len();
        failing_iwa.push(0x00);
        failing_iwa.push((clen & 0xff) as u8);
        failing_iwa.push(((clen >> 8) & 0xff) as u8);
        failing_iwa.push(((clen >> 16) & 0xff) as u8);
        failing_iwa.extend_from_slice(&compressed);
        // Append corrupt trailing Snappy chunk (claims 1 byte, payload invalid).
        failing_iwa.extend_from_slice(&[0x00, 0x02, 0x00, 0x00, 0xFF, 0xFF]);

        // Pack 10 copies into a ZIP archive (10 * 10 MiB = 100 MiB > 64 MiB MAX_IWA_TOTAL_BYTES).
        let mut zip_buf = std::io::Cursor::new(Vec::new());
        {
            let mut writer = zip::ZipWriter::new(&mut zip_buf);
            let opts =
                SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
            for idx in 0..10 {
                writer
                    .start_file(format!("Index/Fail-{idx:02}.iwa"), opts)
                    .expect("start zip entry");
                writer.write_all(&failing_iwa).expect("write failing iwa");
            }
            writer.finish().expect("finish zip");
        }

        let mut report = InspectReport::default();
        let mut archive = Archive::open_bytes(zip_buf.get_ref(), &mut report).expect("open zip");
        let (members, warnings, truncated) = collect_decompressed_iwa_members(&mut archive);

        assert!(members.is_empty(), "all failing members should be rejected");
        assert!(truncated, "failed expansions must mark truncated = true");
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("cumulative decompressed byte cap")),
            "expected 64 MiB cumulative cap warning after charging failed expansions, got: {warnings:?}"
        );
        // 7 members * 10 MiB = 70 MiB >= 64 MiB -> loop must break before processing all 10 members.
        let decode_failures = warnings
            .iter()
            .filter(|w| w.starts_with("failed to decode"))
            .count();
        assert!(
            decode_failures <= 7,
            "expected loop to stop once 64 MiB cap was reached (<=7 members), got {decode_failures}"
        );
    }

    #[test]
    fn incomplete_trailing_iwa_payload_retains_prefix_and_marks_truncated() {
        fn push_proto_varint(field_num: u32, value: u64, out: &mut Vec<u8>) {
            encode_varint((field_num << 3) as usize, out);
            encode_varint(value as usize, out);
        }
        fn push_proto_bytes(field_num: u32, data: &[u8], out: &mut Vec<u8>) {
            encode_varint(((field_num << 3) | 2) as usize, out);
            encode_varint(data.len(), out);
            out.extend_from_slice(data);
        }

        // Valid TSWP.StorageArchive (type 2001) payload with field 3 text.
        let mut msg1_payload = Vec::new();
        push_proto_bytes(
            field::TEXT_STORAGE_TEXT,
            b"Valid leading Pages paragraph",
            &mut msg1_payload,
        );

        let mut msg1_info = Vec::new();
        push_proto_varint(
            field::MESSAGE_TYPE,
            u64::from(TEXT_STORAGE_ARCHIVE_TYPE),
            &mut msg1_info,
        );
        push_proto_varint(
            field::MESSAGE_LENGTH,
            msg1_payload.len() as u64,
            &mut msg1_info,
        );

        // Second message declares 200 bytes of payload, but only 5 bytes are present.
        let mut msg2_info = Vec::new();
        push_proto_varint(
            field::MESSAGE_TYPE,
            u64::from(TEXT_STORAGE_ARCHIVE_TYPE),
            &mut msg2_info,
        );
        push_proto_varint(field::MESSAGE_LENGTH, 200, &mut msg2_info);

        let mut archive_info = Vec::new();
        push_proto_varint(field::ARCHIVE_IDENTIFIER, 1, &mut archive_info);
        push_proto_bytes(field::ARCHIVE_MESSAGE_INFO, &msg1_info, &mut archive_info);
        push_proto_bytes(field::ARCHIVE_MESSAGE_INFO, &msg2_info, &mut archive_info);

        let mut iwa_bytes = Vec::new();
        encode_varint(archive_info.len(), &mut iwa_bytes);
        iwa_bytes.extend_from_slice(&archive_info);
        iwa_bytes.extend_from_slice(&msg1_payload);
        iwa_bytes.extend_from_slice(b"trunc");

        let mut budget = IwaBudget::new();
        let texts = extract_text_from_iwa_member(&iwa_bytes, &mut budget)
            .expect("truncated trailing payload should return retained prefix");
        assert_eq!(texts, vec!["Valid leading Pages paragraph".to_owned()]);
        assert!(
            budget.truncated,
            "incomplete trailing .iwa payload must mark budget.truncated = true"
        );

        // Verify Pages extraction end-to-end retains the prefix and reports Partial status.
        use std::io::Write;
        use zip::write::SimpleFileOptions;
        let compressed = snap::raw::Encoder::new()
            .compress_vec(&iwa_bytes)
            .expect("compress snappy");
        let mut framed_iwa = Vec::new();
        framed_iwa.push(0x00);
        let clen = compressed.len();
        framed_iwa.push((clen & 0xff) as u8);
        framed_iwa.push(((clen >> 8) & 0xff) as u8);
        framed_iwa.push(((clen >> 16) & 0xff) as u8);
        framed_iwa.extend_from_slice(&compressed);

        let mut zip_buf = std::io::Cursor::new(Vec::new());
        {
            let mut writer = zip::ZipWriter::new(&mut zip_buf);
            let opts =
                SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
            writer
                .start_file("Index/Document.iwa", opts)
                .expect("start Document.iwa");
            writer.write_all(&framed_iwa).expect("write Document.iwa");
            writer.finish().expect("finish zip");
        }

        let ext = crate::extract_bytes(
            zip_buf.get_ref(),
            "doc.pages",
            &crate::ByteExtractOptions::default(),
        );
        let md = ext.render_markdown_full(true, false);
        assert!(
            md.contains("Valid leading Pages paragraph"),
            "Pages extraction must retain prefix text, got:\n{md}"
        );
        assert_eq!(
            ext.report.status,
            crate::reports::OperationStatus::Partial,
            "Pages extraction must report Partial status on incomplete trailing .iwa payload"
        );
        assert!(
            ext.report
                .diagnostics
                .iter()
                .any(|d| d.severity == DiagnosticSeverity::Warning),
            "Pages extraction must emit a truncation warning on incomplete trailing .iwa payload, got: {:?}",
            ext.report.diagnostics
        );
    }
}
