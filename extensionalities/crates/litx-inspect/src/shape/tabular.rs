//! Module: glassbox-inspect streaming CSV/TSV delimited shape profiler.
//! File: shape/tabular.rs.
//! Responsibility: Stream delimited files into bounded zero-content Table ShapeProfiles without retaining cell values.

#![allow(dead_code)] // Wired into metadata.rs in Wave 3 (1.3.1).

use crate::shape::ast::{
    CanonicalType, CapHit, ColumnShape, Reservoir64, ShapeProfile, ShapeResult, TabObjectKind,
    TabShape, shape_warning,
};
use crate::shape::io::{
    BoundedReader, STREAM_SCAN_CAP_BYTES, is_scan_cap_error, open_regular_readonly,
};
use std::fmt;
use std::io::{self, Read};
use std::path::Path;

/// Maximum number of header columns accepted for a delimited table.
pub(crate) const MAX_COLUMNS: usize = 16_384;
/// Maximum byte offset allowed for the header record of a delimited file (1 MiB).
pub(crate) const MAX_HEADER_BYTES: u64 = 1 << 20;
/// Maximum bytes allowed for a single delimited data row (2 MiB).
pub(crate) const MAX_ROW_BYTES: u64 = 2 << 20;
/// Explicit internal buffer size for `csv::Reader` (8 KiB) to bound per-record read-ahead.
const CSV_READER_BUFFER_BYTES: usize = 8 * 1024;

/// Marker error embedded inside [`std::io::Error`] when [`RecordBudgetReader`] exceeds a per-record byte cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RecordCapExceededError {
    /// Configured per-record byte ceiling that was exceeded.
    cap: u64,
}

impl fmt::Display for RecordCapExceededError {
    /// Formats the content-free per-record byte cap error message.
    ///
    /// Accepts `&self` and a formatter. Returns `fmt::Result`. Cannot fail on valid streams.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CSV/TSV record byte cap ({} bytes) exceeded", self.cap)
    }
}

impl std::error::Error for RecordCapExceededError {}

/// Sequential [`Read`] adapter enforcing a resettable per-record byte cap over an inner reader.
///
/// Initialized with [`MAX_HEADER_BYTES`] while reading the header record and reset
/// with [`MAX_ROW_BYTES`] after the header and after each completed data row so
/// multi-megabyte normal files complete cleanly while any single unbounded record
/// stops immediately at the active cap.
struct RecordBudgetReader<R> {
    inner: R,
    record_cap: u64,
    bytes_in_record: u64,
    cap_hit: bool,
}

impl<R> RecordBudgetReader<R> {
    /// Wraps `inner` with an explicit per-record byte ceiling.
    ///
    /// Accepts an inner reader and `record_cap` in bytes. Returns a fresh
    /// [`RecordBudgetReader`] initialized at zero bytes read for the current record.
    /// Performs no I/O and cannot fail.
    fn new(inner: R, record_cap: u64) -> Self {
        Self {
            inner,
            record_cap,
            bytes_in_record: 0,
            cap_hit: false,
        }
    }

    /// Resets the per-record byte counter and updates the active byte ceiling for the next record.
    ///
    /// Accepts `&mut self` and `record_cap` in bytes. Clears `bytes_in_record`
    /// and `cap_hit` after a completed record. Performs no I/O and cannot fail.
    fn reset_record(&mut self, record_cap: u64) {
        self.record_cap = record_cap;
        self.bytes_in_record = 0;
        self.cap_hit = false;
    }

    /// Returns `true` once the active record attempted to cross `record_cap`.
    ///
    /// Accepts `&self`. Performs no I/O and cannot fail.
    fn cap_hit(&self) -> bool {
        self.cap_hit
    }

    /// Returns a shared reference to the wrapped inner reader.
    ///
    /// Accepts `&self`. Performs no I/O and cannot fail.
    fn inner(&self) -> &R {
        &self.inner
    }
}

impl<R: Read> Read for RecordBudgetReader<R> {
    /// Reads up to the remaining per-record byte budget, failing with [`RecordCapExceededError`] if more bytes exist.
    ///
    /// Accepts `&mut self` and destination buffer `buf`. Returns bytes read,
    /// `Ok(0)` at true EOF (including records ending exactly at `record_cap`),
    /// or an `io::Error` wrapping [`RecordCapExceededError`] once the record
    /// exceeds `record_cap`.
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.cap_hit {
            return Err(io::Error::other(RecordCapExceededError {
                cap: self.record_cap,
            }));
        }
        let remaining = self.record_cap.saturating_sub(self.bytes_in_record);
        if remaining == 0 {
            let mut probe = [0u8; 1];
            match self.inner.read(&mut probe) {
                Ok(0) => return Ok(0),
                Ok(_) => {
                    self.cap_hit = true;
                    return Err(io::Error::other(RecordCapExceededError {
                        cap: self.record_cap,
                    }));
                }
                Err(err) => return Err(err),
            }
        }
        if buf.is_empty() {
            return Ok(0);
        }
        let allowed = (remaining.min(buf.len() as u64)) as usize;
        let read_now = self.inner.read(&mut buf[..allowed])?;
        self.bytes_in_record = self.bytes_in_record.saturating_add(read_now as u64);
        Ok(read_now)
    }
}

/// Identifies which per-row metadata cap terminated streaming data-row profiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RowCapHit {
    /// A single data row exceeded [`MAX_ROW_BYTES`].
    Bytes,
    /// A single data row exceeded [`MAX_COLUMNS`] fields.
    Columns,
}

impl RowCapHit {
    /// Returns the content-free diagnostic message for this row cap condition.
    ///
    /// Accepts `self`. Returns a static warning message string. Cannot fail.
    const fn diagnostic_message(self) -> &'static str {
        match self {
            Self::Bytes => "CSV/TSV row byte cap exceeded",
            Self::Columns => "CSV/TSV row column cap exceeded",
        }
    }
}

/// Structured profiling output returned for a CSV or TSV delimited file.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TabularShapeOutput {
    pub(crate) shape: ShapeResult,
    pub(crate) headers: Vec<String>,
    pub(crate) rows: u64,
    pub(crate) columns: usize,
}

/// Mutable per-column accumulator tracking canonical type widening and byte telemetry.
struct ColumnAcc {
    name: String,
    canonical_type: Option<CanonicalType>,
    telemetry: Reservoir64,
}

impl ColumnAcc {
    /// Creates a fresh column accumulator for the header `name`.
    ///
    /// Accepts the column header name. Returns a [`ColumnAcc`] with no observed
    /// values and an empty deterministic [`Reservoir64`]. Performs no I/O and
    /// cannot fail.
    fn new(name: String) -> Self {
        Self {
            name,
            canonical_type: None,
            telemetry: Reservoir64::new(),
        }
    }

    /// Classifies one raw cell byte slice and updates type and byte-length telemetry.
    ///
    /// Accepts `&mut self` and the raw cell bytes (never retained). ASCII
    /// whitespace is trimmed only for type probing; raw byte length is recorded
    /// into [`Reservoir64`] for non-empty cells while empty/whitespace-only
    /// cells record a null observation without poisoning non-null types.
    /// Performs no I/O and cannot fail.
    fn observe_cell(&mut self, raw: &[u8]) {
        let trimmed = trim_ascii_whitespace(raw);
        if trimmed.is_empty() {
            self.telemetry.observe_null();
            return;
        }
        let inferred = infer_scalar_type(trimmed);
        self.canonical_type = Some(match self.canonical_type {
            None => inferred,
            Some(existing) => CanonicalType::widen_scalar(existing, inferred),
        });
        self.telemetry.observe(raw.len() as u64);
    }

    /// Records one missing cell (from a ragged short row) as a null observation.
    ///
    /// Accepts `&mut self`. Increments total and null counts without altering
    /// the inferred non-null [`CanonicalType`]. Performs no I/O and cannot fail.
    fn observe_null(&mut self) {
        self.telemetry.observe_null();
    }

    /// Finalizes this accumulator into a serializable [`ColumnShape`].
    ///
    /// Accepts `self` and the total number of observed data `rows`. Returns a
    /// [`ColumnShape`] with finalized telemetry and `nullable` set when at
    /// least one data row was observed. Performs no I/O and cannot fail.
    fn finalize(self, rows: u64) -> ColumnShape {
        let telemetry = self.telemetry.finalize();
        let nullable = if rows > 0 {
            Some(telemetry.null_count > 0)
        } else {
            None
        };
        ColumnShape {
            name: self.name,
            canonical_type: self.canonical_type.unwrap_or(CanonicalType::Null),
            physical_type: None,
            logical_type: None,
            nullable,
            telemetry: Some(telemetry),
        }
    }
}

/// Trims leading and trailing ASCII whitespace bytes from `bytes`.
///
/// Accepts a byte slice. Returns a subslice without leading or trailing ASCII
/// whitespace (`space`, `\t`, `\r`, `\n`, `\x0c`). Performs no allocation or
/// I/O and cannot fail.
fn trim_ascii_whitespace(bytes: &[u8]) -> &[u8] {
    let start = bytes
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .unwrap_or(bytes.len());
    let end = bytes[start..]
        .iter()
        .rposition(|b| !b.is_ascii_whitespace())
        .map_or(start, |idx| start + idx + 1);
    &bytes[start..end]
}

/// Infers the [`CanonicalType`] of a non-empty, trimmed delimited cell byte slice.
///
/// Accepts a non-empty byte slice with ASCII whitespace already trimmed.
/// Classification order:
/// 1. `"true"` or `"false"` (ASCII case-insensitive) -> [`CanonicalType::Boolean`]
/// 2. Strict base-10 signed integer (`i64`) -> [`CanonicalType::Integer`]
/// 3. Finite IEEE-754 float (`f64::is_finite`) -> [`CanonicalType::Float`]
/// 4. Everything else (including `NaN`/`inf` and non-UTF-8 bytes) -> [`CanonicalType::String`]
///
/// Performs no heap allocation or I/O and cannot fail.
fn infer_scalar_type(trimmed: &[u8]) -> CanonicalType {
    if trimmed.eq_ignore_ascii_case(b"true") || trimmed.eq_ignore_ascii_case(b"false") {
        return CanonicalType::Boolean;
    }
    if let Ok(text) = std::str::from_utf8(trimmed) {
        if text.parse::<i64>().is_ok() {
            return CanonicalType::Integer;
        }
        if text.parse::<f64>().is_ok_and(f64::is_finite) {
            return CanonicalType::Float;
        }
    }
    CanonicalType::String
}

/// Returns `true` when `error` originated from [`BoundedReader`] exceeding its byte scan cap.
///
/// Accepts a reference to a [`csv::Error`]. Returns `true` iff the error wraps
/// an I/O [`crate::shape::io::ScanCapExceededError`]. Performs no I/O and cannot fail.
fn is_csv_scan_cap_error(error: &csv::Error) -> bool {
    matches!(error.kind(), csv::ErrorKind::Io(io_err) if is_scan_cap_error(io_err))
}

/// Returns `true` when `error` originated from [`RecordBudgetReader`] exceeding its per-record byte cap.
///
/// Accepts a reference to a [`csv::Error`]. Returns `true` iff the error wraps
/// an I/O [`RecordCapExceededError`]. Performs no I/O and cannot fail.
fn is_csv_record_cap_error(error: &csv::Error) -> bool {
    matches!(
        error.kind(),
        csv::ErrorKind::Io(io_err)
            if io_err
                .get_ref()
                .is_some_and(|inner| inner.is::<RecordCapExceededError>())
    )
}

/// Builds the finalized [`TabularShapeOutput`] from accumulated column states and cap flags.
///
/// Accepts header names, column accumulators, observed data row count, whether
/// the streaming scan byte cap was reached, and an optional per-row metadata cap
/// reason. Returns a complete or partial [`TabularShapeOutput`] with
/// deterministic `ShapeProfile::Table`. Performs no I/O and cannot fail.
fn build_tabular_output(
    headers: Vec<String>,
    column_accs: Vec<ColumnAcc>,
    rows: u64,
    scan_cap_hit: bool,
    row_cap_hit: Option<RowCapHit>,
) -> TabularShapeOutput {
    let columns: Vec<ColumnShape> = column_accs
        .into_iter()
        .map(|acc| acc.finalize(rows))
        .collect();
    let column_count = columns.len();
    let metadata_cap_hit = row_cap_hit.is_some();
    let truncated = scan_cap_hit || metadata_cap_hit;
    let mut diagnostics = Vec::new();
    if scan_cap_hit {
        diagnostics.push(shape_warning(
            CapHit::ScanBytes.diagnostic_code(),
            CapHit::ScanBytes.diagnostic_message(),
        ));
    }
    if let Some(reason) = row_cap_hit {
        diagnostics.push(shape_warning(
            "metadata_cap_exceeded",
            reason.diagnostic_message(),
        ));
    }
    let profile = ShapeProfile::Table {
        table: TabShape {
            name: None,
            object_kind: Some(TabObjectKind::File),
            visibility: None,
            rows: Some(rows),
            row_groups: None,
            column_count,
            columns,
            root: None,
            truncated,
        },
        truncated,
    };
    let shape = ShapeResult {
        profile,
        truncated,
        scan_cap_hit,
        metadata_cap_hit,
        diagnostics,
    };
    TabularShapeOutput {
        shape,
        headers,
        rows,
        columns: column_count,
    }
}

/// Profiles a delimited (CSV/TSV) regular file at `path` under the 256 MiB streaming scan cap.
///
/// Accepts the input file `path` and single-byte `delimiter` (e.g. `b','` or
/// `b'\t'`). Opens the file read-only without following symlinks via
/// [`open_regular_readonly`] and streams records through
/// [`profile_delimited_reader`]. Returns [`TabularShapeOutput`] or an error on
/// non-regular files, I/O errors, oversized headers (`> 16_384` columns or
/// `> 1 MiB`), or malformed CSV structure. Never retains cell values.
pub(crate) fn profile_delimited(
    path: &Path,
    delimiter: u8,
) -> Result<TabularShapeOutput, Box<dyn std::error::Error>> {
    let (file, _) = open_regular_readonly(path)?;
    profile_delimited_reader(file, delimiter, STREAM_SCAN_CAP_BYTES)
}

/// Streams a delimited (CSV/TSV) reader into a bounded, zero-content [`TabularShapeOutput`].
///
/// Accepts any [`Read`] stream, single-byte `delimiter`, and maximum byte
/// `scan_cap`. Enforces streaming per-record byte budgets via
/// [`RecordBudgetReader`] (`<= 1 MiB` for the header record, `<= 2 MiB` per
/// data row) plus `<= 16_384` columns on headers and data rows, streams rows
/// through a reusable [`csv::ByteRecord`] without retaining cell values,
/// widens per-column [`CanonicalType`], and records raw byte-length
/// [`Reservoir64`] telemetry. Oversized headers return a header-cap error;
/// oversized data rows stop cleanly with `truncated = true`,
/// `metadata_cap_hit = true`, and a `metadata_cap_exceeded` warning; reaching
/// `scan_cap` stops cleanly with `truncated = true`, `scan_cap_hit = true`,
/// and a `shape_scan_cap_exceeded` warning.
pub(crate) fn profile_delimited_reader<R: Read>(
    reader: R,
    delimiter: u8,
    scan_cap: u64,
) -> Result<TabularShapeOutput, Box<dyn std::error::Error>> {
    let bounded = BoundedReader::new(reader, scan_cap);
    let record_bounded = RecordBudgetReader::new(bounded, MAX_HEADER_BYTES);
    let mut csv_reader = csv::ReaderBuilder::new()
        .delimiter(delimiter)
        .flexible(true)
        .buffer_capacity(CSV_READER_BUFFER_BYTES)
        .from_reader(record_bounded);

    let header_record = match csv_reader.byte_headers() {
        Ok(record) => record.clone(),
        Err(err) => {
            if is_csv_record_cap_error(&err) || csv_reader.get_ref().cap_hit() {
                return Err("CSV header byte/column cap exceeded".into());
            }
            if is_csv_scan_cap_error(&err) || csv_reader.get_ref().inner().cap_hit() {
                if scan_cap > MAX_HEADER_BYTES {
                    return Err("CSV header byte/column cap exceeded".into());
                }
                return Ok(build_tabular_output(Vec::new(), Vec::new(), 0, true, None));
            }
            return Err(Box::new(err));
        }
    };

    if header_record.len() > MAX_COLUMNS || csv_reader.position().byte() > MAX_HEADER_BYTES {
        return Err("CSV header byte/column cap exceeded".into());
    }

    if header_record.is_empty() && csv_reader.position().byte() == 0 {
        return Ok(build_tabular_output(Vec::new(), Vec::new(), 0, false, None));
    }

    let mut headers = Vec::with_capacity(header_record.len());
    let mut column_accs = Vec::with_capacity(header_record.len());
    for field in &header_record {
        let name = String::from_utf8_lossy(field).into_owned();
        headers.push(name.clone());
        column_accs.push(ColumnAcc::new(name));
    }

    csv_reader.get_mut().reset_record(MAX_ROW_BYTES);

    let mut record = csv::ByteRecord::new();
    let mut rows = 0u64;
    let mut scan_cap_hit = false;
    let mut row_cap_hit = None;

    loop {
        let row_start_byte = csv_reader.position().byte();
        match csv_reader.read_byte_record(&mut record) {
            Ok(true) => {
                let row_bytes = csv_reader.position().byte().saturating_sub(row_start_byte);
                if row_bytes > MAX_ROW_BYTES {
                    row_cap_hit = Some(RowCapHit::Bytes);
                    break;
                }
                if record.len() > MAX_COLUMNS {
                    row_cap_hit = Some(RowCapHit::Columns);
                    break;
                }
                rows = rows.checked_add(1).ok_or("CSV row count overflow")?;
                for (col_idx, acc) in column_accs.iter_mut().enumerate() {
                    match record.get(col_idx) {
                        Some(cell_bytes) => acc.observe_cell(cell_bytes),
                        None => acc.observe_null(),
                    }
                }
                csv_reader.get_mut().reset_record(MAX_ROW_BYTES);
            }
            Ok(false) => break,
            Err(err) => {
                if is_csv_record_cap_error(&err) || csv_reader.get_ref().cap_hit() {
                    row_cap_hit = Some(RowCapHit::Bytes);
                    break;
                }
                if is_csv_scan_cap_error(&err) || csv_reader.get_ref().inner().cap_hit() {
                    scan_cap_hit = true;
                    break;
                }
                return Err(Box::new(err));
            }
        }
    }

    Ok(build_tabular_output(
        headers,
        column_accs,
        rows,
        scan_cap_hit,
        row_cap_hit,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::ast::MagnitudeBand;
    use std::io::Cursor;

    /// Verifies CSV profiling captures headers, exact row counts, canonical types,
    /// integer+float widening, null non-poisoning, mixed types, byte telemetry,
    /// and leaks zero cell payload strings.
    #[test]
    fn csv_profiles_types_widening_telemetry_and_zero_leak() {
        let secret_payload = "TOP_SECRET_CUSTOMER_PAYLOAD_999999";
        let dump_payload = "X".repeat(600);
        let csv_data = format!(
            "id,amount,active,label,empty_col,mixed_col,notes\n\
             1,10,true,{secret_payload},,42,short\n\
             2,12.5,FALSE,alpha,,hello,{dump_payload}\n\
             30,-7,True,,,100,\n"
        );

        let out = profile_delimited_reader(
            Cursor::new(csv_data.as_bytes()),
            b',',
            STREAM_SCAN_CAP_BYTES,
        )
        .unwrap();

        assert_eq!(
            out.headers,
            vec![
                "id",
                "amount",
                "active",
                "label",
                "empty_col",
                "mixed_col",
                "notes"
            ]
        );
        assert_eq!(out.rows, 3);
        assert_eq!(out.columns, 7);
        assert!(!out.shape.truncated);
        assert!(!out.shape.scan_cap_hit);
        assert!(!out.shape.metadata_cap_hit);
        assert!(out.shape.diagnostics.is_empty());

        let ShapeProfile::Table { table, truncated } = &out.shape.profile else {
            panic!("expected ShapeProfile::Table");
        };
        assert!(!truncated);
        assert_eq!(table.object_kind, Some(TabObjectKind::File));
        assert_eq!(table.name, None);
        assert_eq!(table.visibility, None);
        assert_eq!(table.rows, Some(3));
        assert_eq!(table.column_count, 7);

        let cols = &table.columns;
        // id: integer, 3 non-null rows, bytes 1, 1, 2 -> min 1, max 2, median 1
        assert_eq!(cols[0].canonical_type, CanonicalType::Integer);
        assert_eq!(cols[0].nullable, Some(false));
        let id_tel = cols[0].telemetry.as_ref().unwrap();
        assert_eq!(id_tel.count, 3);
        assert_eq!(id_tel.null_count, 0);
        assert_eq!(id_tel.min_bytes, 1);
        assert_eq!(id_tel.max_bytes, 2);
        assert_eq!(id_tel.median_bytes, 1);
        assert_eq!(id_tel.magnitude, MagnitudeBand::Short);

        // amount: 10 (int) + 12.5 (float) + -7 (int) -> widened to Float
        assert_eq!(cols[1].canonical_type, CanonicalType::Float);
        assert_eq!(cols[1].nullable, Some(false));

        // active: true, FALSE, True -> Boolean
        assert_eq!(cols[2].canonical_type, CanonicalType::Boolean);
        assert_eq!(cols[2].nullable, Some(false));

        // label: string + string + empty -> String with null_count = 1 (null never poisons)
        assert_eq!(cols[3].canonical_type, CanonicalType::String);
        assert_eq!(cols[3].nullable, Some(true));
        let label_tel = cols[3].telemetry.as_ref().unwrap();
        assert_eq!(label_tel.count, 3);
        assert_eq!(label_tel.null_count, 1);
        assert_eq!(label_tel.min_bytes, 5);
        assert_eq!(label_tel.max_bytes, secret_payload.len() as u64);
        assert_eq!(label_tel.magnitude, MagnitudeBand::Medium);

        // empty_col: all empty -> Null
        assert_eq!(cols[4].canonical_type, CanonicalType::Null);
        assert_eq!(cols[4].nullable, Some(true));
        let empty_tel = cols[4].telemetry.as_ref().unwrap();
        assert_eq!(empty_tel.count, 3);
        assert_eq!(empty_tel.null_count, 3);

        // mixed_col: 42 (int) + hello (string) + 100 (int) -> Mixed
        assert_eq!(cols[5].canonical_type, CanonicalType::Mixed);

        // notes: 5 bytes + 600 bytes + empty -> String with TextDump magnitude
        assert_eq!(cols[6].canonical_type, CanonicalType::String);
        let notes_tel = cols[6].telemetry.as_ref().unwrap();
        assert_eq!(notes_tel.max_bytes, 600);
        assert_eq!(notes_tel.magnitude, MagnitudeBand::TextDump);

        // Zero cell-value leakage anywhere in serialized JSON.
        let serialized = serde_json::to_string(&out.shape.profile).unwrap();
        assert!(!serialized.contains(secret_payload));
        assert!(!serialized.contains("alpha"));
        assert!(!serialized.contains("hello"));
        assert!(!serialized.contains(&dump_payload));
    }

    /// Verifies TSV tab-delimited profiling, ragged short rows, NaN/inf staying String,
    /// and deterministic byte-identical JSON across runs.
    #[test]
    fn tsv_profiles_tab_delimiter_ragged_rows_and_determinism() {
        let tsv_data = "k\tval\tflag\n\
                        1\tNaN\ttrue\n\
                        2\tinf\n\
                        3\t-inf\tfalse\n";

        let out1 = profile_delimited_reader(
            Cursor::new(tsv_data.as_bytes()),
            b'\t',
            STREAM_SCAN_CAP_BYTES,
        )
        .unwrap();
        let out2 = profile_delimited_reader(
            Cursor::new(tsv_data.as_bytes()),
            b'\t',
            STREAM_SCAN_CAP_BYTES,
        )
        .unwrap();

        assert_eq!(
            serde_json::to_string(&out1.shape.profile).unwrap(),
            serde_json::to_string(&out2.shape.profile).unwrap()
        );
        assert_eq!(out1.headers, vec!["k", "val", "flag"]);
        assert_eq!(out1.rows, 3);
        assert_eq!(out1.columns, 3);

        let ShapeProfile::Table { table, .. } = &out1.shape.profile else {
            panic!("expected Table");
        };
        assert_eq!(table.columns[0].canonical_type, CanonicalType::Integer);
        // Non-finite floats NaN / inf / -inf must stay String.
        assert_eq!(table.columns[1].canonical_type, CanonicalType::String);
        // Ragged row 2 omitted col 3 -> Boolean with null_count = 1.
        assert_eq!(table.columns[2].canonical_type, CanonicalType::Boolean);
        assert_eq!(table.columns[2].nullable, Some(true));
        assert_eq!(table.columns[2].telemetry.as_ref().unwrap().null_count, 1);
    }

    /// Verifies reduced scan cap stops cleanly with partial row count, `truncated = true`,
    /// `scan_cap_hit = true`, and a `shape_scan_cap_exceeded` diagnostic.
    #[test]
    fn reduced_scan_cap_stops_cleanly_with_partial_rows() {
        let mut data = String::from("id,name,score\n");
        for i in 0..500 {
            data.push_str(&format!("{i},SECRET_ROW_{i:04},99.5\n"));
        }

        let out = profile_delimited_reader(Cursor::new(data.as_bytes()), b',', 128).unwrap();

        assert_eq!(out.headers, vec!["id", "name", "score"]);
        assert!(out.rows > 0 && out.rows < 500, "rows={}", out.rows);
        assert!(out.shape.truncated);
        assert!(out.shape.scan_cap_hit);
        assert!(!out.shape.metadata_cap_hit);
        assert_eq!(out.shape.diagnostics.len(), 1);
        assert_eq!(out.shape.diagnostics[0].code, "shape_scan_cap_exceeded");

        let serialized = serde_json::to_string(&out.shape.profile).unwrap();
        assert!(!serialized.contains("SECRET_ROW_"));
    }

    /// Verifies empty and header-only CSV inputs produce clean non-truncated outputs
    /// and oversized headers are rejected.
    #[test]
    fn empty_header_only_and_oversized_header_boundaries() {
        let empty =
            profile_delimited_reader(Cursor::new(b""), b',', STREAM_SCAN_CAP_BYTES).unwrap();
        assert!(empty.headers.is_empty());
        assert_eq!(empty.rows, 0);
        assert_eq!(empty.columns, 0);
        assert!(!empty.shape.truncated);

        let header_only =
            profile_delimited_reader(Cursor::new(b"a,b\n"), b',', STREAM_SCAN_CAP_BYTES).unwrap();
        assert_eq!(header_only.headers, vec!["a", "b"]);
        assert_eq!(header_only.rows, 0);
        assert_eq!(header_only.columns, 2);
        let ShapeProfile::Table { table, .. } = &header_only.shape.profile else {
            panic!("expected Table");
        };
        assert_eq!(table.columns[0].canonical_type, CanonicalType::Null);
        assert_eq!(table.columns[0].nullable, None);

        // Header exceeding MAX_COLUMNS (16_384) is rejected.
        let too_many_cols = vec!["c"; MAX_COLUMNS + 1].join(",") + "\n";
        let err = profile_delimited_reader(
            Cursor::new(too_many_cols.as_bytes()),
            b',',
            STREAM_SCAN_CAP_BYTES,
        )
        .unwrap_err();
        assert!(err.to_string().contains("cap exceeded"), "{err}");
    }

    /// Verifies `profile_delimited` opens a regular file on disk and profiles it end-to-end.
    #[test]
    fn profile_delimited_reads_regular_file() {
        let dir = crate::shape::io::canonical_temp_dir().join(format!(
            "glassbox_tabular_shape_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sample.csv");
        std::fs::write(&path, "a,b\n1,2.5\n3,4\n").unwrap();

        let out = profile_delimited(&path, b',').unwrap();
        assert_eq!(out.headers, vec!["a", "b"]);
        assert_eq!(out.rows, 2);
        assert_eq!(out.columns, 2);

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    /// Test reader wrapper counting total bytes pulled from an inner stream.
    struct CountingReader<R> {
        inner: R,
        bytes_read: std::rc::Rc<std::cell::Cell<u64>>,
    }

    impl<R> CountingReader<R> {
        /// Wraps `inner` and returns the counting reader paired with its shared byte counter.
        ///
        /// Accepts an inner reader. Returns `(CountingReader, Rc<Cell<u64>>)`. Cannot fail.
        fn new(inner: R) -> (Self, std::rc::Rc<std::cell::Cell<u64>>) {
            let counter = std::rc::Rc::new(std::cell::Cell::new(0));
            (
                Self {
                    inner,
                    bytes_read: std::rc::Rc::clone(&counter),
                },
                counter,
            )
        }
    }

    impl<R: Read> Read for CountingReader<R> {
        /// Delegates to `inner.read` and increments the shared byte counter by bytes delivered.
        ///
        /// Accepts `&mut self` and destination buffer `buf`. Returns the underlying `io::Result<usize>`.
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let n = self.inner.read(buf)?;
            self.bytes_read
                .set(self.bytes_read.get().saturating_add(n as u64));
            Ok(n)
        }
    }

    /// Verifies a 2 MiB headerless comma-only stream fails cleanly at the 1 MiB header byte cap
    /// without buffering the full 2 MiB payload.
    #[test]
    fn headerless_2mib_comma_stream_stops_at_header_byte_cap() {
        let payload = vec![b','; 2 << 20];
        let (reader, bytes_read) = CountingReader::new(Cursor::new(payload));

        let err = profile_delimited_reader(reader, b',', STREAM_SCAN_CAP_BYTES).unwrap_err();
        assert!(err.to_string().contains("cap exceeded"), "{err}");
        assert!(
            bytes_read.get() <= MAX_HEADER_BYTES + 16 * 1024,
            "expected read to stop near MAX_HEADER_BYTES, read {} bytes",
            bytes_read.get()
        );
    }

    /// Verifies a valid header followed by a 4 MiB comma-only data row stops cleanly as a
    /// partial result with `metadata_cap_hit = true` without buffering the full 4 MiB row.
    #[test]
    fn oversized_4mib_comma_data_row_stops_cleanly_partial() {
        let mut payload = Vec::with_capacity(2 + (4 << 20));
        payload.extend_from_slice(b"a\n");
        payload.resize(payload.len() + (4 << 20), b',');
        let (reader, bytes_read) = CountingReader::new(Cursor::new(payload));

        let out = profile_delimited_reader(reader, b',', STREAM_SCAN_CAP_BYTES).unwrap();

        assert_eq!(out.headers, vec!["a"]);
        assert_eq!(out.columns, 1);
        assert_eq!(out.rows, 0);
        assert!(out.shape.truncated);
        assert!(!out.shape.scan_cap_hit);
        assert!(out.shape.metadata_cap_hit);
        assert_eq!(out.shape.diagnostics.len(), 1);
        assert_eq!(out.shape.diagnostics[0].code, "metadata_cap_exceeded");
        assert_eq!(
            out.shape.diagnostics[0].message,
            "CSV/TSV row byte cap exceeded"
        );
        let ShapeProfile::Table { table, truncated } = &out.shape.profile else {
            panic!("expected Table");
        };
        assert!(*truncated);
        assert!(table.truncated);
        assert!(
            bytes_read.get() <= MAX_ROW_BYTES + 16 * 1024,
            "expected read to stop near MAX_ROW_BYTES, read {} bytes",
            bytes_read.get()
        );
    }

    /// Verifies a multi-megabyte multi-row CSV (> 3 MiB across normal short rows) completes
    /// without tripping the 2 MiB per-row cap or truncating.
    #[test]
    fn multi_row_csv_exceeding_single_row_cap_completes() {
        let row_line = "12345,678.9,SHORT_SECRET_CELL_0001\n";
        let expected_rows: u64 = 100_000;
        let mut payload = String::with_capacity(16 + (expected_rows as usize) * row_line.len());
        payload.push_str("id,amount,tag\n");
        for _ in 0..expected_rows {
            payload.push_str(row_line);
        }
        assert!(
            payload.len() as u64 > (3 << 20),
            "test fixture must exceed 3 MiB, got {} bytes",
            payload.len()
        );

        let out =
            profile_delimited_reader(Cursor::new(payload.as_bytes()), b',', STREAM_SCAN_CAP_BYTES)
                .unwrap();

        assert_eq!(out.headers, vec!["id", "amount", "tag"]);
        assert_eq!(out.columns, 3);
        assert_eq!(out.rows, expected_rows);
        assert!(!out.shape.truncated);
        assert!(!out.shape.scan_cap_hit);
        assert!(!out.shape.metadata_cap_hit);
        assert!(out.shape.diagnostics.is_empty());

        let serialized = serde_json::to_string(&out.shape.profile).unwrap();
        assert!(!serialized.contains("SHORT_SECRET_CELL_0001"));
    }

    /// Verifies valid prefix rows survive before an oversized unclosed-quote or wide-column row
    /// stops profiling cleanly with `metadata_cap_exceeded`.
    #[test]
    fn oversized_row_preserves_valid_prefix_and_enforces_column_cap() {
        let mut unclosed_quote = Vec::with_capacity(32 + (3 << 20));
        unclosed_quote.extend_from_slice(b"id,note\n42,SECRET_VALID_PREFIX\n99,\"");
        unclosed_quote.resize(unclosed_quote.len() + (3 << 20), b'X');
        let (reader, bytes_read) = CountingReader::new(Cursor::new(unclosed_quote));

        let out = profile_delimited_reader(reader, b',', STREAM_SCAN_CAP_BYTES).unwrap();
        assert_eq!(out.rows, 1);
        assert!(out.shape.truncated);
        assert!(out.shape.metadata_cap_hit);
        assert_eq!(out.shape.diagnostics[0].code, "metadata_cap_exceeded");
        assert_eq!(
            out.shape.diagnostics[0].message,
            "CSV/TSV row byte cap exceeded"
        );
        assert!(bytes_read.get() <= MAX_ROW_BYTES + 16 * 1024);
        let serialized = serde_json::to_string(&out.shape.profile).unwrap();
        assert!(!serialized.contains("SECRET_VALID_PREFIX"));

        // Data row exceeding MAX_COLUMNS within < 2 MiB stops cleanly without counting the bad row.
        let mut wide_row = String::from("a\n1\n");
        wide_row.push_str(&",".repeat(MAX_COLUMNS));
        wide_row.push('\n');
        let wide_out = profile_delimited_reader(
            Cursor::new(wide_row.as_bytes()),
            b',',
            STREAM_SCAN_CAP_BYTES,
        )
        .unwrap();
        assert_eq!(wide_out.rows, 1);
        assert!(wide_out.shape.truncated);
        assert!(wide_out.shape.metadata_cap_hit);
        assert_eq!(wide_out.shape.diagnostics[0].code, "metadata_cap_exceeded");
        assert_eq!(
            wide_out.shape.diagnostics[0].message,
            "CSV/TSV row column cap exceeded"
        );
    }
}
