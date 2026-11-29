//! Module: glassbox-inspect pure-Rust read-only SQLite schema catalog profiler.
//! File: shape/sqlite.rs.
//! Responsibility: Inspect SQLite3 page-1 sqlite_schema B-trees read-only into zero-content MultiTable ShapeProfiles.

#![allow(dead_code)] // Wired into metadata.rs in Wave 3 (1.3.1).

use crate::shape::ast::{
    AstBudget, CanonicalType, CapHit, ColumnShape, ShapeProfile, ShapeResult, TabObjectKind,
    TabShape,
};
use crate::shape::io::{
    SQLITE_MAX_PAGES, SQLITE_MAX_READ_BYTES, SeekBudget, ShapeIoError, open_regular_readonly,
};
use std::collections::HashSet;
use std::io::{Read, Seek};
use std::path::Path;

/// SQLite3 database file header magic bytes (`"SQLite format 3\0"`).
const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";
/// Fixed byte length of the SQLite3 database file header on page 1.
const SQLITE_HEADER_BYTES: usize = 100;
/// Minimum valid SQLite3 usable page size in bytes (SQLite file format §1.3.2).
const SQLITE_MIN_USABLE_PAGE_BYTES: usize = 480;
/// Maximum number of seek operations permitted while reading `sqlite_schema`.
const SQLITE_MAX_SEEKS: usize = 512;
/// Maximum byte length accepted for a single `sqlite_schema` record payload (4 MiB).
const SQLITE_MAX_RECORD_PAYLOAD_BYTES: usize = 4 << 20;
/// Maximum number of tables/views retained in a single SQLite catalog profile.
const SQLITE_MAX_TABLES: usize = 4_096;
/// Maximum number of columns parsed per `CREATE TABLE` DDL statement.
const SQLITE_MAX_COLUMNS_PER_TABLE: usize = 16_384;
/// SQLite table B-tree interior page type flag.
const PAGE_TYPE_TABLE_INTERIOR: u8 = 0x05;
/// SQLite table B-tree leaf page type flag.
const PAGE_TYPE_TABLE_LEAF: u8 = 0x0d;

/// Structured output returned by the pure-Rust read-only SQLite catalog profiler.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SqliteShapeOutput {
    pub(crate) shape: ShapeResult,
    pub(crate) table_count: u64,
    pub(crate) table_names: Vec<String>,
}

/// Checks whether the regular file at `path` begins with the 16-byte SQLite3 magic header.
///
/// Accepts a filesystem path. Opens the file strictly read-only without following
/// symlinks via [`open_regular_readonly`], reads only the first 16 bytes, and
/// returns `true` iff they equal `b"SQLite format 3\0"`. Returns `false` on any
/// I/O error, non-regular file, or short file without panicking.
pub(crate) fn is_sqlite_header(path: &Path) -> bool {
    let Ok((mut file, file_len)) = open_regular_readonly(path) else {
        return false;
    };
    if file_len < SQLITE_MAGIC.len() as u64 {
        return false;
    }
    let mut magic = [0u8; 16];
    if file.read_exact(&mut magic).is_err() {
        return false;
    }
    &magic == SQLITE_MAGIC
}

/// Profiles a SQLite3 database file strictly read-only by walking its page-1 `sqlite_schema` B-tree.
///
/// Accepts a filesystem path. Opens the file via [`open_regular_readonly`]
/// (`O_RDONLY`, no symlinks) and delegates to [`profile_sqlite_seeker`]. Never
/// scans table data pages and never creates `-wal`, `-shm`, or `-journal` files.
/// Returns [`SqliteShapeOutput`] or an error on invalid header, cycle, or I/O failure.
pub(crate) fn profile_sqlite(path: &Path) -> Result<SqliteShapeOutput, Box<dyn std::error::Error>> {
    let (file, file_len) = open_regular_readonly(path)?;
    profile_sqlite_seeker(file, file_len)
}

/// Profiles a SQLite3 database from any `Read + Seek` source within strict page, byte, and seek budgets.
///
/// Accepts a seekable reader and its declared `file_len`. Validates the 100-byte
/// SQLite3 header, traverses the page-1 `sqlite_schema` table B-tree (`0x05`
/// interior and `0x0d` leaf pages plus overflow chains) with cycle detection and
/// a `SQLITE_MAX_PAGES` (`256`) cap, filters out internal `sqlite_*` entries,
/// and parses `CREATE TABLE` DDL column declarations into [`ShapeProfile::MultiTable`].
/// Always sets `rows: None`.
pub(crate) fn profile_sqlite_seeker<R: Read + Seek>(
    reader: R,
    file_len: u64,
) -> Result<SqliteShapeOutput, Box<dyn std::error::Error>> {
    if file_len < SQLITE_HEADER_BYTES as u64 {
        return Err(format!(
            "SQLite file is too short ({file_len} bytes; minimum header is {SQLITE_HEADER_BYTES})"
        )
        .into());
    }

    let mut budget = SeekBudget::new(reader, file_len, SQLITE_MAX_READ_BYTES, SQLITE_MAX_SEEKS);
    let mut header_bytes = [0u8; SQLITE_HEADER_BYTES];
    budget.read_into_at(0, &mut header_bytes)?;
    let header = parse_sqlite_header(&header_bytes)?;

    let mut visited: HashSet<u32> = HashSet::new();
    let mut page_stack: Vec<u32> = vec![1];
    let mut tables: Vec<TabShape> = Vec::new();
    let mut ast_budget = AstBudget::new();

    while let Some(page_num) = page_stack.pop() {
        if page_num == 0 {
            return Err("invalid SQLite page number 0".into());
        }
        if !visited.insert(page_num) {
            return Err(format!("cycle detected in SQLite B-tree at page {page_num}").into());
        }
        if visited.len() > SQLITE_MAX_PAGES {
            ast_budget.record_cap(CapHit::UniqueNodes);
            break;
        }

        let page_bytes = match read_sqlite_page(&mut budget, page_num, header.page_size) {
            Ok(bytes) => bytes,
            Err(PageReadError::BudgetHit) if page_num > 1 => {
                ast_budget.record_cap(CapHit::ScanBytes);
                break;
            }
            Err(PageReadError::BudgetHit) => {
                return Err("SQLite read budget exceeded while reading root page 1".into());
            }
            Err(PageReadError::Fatal(msg)) => return Err(msg.into()),
        };

        let header_offset = if page_num == 1 {
            SQLITE_HEADER_BYTES
        } else {
            0
        };
        if header_offset + 8 > header.usable_size {
            return Err("SQLite B-tree page header exceeds usable page size".into());
        }

        let page_type = page_bytes[header_offset];
        let cell_count =
            u16::from_be_bytes([page_bytes[header_offset + 3], page_bytes[header_offset + 4]])
                as usize;

        match page_type {
            PAGE_TYPE_TABLE_INTERIOR => {
                let children = parse_interior_page_children(
                    &page_bytes[..header.usable_size],
                    header_offset,
                    cell_count,
                )?;
                for child in children.into_iter().rev() {
                    page_stack.push(child);
                }
            }
            PAGE_TYPE_TABLE_LEAF => {
                let stop = process_leaf_page(
                    &page_bytes[..header.usable_size],
                    header_offset,
                    cell_count,
                    &header,
                    &mut budget,
                    &mut visited,
                    &mut tables,
                    &mut ast_budget,
                )?;
                if stop {
                    break;
                }
            }
            other => {
                return Err(format!(
                    "unexpected SQLite B-tree page type 0x{other:02x} on page {page_num}"
                )
                .into());
            }
        }
    }

    let truncated = ast_budget.truncated();
    let table_count = tables.len() as u64;
    let table_names = tables.iter().filter_map(|t| t.name.clone()).collect();
    let profile = ShapeProfile::MultiTable { tables, truncated };

    Ok(SqliteShapeOutput {
        shape: ShapeResult::from_budget(profile, &ast_budget),
        table_count,
        table_names,
    })
}

/// Supported SQLite3 database text encodings recorded in header bytes `56..60`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TextEncoding {
    Utf8,
    Utf16Le,
    Utf16Be,
}

/// Validated metadata parsed from the 100-byte SQLite3 database header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SqliteHeader {
    page_size: usize,
    usable_size: usize,
    encoding: TextEncoding,
}

/// Parses and validates the 100-byte SQLite3 database header.
///
/// Accepts the first 100 bytes of a file. Verifies the `SQLite format 3\0` magic,
/// decodes the page size (`1` -> `65536`, else power of two in `512..=32768`),
/// computes `usable_size = page_size - reserved >= 480`, and reads the text
/// encoding. Returns [`SqliteHeader`] or a descriptive error.
fn parse_sqlite_header(
    header: &[u8; SQLITE_HEADER_BYTES],
) -> Result<SqliteHeader, Box<dyn std::error::Error>> {
    if &header[..16] != SQLITE_MAGIC {
        return Err("invalid SQLite3 header magic".into());
    }

    let raw_page_size = u16::from_be_bytes([header[16], header[17]]);
    let page_size = if raw_page_size == 1 {
        65_536usize
    } else if (512..=32_768).contains(&raw_page_size) && raw_page_size.is_power_of_two() {
        raw_page_size as usize
    } else {
        return Err(format!("invalid SQLite3 page size ({raw_page_size})").into());
    };

    let reserved = header[20] as usize;
    let usable_size = page_size
        .checked_sub(reserved)
        .ok_or("SQLite3 reserved bytes exceed page size")?;
    if usable_size < SQLITE_MIN_USABLE_PAGE_BYTES {
        return Err(format!(
            "invalid SQLite3 usable page size ({usable_size}; minimum is {SQLITE_MIN_USABLE_PAGE_BYTES})"
        )
        .into());
    }

    let enc_code = u32::from_be_bytes([header[56], header[57], header[58], header[59]]);
    let encoding = match enc_code {
        0 | 1 => TextEncoding::Utf8,
        2 => TextEncoding::Utf16Le,
        3 => TextEncoding::Utf16Be,
        other => return Err(format!("unsupported SQLite3 text encoding ({other})").into()),
    };

    Ok(SqliteHeader {
        page_size,
        usable_size,
        encoding,
    })
}

/// Internal error classification distinguishing clean budget caps from fatal format/I/O errors.
enum PageReadError {
    BudgetHit,
    Fatal(String),
}

/// Reads one 1-based SQLite page from `budget` at `(page_num - 1) * page_size`.
///
/// Accepts a mutable [`SeekBudget`], 1-based `page_num`, and `page_size`.
/// Returns the page bytes or a [`PageReadError`]. Never panics on offset overflow.
fn read_sqlite_page<R: Read + Seek>(
    budget: &mut SeekBudget<R>,
    page_num: u32,
    page_size: usize,
) -> Result<Vec<u8>, PageReadError> {
    let offset = u64::from(page_num - 1)
        .checked_mul(page_size as u64)
        .ok_or_else(|| PageReadError::Fatal("SQLite page offset overflow".to_owned()))?;

    budget
        .read_exact_at(offset, page_size)
        .map_err(|err| match err {
            ShapeIoError::SeekByteBudgetExceeded { .. }
            | ShapeIoError::SeekCountBudgetExceeded { .. } => PageReadError::BudgetHit,
            other => {
                PageReadError::Fatal(format!("failed to read SQLite page {page_num}: {other}"))
            }
        })
}

/// Extracts ordered child page pointers (`left_child...` followed by `right_most_ptr`) from a `0x05` interior page.
///
/// Accepts the usable page slice, `header_offset`, and `cell_count`. Validates
/// all header and cell pointer bounds before reading. Returns ordered child page
/// numbers or an error on truncated/corrupt offsets.
fn parse_interior_page_children(
    page: &[u8],
    header_offset: usize,
    cell_count: usize,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let ptr_start = header_offset
        .checked_add(12)
        .ok_or("SQLite interior header offset overflow")?;
    let ptr_bytes = cell_count
        .checked_mul(2)
        .ok_or("SQLite cell pointer table overflow")?;
    let ptr_end = ptr_start
        .checked_add(ptr_bytes)
        .ok_or("SQLite cell pointer table overflow")?;
    if ptr_end > page.len() {
        return Err("SQLite interior cell pointer array exceeds usable page size".into());
    }

    let right_most = u32::from_be_bytes([
        page[header_offset + 8],
        page[header_offset + 9],
        page[header_offset + 10],
        page[header_offset + 11],
    ]);

    let mut children = Vec::with_capacity(cell_count.saturating_add(1));
    for i in 0..cell_count {
        let p = ptr_start + i * 2;
        let cell_off = u16::from_be_bytes([page[p], page[p + 1]]) as usize;
        if cell_off.checked_add(4).is_none_or(|end| end > page.len()) {
            return Err("SQLite interior cell offset out of bounds".into());
        }
        let left_child = u32::from_be_bytes([
            page[cell_off],
            page[cell_off + 1],
            page[cell_off + 2],
            page[cell_off + 3],
        ]);
        children.push(left_child);
    }
    children.push(right_most);
    Ok(children)
}

/// Processes every cell in a `0x0d` leaf page of `sqlite_schema`, appending discovered tables and views.
///
/// Accepts the usable page slice, `header_offset`, `cell_count`, validated
/// [`SqliteHeader`], mutable [`SeekBudget`], visited-page cycle set, output
/// `tables`, and shared [`AstBudget`]. Returns `Ok(true)` when traversal should
/// stop early due to a budget cap, `Ok(false)` to continue, or `Err` on corrupt
/// pages or overflow cycles.
#[allow(clippy::too_many_arguments)]
fn process_leaf_page<R: Read + Seek>(
    page: &[u8],
    header_offset: usize,
    cell_count: usize,
    header: &SqliteHeader,
    budget: &mut SeekBudget<R>,
    visited: &mut HashSet<u32>,
    tables: &mut Vec<TabShape>,
    ast_budget: &mut AstBudget,
) -> Result<bool, Box<dyn std::error::Error>> {
    let ptr_start = header_offset
        .checked_add(8)
        .ok_or("SQLite leaf header offset overflow")?;
    let ptr_bytes = cell_count
        .checked_mul(2)
        .ok_or("SQLite cell pointer table overflow")?;
    let ptr_end = ptr_start
        .checked_add(ptr_bytes)
        .ok_or("SQLite cell pointer table overflow")?;
    if ptr_end > page.len() {
        return Err("SQLite leaf cell pointer array exceeds usable page size".into());
    }

    for i in 0..cell_count {
        let p = ptr_start + i * 2;
        let cell_off = u16::from_be_bytes([page[p], page[p + 1]]) as usize;
        if cell_off >= page.len() {
            return Err("SQLite leaf cell offset out of bounds".into());
        }

        let Some(payload) =
            read_leaf_cell_payload(page, cell_off, header, budget, visited, ast_budget)?
        else {
            return Ok(true);
        };

        let Some(entry) = decode_schema_record(&payload, header.encoding)? else {
            continue;
        };

        if entry.name.starts_with("sqlite_") {
            continue;
        }

        let object_kind = match entry.obj_type.as_str() {
            "table" => TabObjectKind::Table,
            "view" => TabObjectKind::View,
            _ => continue,
        };

        if tables.len() >= SQLITE_MAX_TABLES {
            ast_budget.record_cap(CapHit::UniqueNodes);
            return Ok(true);
        }
        if !ast_budget.charge_key_bytes(entry.name.len()) {
            return Ok(true);
        }

        let (columns, table_truncated) = match (object_kind, entry.sql.as_deref()) {
            (TabObjectKind::Table, Some(sql)) => parse_create_table_columns(sql, ast_budget),
            _ => (Vec::new(), false),
        };

        tables.push(TabShape {
            name: Some(entry.name),
            object_kind: Some(object_kind),
            visibility: None,
            rows: None,
            row_groups: None,
            column_count: columns.len(),
            columns,
            root: None,
            truncated: table_truncated,
        });
    }

    Ok(false)
}

/// Extracts one leaf-cell payload, following overflow page chains within visited-page and byte budgets.
///
/// Accepts the usable page slice, `cell_off`, [`SqliteHeader`], mutable
/// [`SeekBudget`], cycle-guard `visited` set, and [`AstBudget`]. Implements the
/// SQLite3 local payload formula (`X = U - 35`, `M = ((U - 12) * 32 / 255) - 23`,
/// `K = M + ((P - M) % (U - 4))`). Returns `Ok(Some(payload))` on success,
/// `Ok(None)` when a page or byte budget cap stops traversal cleanly, or `Err`
/// on malformed cells or overflow page cycles.
fn read_leaf_cell_payload<R: Read + Seek>(
    page: &[u8],
    cell_off: usize,
    header: &SqliteHeader,
    budget: &mut SeekBudget<R>,
    visited: &mut HashSet<u32>,
    ast_budget: &mut AstBudget,
) -> Result<Option<Vec<u8>>, Box<dyn std::error::Error>> {
    let (payload_len_u64, after_len) = read_varint(page, cell_off)?;
    let (_rowid, payload_start) = read_varint(page, after_len)?;

    let payload_len = usize::try_from(payload_len_u64)
        .map_err(|_| "SQLite cell payload length exceeds address space")?;
    if payload_len > SQLITE_MAX_RECORD_PAYLOAD_BYTES {
        return Err(format!(
            "SQLite schema record payload ({payload_len} bytes) exceeds {SQLITE_MAX_RECORD_PAYLOAD_BYTES}-byte limit"
        )
        .into());
    }

    let u = header.usable_size as u64;
    let x = u - 35;
    let m = ((u - 12) * 32 / 255) - 23;
    let (local_len, has_overflow) = if payload_len_u64 <= x {
        (payload_len, false)
    } else {
        let k = m + ((payload_len_u64 - m) % (u - 4));
        let local = if k <= x { k as usize } else { m as usize };
        (local, true)
    };

    let local_end = payload_start
        .checked_add(local_len)
        .ok_or("SQLite local payload offset overflow")?;
    let required_end = if has_overflow {
        local_end
            .checked_add(4)
            .ok_or("SQLite overflow pointer offset overflow")?
    } else {
        local_end
    };
    if required_end > page.len() {
        return Err("SQLite leaf cell local payload exceeds usable page size".into());
    }

    let mut payload = Vec::with_capacity(payload_len);
    payload.extend_from_slice(&page[payload_start..local_end]);

    if !has_overflow {
        return Ok(Some(payload));
    }

    let mut next_overflow = u32::from_be_bytes([
        page[local_end],
        page[local_end + 1],
        page[local_end + 2],
        page[local_end + 3],
    ]);

    let chunk_cap = header
        .usable_size
        .checked_sub(4)
        .ok_or("SQLite usable page size too small for overflow chain")?;

    while payload.len() < payload_len {
        if next_overflow == 0 {
            return Err("truncated SQLite overflow page chain".into());
        }
        if !visited.insert(next_overflow) {
            return Err(format!(
                "cycle detected in SQLite overflow page chain at page {next_overflow}"
            )
            .into());
        }
        if visited.len() > SQLITE_MAX_PAGES {
            ast_budget.record_cap(CapHit::UniqueNodes);
            return Ok(None);
        }

        let ov_page = match read_sqlite_page(budget, next_overflow, header.page_size) {
            Ok(bytes) => bytes,
            Err(PageReadError::BudgetHit) => {
                ast_budget.record_cap(CapHit::ScanBytes);
                return Ok(None);
            }
            Err(PageReadError::Fatal(msg)) => return Err(msg.into()),
        };

        next_overflow = u32::from_be_bytes([ov_page[0], ov_page[1], ov_page[2], ov_page[3]]);
        let remaining = payload_len - payload.len();
        let take = remaining.min(chunk_cap);
        payload.extend_from_slice(&ov_page[4..4 + take]);
    }

    Ok(Some(payload))
}

/// Decodes one SQLite big-endian Huffman varint (1 to 9 bytes) starting at `offset`.
///
/// Accepts `data` and starting byte `offset`. Returns `(decoded_u64, next_offset)`
/// or an error if `data` ends before the varint terminates. Cannot panic.
fn read_varint(data: &[u8], offset: usize) -> Result<(u64, usize), Box<dyn std::error::Error>> {
    let mut value = 0u64;
    for i in 0..9 {
        let pos = offset
            .checked_add(i)
            .ok_or("SQLite varint offset overflow")?;
        let byte = *data.get(pos).ok_or("truncated SQLite varint")?;
        if i == 8 {
            value = (value << 8) | u64::from(byte);
            return Ok((value, pos + 1));
        }
        value = (value << 7) | u64::from(byte & 0x7f);
        if (byte & 0x80) == 0 {
            return Ok((value, pos + 1));
        }
    }
    Err("malformed SQLite varint".into())
}

/// Decoded `sqlite_schema` row fields needed for catalog profiling.
#[derive(Debug, Clone)]
struct SchemaRow {
    obj_type: String,
    name: String,
    sql: Option<String>,
}

/// Decoded column value from a SQLite record body.
#[derive(Debug)]
enum RecordValue {
    Null,
    Int,
    Float,
    Blob,
    Text(String),
}

/// Decodes a `sqlite_schema` record `(type, name, tbl_name, rootpage, sql)` from raw payload bytes.
///
/// Accepts the reassembled record `payload` and database [`TextEncoding`].
/// Supports all SQLite serial types (`0`, `1..=9`, even `>= 12` BLOB, odd `>= 13`
/// TEXT). Returns `Ok(Some(SchemaRow))` when `type` and `name` are present text
/// fields, `Ok(None)` if a row lacks text `type`/`name`, or `Err` on malformed records.
fn decode_schema_record(
    payload: &[u8],
    encoding: TextEncoding,
) -> Result<Option<SchemaRow>, Box<dyn std::error::Error>> {
    if payload.is_empty() {
        return Ok(None);
    }

    let (header_len_u64, mut hdr_pos) = read_varint(payload, 0)?;
    let header_len = usize::try_from(header_len_u64)
        .map_err(|_| "SQLite record header length exceeds address space")?;
    if header_len < hdr_pos || header_len > payload.len() {
        return Err("SQLite record header length out of bounds".into());
    }

    let mut serial_types = Vec::new();
    while hdr_pos < header_len {
        if serial_types.len() >= 64 {
            return Err("SQLite schema record declares too many columns".into());
        }
        let (st, next_pos) = read_varint(payload, hdr_pos)?;
        serial_types.push(st);
        hdr_pos = next_pos;
    }

    let mut body_pos = header_len;
    let mut values = Vec::with_capacity(serial_types.len().min(5));
    for (idx, st) in serial_types.into_iter().enumerate() {
        let retain_text = matches!(idx, 0 | 1 | 4);
        let (val, next_body) = decode_record_value(payload, body_pos, st, encoding, retain_text)?;
        body_pos = next_body;
        if idx < 5 {
            values.push(val);
        }
    }

    if values.len() < 5 {
        return Ok(None);
    }

    let mut iter = values.into_iter();
    let obj_type = match iter.next() {
        Some(RecordValue::Text(s)) => s,
        _ => return Ok(None),
    };
    let name = match iter.next() {
        Some(RecordValue::Text(s)) => s,
        _ => return Ok(None),
    };
    let _tbl_name = iter.next();
    let _rootpage = iter.next();
    let sql = match iter.next() {
        Some(RecordValue::Text(s)) => Some(s),
        _ => None,
    };

    Ok(Some(SchemaRow {
        obj_type,
        name,
        sql,
    }))
}

/// Decodes one value from a SQLite record body according to its serial type code.
///
/// Accepts `payload`, current `offset`, `serial_type`, [`TextEncoding`], and
/// `retain_text` (`false` skips UTF decoding for unused columns). Returns
/// `(RecordValue, next_offset)` or an error if the value exceeds `payload` bounds
/// or uses reserved serial types `10`/`11`.
fn decode_record_value(
    payload: &[u8],
    offset: usize,
    serial_type: u64,
    encoding: TextEncoding,
    retain_text: bool,
) -> Result<(RecordValue, usize), Box<dyn std::error::Error>> {
    match serial_type {
        0 => Ok((RecordValue::Null, offset)),
        1 => advance_record_slice(payload, offset, 1).map(|next| (RecordValue::Int, next)),
        2 => advance_record_slice(payload, offset, 2).map(|next| (RecordValue::Int, next)),
        3 => advance_record_slice(payload, offset, 3).map(|next| (RecordValue::Int, next)),
        4 => advance_record_slice(payload, offset, 4).map(|next| (RecordValue::Int, next)),
        5 => advance_record_slice(payload, offset, 6).map(|next| (RecordValue::Int, next)),
        6 => advance_record_slice(payload, offset, 8).map(|next| (RecordValue::Int, next)),
        7 => advance_record_slice(payload, offset, 8).map(|next| (RecordValue::Float, next)),
        8 | 9 => Ok((RecordValue::Int, offset)),
        10 | 11 => Err(format!("unsupported reserved SQLite serial type ({serial_type})").into()),
        n if n % 2 == 0 => {
            let len = usize::try_from((n - 12) / 2)
                .map_err(|_| "SQLite BLOB length exceeds address space")?;
            let next = advance_record_slice(payload, offset, len)?;
            Ok((RecordValue::Blob, next))
        }
        n => {
            let len = usize::try_from((n - 13) / 2)
                .map_err(|_| "SQLite TEXT length exceeds address space")?;
            let next = advance_record_slice(payload, offset, len)?;
            if !retain_text {
                return Ok((RecordValue::Blob, next));
            }
            let text = decode_sqlite_text(&payload[offset..next], encoding);
            Ok((RecordValue::Text(text), next))
        }
    }
}

/// Validates and advances `offset` by `len` bytes inside a record payload slice.
///
/// Accepts `payload`, `offset`, and byte `len`. Returns `offset + len` when in
/// bounds or an explicit bounds error. Cannot panic.
fn advance_record_slice(
    payload: &[u8],
    offset: usize,
    len: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
    let end = offset
        .checked_add(len)
        .ok_or("SQLite record body offset overflow")?;
    if end > payload.len() {
        return Err("SQLite record body truncated before declared serial type length".into());
    }
    Ok(end)
}

/// Decodes raw SQLite text bytes using the database header's [`TextEncoding`].
///
/// Accepts raw `bytes` and [`TextEncoding`]. Converts UTF-8, UTF-16LE, or
/// UTF-16BE lossily without panicking on invalid code units.
fn decode_sqlite_text(bytes: &[u8], encoding: TextEncoding) -> String {
    match encoding {
        TextEncoding::Utf8 => String::from_utf8_lossy(bytes).into_owned(),
        TextEncoding::Utf16Le => {
            let units: Vec<u16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect();
            String::from_utf16_lossy(&units)
        }
        TextEncoding::Utf16Be => {
            let units: Vec<u16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_be_bytes(c))
                .collect();
            String::from_utf16_lossy(&units)
        }
    }
}

/// Lexical token emitted by the panic-free SQLite `CREATE TABLE` DDL tokenizer.
#[derive(Debug, Clone, PartialEq, Eq)]
enum SqlToken {
    Ident { text: String, quoted: bool },
    Number(String),
    StringLit,
    LParen,
    RParen,
    Comma,
    Other(char),
}

/// Tokenizes a SQLite DDL statement while skipping comments and discarding string-literal contents.
///
/// Accepts a `CREATE TABLE` SQL slice. Handles `"..."` (with `""` escape),
/// `` `...` `` (with `` `` `` escape), `[...]` bracket identifiers, `'...'`
/// string literals (content discarded to preserve zero-content discipline),
/// `--` line comments, and `/* ... */` block comments. Never panics on
/// malformed or unterminated constructs.
fn tokenize_sql(sql: &str) -> Vec<SqlToken> {
    let mut tokens = Vec::new();
    let mut chars = sql.chars().peekable();

    while let Some(&ch) = chars.peek() {
        if ch.is_whitespace() {
            chars.next();
            continue;
        }

        // Line comment: `-- ... \n`
        if ch == '-' {
            let mut look = chars.clone();
            look.next();
            if look.peek() == Some(&'-') {
                chars.next();
                chars.next();
                for c in chars.by_ref() {
                    if c == '\n' {
                        break;
                    }
                }
                continue;
            }
        }

        // Block comment: `/* ... */`
        if ch == '/' {
            let mut look = chars.clone();
            look.next();
            if look.peek() == Some(&'*') {
                chars.next();
                chars.next();
                let mut prev = '\0';
                for c in chars.by_ref() {
                    if prev == '*' && c == '/' {
                        break;
                    }
                    prev = c;
                }
                continue;
            }
        }

        match ch {
            '(' => {
                chars.next();
                tokens.push(SqlToken::LParen);
            }
            ')' => {
                chars.next();
                tokens.push(SqlToken::RParen);
            }
            ',' => {
                chars.next();
                tokens.push(SqlToken::Comma);
            }
            '"' | '`' => {
                let quote = ch;
                chars.next();
                let mut ident = String::new();
                while let Some(c) = chars.next() {
                    if c == quote {
                        if chars.peek() == Some(&quote) {
                            chars.next();
                            ident.push(quote);
                        } else {
                            break;
                        }
                    } else {
                        ident.push(c);
                    }
                }
                tokens.push(SqlToken::Ident {
                    text: ident,
                    quoted: true,
                });
            }
            '[' => {
                chars.next();
                let mut ident = String::new();
                for c in chars.by_ref() {
                    if c == ']' {
                        break;
                    }
                    ident.push(c);
                }
                tokens.push(SqlToken::Ident {
                    text: ident,
                    quoted: true,
                });
            }
            '\'' => {
                chars.next();
                while let Some(c) = chars.next() {
                    if c == '\'' {
                        if chars.peek() == Some(&'\'') {
                            chars.next();
                        } else {
                            break;
                        }
                    }
                }
                tokens.push(SqlToken::StringLit);
            }
            c if c.is_ascii_digit() => {
                let mut num = String::new();
                while let Some(&d) = chars.peek() {
                    if d.is_ascii_digit() || d == '.' {
                        num.push(d);
                        chars.next();
                    } else {
                        break;
                    }
                }
                tokens.push(SqlToken::Number(num));
            }
            c if is_ident_start(c) => {
                let mut ident = String::new();
                while let Some(&next) = chars.peek() {
                    if is_ident_continue(next) {
                        ident.push(next);
                        chars.next();
                    } else {
                        break;
                    }
                }
                tokens.push(SqlToken::Ident {
                    text: ident,
                    quoted: false,
                });
            }
            other => {
                chars.next();
                tokens.push(SqlToken::Other(other));
            }
        }
    }

    tokens
}

/// Returns `true` when `ch` can start an unquoted SQLite identifier.
///
/// Accepts a Unicode scalar value. Returns `true` for ASCII/Unicode alphabetic
/// characters or `_`. Cannot fail.
fn is_ident_start(ch: char) -> bool {
    ch == '_' || ch.is_alphabetic()
}

/// Returns `true` when `ch` can continue an unquoted SQLite identifier.
///
/// Accepts a Unicode scalar value. Returns `true` for alphanumeric, `_`, or `$`.
/// Cannot fail.
fn is_ident_continue(ch: char) -> bool {
    ch == '_' || ch == '$' || ch.is_alphanumeric()
}

/// Returns `true` if `token` is an unquoted identifier matching ASCII `keyword` case-insensitively.
///
/// Accepts a [`SqlToken`] reference and uppercase ASCII `keyword`. Cannot fail.
fn is_unquoted_keyword(token: &SqlToken, keyword: &str) -> bool {
    matches!(
        token,
        SqlToken::Ident { text, quoted: false } if text.eq_ignore_ascii_case(keyword)
    )
}

/// Returns `true` when an unquoted token begins a SQLite column-level constraint clause.
///
/// Accepts a [`SqlToken`] reference. Used to terminate declared type-name collection.
fn is_column_constraint_start(token: &SqlToken) -> bool {
    const KEYWORDS: &[&str] = &[
        "CONSTRAINT",
        "PRIMARY",
        "NOT",
        "NULL",
        "UNIQUE",
        "CHECK",
        "DEFAULT",
        "COLLATE",
        "REFERENCES",
        "GENERATED",
        "AS",
    ];
    KEYWORDS.iter().any(|kw| is_unquoted_keyword(token, kw))
}

/// Returns `true` when a table-item token slice represents a table-level constraint rather than a column.
///
/// Accepts a slice of tokens for one top-level comma-separated item inside
/// `CREATE TABLE (...)`. Recognizes `CONSTRAINT`, `PRIMARY KEY`, `FOREIGN KEY`,
/// `UNIQUE (...)`, and `CHECK (...)` when unquoted. Quoted identifiers are
/// always treated as column names.
fn is_table_constraint(item: &[SqlToken]) -> bool {
    let Some(first) = item.first() else {
        return true;
    };
    if is_unquoted_keyword(first, "CONSTRAINT") {
        return true;
    }
    if is_unquoted_keyword(first, "PRIMARY")
        && item.get(1).is_some_and(|t| is_unquoted_keyword(t, "KEY"))
    {
        return true;
    }
    if is_unquoted_keyword(first, "FOREIGN")
        && item.get(1).is_some_and(|t| is_unquoted_keyword(t, "KEY"))
    {
        return true;
    }
    if (is_unquoted_keyword(first, "CHECK") || is_unquoted_keyword(first, "UNIQUE"))
        && matches!(item.get(1), Some(SqlToken::LParen))
    {
        return true;
    }
    false
}

/// Parses `CREATE TABLE (...)` DDL column declarations into [`ColumnShape`] entries.
///
/// Accepts the raw `sql` DDL string from `sqlite_schema` and the shared
/// [`AstBudget`]. Skips `CREATE VIRTUAL TABLE ... USING ...` statements and
/// table-level constraints cleanly, enforces column and key-byte caps, and maps
/// declared SQLite column types using SQLite Type Affinity rules. Never panics.
fn parse_create_table_columns(sql: &str, ast_budget: &mut AstBudget) -> (Vec<ColumnShape>, bool) {
    let tokens = tokenize_sql(sql);
    let Some(body_tokens) = extract_table_body_tokens(&tokens) else {
        return (Vec::new(), false);
    };

    let mut columns = Vec::new();
    let mut truncated = false;
    let mut depth = 0usize;
    let mut item_start = 0usize;

    for idx in 0..=body_tokens.len() {
        let at_end = idx == body_tokens.len();
        let is_split = if at_end {
            true
        } else {
            match body_tokens[idx] {
                SqlToken::LParen => {
                    depth = depth.saturating_add(1);
                    false
                }
                SqlToken::RParen => {
                    depth = depth.saturating_sub(1);
                    false
                }
                SqlToken::Comma if depth == 0 => true,
                _ => false,
            }
        };

        if is_split {
            let item = &body_tokens[item_start..idx];
            item_start = idx + 1;
            if let Some(col) = parse_single_column_item(item) {
                if columns.len() >= SQLITE_MAX_COLUMNS_PER_TABLE {
                    ast_budget.record_cap(CapHit::UniqueNodes);
                    truncated = true;
                    break;
                }
                if !ast_budget.charge_key_bytes(col.name.len()) {
                    truncated = true;
                    break;
                }
                columns.push(col);
            }
        }
    }

    (columns, truncated)
}

/// Extracts the balanced token slice inside the outer `(...)` of a `CREATE TABLE` DDL statement.
///
/// Accepts tokenized DDL tokens. Returns `None` for virtual tables (`USING`
/// before `(`) or statements without a parenthesized column list. Cannot panic.
fn extract_table_body_tokens(tokens: &[SqlToken]) -> Option<&[SqlToken]> {
    let mut open_idx = None;
    for (idx, token) in tokens.iter().enumerate() {
        if is_unquoted_keyword(token, "USING") {
            return None;
        }
        if matches!(token, SqlToken::LParen) {
            open_idx = Some(idx);
            break;
        }
    }
    let start = open_idx? + 1;
    let mut depth = 1usize;
    for (idx, token) in tokens.iter().enumerate().skip(start) {
        match token {
            SqlToken::LParen => depth = depth.saturating_add(1),
            SqlToken::RParen => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(&tokens[start..idx]);
                }
            }
            _ => {}
        }
    }
    // Unterminated DDL fallback: inspect remaining tokens safely without panicking.
    Some(&tokens[start..])
}

/// Parses one top-level comma-separated item from `CREATE TABLE (...)` into a [`ColumnShape`].
///
/// Accepts a token slice for one item. Returns `None` for empty items or
/// table-level constraints (`PRIMARY KEY`, `FOREIGN KEY`, `UNIQUE`, `CHECK`,
/// `CONSTRAINT`), and `Some(ColumnShape)` for column declarations. Cannot panic.
fn parse_single_column_item(item: &[SqlToken]) -> Option<ColumnShape> {
    if item.is_empty() || is_table_constraint(item) {
        return None;
    }

    let name = match &item[0] {
        SqlToken::Ident { text, .. } if !text.is_empty() => text.clone(),
        _ => return None,
    };

    let (declared_type, constraint_start) = extract_declared_type(&item[1..]);
    let nullable = Some(!has_top_level_not_null(&item[1 + constraint_start..]));
    let (canonical_type, physical_type) = map_sqlite_type_affinity(&declared_type);

    Some(ColumnShape {
        name,
        canonical_type,
        physical_type,
        logical_type: None,
        nullable,
        telemetry: None,
    })
}

/// Extracts the declared column type string and the index where column constraints begin.
///
/// Accepts tokens following the column name. Collects type words and optional
/// parenthesized precision/scale arguments (such as `NUMERIC(10, 2)` or
/// `VARCHAR(255)`) until the first top-level column constraint keyword.
fn extract_declared_type(tokens: &[SqlToken]) -> (String, usize) {
    let mut out = String::new();
    let mut idx = 0usize;

    while idx < tokens.len() {
        let token = &tokens[idx];
        if is_column_constraint_start(token) {
            break;
        }
        match token {
            SqlToken::Ident { text, .. } => {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(text);
                idx += 1;
            }
            SqlToken::LParen => {
                out.push('(');
                idx += 1;
                let mut depth = 1usize;
                let mut need_space = false;
                while idx < tokens.len() && depth > 0 {
                    match &tokens[idx] {
                        SqlToken::LParen => {
                            depth += 1;
                            out.push('(');
                            need_space = false;
                        }
                        SqlToken::RParen => {
                            depth -= 1;
                            out.push(')');
                            need_space = false;
                        }
                        SqlToken::Comma => {
                            out.push_str(", ");
                            need_space = false;
                        }
                        SqlToken::Number(n) => {
                            if need_space {
                                out.push(' ');
                            }
                            out.push_str(n);
                            need_space = true;
                        }
                        SqlToken::Ident { text, .. } => {
                            if need_space {
                                out.push(' ');
                            }
                            out.push_str(text);
                            need_space = true;
                        }
                        SqlToken::Other(c) => {
                            out.push(*c);
                            need_space = false;
                        }
                        SqlToken::StringLit => {}
                    }
                    idx += 1;
                }
                break;
            }
            _ => break,
        }
    }

    (out, idx)
}

/// Scans column constraint tokens at parenthesis depth `0` for an explicit `NOT NULL` constraint.
///
/// Accepts the constraint token slice after the declared type. Ignores tokens
/// nested inside `CHECK (...)` or `DEFAULT (...)` expressions so expressions
/// like `CHECK (x IS NOT NULL)` do not misclassify nullability.
fn has_top_level_not_null(tokens: &[SqlToken]) -> bool {
    let mut depth = 0usize;
    let mut prev_was_not = false;

    for token in tokens {
        match token {
            SqlToken::LParen => {
                depth = depth.saturating_add(1);
                prev_was_not = false;
            }
            SqlToken::RParen => {
                depth = depth.saturating_sub(1);
                prev_was_not = false;
            }
            _ if depth == 0 => {
                if prev_was_not && is_unquoted_keyword(token, "NULL") {
                    return true;
                }
                prev_was_not = is_unquoted_keyword(token, "NOT");
            }
            _ => {
                prev_was_not = false;
            }
        }
    }

    false
}

/// Maps a declared SQLite column type string to `(CanonicalType, Option<String>)` via SQLite Type Affinity rules.
///
/// Accepts the declared type string. Rules:
/// - Empty -> `(Mixed, None)`
/// - Contains `INT` -> `Integer`
/// - Contains `CHAR` | `CLOB` | `TEXT` -> `String`
/// - Contains `BLOB` -> `String` (normalizing exact `"blob"` to `Some("BLOB")`)
/// - Contains `REAL` | `FLOA` | `DOUB` -> `Float`
/// - Contains `BOOL` -> `Boolean`
/// - Other (such as `NUMERIC(10, 2)`) -> `Mixed` with preserved declared type.
fn map_sqlite_type_affinity(declared: &str) -> (CanonicalType, Option<String>) {
    let trimmed = declared.trim();
    if trimmed.is_empty() {
        return (CanonicalType::Mixed, None);
    }

    let upper = trimmed.to_ascii_uppercase();
    if upper.contains("INT") {
        (CanonicalType::Integer, Some(trimmed.to_owned()))
    } else if upper.contains("CHAR") || upper.contains("CLOB") || upper.contains("TEXT") {
        (CanonicalType::String, Some(trimmed.to_owned()))
    } else if upper.contains("BLOB") {
        let physical = if upper == "BLOB" {
            "BLOB".to_owned()
        } else {
            trimmed.to_owned()
        };
        (CanonicalType::String, Some(physical))
    } else if upper.contains("REAL") || upper.contains("FLOA") || upper.contains("DOUB") {
        (CanonicalType::Float, Some(trimmed.to_owned()))
    } else if upper.contains("BOOL") {
        (CanonicalType::Boolean, Some(trimmed.to_owned()))
    } else {
        (CanonicalType::Mixed, Some(trimmed.to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// Encodes a 64-bit unsigned integer into SQLite big-endian Huffman varint format.
    fn encode_varint(value: u64) -> Vec<u8> {
        if value <= 0x7f {
            return vec![value as u8];
        }
        if value > (1u64 << 56) - 1 {
            let mut out = [0u8; 9];
            out[8] = (value & 0xff) as u8;
            let mut rem = value >> 8;
            for i in (0..8).rev() {
                out[i] = ((rem & 0x7f) as u8) | 0x80;
                rem >>= 7;
            }
            return out.to_vec();
        }
        let mut chunks = Vec::new();
        let mut rem = value;
        chunks.push((rem & 0x7f) as u8);
        rem >>= 7;
        while rem > 0 {
            chunks.push(((rem & 0x7f) as u8) | 0x80);
            rem >>= 7;
        }
        chunks.reverse();
        chunks
    }

    /// Encodes a 5-column `sqlite_schema` record `(type, name, tbl_name, rootpage, sql)`.
    fn encode_schema_record(
        obj_type: &str,
        name: &str,
        tbl_name: &str,
        rootpage: u8,
        sql: Option<&str>,
    ) -> Vec<u8> {
        let mut serials = Vec::new();
        serials.extend_from_slice(&encode_varint((obj_type.len() as u64) * 2 + 13));
        serials.extend_from_slice(&encode_varint((name.len() as u64) * 2 + 13));
        serials.extend_from_slice(&encode_varint((tbl_name.len() as u64) * 2 + 13));
        serials.extend_from_slice(&encode_varint(1)); // 1-byte signed int for rootpage
        match sql {
            Some(s) => serials.extend_from_slice(&encode_varint((s.len() as u64) * 2 + 13)),
            None => serials.extend_from_slice(&encode_varint(0)),
        }

        // Compute header length including its own varint length.
        let mut hdr_len = serials.len() + 1;
        loop {
            let len_varint = encode_varint(hdr_len as u64);
            let expected = serials.len() + len_varint.len();
            if expected == hdr_len {
                break;
            }
            hdr_len = expected;
        }

        let mut out = encode_varint(hdr_len as u64);
        out.extend_from_slice(&serials);
        out.extend_from_slice(obj_type.as_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(tbl_name.as_bytes());
        out.push(rootpage);
        if let Some(s) = sql {
            out.extend_from_slice(s.as_bytes());
        }
        out
    }

    /// Writes the 100-byte SQLite3 file header into the start of page 1.
    fn write_sqlite_header(page1: &mut [u8], page_size: usize, page_count: u32) {
        page1[..16].copy_from_slice(SQLITE_MAGIC);
        let raw_ps = if page_size == 65_536 {
            1u16
        } else {
            page_size as u16
        };
        page1[16..18].copy_from_slice(&raw_ps.to_be_bytes());
        page1[18] = 1; // legacy write version
        page1[19] = 1; // legacy read version
        page1[20] = 0; // reserved bytes
        page1[21] = 64; // max embedded payload fraction
        page1[22] = 32; // min embedded payload fraction
        page1[23] = 32; // leaf payload fraction
        page1[28..32].copy_from_slice(&page_count.to_be_bytes());
        page1[56..60].copy_from_slice(&1u32.to_be_bytes()); // UTF-8
    }

    /// Builds a leaf page (`0x0d`) holding inline cells (no overflow) at `header_offset`.
    fn write_leaf_page(page: &mut [u8], header_offset: usize, cells: &[(u64, &[u8], Option<u32>)]) {
        page[header_offset] = PAGE_TYPE_TABLE_LEAF;
        page[header_offset + 3..header_offset + 5]
            .copy_from_slice(&(cells.len() as u16).to_be_bytes());

        let ptr_start = header_offset + 8;
        let mut cursor = page.len();

        for (idx, &(rowid, payload, overflow_first)) in cells.iter().enumerate() {
            let mut cell = Vec::new();
            let total_len = if overflow_first.is_some() {
                // Caller passes full total length via overflow helper when needed.
                payload.len() as u64
            } else {
                payload.len() as u64
            };
            cell.extend_from_slice(&encode_varint(total_len));
            cell.extend_from_slice(&encode_varint(rowid));
            cell.extend_from_slice(payload);
            if let Some(ov) = overflow_first {
                cell.extend_from_slice(&ov.to_be_bytes());
            }

            cursor -= cell.len();
            page[cursor..cursor + cell.len()].copy_from_slice(&cell);
            let p = ptr_start + idx * 2;
            page[p..p + 2].copy_from_slice(&(cursor as u16).to_be_bytes());
        }

        page[header_offset + 5..header_offset + 7].copy_from_slice(&(cursor as u16).to_be_bytes());
    }

    /// Builds a leaf page cell supporting a real SQLite overflow chain across extra pages.
    fn write_leaf_page_with_overflow(
        page: &mut [u8],
        header_offset: usize,
        page_size: usize,
        entries: &[(u64, Vec<u8>)],
        next_free_page: &mut u32,
        extra_pages: &mut Vec<Vec<u8>>,
    ) {
        page[header_offset] = PAGE_TYPE_TABLE_LEAF;
        page[header_offset + 3..header_offset + 5]
            .copy_from_slice(&(entries.len() as u16).to_be_bytes());

        let u = page_size as u64;
        let x = u - 35;
        let m = ((u - 12) * 32 / 255) - 23;
        let chunk_cap = page_size - 4;

        let ptr_start = header_offset + 8;
        let mut cursor = page.len();

        for (idx, (rowid, payload)) in entries.iter().enumerate() {
            let p_len = payload.len() as u64;
            let mut cell = Vec::new();
            cell.extend_from_slice(&encode_varint(p_len));
            cell.extend_from_slice(&encode_varint(*rowid));

            if p_len <= x {
                cell.extend_from_slice(payload);
            } else {
                let k = m + ((p_len - m) % (u - 4));
                let local_len = if k <= x { k as usize } else { m as usize };
                cell.extend_from_slice(&payload[..local_len]);

                let first_ov = *next_free_page;
                cell.extend_from_slice(&first_ov.to_be_bytes());

                let mut rem = &payload[local_len..];
                while !rem.is_empty() {
                    let take = rem.len().min(chunk_cap);
                    let mut ov_page = vec![0u8; page_size];
                    *next_free_page += 1;
                    let next_ptr = if rem.len() > take {
                        *next_free_page
                    } else {
                        0u32
                    };
                    ov_page[..4].copy_from_slice(&next_ptr.to_be_bytes());
                    ov_page[4..4 + take].copy_from_slice(&rem[..take]);
                    extra_pages.push(ov_page);
                    rem = &rem[take..];
                }
            }

            cursor -= cell.len();
            page[cursor..cursor + cell.len()].copy_from_slice(&cell);
            let ptr_pos = ptr_start + idx * 2;
            page[ptr_pos..ptr_pos + 2].copy_from_slice(&(cursor as u16).to_be_bytes());
        }

        page[header_offset + 5..header_offset + 7].copy_from_slice(&(cursor as u16).to_be_bytes());
    }

    /// Builds a valid single-page SQLite3 database with quoted columns, types, constraints, view, and `sqlite_sequence`.
    fn build_single_page_sqlite_db() -> Vec<u8> {
        let page_size = 4096usize;
        let mut page1 = vec![0u8; page_size];
        write_sqlite_header(&mut page1, page_size, 1);

        let rec1 = encode_schema_record(
            "table",
            "orders",
            "orders",
            2,
            Some(
                r#"CREATE TABLE "orders" (
                    id INTEGER PRIMARY KEY NOT NULL,
                    "customer name" TEXT NOT NULL DEFAULT 'SENTINEL_SQLITE_DEFAULT',
                    `unit_price` REAL CHECK (unit_price IS NOT NULL),
                    [raw_blob] BLOB,
                    tax_rate NUMERIC(10, 2) NOT NULL,
                    is_paid BOOLEAN,
                    CONSTRAINT pk_orders PRIMARY KEY (id),
                    FOREIGN KEY (id) REFERENCES customers(id)
                )"#,
            ),
        );
        let rec2 = encode_schema_record(
            "table",
            "sqlite_sequence",
            "sqlite_sequence",
            3,
            Some("CREATE TABLE sqlite_sequence(name,seq)"),
        );
        let rec3 = encode_schema_record(
            "view",
            "active_orders",
            "active_orders",
            0,
            Some("CREATE VIEW active_orders AS SELECT id FROM orders"),
        );
        let rec4 = encode_schema_record(
            "index",
            "idx_orders_price",
            "orders",
            4,
            Some("CREATE INDEX idx_orders_price ON orders(unit_price)"),
        );

        write_leaf_page(
            &mut page1,
            SQLITE_HEADER_BYTES,
            &[
                (1, &rec1, None),
                (2, &rec2, None),
                (3, &rec3, None),
                (4, &rec4, None),
            ],
        );
        page1
    }

    /// Builds a valid multi-page SQLite3 database with `0x05` interior root, two `0x0d` leaves, and an overflow chain.
    fn build_multipage_overflow_sqlite_db() -> Vec<u8> {
        let page_size = 512usize;
        let mut page1 = vec![0u8; page_size];
        let mut page2 = vec![0u8; page_size];
        let mut page3 = vec![0u8; page_size];
        let mut extra_pages: Vec<Vec<u8>> = Vec::new();
        let mut next_free_page = 4u32;

        // Page 2: left leaf with one normal table.
        let rec_a = encode_schema_record(
            "table",
            "accounts",
            "accounts",
            10,
            Some("CREATE TABLE accounts (acct_id INT NOT NULL, owner VARCHAR(64))"),
        );
        write_leaf_page_with_overflow(
            &mut page2,
            0,
            page_size,
            &[(1, rec_a)],
            &mut next_free_page,
            &mut extra_pages,
        );

        // Page 3: right leaf with a wide DDL exceeding 512 - 35 = 477 bytes so it spills across 2+ overflow pages.
        let mut wide_cols = Vec::new();
        for i in 0..30 {
            wide_cols.push(format!("metric_col_{i:02} DOUBLE PRECISION NOT NULL"));
        }
        let wide_sql = format!("CREATE TABLE wide_metrics ({})", wide_cols.join(", "));
        assert!(wide_sql.len() > page_size * 2);
        let rec_b =
            encode_schema_record("table", "wide_metrics", "wide_metrics", 11, Some(&wide_sql));
        write_leaf_page_with_overflow(
            &mut page3,
            0,
            page_size,
            &[(2, rec_b)],
            &mut next_free_page,
            &mut extra_pages,
        );

        // Page 1: `0x05` interior root pointing to left child page 2 and rightmost child page 3.
        let total_pages = (3 + extra_pages.len()) as u32;
        write_sqlite_header(&mut page1, page_size, total_pages);
        page1[SQLITE_HEADER_BYTES] = PAGE_TYPE_TABLE_INTERIOR;
        page1[SQLITE_HEADER_BYTES + 3..SQLITE_HEADER_BYTES + 5]
            .copy_from_slice(&1u16.to_be_bytes());
        page1[SQLITE_HEADER_BYTES + 8..SQLITE_HEADER_BYTES + 12]
            .copy_from_slice(&3u32.to_be_bytes()); // rightmost child = page 3

        let mut cell = Vec::new();
        cell.extend_from_slice(&2u32.to_be_bytes()); // left child = page 2
        cell.extend_from_slice(&encode_varint(1)); // divider key = 1
        let cell_pos = page_size - cell.len();
        page1[cell_pos..cell_pos + cell.len()].copy_from_slice(&cell);
        page1[SQLITE_HEADER_BYTES + 5..SQLITE_HEADER_BYTES + 7]
            .copy_from_slice(&(cell_pos as u16).to_be_bytes());
        page1[SQLITE_HEADER_BYTES + 12..SQLITE_HEADER_BYTES + 14]
            .copy_from_slice(&(cell_pos as u16).to_be_bytes());

        let mut db = Vec::with_capacity(page_size * total_pages as usize);
        db.extend_from_slice(&page1);
        db.extend_from_slice(&page2);
        db.extend_from_slice(&page3);
        for extra in extra_pages {
            db.extend_from_slice(&extra);
        }
        db
    }

    /// Verifies SQLite single-page profiling extracts tables, views, quoted columns, affinities, and skips `sqlite_sequence`.
    #[test]
    fn profile_sqlite_parses_tables_views_quoted_columns_and_affinities() {
        let db = build_single_page_sqlite_db();
        let out = profile_sqlite_seeker(Cursor::new(db.clone()), db.len() as u64).unwrap();

        assert_eq!(out.table_count, 2);
        assert_eq!(out.table_names, vec!["orders", "active_orders"]);
        assert!(!out.shape.truncated);

        match &out.shape.profile {
            ShapeProfile::MultiTable { tables, truncated } => {
                assert!(!truncated);
                assert_eq!(tables.len(), 2);

                let orders = &tables[0];
                assert_eq!(orders.name.as_deref(), Some("orders"));
                assert_eq!(orders.object_kind, Some(TabObjectKind::Table));
                assert_eq!(orders.rows, None);
                assert_eq!(orders.column_count, 6);

                // id INTEGER PRIMARY KEY NOT NULL
                assert_eq!(orders.columns[0].name, "id");
                assert_eq!(orders.columns[0].canonical_type, CanonicalType::Integer);
                assert_eq!(orders.columns[0].physical_type.as_deref(), Some("INTEGER"));
                assert_eq!(orders.columns[0].nullable, Some(false));

                // "customer name" TEXT NOT NULL DEFAULT 'SENTINEL_SQLITE_DEFAULT'
                assert_eq!(orders.columns[1].name, "customer name");
                assert_eq!(orders.columns[1].canonical_type, CanonicalType::String);
                assert_eq!(orders.columns[1].nullable, Some(false));

                // `unit_price` REAL CHECK (unit_price IS NOT NULL) -> CHECK parens must not flip nullable!
                assert_eq!(orders.columns[2].name, "unit_price");
                assert_eq!(orders.columns[2].canonical_type, CanonicalType::Float);
                assert_eq!(orders.columns[2].nullable, Some(true));

                // [raw_blob] BLOB
                assert_eq!(orders.columns[3].name, "raw_blob");
                assert_eq!(orders.columns[3].canonical_type, CanonicalType::String);
                assert_eq!(orders.columns[3].physical_type.as_deref(), Some("BLOB"));
                assert_eq!(orders.columns[3].nullable, Some(true));

                // tax_rate NUMERIC(10, 2) NOT NULL
                assert_eq!(orders.columns[4].name, "tax_rate");
                assert_eq!(orders.columns[4].canonical_type, CanonicalType::Mixed);
                assert_eq!(
                    orders.columns[4].physical_type.as_deref(),
                    Some("NUMERIC(10, 2)")
                );
                assert_eq!(orders.columns[4].nullable, Some(false));

                // is_paid BOOLEAN
                assert_eq!(orders.columns[5].name, "is_paid");
                assert_eq!(orders.columns[5].canonical_type, CanonicalType::Boolean);
                assert_eq!(orders.columns[5].nullable, Some(true));

                // View entry
                let view = &tables[1];
                assert_eq!(view.name.as_deref(), Some("active_orders"));
                assert_eq!(view.object_kind, Some(TabObjectKind::View));
                assert_eq!(view.rows, None);
                assert!(view.columns.is_empty());
            }
            other => panic!("expected ShapeProfile::MultiTable, got {other:?}"),
        }

        // Default literal string content must never leak into serialized shape JSON.
        let json = serde_json::to_string(&out.shape.profile).unwrap();
        assert!(!json.contains("SENTINEL_SQLITE_DEFAULT"));
    }

    /// Verifies multi-page `0x05` interior + `0x0d` leaf + multi-page overflow chain decoding.
    #[test]
    fn profile_sqlite_walks_interior_leaf_and_overflow_chains() {
        let db = build_multipage_overflow_sqlite_db();
        let out = profile_sqlite_seeker(Cursor::new(db.clone()), db.len() as u64).unwrap();

        assert_eq!(out.table_count, 2);
        assert_eq!(out.table_names, vec!["accounts", "wide_metrics"]);

        match &out.shape.profile {
            ShapeProfile::MultiTable { tables, .. } => {
                assert_eq!(tables[0].column_count, 2);
                assert_eq!(tables[0].columns[0].name, "acct_id");
                assert_eq!(tables[0].columns[0].canonical_type, CanonicalType::Integer);
                assert_eq!(tables[0].columns[1].name, "owner");
                assert_eq!(tables[0].columns[1].canonical_type, CanonicalType::String);

                assert_eq!(tables[1].column_count, 30);
                assert_eq!(tables[1].columns[0].name, "metric_col_00");
                assert_eq!(tables[1].columns[0].canonical_type, CanonicalType::Float);
                assert_eq!(tables[1].columns[29].name, "metric_col_29");
                assert_eq!(tables[1].columns[29].nullable, Some(false));
            }
            other => panic!("expected ShapeProfile::MultiTable, got {other:?}"),
        }
    }

    /// Verifies crafted B-tree and overflow page cycles are rejected cleanly without looping.
    #[test]
    fn profile_sqlite_rejects_btree_and_overflow_cycles() {
        // 1. Interior page 1 pointing back to page 1.
        let page_size = 512usize;
        let mut btree_cycle = vec![0u8; page_size];
        write_sqlite_header(&mut btree_cycle, page_size, 1);
        btree_cycle[SQLITE_HEADER_BYTES] = PAGE_TYPE_TABLE_INTERIOR;
        btree_cycle[SQLITE_HEADER_BYTES + 3..SQLITE_HEADER_BYTES + 5]
            .copy_from_slice(&0u16.to_be_bytes());
        btree_cycle[SQLITE_HEADER_BYTES + 8..SQLITE_HEADER_BYTES + 12]
            .copy_from_slice(&1u32.to_be_bytes()); // rightmost ptr -> page 1 (cycle!)

        let err = profile_sqlite_seeker(Cursor::new(btree_cycle.clone()), btree_cycle.len() as u64)
            .unwrap_err()
            .to_string();
        assert!(err.contains("cycle"), "expected cycle error, got: {err}");

        // 2. Overflow chain cycle (page 2 -> page 2).
        let mut ov_db = vec![0u8; page_size * 2];
        write_sqlite_header(&mut ov_db[..page_size], page_size, 2);
        ov_db[SQLITE_HEADER_BYTES] = PAGE_TYPE_TABLE_LEAF;
        ov_db[SQLITE_HEADER_BYTES + 3..SQLITE_HEADER_BYTES + 5]
            .copy_from_slice(&1u16.to_be_bytes());

        // Craft a leaf cell declaring 1200 bytes payload with first overflow page = 2.
        let u = page_size as u64;
        let m = ((u - 12) * 32 / 255) - 23;
        let k = m + ((1200 - m) % (u - 4));
        let local_len = if k <= (u - 35) {
            k as usize
        } else {
            m as usize
        };
        let mut cell = Vec::new();
        cell.extend_from_slice(&encode_varint(1200));
        cell.extend_from_slice(&encode_varint(1));
        cell.resize(cell.len() + local_len, 0u8);
        cell.extend_from_slice(&2u32.to_be_bytes()); // overflow page 2
        let cell_pos = page_size - cell.len();
        ov_db[cell_pos..cell_pos + cell.len()].copy_from_slice(&cell);
        ov_db[SQLITE_HEADER_BYTES + 8..SQLITE_HEADER_BYTES + 10]
            .copy_from_slice(&(cell_pos as u16).to_be_bytes());

        // Page 2 points back to page 2 as its next overflow page (cycle!).
        ov_db[page_size..page_size + 4].copy_from_slice(&2u32.to_be_bytes());

        let err = profile_sqlite_seeker(Cursor::new(ov_db.clone()), ov_db.len() as u64)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("cycle"),
            "expected overflow cycle error, got: {err}"
        );
    }

    /// Verifies `is_sqlite_header` and invalid SQLite headers/page sizes are handled safely.
    #[test]
    fn sqlite_header_check_and_invalid_page_size_rejected() {
        let dir = crate::shape::io::canonical_temp_dir()
            .join(format!("glassbox_shape_sqlite_hdr_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("valid.db");
        let fake_path = dir.join("not_sqlite.db");
        std::fs::write(&db_path, build_single_page_sqlite_db()).unwrap();
        std::fs::write(&fake_path, b"not a sqlite database at all").unwrap();

        assert!(is_sqlite_header(&db_path));
        assert!(!is_sqlite_header(&fake_path));

        // Invalid page size (e.g. 777 is not a power of two).
        let mut bad_ps = build_single_page_sqlite_db();
        bad_ps[16..18].copy_from_slice(&777u16.to_be_bytes());
        let err = profile_sqlite_seeker(Cursor::new(bad_ps.clone()), bad_ps.len() as u64)
            .unwrap_err()
            .to_string();
        assert!(err.contains("page size"), "unexpected error: {err}");

        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(&fake_path);
        let _ = std::fs::remove_dir(&dir);
    }

    /// Verifies profiling a SQLite DB inside a `0555` read-only directory succeeds and creates zero sidecar files.
    #[cfg(unix)]
    #[test]
    fn profile_sqlite_in_readonly_0555_directory_creates_zero_sidecars() {
        use std::os::unix::fs::PermissionsExt;

        let dir = crate::shape::io::canonical_temp_dir()
            .join(format!("glassbox_shape_sqlite_ro_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("catalog.sqlite");
        std::fs::write(&db_path, build_single_page_sqlite_db()).unwrap();

        // Lock both file (0444) and parent directory (0555) read-only.
        std::fs::set_permissions(&db_path, std::fs::Permissions::from_mode(0o444)).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o555)).unwrap();

        let result = profile_sqlite(&db_path);
        let entries: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();

        // Restore write permissions before asserting so cleanup always runs.
        let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755));
        let _ = std::fs::set_permissions(&db_path, std::fs::Permissions::from_mode(0o644));
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_dir(&dir);

        let out = result.expect("read-only SQLite profiling must succeed in 0555 directory");
        assert_eq!(out.table_count, 2);
        assert_eq!(out.table_names, vec!["orders", "active_orders"]);
        assert_eq!(
            entries,
            vec!["catalog.sqlite".to_owned()],
            "no -wal, -shm, or -journal sidecars may be created"
        );
    }
}
