//! Module: glassbox-inspect pure-Rust Arrow IPC File, IPC Stream, and Feather v1 FlatBuffers profiler.
//! File: shape/arrow.rs.
//! Responsibility: Validate Apache Arrow IPC Stream `Schema` messages and profile Arrow IPC File (`ARROW1`), IPC Stream (`0xFFFFFFFF`), and Feather v1 (`FEA1`) files into zero-content Table ShapeProfiles without unsafe code.

use crate::shape::ast::{
    AstBudget, CanonicalType, CapHit, ColumnShape, FieldEntry, LeafTelemetry, MagnitudeBand,
    ShapeNode, ShapeProfile, ShapeResult, TabObjectKind, TabShape,
};
use crate::shape::io::ShapeIoError;
#[cfg(test)]
use crate::shape::io::open_regular_readonly;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::{Read, Seek, SeekFrom};
#[cfg(test)]
use std::path::Path;

/// Maximum FlatBuffers message or footer byte length accepted for Arrow / Feather inspection (4 MiB).
pub(crate) const ARROW_MAX_MESSAGE_BYTES: usize = 4 << 20;
/// Maximum seek operations permitted for Arrow IPC File and Feather v1 inspection.
pub(crate) const ARROW_IPC_FILE_MAX_SEEKS: usize = 8;
/// Maximum seek operations permitted when hopping frames in an Arrow IPC Stream.
pub(crate) const ARROW_IPC_STREAM_MAX_SEEKS: usize = 256;
/// Maximum columns decoded per Arrow / Feather schema.
pub(crate) const ARROW_MAX_COLUMNS: usize = crate::shape::ast::MAX_UNIQUE_NODES;
/// Maximum nested `Field.children` depth permitted when validating Arrow schemas.
const ARROW_MAX_FIELD_DEPTH: usize = 64;
/// Maximum `recordBatches` entries row-counted in an Arrow IPC File (`8`-seek budget minus header, trailer, and footer).
const ARROW_IPC_FILE_MAX_ROW_COUNT_BATCHES: usize = 5;
/// Maximum indirect FlatBuffers table, vector, and string validation steps per message or footer.
const MAX_FB_VALIDATION_STEPS: usize = 250_000;

/// Apache Arrow `format/Schema.fbs` `union Type` discriminators (`0..=26`), shared with Wave 2.
pub(crate) const ARROW_TYPE_NONE: u8 = 0;
pub(crate) const ARROW_TYPE_NULL: u8 = 1;
pub(crate) const ARROW_TYPE_INT: u8 = 2;
pub(crate) const ARROW_TYPE_FLOATING_POINT: u8 = 3;
pub(crate) const ARROW_TYPE_BINARY: u8 = 4;
pub(crate) const ARROW_TYPE_UTF8: u8 = 5;
pub(crate) const ARROW_TYPE_BOOL: u8 = 6;
pub(crate) const ARROW_TYPE_DECIMAL: u8 = 7;
pub(crate) const ARROW_TYPE_DATE: u8 = 8;
pub(crate) const ARROW_TYPE_TIME: u8 = 9;
pub(crate) const ARROW_TYPE_TIMESTAMP: u8 = 10;
pub(crate) const ARROW_TYPE_INTERVAL: u8 = 11;
pub(crate) const ARROW_TYPE_LIST: u8 = 12;
pub(crate) const ARROW_TYPE_STRUCT: u8 = 13;
pub(crate) const ARROW_TYPE_UNION: u8 = 14;
pub(crate) const ARROW_TYPE_FIXED_SIZE_BINARY: u8 = 15;
pub(crate) const ARROW_TYPE_FIXED_SIZE_LIST: u8 = 16;
pub(crate) const ARROW_TYPE_MAP: u8 = 17;
pub(crate) const ARROW_TYPE_DURATION: u8 = 18;
pub(crate) const ARROW_TYPE_LARGE_BINARY: u8 = 19;
pub(crate) const ARROW_TYPE_LARGE_UTF8: u8 = 20;
pub(crate) const ARROW_TYPE_LARGE_LIST: u8 = 21;
pub(crate) const ARROW_TYPE_RUN_END_ENCODED: u8 = 22;
pub(crate) const ARROW_TYPE_BINARY_VIEW: u8 = 23;
pub(crate) const ARROW_TYPE_UTF8_VIEW: u8 = 24;
pub(crate) const ARROW_TYPE_LIST_VIEW: u8 = 25;
pub(crate) const ARROW_TYPE_LARGE_LIST_VIEW: u8 = 26;

/// Maximum Arrow FlatBuffers `Type` union discriminator (`LargeListView = 26`).
const ARROW_MAX_TYPE_DISCRIMINATOR: u8 = ARROW_TYPE_LARGE_LIST_VIEW;

/// 6-byte trailing magic identifying an Apache Arrow IPC File.
const ARROW_FILE_MAGIC: &[u8; 6] = b"ARROW1";
/// 8-byte padded leading magic identifying an Apache Arrow IPC File.
const ARROW_FILE_HEADER: &[u8; 8] = b"ARROW1\0\0";
/// Minimum valid byte length for an Arrow IPC File (`8`-byte header + `10`-byte trailer).
const ARROW_FILE_MIN_BYTES: u64 = 18;
/// 4-byte leading and trailing magic identifying a legacy Apache Feather v1 file.
const FEATHER_V1_MAGIC: &[u8; 4] = b"FEA1";
/// Minimum valid byte length for a Feather v1 file (`4`-byte header + `8`-byte trailer).
const FEATHER_V1_MIN_BYTES: u64 = 12;
/// 4-byte Arrow IPC Stream continuation marker (`0xFFFFFFFF`).
const IPC_CONTINUATION_TOKEN: [u8; 4] = [0xFF, 0xFF, 0xFF, 0xFF];

/// Apache Arrow `MessageHeader` union discriminators (`format/Message.fbs`).
const ARROW_MSG_SCHEMA: u8 = 1;
const ARROW_MSG_DICTIONARY_BATCH: u8 = 2;
const ARROW_MSG_RECORD_BATCH: u8 = 3;

/// Fixed byte width of an inline FlatBuffers `Block` struct (`i64 + i32 + 4B pad + i64`).
const ARROW_BLOCK_STRUCT_SIZE: usize = 24;
/// Fixed byte width of an inline FlatBuffers `FieldNode` struct (`i64 + i64`).
const ARROW_FIELD_NODE_STRUCT_SIZE: usize = 16;
/// Fixed byte width of an inline FlatBuffers `Buffer` struct (`i64 + i64`).
const ARROW_BUFFER_STRUCT_SIZE: usize = 16;

/// Apache Feather v1 `fbs::Type` enum discriminators (`0..=18`).
const FEATHER_TYPE_BOOL: u8 = 0;
const FEATHER_TYPE_INT8: u8 = 1;
const FEATHER_TYPE_INT16: u8 = 2;
const FEATHER_TYPE_INT32: u8 = 3;
const FEATHER_TYPE_INT64: u8 = 4;
const FEATHER_TYPE_UINT8: u8 = 5;
const FEATHER_TYPE_UINT16: u8 = 6;
const FEATHER_TYPE_UINT32: u8 = 7;
const FEATHER_TYPE_UINT64: u8 = 8;
const FEATHER_TYPE_FLOAT: u8 = 9;
const FEATHER_TYPE_DOUBLE: u8 = 10;
const FEATHER_TYPE_UTF8: u8 = 11;
const FEATHER_TYPE_BINARY: u8 = 12;
const FEATHER_TYPE_CATEGORY: u8 = 13;
const FEATHER_TYPE_TIMESTAMP: u8 = 14;
const FEATHER_TYPE_DATE: u8 = 15;
const FEATHER_TYPE_TIME: u8 = 16;
const FEATHER_TYPE_LARGE_UTF8: u8 = 17;
const FEATHER_TYPE_LARGE_BINARY: u8 = 18;
/// Maximum recognized Feather v1 `Type` discriminator (`LARGE_BINARY = 18`).
const FEATHER_MAX_TYPE_DISCRIMINATOR: u8 = FEATHER_TYPE_LARGE_BINARY;

/// Apache Feather v1 `TypeMetadata` union discriminators (`1..=4`).
const FEATHER_META_CATEGORY: u8 = 1;
const FEATHER_META_TIMESTAMP: u8 = 2;
const FEATHER_META_DATE: u8 = 3;
const FEATHER_META_TIME: u8 = 4;

/// Arrow / Feather container variant detected from byte signatures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArrowFormatKind {
    IpcFile,
    IpcStream,
    FeatherV1,
}

/// Structured output returned by the pure-Rust Arrow IPC / Feather table profiler.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ArrowShapeOutput {
    pub(crate) shape: ShapeResult,
    pub(crate) format: ArrowFormatKind,
    pub(crate) rows: Option<u64>,
    pub(crate) record_batches: Option<u64>,
    pub(crate) column_names: Vec<String>,
    pub(crate) partial_cap_exceeded: bool,
}

/// Typed failure surface for Arrow IPC File, Arrow IPC Stream, and Feather v1 profiling.
#[derive(Debug)]
pub(crate) enum ArrowProfileError {
    /// Invalid or truncated IPC File / Feather v1 trailer, zero or out-of-bounds declared footer
    /// length, or malformed FlatBuffers `Footer` / Feather v1 `CTable` structure, schema, or blocks.
    FooterMalformed(String),
    /// Declared IPC File footer, Feather v1 `CTable`, or IPC Stream metadata exceeds the `4 MiB`
    /// metadata cap, or a fatal footer/schema read hits the byte cap.
    MetadataCapExceeded(String),
    /// Malformed IPC Stream or IPC File encapsulated message framing, invalid `Schema` /
    /// `RecordBatch` / `DictionaryBatch`, out-of-bounds `Buffer` span, or unindexed frame gap.
    IpcMalformed(String),
    /// Fatal seek or byte budget violation from the bounded seekable I/O seam.
    SeekBudgetExceeded(ShapeIoError),
    /// Underlying regular-file open or I/O read/seek failure.
    Io(ShapeIoError),
}

impl ArrowProfileError {
    /// Returns the stable diagnostic code corresponding to this Arrow/Feather profiling failure.
    ///
    /// Accepts `&self`. Returns `"arrow_footer_malformed"`, `"metadata_cap_exceeded"`,
    /// `"arrow_ipc_malformed"`, or `"shape_scan_cap_exceeded"`. Performs no I/O and cannot fail.
    pub(crate) fn diagnostic_code(&self) -> &'static str {
        match self {
            Self::FooterMalformed(_) => "arrow_footer_malformed",
            Self::MetadataCapExceeded(_) => "metadata_cap_exceeded",
            Self::IpcMalformed(_) => "arrow_ipc_malformed",
            Self::SeekBudgetExceeded(_) => "shape_scan_cap_exceeded",
            Self::Io(_) => "arrow_ipc_malformed",
        }
    }
}

impl std::fmt::Display for ArrowProfileError {
    /// Formats a content-free diagnostic message describing the Arrow/Feather failure.
    ///
    /// Accepts `&self` and a formatter. Returns `std::fmt::Result`. Never leaks data values.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::FooterMalformed(msg)
            | Self::MetadataCapExceeded(msg)
            | Self::IpcMalformed(msg) => f.write_str(msg),
            Self::SeekBudgetExceeded(err) | Self::Io(err) => std::fmt::Display::fmt(err, f),
        }
    }
}

impl std::error::Error for ArrowProfileError {
    /// Returns the underlying [`ShapeIoError`] source for I/O or seek-budget failures.
    ///
    /// Accepts `&self`. Returns `Some(err)` for `SeekBudgetExceeded` and `Io`, or `None` for
    /// format/cap errors. Performs no I/O and cannot fail.
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::SeekBudgetExceeded(err) | Self::Io(err) => Some(err),
            Self::FooterMalformed(_) | Self::MetadataCapExceeded(_) | Self::IpcMalformed(_) => None,
        }
    }
}

impl From<std::io::Error> for ArrowProfileError {
    /// Wraps a raw [`std::io::Error`] into [`ArrowProfileError::Io`].
    ///
    /// Accepts `err: std::io::Error`. Returns `ArrowProfileError::Io(ShapeIoError::Io(err))`.
    fn from(err: std::io::Error) -> Self {
        Self::Io(ShapeIoError::Io(err))
    }
}

/// Maps a [`ShapeIoError`] from an IPC File or Feather v1 trailer/footer read to [`ArrowProfileError`].
///
/// Accepts `err`. Maps `SeekByteBudgetExceeded` to [`ArrowProfileError::MetadataCapExceeded`],
/// `SeekCountBudgetExceeded` to [`ArrowProfileError::SeekBudgetExceeded`], `OutOfBounds` to
/// [`ArrowProfileError::FooterMalformed`], and all other I/O failures to [`ArrowProfileError::Io`].
fn map_footer_io_error(err: ShapeIoError) -> ArrowProfileError {
    match err {
        ShapeIoError::SeekByteBudgetExceeded { cap } => ArrowProfileError::MetadataCapExceeded(
            format!("Arrow/Feather footer metadata exceeded {cap}-byte cap"),
        ),
        ShapeIoError::SeekCountBudgetExceeded { .. } => ArrowProfileError::SeekBudgetExceeded(err),
        ShapeIoError::OutOfBounds { .. } => ArrowProfileError::FooterMalformed(err.to_string()),
        other => ArrowProfileError::Io(other),
    }
}

/// Maps a [`ShapeIoError`] from an IPC Stream or IPC File message scan to [`ArrowProfileError`].
///
/// Accepts `err` and `byte_cap_is_metadata_cap` (`true` when reading a required Message 0 schema).
/// Maps fatal schema byte caps to [`ArrowProfileError::MetadataCapExceeded`], other seek/byte
/// caps to [`ArrowProfileError::SeekBudgetExceeded`], `OutOfBounds` to
/// [`ArrowProfileError::IpcMalformed`], and all other I/O failures to [`ArrowProfileError::Io`].
fn map_ipc_io_error(err: ShapeIoError, byte_cap_is_metadata_cap: bool) -> ArrowProfileError {
    match err {
        ShapeIoError::SeekByteBudgetExceeded { cap } if byte_cap_is_metadata_cap => {
            ArrowProfileError::MetadataCapExceeded(format!(
                "Arrow IPC metadata read exceeded {cap}-byte cap"
            ))
        }
        ShapeIoError::SeekByteBudgetExceeded { .. }
        | ShapeIoError::SeekCountBudgetExceeded { .. } => {
            ArrowProfileError::SeekBudgetExceeded(err)
        }
        ShapeIoError::OutOfBounds { .. } => ArrowProfileError::IpcMalformed(err.to_string()),
        other => ArrowProfileError::Io(other),
    }
}

/// Reads a little-endian `u16` at `offset` within `buf` with explicit bounds checking.
///
/// Accepts a byte slice and byte offset. Returns `Some(u16)` when `offset..offset + 2`
/// lies inside `buf`, or `None` otherwise. Never panics and uses zero unsafe code.
fn read_u16_le(buf: &[u8], offset: usize) -> Option<u16> {
    let bytes: [u8; 2] = buf.get(offset..offset.checked_add(2)?)?.try_into().ok()?;
    Some(u16::from_le_bytes(bytes))
}

/// Reads a little-endian `u32` at `offset` within `buf` with explicit bounds checking.
///
/// Accepts a byte slice and byte offset. Returns `Some(u32)` when `offset..offset + 4`
/// lies inside `buf`, or `None` otherwise. Never panics and uses zero unsafe code.
fn read_u32_le(buf: &[u8], offset: usize) -> Option<u32> {
    let bytes: [u8; 4] = buf.get(offset..offset.checked_add(4)?)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

/// Reads a little-endian `i16` at `offset` within `buf` with explicit bounds checking.
///
/// Accepts a byte slice and byte offset. Returns `Some(i16)` when `offset..offset + 2`
/// lies inside `buf`, or `None` otherwise. Never panics and uses zero unsafe code.
fn read_i16_le(buf: &[u8], offset: usize) -> Option<i16> {
    let bytes: [u8; 2] = buf.get(offset..offset.checked_add(2)?)?.try_into().ok()?;
    Some(i16::from_le_bytes(bytes))
}

/// Reads a little-endian `i32` at `offset` within `buf` with explicit bounds checking.
///
/// Accepts a byte slice and byte offset. Returns `Some(i32)` when `offset..offset + 4`
/// lies inside `buf`, or `None` otherwise. Never panics and uses zero unsafe code.
fn read_i32_le(buf: &[u8], offset: usize) -> Option<i32> {
    let bytes: [u8; 4] = buf.get(offset..offset.checked_add(4)?)?.try_into().ok()?;
    Some(i32::from_le_bytes(bytes))
}

/// Reads a little-endian `i64` at `offset` within `buf` with explicit bounds checking.
///
/// Accepts a byte slice and byte offset. Returns `Some(i64)` when `offset..offset + 8`
/// lies inside `buf`, or `None` otherwise. Never panics and uses zero unsafe code.
fn read_i64_le(buf: &[u8], offset: usize) -> Option<i64> {
    let bytes: [u8; 8] = buf.get(offset..offset.checked_add(8)?)?.try_into().ok()?;
    Some(i64::from_le_bytes(bytes))
}

/// Validates a FlatBuffers table header at `table_pos` and returns `(vtable_pos, vtable_len, table_len)`.
///
/// Accepts the backing byte slice and table byte offset. Returns `Some((vtable_pos,
/// vtable_len, table_len))` when the soffset, vtable slice, and inline table slice
/// all lie within `buf` with valid alignment/lengths, or `None` on any corruption.
/// Performs no I/O and uses zero unsafe code.
fn validate_fb_table(buf: &[u8], table_pos: usize) -> Option<(usize, usize, usize)> {
    let vtable_rel = read_i32_le(buf, table_pos)?;
    let vtable_pos_i64 = i64::try_from(table_pos)
        .ok()?
        .checked_sub(i64::from(vtable_rel))?;
    let vtable_pos = usize::try_from(vtable_pos_i64).ok()?;
    let vtable_len = usize::from(read_u16_le(buf, vtable_pos)?);
    let table_len = usize::from(read_u16_le(buf, vtable_pos.checked_add(2)?)?);
    if vtable_len < 4 || !vtable_len.is_multiple_of(2) || table_len < 4 {
        return None;
    }
    let vtable_end = vtable_pos.checked_add(vtable_len)?;
    let table_end = table_pos.checked_add(table_len)?;
    if vtable_end > buf.len() || table_end > buf.len() {
        return None;
    }
    Some((vtable_pos, vtable_len, table_len))
}

/// Resolves and width-checks the byte offset of one FlatBuffers field slot inside a validated table.
///
/// Accepts `buf`, `table_pos`, validated `(vtable_pos, vtable_len, object_size)`,
/// the vtable slot byte offset (`4 + 2 * field_index`), and the field's exact
/// byte width `field_width`. Returns `Some(Some(field_pos))` when present with
/// `rel >= 4`, `rel + field_width <= object_size`, and `field_pos + field_width <= buf.len()`;
/// `Some(None)` when omitted (default); or `None` on any overlap or out-of-bounds corruption.
/// Performs no I/O and uses zero unsafe code.
fn fb_field_pos(
    buf: &[u8],
    table_pos: usize,
    vtable_pos: usize,
    vtable_len: usize,
    object_size: usize,
    vtable_slot: usize,
    field_width: usize,
) -> Option<Option<usize>> {
    if vtable_slot.checked_add(2)? > vtable_len {
        return Some(None);
    }
    let rel = usize::from(read_u16_le(buf, vtable_pos.checked_add(vtable_slot)?)?);
    if rel == 0 {
        return Some(None);
    }
    if rel < 4 || rel.checked_add(field_width)? > object_size {
        return None;
    }
    let field_pos = table_pos.checked_add(rel)?;
    if field_pos.checked_add(field_width)? > buf.len() {
        return None;
    }
    Some(Some(field_pos))
}

/// Computes the FlatBuffers work-budget step cost for a string of `byte_len` bytes.
///
/// Accepts the string's byte length. Returns at least `1` step plus `1` step per
/// 64 bytes so oversized or aliased strings are charged proportionally before UTF-8
/// validation or allocation. Performs no I/O and cannot fail.
fn fb_string_work_steps(byte_len: usize) -> usize {
    1usize.saturating_add(byte_len / 64)
}

/// Cumulative FlatBuffers validation work counter shared across all buffers of one file or stream.
#[derive(Debug)]
struct FbWorkBudget {
    remaining_steps: usize,
}

impl FbWorkBudget {
    /// Creates a new cumulative FlatBuffers work budget initialized to [`MAX_FB_VALIDATION_STEPS`].
    ///
    /// Accepts no parameters. Returns a fresh [`FbWorkBudget`]. Performs no I/O and cannot fail.
    fn new() -> Self {
        Self {
            remaining_steps: MAX_FB_VALIDATION_STEPS,
        }
    }

    /// Consumes `steps` validation units, returning `false` when insufficient budget remains.
    ///
    /// Accepts `&mut self` and `steps`. Decrements `remaining_steps` when `remaining_steps >= steps`
    /// and returns `true`; otherwise sets `remaining_steps = 0` and returns `false`.
    /// Performs no I/O and cannot fail.
    fn charge_steps(&mut self, steps: usize) -> bool {
        if self.remaining_steps < steps {
            self.remaining_steps = 0;
            return false;
        }
        self.remaining_steps -= steps;
        true
    }

    /// Consumes one validation step, returning `false` when exhausted.
    ///
    /// Accepts `&mut self`. Returns `true` when at least one step remained, `false` otherwise.
    /// Performs no I/O and cannot fail.
    fn charge_step(&mut self) -> bool {
        self.charge_steps(1)
    }

    /// Creates a buffer-scoped validation context borrowing this work budget with fresh empty memos.
    ///
    /// Accepts `&mut self`. Returns an [`FbValidationBudget`] whose offset-keyed memoization sets
    /// are scoped strictly to a single FlatBuffers buffer (`&[u8]`) so numeric offsets can never
    /// leak across footer and message buffers. Performs no I/O and cannot fail.
    fn for_buffer(&mut self) -> FbValidationBudget<'_> {
        FbValidationBudget {
            work: self,
            validated_metadata_vecs: HashSet::new(),
            validated_tables: HashSet::new(),
        }
    }
}

/// Buffer-scoped FlatBuffers validation context combining a shared [`FbWorkBudget`] with per-buffer memos.
#[derive(Debug)]
struct FbValidationBudget<'a> {
    work: &'a mut FbWorkBudget,
    validated_metadata_vecs: HashSet<usize>,
    validated_tables: HashSet<usize>,
}

impl FbValidationBudget<'_> {
    /// Consumes one validation step from the underlying cumulative [`FbWorkBudget`].
    ///
    /// Accepts `&mut self`. Returns `true` when budget remained, `false` when exhausted.
    /// Performs no I/O and cannot fail.
    fn charge_step(&mut self) -> bool {
        self.work.charge_step()
    }

    /// Consumes `steps` validation units from the underlying cumulative [`FbWorkBudget`].
    ///
    /// Accepts `&mut self` and `steps`. Returns `true` when sufficient budget remained,
    /// `false` when exhausted. Performs no I/O and cannot fail.
    fn charge_steps(&mut self, steps: usize) -> bool {
        self.work.charge_steps(steps)
    }
}

/// Unified bounded `Read + Seek` reader enforcing exact byte and seek caps without rewind seeks.
///
/// Tracks `pos`, cumulative metadata `bytes_read <= max_bytes`, and explicit `seeks <= max_seeks`
/// starting from any already-read leading magic offset (for example offset `4` after peeking
/// magic bytes in `profile_arrow_seeker`), with zero read-ahead buffering.
struct ArrowSeekReader<R> {
    inner: R,
    file_len: u64,
    pos: u64,
    max_bytes: u64,
    bytes_read: u64,
    max_seeks: usize,
    seeks: usize,
}

impl<R: Read + Seek> ArrowSeekReader<R> {
    /// Creates a bounded seek reader initialized at `pos` with `bytes_read` and `seeks` already consumed.
    ///
    /// Accepts `inner`, `file_len`, current byte `pos`, prior `bytes_read`, `max_bytes` ceiling,
    /// prior `seeks`, and `max_seeks` ceiling. Returns a fresh [`ArrowSeekReader`]. Performs no I/O.
    fn new_at_offset(
        inner: R,
        file_len: u64,
        pos: u64,
        bytes_read: u64,
        max_bytes: u64,
        seeks: usize,
        max_seeks: usize,
    ) -> Self {
        Self {
            inner,
            file_len,
            pos,
            max_bytes,
            bytes_read,
            max_seeks,
            seeks,
        }
    }

    /// Returns the current logical byte position in the stream.
    ///
    /// Accepts `&self`. Returns `pos`. Performs no I/O and cannot fail.
    fn position(&self) -> u64 {
        self.pos
    }

    /// Returns the declared total file byte length.
    ///
    /// Accepts `&self`. Returns `file_len`. Performs no I/O and cannot fail.
    fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Returns the remaining bytes between `pos` and `file_len`.
    ///
    /// Accepts `&self`. Returns `file_len.saturating_sub(pos)`. Performs no I/O and cannot fail.
    fn remaining(&self) -> u64 {
        self.file_len.saturating_sub(self.pos)
    }

    /// Returns the remaining cumulative metadata byte budget.
    ///
    /// Accepts `&self`. Returns `max_bytes.saturating_sub(bytes_read)`. Performs no I/O and cannot fail.
    fn remaining_bytes_budget(&self) -> u64 {
        self.max_bytes.saturating_sub(self.bytes_read)
    }

    /// Seeks explicitly to `offset` within `file_len`, charging `1` seek against `max_seeks`.
    ///
    /// Accepts `&mut self` and target byte `offset`. Returns `Ok(())` or
    /// [`ShapeIoError::OutOfBounds`], [`ShapeIoError::SeekCountBudgetExceeded`], or I/O error.
    fn seek_to(&mut self, offset: u64) -> Result<(), ShapeIoError> {
        if offset > self.file_len {
            return Err(ShapeIoError::OutOfBounds {
                offset,
                len: 0,
                file_len: self.file_len,
            });
        }
        if self.seeks >= self.max_seeks {
            return Err(ShapeIoError::SeekCountBudgetExceeded {
                cap: self.max_seeks,
            });
        }
        self.inner.seek(SeekFrom::Start(offset))?;
        self.seeks += 1;
        self.pos = offset;
        Ok(())
    }

    /// Reads exactly `buf.len()` bytes sequentially from `pos` with zero seeks and zero read-ahead.
    ///
    /// Accepts `&mut self` and destination slice `buf`. Validates file bounds and `max_bytes`
    /// before reading. Returns `Ok(())` or a [`ShapeIoError`].
    fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), ShapeIoError> {
        let len = buf.len();
        let end = self
            .pos
            .checked_add(len as u64)
            .ok_or(ShapeIoError::OutOfBounds {
                offset: self.pos,
                len,
                file_len: self.file_len,
            })?;
        if end > self.file_len {
            return Err(ShapeIoError::OutOfBounds {
                offset: self.pos,
                len,
                file_len: self.file_len,
            });
        }
        let next_bytes = self.bytes_read.checked_add(len as u64).ok_or(
            ShapeIoError::SeekByteBudgetExceeded {
                cap: self.max_bytes,
            },
        )?;
        if next_bytes > self.max_bytes {
            return Err(ShapeIoError::SeekByteBudgetExceeded {
                cap: self.max_bytes,
            });
        }
        if len > 0 {
            self.inner.read_exact(buf)?;
            self.pos = end;
            self.bytes_read = next_bytes;
        }
        Ok(())
    }

    /// Allocates and reads exactly `len` sequential bytes from `pos` after validating bounds and byte budget.
    ///
    /// Accepts `&mut self` and exact byte count `len`. Validates bounds and `max_bytes`
    /// before allocating `vec![0u8; len]`. Returns the read bytes or a [`ShapeIoError`].
    fn read_exact_vec(&mut self, len: usize) -> Result<Vec<u8>, ShapeIoError> {
        let end = self
            .pos
            .checked_add(len as u64)
            .ok_or(ShapeIoError::OutOfBounds {
                offset: self.pos,
                len,
                file_len: self.file_len,
            })?;
        if end > self.file_len {
            return Err(ShapeIoError::OutOfBounds {
                offset: self.pos,
                len,
                file_len: self.file_len,
            });
        }
        let next_bytes = self.bytes_read.checked_add(len as u64).ok_or(
            ShapeIoError::SeekByteBudgetExceeded {
                cap: self.max_bytes,
            },
        )?;
        if next_bytes > self.max_bytes {
            return Err(ShapeIoError::SeekByteBudgetExceeded {
                cap: self.max_bytes,
            });
        }
        let mut buf = vec![0u8; len];
        if len > 0 {
            self.inner.read_exact(&mut buf)?;
            self.pos = end;
            self.bytes_read = next_bytes;
        }
        Ok(buf)
    }

    /// Seeks to `offset` and reads exact `buf.len()` bytes in one seek operation.
    ///
    /// Accepts `&mut self`, `offset`, and `buf`. Validates bounds, seek cap, and byte cap
    /// before seeking. Returns `Ok(())` or a [`ShapeIoError`].
    fn seek_and_read_into(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), ShapeIoError> {
        let len = buf.len();
        let end = offset
            .checked_add(len as u64)
            .ok_or(ShapeIoError::OutOfBounds {
                offset,
                len,
                file_len: self.file_len,
            })?;
        if end > self.file_len {
            return Err(ShapeIoError::OutOfBounds {
                offset,
                len,
                file_len: self.file_len,
            });
        }
        let next_bytes = self.bytes_read.checked_add(len as u64).ok_or(
            ShapeIoError::SeekByteBudgetExceeded {
                cap: self.max_bytes,
            },
        )?;
        if next_bytes > self.max_bytes {
            return Err(ShapeIoError::SeekByteBudgetExceeded {
                cap: self.max_bytes,
            });
        }
        self.seek_to(offset)?;
        self.read_exact(buf)
    }

    /// Seeks to `offset` and reads an exact `len`-byte vector in one seek operation.
    ///
    /// Accepts `&mut self`, `offset`, and `len`. Validates bounds, seek cap, and byte cap
    /// before seeking or allocating. Returns the read bytes or a [`ShapeIoError`].
    fn seek_and_read_vec(&mut self, offset: u64, len: usize) -> Result<Vec<u8>, ShapeIoError> {
        let end = offset
            .checked_add(len as u64)
            .ok_or(ShapeIoError::OutOfBounds {
                offset,
                len,
                file_len: self.file_len,
            })?;
        if end > self.file_len {
            return Err(ShapeIoError::OutOfBounds {
                offset,
                len,
                file_len: self.file_len,
            });
        }
        let next_bytes = self.bytes_read.checked_add(len as u64).ok_or(
            ShapeIoError::SeekByteBudgetExceeded {
                cap: self.max_bytes,
            },
        )?;
        if next_bytes > self.max_bytes {
            return Err(ShapeIoError::SeekByteBudgetExceeded {
                cap: self.max_bytes,
            });
        }
        self.seek_to(offset)?;
        self.read_exact_vec(len)
    }

    /// Skips `len` payload bytes via `SeekFrom::Start(pos + len)` without charging `bytes_read`.
    ///
    /// Accepts `&mut self` and byte count `len`. Validates `pos + len <= file_len` and
    /// `seeks < max_seeks`, issues `1` seek when `len > 0`, and touches zero payload bytes.
    /// Returns `Ok(())` or a [`ShapeIoError`].
    fn skip_payload(&mut self, len: u64) -> Result<(), ShapeIoError> {
        let target = self.pos.checked_add(len).ok_or(ShapeIoError::OutOfBounds {
            offset: self.pos,
            len: usize::try_from(len).unwrap_or(usize::MAX),
            file_len: self.file_len,
        })?;
        if target > self.file_len {
            return Err(ShapeIoError::OutOfBounds {
                offset: self.pos,
                len: usize::try_from(len).unwrap_or(usize::MAX),
                file_len: self.file_len,
            });
        }
        if len == 0 {
            return Ok(());
        }
        self.seek_to(target)
    }
}

/// Validates a FlatBuffers NUL-terminated string at `uoffset_pos` (`rel >= 4`, `[u32 len][bytes][0x00]` within `buf`).
///
/// Accepts `buf`, the byte offset of the `u32` relative string offset inside a table, and
/// mutable [`FbValidationBudget`]. Reads the length first, charges work proportional to
/// string length, and returns `true` only when the string length, payload bytes, and trailing
/// FlatBuffers NUL terminator (`buf[data_start + str_len] == 0`) all lie strictly within `buf`.
/// Performs no I/O and uses zero unsafe code.
fn validate_fb_string_at(
    buf: &[u8],
    uoffset_pos: usize,
    budget: &mut FbValidationBudget<'_>,
) -> bool {
    let Some(rel) = read_u32_le(buf, uoffset_pos).map(|v| v as usize) else {
        return false;
    };
    if rel < 4 {
        return false;
    }
    let Some(str_pos) = uoffset_pos.checked_add(rel) else {
        return false;
    };
    let Some(str_len) = read_u32_le(buf, str_pos).map(|v| v as usize) else {
        return false;
    };
    if !budget.charge_steps(fb_string_work_steps(str_len)) {
        return false;
    }
    let Some(data_start) = str_pos.checked_add(4) else {
        return false;
    };
    let Some(nul_pos) = data_start.checked_add(str_len) else {
        return false;
    };
    buf.get(nul_pos) == Some(&0)
}

/// Validates an Apache Arrow FlatBuffers `KeyValue` table (`key: string`, `value: string`).
///
/// Accepts `buf`, table byte offset `kv_pos`, and mutable [`FbValidationBudget`].
/// Charges 1 step on EVERY traversed reference BEFORE consulting `budget.validated_tables`,
/// and returns `true` when the table header and any present `key` / `value` strings are valid
/// NUL-terminated FlatBuffers strings within `buf`. Performs no I/O and uses zero unsafe code.
fn validate_fb_key_value_table(
    buf: &[u8],
    kv_pos: usize,
    budget: &mut FbValidationBudget<'_>,
) -> bool {
    if !budget.charge_step() {
        return false;
    }
    if budget.validated_tables.contains(&kv_pos) {
        return true;
    }
    let Some((vtable_pos, vtable_len, object_size)) = validate_fb_table(buf, kv_pos) else {
        return false;
    };
    for slot in [4usize, 6usize] {
        match fb_field_pos(buf, kv_pos, vtable_pos, vtable_len, object_size, slot, 4) {
            Some(Some(str_uoff)) => {
                if !validate_fb_string_at(buf, str_uoff, budget) {
                    return false;
                }
            }
            Some(None) => {}
            None => return false,
        }
    }
    budget.validated_tables.insert(kv_pos);
    true
}

/// Validates a FlatBuffers `[KeyValue]` `custom_metadata` vector at `meta_uoff_pos` with buffer-scoped memoization.
///
/// Accepts `buf`, the byte offset of the `u32` vector uoffset inside `Schema`, `Field`,
/// `Message`, or `Footer`, and mutable [`FbValidationBudget`]. Charges 1 step on EVERY
/// traversed reference BEFORE checking `budget.validated_metadata_vecs`, memoizing `vec_pos`
/// strictly within the current buffer so shared `custom_metadata` vectors validate their
/// entries once while DAG fan-in still consumes work budget. Returns `true` when valid within
/// `buf` and step budget, `false` otherwise. Performs no I/O and uses zero unsafe code.
fn validate_fb_custom_metadata_vec(
    buf: &[u8],
    meta_uoff_pos: usize,
    budget: &mut FbValidationBudget<'_>,
) -> bool {
    if !budget.charge_step() {
        return false;
    }
    let Some(vec_rel) = read_u32_le(buf, meta_uoff_pos).map(|v| v as usize) else {
        return false;
    };
    if vec_rel < 4 {
        return false;
    }
    let Some(vec_pos) = meta_uoff_pos.checked_add(vec_rel) else {
        return false;
    };
    if !budget.validated_metadata_vecs.insert(vec_pos) {
        return true;
    }
    let Some(vec_len) = read_u32_le(buf, vec_pos).map(|v| v as usize) else {
        return false;
    };
    if vec_len > ARROW_MAX_COLUMNS {
        return false;
    }
    let Some(vec_bytes) = vec_len.checked_mul(4) else {
        return false;
    };
    let Some(vec_data_pos) = vec_pos.checked_add(4) else {
        return false;
    };
    let Some(vec_end) = vec_data_pos.checked_add(vec_bytes) else {
        return false;
    };
    if vec_end > buf.len() {
        return false;
    }
    for index in 0..vec_len {
        let Some(elem_pos) = vec_data_pos.checked_add(index * 4) else {
            return false;
        };
        let Some(elem_rel) = read_u32_le(buf, elem_pos).map(|v| v as usize) else {
            return false;
        };
        if elem_rel < 4 {
            return false;
        }
        let Some(kv_pos) = elem_pos.checked_add(elem_rel) else {
            return false;
        };
        if !validate_fb_key_value_table(buf, kv_pos, budget) {
            return false;
        }
    }
    true
}

/// Validates an Apache Arrow FlatBuffers `Int` table (`bitWidth: i32`, `is_signed: bool`).
///
/// Accepts `buf`, `pos`, and mutable [`FbValidationBudget`]. Charges 1 step and returns
/// `true` when the table header and any present scalar slot widths lie within `object_size`
/// and `buf`. Performs no I/O and uses zero unsafe code.
fn validate_fb_int_table(buf: &[u8], pos: usize, budget: &mut FbValidationBudget<'_>) -> bool {
    if !budget.charge_step() {
        return false;
    }
    let Some((vt, vtl, obj)) = validate_fb_table(buf, pos) else {
        return false;
    };
    fb_field_pos(buf, pos, vt, vtl, obj, 4, 4).is_some()
        && fb_field_pos(buf, pos, vt, vtl, obj, 6, 1).is_some()
}

/// Validates an Apache Arrow FlatBuffers `DictionaryEncoding` table (`id`, `indexType`, `isOrdered`, `dictionaryKind`).
///
/// Accepts `buf`, `dict_pos`, and mutable [`FbValidationBudget`]. Charges 1 step BEFORE
/// consulting `budget.validated_tables`. Returns `true` when the table header, scalar slot
/// widths, and optional `indexType` (`Int`) subtable are all valid within `buf`. Performs no
/// I/O and uses zero unsafe code.
fn validate_fb_dictionary_encoding(
    buf: &[u8],
    dict_pos: usize,
    budget: &mut FbValidationBudget<'_>,
) -> bool {
    if !budget.charge_step() {
        return false;
    }
    if budget.validated_tables.contains(&dict_pos) {
        return true;
    }
    let Some((vt, vtl, obj)) = validate_fb_table(buf, dict_pos) else {
        return false;
    };
    if fb_field_pos(buf, dict_pos, vt, vtl, obj, 4, 8).is_none()
        || fb_field_pos(buf, dict_pos, vt, vtl, obj, 8, 1).is_none()
        || fb_field_pos(buf, dict_pos, vt, vtl, obj, 10, 2).is_none()
    {
        return false;
    }
    let valid = match fb_field_pos(buf, dict_pos, vt, vtl, obj, 6, 4) {
        Some(Some(idx_uoff_pos)) => {
            let Some(rel) = read_u32_le(buf, idx_uoff_pos).map(|v| v as usize) else {
                return false;
            };
            if rel < 4 {
                return false;
            }
            let Some(idx_pos) = idx_uoff_pos.checked_add(rel) else {
                return false;
            };
            validate_fb_int_table(buf, idx_pos, budget)
        }
        Some(None) => true,
        None => false,
    };
    if valid {
        budget.validated_tables.insert(dict_pos);
    }
    valid
}

/// Validates an Apache Arrow FlatBuffers `Field.type` union subtable according to `type_type` ([B5]).
///
/// Accepts `buf`, `type_type` (`0..=26`), `type_pos`, and mutable [`FbValidationBudget`].
/// Validates the table header plus all type-specific inline scalar slot widths and indirect
/// references (`Union.typeIds` `[i32]` vector and `Timestamp.timezone` NUL-terminated string).
/// Returns `true` when valid within `buf` and step budget, `false` otherwise. Performs no I/O
/// and uses zero unsafe code.
fn validate_fb_arrow_type_table(
    buf: &[u8],
    type_type: u8,
    type_pos: usize,
    budget: &mut FbValidationBudget<'_>,
) -> bool {
    if !budget.charge_step() {
        return false;
    }
    let Some((vt, vtl, obj)) = validate_fb_table(buf, type_pos) else {
        return false;
    };
    match type_type {
        // Int (2): bitWidth (i32, slot 0), is_signed (bool, slot 1).
        ARROW_TYPE_INT => validate_fb_int_table(buf, type_pos, budget),
        // FloatingPoint (3), Date (8), Interval (11), Duration (18): single i16 enum at slot 0.
        ARROW_TYPE_FLOATING_POINT | ARROW_TYPE_DATE | ARROW_TYPE_INTERVAL | ARROW_TYPE_DURATION => {
            fb_field_pos(buf, type_pos, vt, vtl, obj, 4, 2).is_some()
        }
        // Decimal (7): precision (i32, slot 0), scale (i32, slot 1), bitWidth (i32, slot 2).
        ARROW_TYPE_DECIMAL => {
            fb_field_pos(buf, type_pos, vt, vtl, obj, 4, 4).is_some()
                && fb_field_pos(buf, type_pos, vt, vtl, obj, 6, 4).is_some()
                && fb_field_pos(buf, type_pos, vt, vtl, obj, 8, 4).is_some()
        }
        // FixedSizeBinary (15: byteWidth i32), FixedSizeList (16: listSize i32) at slot 0.
        ARROW_TYPE_FIXED_SIZE_BINARY | ARROW_TYPE_FIXED_SIZE_LIST => {
            fb_field_pos(buf, type_pos, vt, vtl, obj, 4, 4).is_some()
        }
        // Time (9): unit (i16, slot 0), bitWidth (i32, slot 1).
        ARROW_TYPE_TIME => {
            fb_field_pos(buf, type_pos, vt, vtl, obj, 4, 2).is_some()
                && fb_field_pos(buf, type_pos, vt, vtl, obj, 6, 4).is_some()
        }
        // Timestamp (10): unit (i16, slot 0), optional timezone (string, slot 1).
        ARROW_TYPE_TIMESTAMP => {
            if fb_field_pos(buf, type_pos, vt, vtl, obj, 4, 2).is_none() {
                return false;
            }
            match fb_field_pos(buf, type_pos, vt, vtl, obj, 6, 4) {
                Some(Some(tz_uoff_pos)) => validate_fb_string_at(buf, tz_uoff_pos, budget),
                Some(None) => true,
                None => false,
            }
        }
        // Union (14): mode (i16, slot 0), optional typeIds ([i32], slot 1).
        ARROW_TYPE_UNION => {
            if fb_field_pos(buf, type_pos, vt, vtl, obj, 4, 2).is_none() {
                return false;
            }
            match fb_field_pos(buf, type_pos, vt, vtl, obj, 6, 4) {
                Some(Some(ids_uoff_pos)) => {
                    if !budget.charge_step() {
                        return false;
                    }
                    let Some(vec_rel) = read_u32_le(buf, ids_uoff_pos).map(|v| v as usize) else {
                        return false;
                    };
                    if vec_rel < 4 {
                        return false;
                    }
                    let Some(vec_pos) = ids_uoff_pos.checked_add(vec_rel) else {
                        return false;
                    };
                    let Some(vec_len) = read_u32_le(buf, vec_pos).map(|v| v as usize) else {
                        return false;
                    };
                    if vec_len > ARROW_MAX_COLUMNS {
                        return false;
                    }
                    let Some(vec_bytes) = vec_len.checked_mul(4) else {
                        return false;
                    };
                    let Some(vec_end) = vec_pos
                        .checked_add(4)
                        .and_then(|p| p.checked_add(vec_bytes))
                    else {
                        return false;
                    };
                    vec_end <= buf.len()
                }
                Some(None) => true,
                None => false,
            }
        }
        // Map (17): keysSorted (bool, slot 0).
        ARROW_TYPE_MAP => fb_field_pos(buf, type_pos, vt, vtl, obj, 4, 1).is_some(),
        // Empty-field Arrow type tables (Null, Binary, Utf8, Bool, List, Struct, Large*,
        // RunEndEncoded, BinaryView, Utf8View, ListView, LargeListView, or None).
        ARROW_TYPE_NONE
        | ARROW_TYPE_NULL
        | ARROW_TYPE_BINARY
        | ARROW_TYPE_UTF8
        | ARROW_TYPE_BOOL
        | ARROW_TYPE_LIST
        | ARROW_TYPE_STRUCT
        | ARROW_TYPE_LARGE_BINARY
        | ARROW_TYPE_LARGE_UTF8
        | ARROW_TYPE_LARGE_LIST
        | ARROW_TYPE_RUN_END_ENCODED
        | ARROW_TYPE_BINARY_VIEW
        | ARROW_TYPE_UTF8_VIEW
        | ARROW_TYPE_LIST_VIEW
        | ARROW_TYPE_LARGE_LIST_VIEW => true,
        _ => false,
    }
}

/// Recursively validates an Apache Arrow FlatBuffers `Field` table, its sub-tables
/// (`name`, `type`, `dictionary`, `custom_metadata`), and its nested `children` vector ([B5]).
///
/// Accepts `buf`, `field_pos`, current recursion `depth` (capped at [`ARROW_MAX_FIELD_DEPTH`]),
/// mutable `nodes_visited` counter (capped at [`ARROW_MAX_COLUMNS`]), and mutable
/// [`FbValidationBudget`]. Memoizes validated leaf `Field` tables in `budget.validated_tables`
/// and shared `custom_metadata` vectors in `budget.validated_metadata_vecs`. Returns `true`
/// only when every present slot and child `Field` table lies strictly within `buf` and step
/// budget. Performs no I/O and uses zero unsafe code.
fn validate_fb_arrow_field(
    buf: &[u8],
    field_pos: usize,
    depth: usize,
    nodes_visited: &mut usize,
    budget: &mut FbValidationBudget<'_>,
) -> bool {
    if depth > ARROW_MAX_FIELD_DEPTH || *nodes_visited >= ARROW_MAX_COLUMNS {
        return false;
    }
    if !budget.charge_step() {
        return false;
    }
    *nodes_visited += 1;
    if budget.validated_tables.contains(&field_pos) {
        return true;
    }
    let Some((vtable_pos, vtable_len, object_size)) = validate_fb_table(buf, field_pos) else {
        return false;
    };

    // Slot 0 (vtable offset 4, width 4): optional `name: string`.
    match fb_field_pos(buf, field_pos, vtable_pos, vtable_len, object_size, 4, 4) {
        Some(Some(name_pos)) => {
            if !validate_fb_string_at(buf, name_pos, budget) {
                return false;
            }
        }
        Some(None) => {}
        None => return false,
    }

    // Slot 1 (vtable offset 6, width 1): optional `nullable: bool`.
    if fb_field_pos(buf, field_pos, vtable_pos, vtable_len, object_size, 6, 1).is_none() {
        return false;
    }

    // Slot 2 (vtable offset 8, width 1): optional `type_type: Type` (0..=26).
    let type_type = match fb_field_pos(buf, field_pos, vtable_pos, vtable_len, object_size, 8, 1) {
        Some(Some(pos)) => match buf.get(pos).copied() {
            Some(disc) if disc <= ARROW_MAX_TYPE_DISCRIMINATOR => disc,
            _ => return false,
        },
        Some(None) => 0,
        None => return false,
    };

    // Slot 3 (vtable offset 10, width 4): optional `type` union table (required if `type_type != 0`).
    match fb_field_pos(buf, field_pos, vtable_pos, vtable_len, object_size, 10, 4) {
        Some(Some(type_uoff_pos)) => {
            let Some(rel) = read_u32_le(buf, type_uoff_pos).map(|v| v as usize) else {
                return false;
            };
            if rel < 4 {
                return false;
            }
            let Some(type_pos) = type_uoff_pos.checked_add(rel) else {
                return false;
            };
            if !validate_fb_arrow_type_table(buf, type_type, type_pos, budget) {
                return false;
            }
        }
        Some(None) => {
            if type_type != 0 {
                return false;
            }
        }
        None => return false,
    }

    // Slot 4 (vtable offset 12, width 4): optional `dictionary: DictionaryEncoding` table.
    match fb_field_pos(buf, field_pos, vtable_pos, vtable_len, object_size, 12, 4) {
        Some(Some(dict_uoff_pos)) => {
            let Some(rel) = read_u32_le(buf, dict_uoff_pos).map(|v| v as usize) else {
                return false;
            };
            if rel < 4 {
                return false;
            }
            let Some(dict_pos) = dict_uoff_pos.checked_add(rel) else {
                return false;
            };
            if !validate_fb_dictionary_encoding(buf, dict_pos, budget) {
                return false;
            }
        }
        Some(None) => {}
        None => return false,
    }

    // Slot 5 (vtable offset 14, width 4): optional `children: [Field]` vector.
    let mut has_children = false;
    match fb_field_pos(buf, field_pos, vtable_pos, vtable_len, object_size, 14, 4) {
        Some(Some(children_uoff_pos)) => {
            if !budget.charge_step() {
                return false;
            }
            let Some(vec_rel) = read_u32_le(buf, children_uoff_pos).map(|v| v as usize) else {
                return false;
            };
            if vec_rel < 4 {
                return false;
            }
            let Some(vec_pos) = children_uoff_pos.checked_add(vec_rel) else {
                return false;
            };
            let Some(vec_len) = read_u32_le(buf, vec_pos).map(|v| v as usize) else {
                return false;
            };
            if vec_len > ARROW_MAX_COLUMNS {
                return false;
            }
            let Some(vec_bytes) = vec_len.checked_mul(4) else {
                return false;
            };
            let Some(vec_data_pos) = vec_pos.checked_add(4) else {
                return false;
            };
            let Some(vec_end) = vec_data_pos.checked_add(vec_bytes) else {
                return false;
            };
            if vec_end > buf.len() {
                return false;
            }
            has_children = vec_len > 0;
            for index in 0..vec_len {
                let Some(elem_pos) = vec_data_pos.checked_add(index * 4) else {
                    return false;
                };
                let Some(elem_rel) = read_u32_le(buf, elem_pos).map(|v| v as usize) else {
                    return false;
                };
                if elem_rel < 4 {
                    return false;
                }
                let Some(child_pos) = elem_pos.checked_add(elem_rel) else {
                    return false;
                };
                if !validate_fb_arrow_field(buf, child_pos, depth + 1, nodes_visited, budget) {
                    return false;
                }
            }
        }
        Some(None) => {}
        None => return false,
    }

    // Slot 6 (vtable offset 16, width 4): optional `custom_metadata: [KeyValue]` vector.
    match fb_field_pos(buf, field_pos, vtable_pos, vtable_len, object_size, 16, 4) {
        Some(Some(meta_uoff_pos)) => {
            if !validate_fb_custom_metadata_vec(buf, meta_uoff_pos, budget) {
                return false;
            }
        }
        Some(None) => {}
        None => return false,
    }

    // Memoize leaf Field tables (depth-independent) so shared Field definitions validate once.
    if !has_children {
        budget.validated_tables.insert(field_pos);
    }

    true
}

/// Validates an Apache Arrow FlatBuffers `Schema` table at `schema_pos` under `budget`.
///
/// Accepts `buf`, `schema_pos`, and mutable [`FbValidationBudget`]. Verifies the `Schema`
/// vtable, optional `endianness` (`0 | 1`), optional `custom_metadata`, optional `features`
/// (`[i64]`, capped at 1,024 entries), and optional `fields` vector plus all nested `Field`
/// tables within `buf`. Returns `true` when valid within step budget, `false` on any
/// truncation, overlap, invalid field, or exhausted step budget. Performs no I/O and uses zero unsafe code.
fn validate_fb_schema_table(
    buf: &[u8],
    schema_pos: usize,
    budget: &mut FbValidationBudget<'_>,
) -> bool {
    if !budget.charge_step() {
        return false;
    }
    let Some((s_vtable_pos, s_vtable_len, s_object_size)) = validate_fb_table(buf, schema_pos)
    else {
        return false;
    };
    // Schema field 0 (slot 4, width 2): endianness (0 = Little, 1 = Big).
    match fb_field_pos(
        buf,
        schema_pos,
        s_vtable_pos,
        s_vtable_len,
        s_object_size,
        4,
        2,
    ) {
        Some(Some(pos)) => match read_i16_le(buf, pos) {
            Some(0 | 1) => {}
            _ => return false,
        },
        Some(None) => {}
        None => return false,
    }
    // Schema field 2 (slot 8, width 4): optional `custom_metadata: [KeyValue]`.
    match fb_field_pos(
        buf,
        schema_pos,
        s_vtable_pos,
        s_vtable_len,
        s_object_size,
        8,
        4,
    ) {
        Some(Some(meta_uoff_pos)) => {
            if !validate_fb_custom_metadata_vec(buf, meta_uoff_pos, budget) {
                return false;
            }
        }
        Some(None) => {}
        None => return false,
    }
    // Schema field 3 (slot 10, width 4): optional `features: [i64]` (capped at 1,024 entries).
    match fb_field_pos(
        buf,
        schema_pos,
        s_vtable_pos,
        s_vtable_len,
        s_object_size,
        10,
        4,
    ) {
        Some(Some(feat_uoff_pos)) => {
            if !budget.charge_step() {
                return false;
            }
            let Some(vec_rel) = read_u32_le(buf, feat_uoff_pos).map(|v| v as usize) else {
                return false;
            };
            if vec_rel < 4 {
                return false;
            }
            let Some(vec_pos) = feat_uoff_pos.checked_add(vec_rel) else {
                return false;
            };
            let Some(vec_len) = read_u32_le(buf, vec_pos).map(|v| v as usize) else {
                return false;
            };
            if vec_len > 1_024 {
                return false;
            }
            let Some(vec_bytes) = vec_len.checked_mul(8) else {
                return false;
            };
            let Some(vec_end) = vec_pos
                .checked_add(4)
                .and_then(|p| p.checked_add(vec_bytes))
            else {
                return false;
            };
            if vec_end > buf.len() {
                return false;
            }
        }
        Some(None) => {}
        None => return false,
    }
    // Schema field 1 (slot 6, width 4): fields vector offset (if present, must be valid and in bounds).
    match fb_field_pos(
        buf,
        schema_pos,
        s_vtable_pos,
        s_vtable_len,
        s_object_size,
        6,
        4,
    ) {
        Some(Some(fields_pos)) => {
            if !budget.charge_step() {
                return false;
            }
            let Some(vec_rel) = read_u32_le(buf, fields_pos).map(|value| value as usize) else {
                return false;
            };
            if vec_rel < 4 {
                return false;
            }
            let Some(vec_pos) = fields_pos.checked_add(vec_rel) else {
                return false;
            };
            let Some(vec_len) = read_u32_le(buf, vec_pos).map(|value| value as usize) else {
                return false;
            };
            if vec_len > ARROW_MAX_COLUMNS {
                return false;
            }
            let Some(vec_bytes) = vec_len.checked_mul(4) else {
                return false;
            };
            let Some(vec_data_pos) = vec_pos.checked_add(4) else {
                return false;
            };
            let Some(vec_end) = vec_data_pos.checked_add(vec_bytes) else {
                return false;
            };
            if vec_end > buf.len() {
                return false;
            }
            let mut nodes_visited = 0usize;
            for index in 0..vec_len {
                let Some(elem_pos) = vec_data_pos.checked_add(index * 4) else {
                    return false;
                };
                let Some(elem_rel) = read_u32_le(buf, elem_pos).map(|v| v as usize) else {
                    return false;
                };
                if elem_rel < 4 {
                    return false;
                }
                let Some(field_pos) = elem_pos.checked_add(elem_rel) else {
                    return false;
                };
                if !validate_fb_arrow_field(buf, field_pos, 0, &mut nodes_visited, budget) {
                    return false;
                }
            }
            true
        }
        Some(None) => true,
        None => false,
    }
}

/// Validates an Arrow IPC Stream `Message(Schema)` byte slice using a caller-supplied [`FbValidationBudget`].
///
/// Accepts `meta_bytes` and mutable `budget`. Enforces all Wave 1 structural checks while
/// bounding indirect validation steps and memoizing shared `custom_metadata` vectors and
/// tables. Returns `true` when valid, `false` otherwise. Performs no I/O and uses zero unsafe code.
fn validate_ipc_stream_schema_message_with_budget(
    meta_bytes: &[u8],
    budget: &mut FbValidationBudget<'_>,
) -> bool {
    if !(12..=ARROW_MAX_MESSAGE_BYTES).contains(&meta_bytes.len()) || !budget.charge_step() {
        return false;
    }
    let Some(root_offset) = read_u32_le(meta_bytes, 0).map(|value| value as usize) else {
        return false;
    };
    if root_offset < 4 || root_offset >= meta_bytes.len() {
        return false;
    }
    let Some((vtable_pos, vtable_len, object_size)) = validate_fb_table(meta_bytes, root_offset)
    else {
        return false;
    };
    let Some(message_end) = root_offset.checked_add(object_size) else {
        return false;
    };
    // Field 0 (slot 4, width 2): version: MetadataVersion (i16, default 0 = V1; valid 0..=4 = V1..=V5).
    let version = match fb_field_pos(
        meta_bytes,
        root_offset,
        vtable_pos,
        vtable_len,
        object_size,
        4,
        2,
    ) {
        Some(Some(pos)) => match read_i16_le(meta_bytes, pos) {
            Some(v) => v,
            None => return false,
        },
        Some(None) => 0,
        None => return false,
    };
    if !(0..=4).contains(&version) {
        return false;
    }
    // Field 1 (slot 6, width 1): header_type: MessageHeader (u8, 1 == Schema).
    let header_type = match fb_field_pos(
        meta_bytes,
        root_offset,
        vtable_pos,
        vtable_len,
        object_size,
        6,
        1,
    ) {
        Some(Some(pos)) => match meta_bytes.get(pos).copied() {
            Some(kind) => kind,
            None => return false,
        },
        Some(None) => 0,
        None => return false,
    };
    if header_type != ARROW_MSG_SCHEMA {
        return false;
    }
    // Field 3 (slot 10, width 8): optional `bodyLength: i64` (must be `0` on `Schema` messages).
    match fb_field_pos(
        meta_bytes,
        root_offset,
        vtable_pos,
        vtable_len,
        object_size,
        10,
        8,
    ) {
        Some(Some(pos)) => {
            if read_i64_le(meta_bytes, pos) != Some(0) {
                return false;
            }
        }
        Some(None) => {}
        None => return false,
    }
    // Field 4 (slot 12, width 4): optional `custom_metadata: [KeyValue]`.
    match fb_field_pos(
        meta_bytes,
        root_offset,
        vtable_pos,
        vtable_len,
        object_size,
        12,
        4,
    ) {
        Some(Some(meta_uoff_pos)) => {
            if !validate_fb_custom_metadata_vec(meta_bytes, meta_uoff_pos, budget) {
                return false;
            }
        }
        Some(None) => {}
        None => return false,
    }
    // Field 2 (slot 8, width 4): header: strictly forward uoffset to non-overlapping Schema table.
    let header_field_pos = match fb_field_pos(
        meta_bytes,
        root_offset,
        vtable_pos,
        vtable_len,
        object_size,
        8,
        4,
    ) {
        Some(Some(pos)) => pos,
        _ => return false,
    };
    let Some(schema_rel) = read_u32_le(meta_bytes, header_field_pos).map(|value| value as usize)
    else {
        return false;
    };
    if schema_rel < 4 {
        return false;
    }
    let Some(schema_pos) = header_field_pos.checked_add(schema_rel) else {
        return false;
    };
    if schema_pos < message_end || schema_pos >= meta_bytes.len() {
        return false;
    }
    validate_fb_schema_table(meta_bytes, schema_pos, budget)
}

/// Validates whether `meta_bytes` holds a well-formed FlatBuffers Arrow `Message` whose `header_type == Schema (1)`.
///
/// Accepts the raw FlatBuffers `Message` byte slice following the 8-byte Arrow IPC
/// Stream continuation prefix (`0xFFFFFFFF` + `meta_len`). Returns `true` only when
/// the root `Message` table, vtable, full-width `MetadataVersion` (`0..=4`),
/// `header_type` (`1 == Schema`), optional `bodyLength` (`i64`), optional
/// `Message.custom_metadata` (`[KeyValue]`), strictly forward non-overlapping `Schema`
/// subtable (`rel_off >= 4` and `schema_pos >= root_offset + object_size`), `Schema`
/// vtable, optional `endianness`, optional `Schema.custom_metadata`, optional
/// `Schema.features` (`[i64]`, capped at 1,024 entries), and optional `fields` vector
/// (plus all nested `Field` tables) are all valid within `meta_bytes` and within the
/// [`MAX_FB_VALIDATION_STEPS`] budget. Returns `false` on any truncation, overlap,
/// self-reference, step-budget exhaustion, or non-Schema message. Performs no I/O and
/// uses zero unsafe code.
pub(crate) fn is_valid_ipc_stream_schema_message(meta_bytes: &[u8]) -> bool {
    let mut work = FbWorkBudget::new();
    let mut budget = work.for_buffer();
    validate_ipc_stream_schema_message_with_budget(meta_bytes, &mut budget)
}

/// Resolves a strictly forward FlatBuffers `u32` uoffset at `uoffset_pos` within `buf`.
///
/// Accepts `buf` and `uoffset_pos`. Returns `Some(target_pos)` when `rel >= 4` and
/// `target_pos < buf.len()`, or `None` on overflow, self-reference, or out-of-bounds.
/// Performs no I/O and uses zero unsafe code.
fn read_fb_uoffset_target(buf: &[u8], uoffset_pos: usize) -> Option<usize> {
    let rel = read_u32_le(buf, uoffset_pos)? as usize;
    if rel < 4 {
        return None;
    }
    let target = uoffset_pos.checked_add(rel)?;
    (target < buf.len()).then_some(target)
}

/// Returns the raw NUL-terminated byte slice of a FlatBuffers string at `uoffset_pos` without UTF-8 scanning or allocation.
///
/// Accepts `buf` and `uoffset_pos`. Verifies `rel >= 4`, string length bounds, and the
/// trailing NUL byte (`buf[data_start + str_len] == 0`), returning `Some(&buf[data_start..nul_pos])`
/// so callers can charge byte/work budgets BEFORE calling `std::str::from_utf8` or allocating.
/// Returns `None` on any bounds or NUL-terminator violation. Performs no I/O and uses zero unsafe code.
fn read_fb_string_raw_bytes(buf: &[u8], uoffset_pos: usize) -> Option<&[u8]> {
    let str_pos = read_fb_uoffset_target(buf, uoffset_pos)?;
    let str_len = read_u32_le(buf, str_pos)? as usize;
    let data_start = str_pos.checked_add(4)?;
    let nul_pos = data_start.checked_add(str_len)?;
    if buf.get(nul_pos) != Some(&0) {
        return None;
    }
    buf.get(data_start..nul_pos)
}

/// Charges name/work budgets FIRST, then UTF-8 validates and allocates a FlatBuffers field name.
///
/// Accepts raw string bytes `raw`, mutable [`AstBudget`], and mutable [`FbWorkBudget`].
/// Checks `ast_budget.charge_key_bytes(raw.len())` BEFORE charging work or running UTF-8
/// validation/allocation: returns `Ok(None)` immediately when the key-byte cap is hit
/// (without scanning or copying `raw`), `Err` if `fb_work` is exhausted or UTF-8 is invalid,
/// or `Ok(Some(String))` when retained. Performs no I/O and uses zero unsafe code.
fn decode_budgeted_utf8_name(
    raw: &[u8],
    ast_budget: &mut AstBudget,
    fb_work: &mut FbWorkBudget,
) -> Result<Option<String>, String> {
    if !ast_budget.charge_key_bytes(raw.len()) {
        return Ok(None);
    }
    if !fb_work.charge_steps(fb_string_work_steps(raw.len())) {
        return Err("FlatBuffers string decoding exceeded validation work budget".into());
    }
    let text = std::str::from_utf8(raw).map_err(|_| "invalid UTF-8 in FlatBuffers field name")?;
    Ok(Some(text.to_owned()))
}

/// Reads and bounds-checks a FlatBuffers vector header referenced by `uoffset_pos`.
///
/// Accepts `buf`, `uoffset_pos`, fixed element byte width `elem_size`, and maximum
/// element cap `max_elems`. Returns `Some((data_start, vec_len))` when the vector
/// count and contiguous element payload fit strictly inside `buf`, or `None` on
/// overflow, cap violation, or truncation. Performs no I/O and uses zero unsafe code.
fn read_fb_vector_header(
    buf: &[u8],
    uoffset_pos: usize,
    elem_size: usize,
    max_elems: usize,
) -> Option<(usize, usize)> {
    let vec_pos = read_fb_uoffset_target(buf, uoffset_pos)?;
    let vec_len = read_u32_le(buf, vec_pos)? as usize;
    if vec_len > max_elems {
        return None;
    }
    let data_start = vec_pos.checked_add(4)?;
    let vec_bytes = vec_len.checked_mul(elem_size)?;
    let vec_end = data_start.checked_add(vec_bytes)?;
    if vec_end > buf.len() {
        return None;
    }
    Some((data_start, vec_len))
}

/// Resolves element `index` inside a validated FlatBuffers vector of table uoffsets.
///
/// Accepts `buf`, the vector's `data_start`, and `index`. Returns `Some(table_pos)`
/// when `elem_pos + elem_rel < buf.len()` and `elem_rel >= 4`, or `None` otherwise.
/// Performs no I/O and uses zero unsafe code.
fn read_fb_table_vec_elem(buf: &[u8], data_start: usize, index: usize) -> Option<usize> {
    let elem_pos = data_start.checked_add(index.checked_mul(4)?)?;
    read_fb_uoffset_target(buf, elem_pos)
}

/// Decoded FlatBuffers Arrow `Message` header envelope (`format/Message.fbs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DecodedArrowMessage {
    header_type: u8,
    header_pos: usize,
    body_length: u64,
}

/// Parses and validates a FlatBuffers Arrow `Message` envelope (`Schema`, `DictionaryBatch`, or `RecordBatch`).
///
/// Accepts the raw FlatBuffers `Message` bytes (excluding framing prefix) and mutable
/// [`FbValidationBudget`]. Validates the root table, `version` (`0..=4`), `header_type`,
/// non-overlapping forward `header` table offset, non-negative `bodyLength`, and optional
/// `custom_metadata`. Returns [`DecodedArrowMessage`] or an explicit error on any
/// FlatBuffers corruption or step-budget exhaustion.
fn parse_arrow_message(
    buf: &[u8],
    fb_budget: &mut FbValidationBudget<'_>,
) -> Result<DecodedArrowMessage, String> {
    if !(12..=ARROW_MAX_MESSAGE_BYTES).contains(&buf.len()) {
        return Err("invalid Arrow IPC Message length".into());
    }
    if !fb_budget.charge_step() {
        return Err("Arrow IPC Message exceeded FlatBuffers validation step budget".into());
    }
    let root_offset = read_u32_le(buf, 0)
        .map(|v| v as usize)
        .ok_or("truncated Arrow IPC Message root offset")?;
    if root_offset < 4 || root_offset >= buf.len() {
        return Err("out-of-bounds Arrow IPC Message root offset".into());
    }
    let (vt, vtl, obj) =
        validate_fb_table(buf, root_offset).ok_or("malformed Arrow IPC Message table")?;
    let message_end = root_offset
        .checked_add(obj)
        .ok_or("overflow computing Arrow IPC Message end")?;

    // Field 0 (slot 4, width 2): version (0..=4).
    let version = match fb_field_pos(buf, root_offset, vt, vtl, obj, 4, 2)
        .ok_or("malformed Arrow Message.version slot")?
    {
        Some(pos) => read_i16_le(buf, pos).ok_or("truncated Arrow Message.version")?,
        None => 0,
    };
    if !(0..=4).contains(&version) {
        return Err(format!("unsupported Arrow MetadataVersion ({version})"));
    }

    // Field 1 (slot 6, width 1): header_type.
    let header_type = match fb_field_pos(buf, root_offset, vt, vtl, obj, 6, 1)
        .ok_or("malformed Arrow Message.header_type slot")?
    {
        Some(pos) => *buf.get(pos).ok_or("truncated Arrow Message.header_type")?,
        None => 0,
    };
    if header_type == 0 {
        return Err("Arrow IPC Message missing header_type".into());
    }

    // Field 2 (slot 8, width 4): header table uoffset (must be strictly non-overlapping).
    let header_field_pos = fb_field_pos(buf, root_offset, vt, vtl, obj, 8, 4)
        .ok_or("malformed Arrow Message.header slot")?
        .ok_or("Arrow IPC Message missing header table")?;
    let header_pos = read_fb_uoffset_target(buf, header_field_pos)
        .ok_or("invalid Arrow Message.header uoffset")?;
    if header_pos < message_end {
        return Err("overlapping Arrow Message.header table".into());
    }

    // Field 3 (slot 10, width 8): bodyLength (i64 >= 0).
    let body_len_i64 = match fb_field_pos(buf, root_offset, vt, vtl, obj, 10, 8)
        .ok_or("malformed Arrow Message.bodyLength slot")?
    {
        Some(pos) => read_i64_le(buf, pos).ok_or("truncated Arrow Message.bodyLength")?,
        None => 0,
    };
    if body_len_i64 < 0 {
        return Err(format!(
            "negative Arrow Message.bodyLength ({body_len_i64})"
        ));
    }

    // Field 4 (slot 12, width 4): optional custom_metadata (validate only, never emit).
    if let Some(meta_pos) = fb_field_pos(buf, root_offset, vt, vtl, obj, 12, 4)
        .ok_or("malformed Arrow Message.custom_metadata slot")?
        && !validate_fb_custom_metadata_vec(buf, meta_pos, fb_budget)
    {
        return Err("malformed Arrow Message.custom_metadata".into());
    }

    Ok(DecodedArrowMessage {
        header_type,
        header_pos,
        body_length: body_len_i64 as u64,
    })
}

/// Validates a FlatBuffers Arrow `RecordBatch` table (including every `Buffer` span) and extracts its row `length`.
///
/// Accepts `buf`, `rb_pos`, the enclosing message's `body_length`, and mutable
/// [`FbValidationBudget`]. Validates the table header, `length: i64 >= 0`, optional
/// `nodes: [FieldNode]`, optional `buffers: [Buffer]` (verifying every entry has
/// `offset >= 0`, `length >= 0`, and checked `offset + length <= body_length` while
/// charging each entry against `fb_budget`), optional `compression`, and optional
/// `variadicBufferCounts: [i64]`. Returns the batch row count as `u64` or an error on
/// any corruption, negative count, out-of-bounds buffer span, or step-budget exhaustion.
/// Performs no I/O and uses zero unsafe code.
fn parse_record_batch_length(
    buf: &[u8],
    rb_pos: usize,
    body_length: u64,
    fb_budget: &mut FbValidationBudget<'_>,
) -> Result<u64, String> {
    if !fb_budget.charge_step() {
        return Err("Arrow RecordBatch exceeded FlatBuffers validation step budget".into());
    }
    let (vt, vtl, obj) =
        validate_fb_table(buf, rb_pos).ok_or("malformed Arrow RecordBatch table")?;

    // Field 0 (slot 4, width 8): length (i64 >= 0).
    let length = match fb_field_pos(buf, rb_pos, vt, vtl, obj, 4, 8)
        .ok_or("malformed RecordBatch.length slot")?
    {
        Some(pos) => read_i64_le(buf, pos).ok_or("truncated RecordBatch.length")?,
        None => 0,
    };
    if length < 0 {
        return Err(format!("negative Arrow RecordBatch.length ({length})"));
    }

    // Field 1 (slot 6, width 4): optional nodes: [FieldNode] (16 B inline structs).
    if let Some(nodes_uoff) =
        fb_field_pos(buf, rb_pos, vt, vtl, obj, 6, 4).ok_or("malformed RecordBatch.nodes slot")?
    {
        if !fb_budget.charge_step() {
            return Err("Arrow RecordBatch.nodes exceeded validation step budget".into());
        }
        if read_fb_vector_header(
            buf,
            nodes_uoff,
            ARROW_FIELD_NODE_STRUCT_SIZE,
            ARROW_MAX_MESSAGE_BYTES / ARROW_FIELD_NODE_STRUCT_SIZE,
        )
        .is_none()
        {
            return Err("malformed Arrow RecordBatch.nodes vector".into());
        }
    }

    // Field 2 (slot 8, width 4): optional buffers: [Buffer] (16 B inline structs).
    // Validate EVERY Buffer span (`offset >= 0`, `length >= 0`, `offset + length <= body_length`).
    if let Some(bufs_uoff) =
        fb_field_pos(buf, rb_pos, vt, vtl, obj, 8, 4).ok_or("malformed RecordBatch.buffers slot")?
    {
        let (data_start, vec_len) = read_fb_vector_header(
            buf,
            bufs_uoff,
            ARROW_BUFFER_STRUCT_SIZE,
            ARROW_MAX_MESSAGE_BYTES / ARROW_BUFFER_STRUCT_SIZE,
        )
        .ok_or("malformed Arrow RecordBatch.buffers vector")?;
        for idx in 0..vec_len {
            if !fb_budget.charge_step() {
                return Err("Arrow RecordBatch.buffers exceeded validation step budget".into());
            }
            let elem_pos = data_start + idx * ARROW_BUFFER_STRUCT_SIZE;
            let buf_offset = read_i64_le(buf, elem_pos).ok_or("truncated Buffer.offset")?;
            let buf_len = read_i64_le(buf, elem_pos + 8).ok_or("truncated Buffer.length")?;
            if buf_offset < 0 || buf_len < 0 {
                return Err(format!(
                    "negative Arrow RecordBatch Buffer span (offset={buf_offset}, length={buf_len})"
                ));
            }
            let buf_end = (buf_offset as u64)
                .checked_add(buf_len as u64)
                .ok_or("overflow computing Arrow RecordBatch Buffer end")?;
            if buf_end > body_length {
                return Err(format!(
                    "Arrow RecordBatch Buffer span [{buf_offset}..{buf_end}] exceeds Message.bodyLength ({body_length})"
                ));
            }
        }
    }

    // Field 3 (slot 10, width 4): optional compression: BodyCompression table.
    if let Some(comp_uoff) = fb_field_pos(buf, rb_pos, vt, vtl, obj, 10, 4)
        .ok_or("malformed RecordBatch.compression slot")?
    {
        if !fb_budget.charge_step() {
            return Err("Arrow BodyCompression exceeded validation step budget".into());
        }
        let comp_pos = read_fb_uoffset_target(buf, comp_uoff)
            .ok_or("invalid RecordBatch.compression uoffset")?;
        let (cvt, cvtl, cobj) =
            validate_fb_table(buf, comp_pos).ok_or("malformed BodyCompression table")?;
        if fb_field_pos(buf, comp_pos, cvt, cvtl, cobj, 4, 1).is_none()
            || fb_field_pos(buf, comp_pos, cvt, cvtl, cobj, 6, 1).is_none()
        {
            return Err("malformed BodyCompression fields".into());
        }
    }

    // Field 4 (slot 12, width 4): optional variadicBufferCounts: [i64].
    if let Some(var_uoff) = fb_field_pos(buf, rb_pos, vt, vtl, obj, 12, 4)
        .ok_or("malformed RecordBatch.variadicBufferCounts slot")?
    {
        if !fb_budget.charge_step() {
            return Err(
                "Arrow RecordBatch.variadicBufferCounts exceeded validation step budget".into(),
            );
        }
        if read_fb_vector_header(buf, var_uoff, 8, ARROW_MAX_MESSAGE_BYTES / 8).is_none() {
            return Err("malformed RecordBatch.variadicBufferCounts vector".into());
        }
    }

    Ok(length as u64)
}

/// Validates a FlatBuffers Arrow `DictionaryBatch` table at `db_pos` including inner `RecordBatch` buffer spans.
///
/// Accepts `buf`, `db_pos`, the enclosing message's `body_length`, and mutable
/// [`FbValidationBudget`]. Verifies the table header, `id` (`i64`) slot, `isDelta` (`bool`)
/// slot, and optional embedded `data: RecordBatch` table (validating every `Buffer` span
/// against `body_length`). Returns `Ok(())` when valid or an error on any corruption or
/// budget exhaustion. Performs no I/O and uses zero unsafe code.
fn validate_dictionary_batch(
    buf: &[u8],
    db_pos: usize,
    body_length: u64,
    fb_budget: &mut FbValidationBudget<'_>,
) -> Result<(), String> {
    if !fb_budget.charge_step() {
        return Err("Arrow DictionaryBatch exceeded FlatBuffers validation step budget".into());
    }
    let (vt, vtl, obj) =
        validate_fb_table(buf, db_pos).ok_or("malformed Arrow DictionaryBatch table")?;
    if fb_field_pos(buf, db_pos, vt, vtl, obj, 4, 8).is_none()
        || fb_field_pos(buf, db_pos, vt, vtl, obj, 8, 1).is_none()
    {
        return Err("malformed Arrow DictionaryBatch scalar slots".into());
    }
    if let Some(data_uoff) = fb_field_pos(buf, db_pos, vt, vtl, obj, 6, 4)
        .ok_or("malformed DictionaryBatch.data slot")?
    {
        let rb_pos =
            read_fb_uoffset_target(buf, data_uoff).ok_or("invalid DictionaryBatch.data uoffset")?;
        let _ = parse_record_batch_length(buf, rb_pos, body_length, fb_budget)?;
    }
    Ok(())
}

/// Maps an Arrow FlatBuffers `TimeUnit` (`0..=3`) to its canonical label.
///
/// Accepts an `i16` enum value. Returns `"SECONDS"`, `"MILLIS"`, `"MICROS"`,
/// `"NANOS"`, or `"UNKNOWN"`. Performs no I/O and cannot fail.
fn arrow_time_unit_name(unit: i16) -> &'static str {
    match unit {
        0 => "SECONDS",
        1 => "MILLIS",
        2 => "MICROS",
        3 => "NANOS",
        _ => "UNKNOWN",
    }
}

/// Decoded canonical, physical, and logical type metadata for one Arrow `Field`.
struct DecodedFieldType {
    canonical: CanonicalType,
    physical: Option<String>,
    logical: Option<String>,
}

/// Decodes canonical, physical, and logical type metadata from an Arrow `Field.type` union.
///
/// Accepts `buf`, `type_type` (`0..=26`), optional `type_pos`, and `has_dictionary`.
/// Returns [`DecodedFieldType`] or an error on malformed type tables. Dictionary-encoded
/// columns unwrap their value `Type` and record `"dictionary"` in `logical`. Never emits
/// user/timezone string payloads. Performs no I/O and uses zero unsafe code.
fn decode_arrow_field_type(
    buf: &[u8],
    type_type: u8,
    type_pos: Option<usize>,
    has_dictionary: bool,
) -> Result<DecodedFieldType, String> {
    let (canonical, physical, mut logical) = match type_type {
        ARROW_TYPE_NONE => (CanonicalType::Null, None, None),
        ARROW_TYPE_NULL => (CanonicalType::Null, Some("NULL".to_owned()), None),
        ARROW_TYPE_INT => {
            let pos = type_pos.ok_or("Arrow Int field missing type table")?;
            let (vt, vtl, obj) = validate_fb_table(buf, pos).ok_or("malformed Arrow Int table")?;
            let bit_width =
                match fb_field_pos(buf, pos, vt, vtl, obj, 4, 4).ok_or("malformed Int.bitWidth")? {
                    Some(p) => read_i32_le(buf, p).ok_or("truncated Int.bitWidth")?,
                    None => 0,
                };
            let is_signed = match fb_field_pos(buf, pos, vt, vtl, obj, 6, 1)
                .ok_or("malformed Int.is_signed")?
            {
                Some(p) => buf.get(p).copied().unwrap_or(0) != 0,
                None => false,
            };
            let label = match (is_signed, bit_width) {
                (true, 8 | 16 | 32 | 64) => format!("INT{bit_width}"),
                (false, 8 | 16 | 32 | 64) => format!("UINT{bit_width}"),
                (true, _) => "INT".to_owned(),
                (false, _) => "UINT".to_owned(),
            };
            (CanonicalType::Integer, Some(label), None)
        }
        ARROW_TYPE_FLOATING_POINT => {
            let pos = type_pos.ok_or("Arrow FloatingPoint field missing type table")?;
            let (vt, vtl, obj) =
                validate_fb_table(buf, pos).ok_or("malformed Arrow FloatingPoint table")?;
            let precision = match fb_field_pos(buf, pos, vt, vtl, obj, 4, 2)
                .ok_or("malformed FloatingPoint.precision")?
            {
                Some(p) => read_i16_le(buf, p).ok_or("truncated FloatingPoint.precision")?,
                None => 0,
            };
            let label = match precision {
                0 => "FLOAT16",
                1 => "FLOAT32",
                2 => "FLOAT64",
                _ => "FLOAT",
            };
            (CanonicalType::Float, Some(label.to_owned()), None)
        }
        ARROW_TYPE_BINARY => (CanonicalType::String, Some("BINARY".to_owned()), None),
        ARROW_TYPE_UTF8 => (CanonicalType::String, Some("UTF8".to_owned()), None),
        ARROW_TYPE_BOOL => (CanonicalType::Boolean, Some("BOOL".to_owned()), None),
        ARROW_TYPE_DECIMAL => {
            let pos = type_pos.ok_or("Arrow Decimal field missing type table")?;
            let (vt, vtl, obj) =
                validate_fb_table(buf, pos).ok_or("malformed Arrow Decimal table")?;
            let precision = match fb_field_pos(buf, pos, vt, vtl, obj, 4, 4)
                .ok_or("malformed Decimal.precision")?
            {
                Some(p) => read_i32_le(buf, p).ok_or("truncated Decimal.precision")?,
                None => 0,
            };
            let scale = match fb_field_pos(buf, pos, vt, vtl, obj, 6, 4)
                .ok_or("malformed Decimal.scale")?
            {
                Some(p) => read_i32_le(buf, p).ok_or("truncated Decimal.scale")?,
                None => 0,
            };
            let bit_width = match fb_field_pos(buf, pos, vt, vtl, obj, 8, 4)
                .ok_or("malformed Decimal.bitWidth")?
            {
                Some(p) => read_i32_le(buf, p).ok_or("truncated Decimal.bitWidth")?,
                None => 128,
            };
            let phys = if bit_width > 0 {
                format!("DECIMAL{bit_width}")
            } else {
                "DECIMAL".to_owned()
            };
            (
                CanonicalType::Float,
                Some(phys),
                Some(format!("DECIMAL({precision},{scale})")),
            )
        }
        ARROW_TYPE_DATE => {
            let pos = type_pos.ok_or("Arrow Date field missing type table")?;
            let (vt, vtl, obj) = validate_fb_table(buf, pos).ok_or("malformed Arrow Date table")?;
            let unit = match fb_field_pos(buf, pos, vt, vtl, obj, 4, 2).ok_or("malformed Date")? {
                Some(p) => read_i16_le(buf, p).ok_or("truncated Date.unit")?,
                None => 1,
            };
            let phys = if unit == 0 { "DATE32" } else { "DATE64" };
            (
                CanonicalType::String,
                Some(phys.to_owned()),
                Some("DATE".to_owned()),
            )
        }
        ARROW_TYPE_TIME => {
            let pos = type_pos.ok_or("Arrow Time field missing type table")?;
            let (vt, vtl, obj) = validate_fb_table(buf, pos).ok_or("malformed Arrow Time table")?;
            let unit =
                match fb_field_pos(buf, pos, vt, vtl, obj, 4, 2).ok_or("malformed Time.unit")? {
                    Some(p) => read_i16_le(buf, p).ok_or("truncated Time.unit")?,
                    None => 1,
                };
            let bit_width = match fb_field_pos(buf, pos, vt, vtl, obj, 6, 4)
                .ok_or("malformed Time.bitWidth")?
            {
                Some(p) => read_i32_le(buf, p).ok_or("truncated Time.bitWidth")?,
                None => 32,
            };
            let phys = if bit_width == 64 { "TIME64" } else { "TIME32" };
            (
                CanonicalType::String,
                Some(phys.to_owned()),
                Some(format!("TIME({})", arrow_time_unit_name(unit))),
            )
        }
        ARROW_TYPE_TIMESTAMP => {
            let pos = type_pos.ok_or("Arrow Timestamp field missing type table")?;
            let (vt, vtl, obj) =
                validate_fb_table(buf, pos).ok_or("malformed Arrow Timestamp table")?;
            let unit = match fb_field_pos(buf, pos, vt, vtl, obj, 4, 2)
                .ok_or("malformed Timestamp.unit")?
            {
                Some(p) => read_i16_le(buf, p).ok_or("truncated Timestamp.unit")?,
                None => 0,
            };
            let has_tz = fb_field_pos(buf, pos, vt, vtl, obj, 6, 4)
                .ok_or("malformed Timestamp.timezone")?
                .is_some();
            let logical = if has_tz {
                format!("TIMESTAMP({},tz=true)", arrow_time_unit_name(unit))
            } else {
                format!("TIMESTAMP({})", arrow_time_unit_name(unit))
            };
            (
                CanonicalType::String,
                Some("TIMESTAMP".to_owned()),
                Some(logical),
            )
        }
        ARROW_TYPE_INTERVAL => (
            CanonicalType::String,
            Some("INTERVAL".to_owned()),
            Some("INTERVAL".to_owned()),
        ),
        ARROW_TYPE_LIST => (CanonicalType::Array, Some("LIST".to_owned()), None),
        ARROW_TYPE_STRUCT => (CanonicalType::Object, Some("STRUCT".to_owned()), None),
        ARROW_TYPE_UNION => (CanonicalType::Mixed, Some("UNION".to_owned()), None),
        ARROW_TYPE_FIXED_SIZE_BINARY => (
            CanonicalType::String,
            Some("FIXED_SIZE_BINARY".to_owned()),
            None,
        ),
        ARROW_TYPE_FIXED_SIZE_LIST => (
            CanonicalType::Array,
            Some("FIXED_SIZE_LIST".to_owned()),
            None,
        ),
        ARROW_TYPE_MAP => (CanonicalType::Map, Some("MAP".to_owned()), None),
        ARROW_TYPE_DURATION => {
            let pos = type_pos.ok_or("Arrow Duration field missing type table")?;
            let (vt, vtl, obj) =
                validate_fb_table(buf, pos).ok_or("malformed Arrow Duration table")?;
            let unit = match fb_field_pos(buf, pos, vt, vtl, obj, 4, 2)
                .ok_or("malformed Duration.unit")?
            {
                Some(p) => read_i16_le(buf, p).ok_or("truncated Duration.unit")?,
                None => 1,
            };
            (
                CanonicalType::String,
                Some("DURATION".to_owned()),
                Some(format!("DURATION({})", arrow_time_unit_name(unit))),
            )
        }
        ARROW_TYPE_LARGE_BINARY => (CanonicalType::String, Some("LARGE_BINARY".to_owned()), None),
        ARROW_TYPE_LARGE_UTF8 => (CanonicalType::String, Some("LARGE_UTF8".to_owned()), None),
        ARROW_TYPE_LARGE_LIST => (CanonicalType::Array, Some("LARGE_LIST".to_owned()), None),
        ARROW_TYPE_RUN_END_ENCODED => (
            CanonicalType::Mixed,
            Some("RUN_END_ENCODED".to_owned()),
            None,
        ),
        ARROW_TYPE_BINARY_VIEW => (CanonicalType::String, Some("BINARY_VIEW".to_owned()), None),
        ARROW_TYPE_UTF8_VIEW => (CanonicalType::String, Some("UTF8_VIEW".to_owned()), None),
        ARROW_TYPE_LIST_VIEW => (CanonicalType::Array, Some("LIST_VIEW".to_owned()), None),
        ARROW_TYPE_LARGE_LIST_VIEW => (
            CanonicalType::Array,
            Some("LARGE_LIST_VIEW".to_owned()),
            None,
        ),
        other => return Err(format!("unknown Arrow Type discriminator ({other})")),
    };

    if has_dictionary {
        logical = match logical {
            Some(inner) => Some(format!("dictionary({inner})")),
            None => Some("dictionary".to_owned()),
        };
    }

    Ok(DecodedFieldType {
        canonical,
        physical,
        logical,
    })
}

/// Creates metadata-only [`LeafTelemetry`] carrying a table row count with zero payload byte statistics.
///
/// Accepts `rows` (or `0` when row count is omitted due to cap). Returns
/// [`LeafTelemetry`] matching `shape/parquet.rs`. Performs no I/O and cannot fail.
fn metadata_leaf_telemetry(rows: u64) -> LeafTelemetry {
    LeafTelemetry {
        count: rows,
        null_count: 0,
        min_bytes: 0,
        max_bytes: 0,
        median_bytes: 0,
        magnitude: MagnitudeBand::Short,
    }
}

/// Decoded single Arrow `Field` metadata borrowing its raw unallocated FlatBuffers name bytes.
struct DecodedArrowField<'a> {
    raw_name: &'a [u8],
    nullable: bool,
    type_type: u8,
    canonical_type: CanonicalType,
    physical_type: Option<String>,
    logical_type: Option<String>,
    children_uoff: Option<usize>,
}

/// Decodes one Arrow FlatBuffers `Field` header without allocating or UTF-8 scanning `name`.
///
/// Accepts `buf` and `field_pos`. Returns [`DecodedArrowField`] borrowing `raw_name`
/// so callers check byte/work budgets BEFORE calling `std::str::from_utf8` or allocating.
/// Returns an error on malformed FlatBuffers fields. Never emits `custom_metadata`.
/// Performs no I/O and uses zero unsafe code.
fn decode_arrow_field_header<'a>(
    buf: &'a [u8],
    field_pos: usize,
) -> Result<DecodedArrowField<'a>, String> {
    let (vt, vtl, obj) = validate_fb_table(buf, field_pos).ok_or("malformed Arrow Field table")?;

    let raw_name = match fb_field_pos(buf, field_pos, vt, vtl, obj, 4, 4)
        .ok_or("malformed Field.name slot")?
    {
        Some(pos) => read_fb_string_raw_bytes(buf, pos).ok_or("malformed Arrow Field.name")?,
        None => &[],
    };
    let nullable = match fb_field_pos(buf, field_pos, vt, vtl, obj, 6, 1)
        .ok_or("malformed Field.nullable slot")?
    {
        Some(pos) => buf.get(pos).copied().unwrap_or(0) != 0,
        None => false,
    };
    let type_type = match fb_field_pos(buf, field_pos, vt, vtl, obj, 8, 1)
        .ok_or("malformed Field.type_type slot")?
    {
        Some(pos) => *buf.get(pos).ok_or("truncated Field.type_type")?,
        None => ARROW_TYPE_NONE,
    };
    let type_pos = match fb_field_pos(buf, field_pos, vt, vtl, obj, 10, 4)
        .ok_or("malformed Field.type slot")?
    {
        Some(uoff) => Some(read_fb_uoffset_target(buf, uoff).ok_or("invalid Field.type uoffset")?),
        None => None,
    };
    let has_dictionary = fb_field_pos(buf, field_pos, vt, vtl, obj, 12, 4)
        .ok_or("malformed Field.dictionary slot")?
        .is_some();
    let children_uoff =
        fb_field_pos(buf, field_pos, vt, vtl, obj, 14, 4).ok_or("malformed Field.children slot")?;

    let decoded_ty = decode_arrow_field_type(buf, type_type, type_pos, has_dictionary)?;

    Ok(DecodedArrowField {
        raw_name,
        nullable,
        type_type,
        canonical_type: decoded_ty.canonical,
        physical_type: decoded_ty.physical,
        logical_type: decoded_ty.logical,
        children_uoff,
    })
}

/// Recursively projects one Arrow FlatBuffers `Field` table into a bounded [`ShapeNode`].
///
/// Accepts `buf`, `field_pos`, `rows_for_node`, recursion `depth`, mutable [`AstBudget`],
/// and mutable [`FbWorkBudget`]. Maps `Struct` -> `Object`, `List`/`LargeList`/`FixedSizeList`/
/// `ListView`/`LargeListView` -> `Array`, `Map` -> `Map` (unwrapping the `entries` struct's
/// value child), `Union`/`RunEndEncoded` -> `Mixed`, and scalars -> `Scalar`. Charges key/work
/// budgets BEFORE UTF-8 validation or string allocation. Returns `Ok(Some(ShapeNode))`,
/// `Ok(None)` when an AST cap truncates traversal, or `Err` on malformed FlatBuffers or work
/// exhaustion. Performs no I/O and uses zero unsafe code.
fn build_arrow_field_shape_node(
    buf: &[u8],
    field_pos: usize,
    rows_for_node: u64,
    depth: usize,
    budget: &mut AstBudget,
    fb_work: &mut FbWorkBudget,
) -> Result<Option<ShapeNode>, String> {
    if !budget.check_depth(depth) || !budget.charge_node() {
        return Ok(None);
    }
    let field = decode_arrow_field_header(buf, field_pos)?;

    let child_positions: Vec<usize> = if let Some(uoff) = field.children_uoff {
        let (data_start, vec_len) = read_fb_vector_header(buf, uoff, 4, ARROW_MAX_COLUMNS)
            .ok_or("malformed Field.children vector")?;
        let mut out = Vec::with_capacity(vec_len);
        for idx in 0..vec_len {
            out.push(
                read_fb_table_vec_elem(buf, data_start, idx)
                    .ok_or("invalid Field.children element uoffset")?,
            );
        }
        out
    } else {
        Vec::new()
    };

    let node = match field.type_type {
        ARROW_TYPE_STRUCT => {
            let mut field_order = Vec::new();
            let mut fields = BTreeMap::new();
            let mut truncated = false;
            for child_pos in child_positions {
                let child_hdr = decode_arrow_field_header(buf, child_pos)?;
                let Some(child_name) =
                    decode_budgeted_utf8_name(child_hdr.raw_name, budget, fb_work)?
                else {
                    truncated = true;
                    continue;
                };
                match build_arrow_field_shape_node(
                    buf,
                    child_pos,
                    rows_for_node,
                    depth + 1,
                    budget,
                    fb_work,
                )? {
                    Some(child_node) => {
                        if !fields.contains_key(&child_name) {
                            field_order.push(child_name.clone());
                        }
                        fields.insert(
                            child_name,
                            FieldEntry {
                                presence_count: rows_for_node,
                                shape: child_node,
                            },
                        );
                    }
                    None => {
                        truncated = true;
                    }
                }
            }
            ShapeNode::Object {
                field_order,
                fields,
                total_instances: rows_for_node,
                truncated,
            }
        }
        ARROW_TYPE_LIST
        | ARROW_TYPE_LARGE_LIST
        | ARROW_TYPE_FIXED_SIZE_LIST
        | ARROW_TYPE_LIST_VIEW
        | ARROW_TYPE_LARGE_LIST_VIEW => {
            let element_shape = if let Some(&elem_pos) = child_positions.first() {
                build_arrow_field_shape_node(
                    buf,
                    elem_pos,
                    rows_for_node,
                    depth + 1,
                    budget,
                    fb_work,
                )?
                .map(Box::new)
            } else {
                None
            };
            ShapeNode::Array {
                element_count: 0,
                min_length: 0,
                max_length: 0,
                element_shape,
                total_instances: rows_for_node,
            }
        }
        ARROW_TYPE_MAP => {
            let value_shape = extract_arrow_map_value_node(
                buf,
                child_positions.first().copied(),
                rows_for_node,
                depth + 1,
                budget,
                fb_work,
            )?;
            ShapeNode::Map {
                key_count: 0,
                value_shape: Box::new(value_shape),
                total_instances: rows_for_node,
            }
        }
        ARROW_TYPE_UNION | ARROW_TYPE_RUN_END_ENCODED => {
            let mut observed = BTreeSet::new();
            for child_pos in child_positions {
                let child_hdr = decode_arrow_field_header(buf, child_pos)?;
                observed.insert(child_hdr.canonical_type);
            }
            let observed_types: Vec<CanonicalType> = observed.into_iter().collect();
            ShapeNode::Mixed {
                observed_types,
                telemetry: None,
            }
        }
        _ => ShapeNode::Scalar {
            value_type: field.canonical_type,
            telemetry: metadata_leaf_telemetry(rows_for_node),
        },
    };

    Ok(Some(node))
}

/// Extracts the value [`ShapeNode`] from an Arrow `Map` field's child `entries` struct.
///
/// Accepts `buf`, optional `entries_field_pos`, `rows_for_node`, recursion `depth`,
/// mutable [`AstBudget`], and mutable [`FbWorkBudget`]. Unwraps Arrow's standard
/// `entries: Struct { key, value }` layout by matching `raw_name == b"value"` (or the
/// second child when unnamed) without extra string allocation, falling back to the child
/// itself or a `Null` scalar when degenerate. Returns `Ok(ShapeNode)` or an error on
/// malformed FlatBuffers. Performs no I/O and uses zero unsafe code.
fn extract_arrow_map_value_node(
    buf: &[u8],
    entries_field_pos: Option<usize>,
    rows_for_node: u64,
    depth: usize,
    budget: &mut AstBudget,
    fb_work: &mut FbWorkBudget,
) -> Result<ShapeNode, String> {
    let fallback_null = || ShapeNode::Scalar {
        value_type: CanonicalType::Null,
        telemetry: metadata_leaf_telemetry(rows_for_node),
    };
    let Some(entries_pos) = entries_field_pos else {
        return Ok(fallback_null());
    };
    let entries_hdr = decode_arrow_field_header(buf, entries_pos)?;
    if entries_hdr.type_type == ARROW_TYPE_STRUCT
        && let Some(uoff) = entries_hdr.children_uoff
    {
        let (data_start, vec_len) = read_fb_vector_header(buf, uoff, 4, ARROW_MAX_COLUMNS)
            .ok_or("malformed Map entries children vector")?;
        let mut chosen_pos = None;
        let mut second_pos = None;
        for idx in 0..vec_len {
            let cpos = read_fb_table_vec_elem(buf, data_start, idx)
                .ok_or("invalid Map entries child uoffset")?;
            if idx == 1 {
                second_pos = Some(cpos);
            }
            let chdr = decode_arrow_field_header(buf, cpos)?;
            if chdr.raw_name == b"value" {
                chosen_pos = Some(cpos);
                break;
            }
        }
        if let Some(target_pos) = chosen_pos.or(second_pos) {
            return Ok(build_arrow_field_shape_node(
                buf,
                target_pos,
                rows_for_node,
                depth,
                budget,
                fb_work,
            )?
            .unwrap_or_else(fallback_null));
        }
    }
    Ok(
        build_arrow_field_shape_node(buf, entries_pos, rows_for_node, depth, budget, fb_work)?
            .unwrap_or_else(fallback_null),
    )
}

/// Checks whether an Arrow `Field` represents a nested container requiring `TabShape.root`.
///
/// Accepts `type_type` and whether the field carries children. Returns `true` for
/// `Struct`, `List*`, `FixedSizeList`, `Map`, `Union`, `RunEndEncoded`, or any
/// field with children. Performs no I/O and cannot fail.
fn is_nested_arrow_field(type_type: u8, has_children: bool) -> bool {
    has_children
        || matches!(
            type_type,
            ARROW_TYPE_STRUCT
                | ARROW_TYPE_LIST
                | ARROW_TYPE_FIXED_SIZE_LIST
                | ARROW_TYPE_LARGE_LIST
                | ARROW_TYPE_LIST_VIEW
                | ARROW_TYPE_LARGE_LIST_VIEW
                | ARROW_TYPE_MAP
                | ARROW_TYPE_UNION
                | ARROW_TYPE_RUN_END_ENCODED
        )
}

/// Projects a validated Arrow FlatBuffers `Schema` table into [`ArrowShapeOutput`].
///
/// Accepts `buf`, `schema_pos`, detected [`ArrowFormatKind`], optional `rows`,
/// optional `record_batches`, mutable [`AstBudget`] (which may already contain
/// [`CapHit::ScanBytes`] when batch row counting hit a seek/byte cap), and mutable
/// [`FbWorkBudget`]. Always reports the exact full schema `column_count` (`fields.len()`)
/// even if the column-name byte budget truncates retained descriptors/names, charging
/// string length against `budget` BEFORE UTF-8 validation or allocation. Returns
/// [`ArrowShapeOutput`] with zero `custom_metadata` leakage.
fn build_arrow_shape_output(
    buf: &[u8],
    schema_pos: usize,
    format: ArrowFormatKind,
    rows: Option<u64>,
    record_batches: Option<u64>,
    budget: &mut AstBudget,
    fb_work: &mut FbWorkBudget,
) -> Result<ArrowShapeOutput, ArrowProfileError> {
    build_arrow_shape_output_inner(
        buf,
        schema_pos,
        format,
        rows,
        record_batches,
        budget,
        fb_work,
    )
    .map_err(|msg| match format {
        ArrowFormatKind::IpcFile | ArrowFormatKind::FeatherV1 => {
            ArrowProfileError::FooterMalformed(msg)
        }
        ArrowFormatKind::IpcStream => ArrowProfileError::IpcMalformed(msg),
    })
}

/// Inner schema-to-[`ArrowShapeOutput`] builder returning plain diagnostic messages.
///
/// Accepts the same parameters as [`build_arrow_shape_output`]. Returns
/// `Result<ArrowShapeOutput, String>` so callers classify errors by container source
/// (`FooterMalformed` vs `IpcMalformed`). Performs no I/O and uses zero unsafe code.
fn build_arrow_shape_output_inner(
    buf: &[u8],
    schema_pos: usize,
    format: ArrowFormatKind,
    rows: Option<u64>,
    record_batches: Option<u64>,
    budget: &mut AstBudget,
    fb_work: &mut FbWorkBudget,
) -> Result<ArrowShapeOutput, String> {
    let (vt, vtl, obj) =
        validate_fb_table(buf, schema_pos).ok_or("malformed Arrow Schema table")?;

    let field_positions: Vec<usize> = match fb_field_pos(buf, schema_pos, vt, vtl, obj, 6, 4)
        .ok_or("malformed Schema.fields slot")?
    {
        Some(fields_uoff) => {
            let (data_start, vec_len) =
                read_fb_vector_header(buf, fields_uoff, 4, ARROW_MAX_COLUMNS)
                    .ok_or("malformed Schema.fields vector")?;
            let mut out = Vec::with_capacity(vec_len);
            for idx in 0..vec_len {
                out.push(
                    read_fb_table_vec_elem(buf, data_start, idx)
                        .ok_or("invalid Schema.fields element uoffset")?,
                );
            }
            out
        }
        None => Vec::new(),
    };

    // Exact validated schema column count regardless of column-name byte truncation ([W2-R13]).
    let total_column_count = field_positions.len();
    let rows_for_node = rows.unwrap_or(0);
    let mut columns = Vec::new();
    let mut column_names = Vec::new();
    let mut has_nested = false;
    let mut retaining_columns = true;

    for &fpos in &field_positions {
        let hdr = decode_arrow_field_header(buf, fpos)?;
        let has_children = match hdr.children_uoff {
            Some(uoff) => read_fb_vector_header(buf, uoff, 4, ARROW_MAX_COLUMNS)
                .map(|(_, len)| len > 0)
                .ok_or("malformed Field.children vector")?,
            None => false,
        };
        if is_nested_arrow_field(hdr.type_type, has_children) {
            has_nested = true;
        }
        if !retaining_columns {
            continue;
        }
        let Some(name) = decode_budgeted_utf8_name(hdr.raw_name, budget, fb_work)? else {
            retaining_columns = false;
            continue;
        };
        column_names.push(name.clone());
        columns.push(ColumnShape {
            name,
            canonical_type: hdr.canonical_type,
            physical_type: hdr.physical_type,
            logical_type: hdr.logical_type,
            nullable: Some(hdr.nullable),
            telemetry: None,
        });
    }

    let root = if has_nested {
        let mut field_order = Vec::new();
        let mut fields = BTreeMap::new();
        for &fpos in &field_positions {
            let hdr = decode_arrow_field_header(buf, fpos)?;
            let Some(name) = decode_budgeted_utf8_name(hdr.raw_name, budget, fb_work)? else {
                break;
            };
            if let Some(node) =
                build_arrow_field_shape_node(buf, fpos, rows_for_node, 1, budget, fb_work)?
            {
                if !fields.contains_key(&name) {
                    field_order.push(name.clone());
                }
                fields.insert(
                    name,
                    FieldEntry {
                        presence_count: rows_for_node,
                        shape: node,
                    },
                );
            }
        }
        Some(ShapeNode::Object {
            field_order,
            fields,
            total_instances: rows_for_node,
            truncated: budget.truncated(),
        })
    } else {
        None
    };

    let truncated = budget.truncated();
    let profile = ShapeProfile::Table {
        table: TabShape {
            name: None,
            object_kind: Some(TabObjectKind::File),
            visibility: None,
            rows,
            row_groups: None,
            column_count: total_column_count,
            columns,
            root,
            truncated,
        },
        truncated,
    };

    Ok(ArrowShapeOutput {
        shape: ShapeResult::from_budget(profile, budget),
        format,
        rows,
        record_batches,
        column_names,
        partial_cap_exceeded: truncated,
    })
}

/// Validated Arrow IPC File `Block` span (`offset`, `metaDataLength`, `bodyLength`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ArrowIpcBlock {
    offset: u64,
    meta_data_length: usize,
    body_length: u64,
}

/// Parses and range-validates a FlatBuffers `[Block]` vector from an Arrow IPC `Footer`.
///
/// Accepts `buf`, `vec_uoff_pos`, and the exclusive upper bound `footer_offset`
/// (`file_len - 10 - footer_len`). Ensures every `Block` has `offset >= 8`,
/// `metaDataLength > 0`, `metaDataLength <= ARROW_MAX_MESSAGE_BYTES`, `bodyLength >= 0`,
/// and `offset + metaDataLength + bodyLength <= footer_offset` using checked arithmetic.
/// Returns `Vec<ArrowIpcBlock>` or an error on any out-of-bounds or negative field.
fn parse_ipc_blocks(
    buf: &[u8],
    vec_uoff_pos: usize,
    footer_offset: u64,
) -> Result<Vec<ArrowIpcBlock>, String> {
    let max_blocks = ARROW_MAX_MESSAGE_BYTES / ARROW_BLOCK_STRUCT_SIZE;
    let (data_start, vec_len) =
        read_fb_vector_header(buf, vec_uoff_pos, ARROW_BLOCK_STRUCT_SIZE, max_blocks)
            .ok_or("malformed Arrow Footer Block vector")?;
    let mut blocks = Vec::with_capacity(vec_len);
    for idx in 0..vec_len {
        let elem_pos = data_start
            .checked_add(idx * ARROW_BLOCK_STRUCT_SIZE)
            .ok_or("overflow indexing Arrow Footer Block")?;
        let offset_i64 = read_i64_le(buf, elem_pos).ok_or("truncated Block.offset")?;
        let meta_len_i32 =
            read_i32_le(buf, elem_pos + 8).ok_or("truncated Block.metaDataLength")?;
        let body_len_i64 = read_i64_le(buf, elem_pos + 16).ok_or("truncated Block.bodyLength")?;
        if offset_i64 < 8 || meta_len_i32 <= 0 || body_len_i64 < 0 {
            return Err(format!(
                "invalid Arrow IPC Block bounds (offset={offset_i64}, meta={meta_len_i32}, body={body_len_i64})"
            ));
        }
        let offset = offset_i64 as u64;
        let meta_data_length = meta_len_i32 as usize;
        if meta_data_length > ARROW_MAX_MESSAGE_BYTES {
            return Err(format!(
                "Arrow IPC Block.metaDataLength ({meta_data_length}) exceeds 4 MiB cap"
            ));
        }
        let body_length = body_len_i64 as u64;
        let meta_end = offset
            .checked_add(meta_data_length as u64)
            .ok_or("overflow computing Arrow IPC Block metadata end")?;
        let block_end = meta_end
            .checked_add(body_length)
            .ok_or("overflow computing Arrow IPC Block body end")?;
        if block_end > footer_offset {
            return Err(format!(
                "Arrow IPC Block [{offset}..{block_end}] exceeds footer offset {footer_offset}"
            ));
        }
        blocks.push(ArrowIpcBlock {
            offset,
            meta_data_length,
            body_length,
        });
    }
    Ok(blocks)
}

/// Expected encapsulated message kind for a footer-declared Arrow IPC File block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IpcFileBlockKind {
    Dictionary,
    RecordBatch,
}

/// Footer-declared Arrow IPC File block tagged with its expected kind and validated end offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct IpcFileBlock {
    kind: IpcFileBlockKind,
    block: ArrowIpcBlock,
    end: u64,
}

/// Merges `dictionaries` and `recordBatches` blocks into ascending physical file order and rejects overlaps.
///
/// Accepts validated `dictionaries` and `record_batches` slices. Tags each block with its
/// [`IpcFileBlockKind`], sorts all spans by ascending `(block.offset, end)`, and rejects any
/// intra- or cross-vector overlap (`next.offset < prev.end`). Returns the physically ordered
/// `Vec<IpcFileBlock>` or an error on overflow or overlapping spans.
fn merge_and_validate_disjoint_ipc_blocks(
    dictionaries: &[ArrowIpcBlock],
    record_batches: &[ArrowIpcBlock],
) -> Result<Vec<IpcFileBlock>, String> {
    let mut blocks: Vec<IpcFileBlock> =
        Vec::with_capacity(dictionaries.len().saturating_add(record_batches.len()));
    for &(kind, slice) in &[
        (IpcFileBlockKind::Dictionary, dictionaries),
        (IpcFileBlockKind::RecordBatch, record_batches),
    ] {
        for &block in slice {
            let end = block
                .offset
                .checked_add(block.meta_data_length as u64)
                .and_then(|v| v.checked_add(block.body_length))
                .ok_or("overflow computing Arrow IPC Block span end")?;
            blocks.push(IpcFileBlock { kind, block, end });
        }
    }
    blocks.sort_unstable_by_key(|entry| (entry.block.offset, entry.end));
    for pair in blocks.windows(2) {
        if pair[1].block.offset < pair[0].end {
            return Err(format!(
                "overlapping Arrow IPC File blocks ([{}..{}] and [{}..{}])",
                pair[0].block.offset, pair[0].end, pair[1].block.offset, pair[1].end
            ));
        }
    }
    Ok(blocks)
}

/// Returns the exact number of top-level `Field` entries in a validated Arrow FlatBuffers `Schema` table.
///
/// Accepts `buf` and `schema_pos`. Returns `Ok(vec_len)` (`0` when `fields` is omitted)
/// or an error if the `Schema` table or `fields` vector header is malformed. Performs no
/// I/O and uses zero unsafe code.
fn arrow_schema_field_count(buf: &[u8], schema_pos: usize) -> Result<usize, String> {
    let (vt, vtl, obj) =
        validate_fb_table(buf, schema_pos).ok_or("malformed Arrow Schema table")?;
    match fb_field_pos(buf, schema_pos, vt, vtl, obj, 6, 4).ok_or("malformed Schema.fields slot")? {
        Some(fields_uoff) => read_fb_vector_header(buf, fields_uoff, 4, ARROW_MAX_COLUMNS)
            .map(|(_, len)| len)
            .ok_or_else(|| "malformed Schema.fields vector".into()),
        None => Ok(0),
    }
}

/// Reads and validates the embedded encapsulated `Schema` message at offset `8` of an Arrow IPC File.
///
/// Accepts mutable `reader` (bounded by the file's `8`-seek / `4 MiB` budget), `footer_offset`,
/// optional `first_block_offset` (`ordered_blocks.first().map(|e| e.block.offset)`),
/// `footer_schema_col_count`, and shared cumulative [`FbWorkBudget`]. Seeks to offset `8`,
/// validates the framing prefix (`0xFFFFFFFF` + `u32` or legacy `u32`), enforces the exact
/// boundary BEFORE reading any Schema metadata payload bytes (`schema_end == first_off` when
/// blocks exist, or `footer_offset - schema_end in {0, 4, 8}` when no blocks exist), reads exact
/// `meta_len` bytes, validates `MessageHeader::Schema` with `bodyLength == 0` and column count
/// matching the Footer schema using a fresh per-buffer memo, and returns
/// `Ok(Some(expected_next_offset))` with `reader.position() == expected_next_offset`. Returns
/// `Ok(None)` if the seek or byte budget is exceeded, or `Err` on any malformed framing,
/// boundary mismatch, schema corruption, or count mismatch. Uses zero unsafe code.
fn read_ipc_file_embedded_schema<R: Read + Seek>(
    reader: &mut ArrowSeekReader<R>,
    footer_offset: u64,
    first_block_offset: Option<u64>,
    footer_schema_col_count: usize,
    file_work: &mut FbWorkBudget,
) -> Result<Option<u64>, ArrowProfileError> {
    const SCHEMA_OFFSET: u64 = 8;
    let prefix_limit = first_block_offset.unwrap_or(footer_offset);
    if prefix_limit < SCHEMA_OFFSET + 4 {
        return Err(ArrowProfileError::IpcMalformed(
            "Arrow IPC File boundary precedes embedded Schema framing prefix".to_owned(),
        ));
    }
    if reader.position() != SCHEMA_OFFSET {
        match reader.seek_to(SCHEMA_OFFSET) {
            Ok(()) => {}
            Err(ShapeIoError::SeekCountBudgetExceeded { .. }) => return Ok(None),
            Err(err) => return Err(map_ipc_io_error(err, false)),
        }
    }

    let mut first4 = [0u8; 4];
    match reader.read_exact(&mut first4) {
        Ok(()) => {}
        Err(ShapeIoError::SeekByteBudgetExceeded { .. }) => return Ok(None),
        Err(err) => return Err(map_ipc_io_error(err, false)),
    }

    let (prefix_len, meta_len) = if first4 == IPC_CONTINUATION_TOKEN {
        if prefix_limit < SCHEMA_OFFSET + 8 {
            return Err(ArrowProfileError::IpcMalformed(
                "Arrow IPC File truncated embedded Schema continuation length".to_owned(),
            ));
        }
        let mut len4 = [0u8; 4];
        match reader.read_exact(&mut len4) {
            Ok(()) => {}
            Err(ShapeIoError::SeekByteBudgetExceeded { .. }) => return Ok(None),
            Err(err) => return Err(map_ipc_io_error(err, false)),
        }
        (8u64, u32::from_le_bytes(len4) as usize)
    } else {
        (4u64, u32::from_le_bytes(first4) as usize)
    };

    if !(12..=ARROW_MAX_MESSAGE_BYTES).contains(&meta_len) {
        return Err(ArrowProfileError::IpcMalformed(format!(
            "invalid Arrow IPC File embedded Schema length ({meta_len})"
        )));
    }
    let schema_end = SCHEMA_OFFSET
        .checked_add(prefix_len)
        .and_then(|v| v.checked_add(meta_len as u64))
        .ok_or_else(|| {
            ArrowProfileError::IpcMalformed(
                "overflow computing Arrow IPC File embedded Schema end".to_owned(),
            )
        })?;
    if schema_end > footer_offset {
        return Err(ArrowProfileError::IpcMalformed(format!(
            "Arrow IPC File embedded Schema end ({schema_end}) exceeds footer offset ({footer_offset})"
        )));
    }
    // Enforce exact embedded Schema end boundary BEFORE reading metadata payload bytes ([W2-B1]).
    match first_block_offset {
        Some(first_off) => {
            if schema_end != first_off {
                return Err(ArrowProfileError::IpcMalformed(format!(
                    "Arrow IPC File embedded Schema end ({schema_end}) does not match first block offset ({first_off})"
                )));
            }
        }
        None => match footer_offset.checked_sub(schema_end) {
            Some(0 | 4 | 8) => {}
            _ => {
                return Err(ArrowProfileError::IpcMalformed(format!(
                    "unindexed gap between Arrow IPC File embedded Schema end ({schema_end}) and footer ({footer_offset})"
                )));
            }
        },
    }

    let schema_bytes = match reader.read_exact_vec(meta_len) {
        Ok(bytes) => bytes,
        Err(ShapeIoError::SeekByteBudgetExceeded { .. }) => return Ok(None),
        Err(err) => return Err(map_ipc_io_error(err, false)),
    };

    let mut schema_budget = file_work.for_buffer();
    if !validate_ipc_stream_schema_message_with_budget(&schema_bytes, &mut schema_budget) {
        return Err(ArrowProfileError::IpcMalformed(
            "Arrow IPC File embedded message at offset 8 is not a valid Schema".to_owned(),
        ));
    }
    let msg = parse_arrow_message(&schema_bytes, &mut schema_budget)
        .map_err(ArrowProfileError::IpcMalformed)?;
    if msg.header_type != ARROW_MSG_SCHEMA || msg.body_length != 0 {
        return Err(ArrowProfileError::IpcMalformed(
            "Arrow IPC File embedded Schema at offset 8 must have header_type=Schema and bodyLength=0"
                .to_owned(),
        ));
    }
    let embedded_col_count = arrow_schema_field_count(&schema_bytes, msg.header_pos)
        .map_err(ArrowProfileError::IpcMalformed)?;
    if embedded_col_count != footer_schema_col_count {
        return Err(ArrowProfileError::IpcMalformed(format!(
            "Arrow IPC File embedded Schema column count ({embedded_col_count}) differs from Footer Schema ({footer_schema_col_count})"
        )));
    }

    Ok(Some(schema_end))
}

/// Reads and validates the exact framing prefix and FlatBuffers `Message` bytes of one Arrow IPC File `Block`.
///
/// Accepts mutable `reader` (bounded by the file's `8`-seek / `4 MiB` budget) and the
/// validated `block`. Issues `1` seek ONLY when `reader.position() != block.offset` (so
/// blocks immediately following the embedded `Schema` or a zero-byte body spend `0` seeks),
/// reads ONLY the `4`- or `8`-byte framing prefix first, requires **exact** framing agreement
/// (`prefix_len + meta_len == block.meta_data_length`, rejecting any extra trailing bytes
/// fail-closed before reading message or body bytes), and reads ONLY exact `meta_len` bytes.
/// Returns `Ok(None)` when the seek or byte budget is exceeded, `Ok(Some(msg_bytes))` on
/// success, or `Err` on malformed framing or I/O error. Uses zero unsafe code.
fn read_ipc_file_block_message<R: Read + Seek>(
    reader: &mut ArrowSeekReader<R>,
    block: ArrowIpcBlock,
) -> Result<Option<Vec<u8>>, ArrowProfileError> {
    if block.meta_data_length < 4 {
        return Err(ArrowProfileError::IpcMalformed(
            "Arrow IPC block metaDataLength shorter than 4-byte framing prefix".to_owned(),
        ));
    }
    if reader.position() != block.offset {
        match reader.seek_to(block.offset) {
            Ok(()) => {}
            Err(ShapeIoError::SeekCountBudgetExceeded { .. }) => return Ok(None),
            Err(err) => return Err(map_ipc_io_error(err, false)),
        }
    }

    let mut first4 = [0u8; 4];
    match reader.read_exact(&mut first4) {
        Ok(()) => {}
        Err(ShapeIoError::SeekByteBudgetExceeded { .. }) => return Ok(None),
        Err(err) => return Err(map_ipc_io_error(err, false)),
    }

    let (prefix_len, meta_len) = if first4 == IPC_CONTINUATION_TOKEN {
        if block.meta_data_length < 8 {
            return Err(ArrowProfileError::IpcMalformed(
                "Arrow IPC block metaDataLength shorter than 8-byte continuation prefix".to_owned(),
            ));
        }
        let mut len4 = [0u8; 4];
        match reader.read_exact(&mut len4) {
            Ok(()) => {}
            Err(ShapeIoError::SeekByteBudgetExceeded { .. }) => return Ok(None),
            Err(err) => return Err(map_ipc_io_error(err, false)),
        }
        (8usize, u32::from_le_bytes(len4) as usize)
    } else {
        (4usize, u32::from_le_bytes(first4) as usize)
    };

    if !(12..=ARROW_MAX_MESSAGE_BYTES).contains(&meta_len) {
        return Err(ArrowProfileError::IpcMalformed(format!(
            "invalid Arrow IPC framed message length ({meta_len})"
        )));
    }
    let framed_len = prefix_len.checked_add(meta_len).ok_or_else(|| {
        ArrowProfileError::IpcMalformed(
            "overflow computing Arrow IPC framed message length".to_owned(),
        )
    })?;
    // Per Arrow IPC spec, `meta_len` already includes 8-byte padding: require exact agreement ([W2-R12]).
    if framed_len != block.meta_data_length {
        return Err(ArrowProfileError::IpcMalformed(format!(
            "Arrow IPC Block.metaDataLength ({}) does not exactly match framed message length ({framed_len})",
            block.meta_data_length
        )));
    }

    match reader.read_exact_vec(meta_len) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(ShapeIoError::SeekByteBudgetExceeded { .. }) => Ok(None),
        Err(err) => Err(map_ipc_io_error(err, false)),
    }
}

/// Validates one Arrow IPC File `DictionaryBatch` block's framing, message header, and inner buffer spans.
///
/// Accepts mutable `reader`, validated dictionary `block`, and shared cumulative [`FbWorkBudget`].
/// Uses a fresh per-buffer memo to validate `MessageHeader::DictionaryBatch`, exact
/// `message.bodyLength == block.bodyLength`, and `DictionaryBatch.data` (`RecordBatch.buffers`
/// spans all `>= 0` and `offset + length <= message.bodyLength`). Returns `Ok(true)` when valid,
/// `Ok(false)` when the file seek/byte budget is exceeded, or `Err` on any malformed framing,
/// wrong header type, mismatched body length, or out-of-bounds buffer span. Uses zero unsafe code.
fn validate_ipc_file_dictionary_block<R: Read + Seek>(
    reader: &mut ArrowSeekReader<R>,
    block: ArrowIpcBlock,
    file_work: &mut FbWorkBudget,
) -> Result<bool, ArrowProfileError> {
    let Some(msg_bytes) = read_ipc_file_block_message(reader, block)? else {
        return Ok(false);
    };
    let mut msg_budget = file_work.for_buffer();
    let msg = parse_arrow_message(&msg_bytes, &mut msg_budget)
        .map_err(ArrowProfileError::IpcMalformed)?;
    if msg.header_type != ARROW_MSG_DICTIONARY_BATCH {
        return Err(ArrowProfileError::IpcMalformed(format!(
            "Arrow IPC File dictionaries entry has non-DictionaryBatch header_type ({})",
            msg.header_type
        )));
    }
    if msg.body_length != block.body_length {
        return Err(ArrowProfileError::IpcMalformed(format!(
            "Arrow IPC File DictionaryBatch bodyLength mismatch (message={}, block={})",
            msg.body_length, block.body_length
        )));
    }
    validate_dictionary_batch(&msg_bytes, msg.header_pos, msg.body_length, &mut msg_budget)
        .map_err(ArrowProfileError::IpcMalformed)?;
    Ok(true)
}

/// Reads and validates one Arrow IPC File `RecordBatch` block header by checking its framing prefix first.
///
/// Accepts mutable `reader` (bounded by the file seek/byte budget), the validated `block`,
/// and shared cumulative [`FbWorkBudget`]. Verifies exact framing agreement via
/// [`read_ipc_file_block_message`], validates `MessageHeader::RecordBatch`,
/// `message.bodyLength == block.bodyLength`, and every `Buffer` span with a **fresh
/// buffer-scoped memo**, and returns the batch row count. Returns `Ok(None)` if the seek
/// or byte budget is exceeded, `Ok(Some(rows))` on success, or `Err` on malformed framing,
/// FlatBuffers corruption, or work-budget exhaustion. Uses zero unsafe code.
fn read_ipc_file_record_batch_rows<R: Read + Seek>(
    reader: &mut ArrowSeekReader<R>,
    block: ArrowIpcBlock,
    file_work: &mut FbWorkBudget,
) -> Result<Option<u64>, ArrowProfileError> {
    let Some(msg_bytes) = read_ipc_file_block_message(reader, block)? else {
        return Ok(None);
    };

    // Fresh per-buffer memoization scoped strictly to `&msg_bytes` ([W2-R14]).
    let mut msg_budget = file_work.for_buffer();
    let msg = parse_arrow_message(&msg_bytes, &mut msg_budget)
        .map_err(ArrowProfileError::IpcMalformed)?;
    if msg.header_type != ARROW_MSG_RECORD_BATCH {
        return Err(ArrowProfileError::IpcMalformed(format!(
            "Arrow IPC File recordBatches entry has non-RecordBatch header_type ({})",
            msg.header_type
        )));
    }
    if msg.body_length != block.body_length {
        return Err(ArrowProfileError::IpcMalformed(format!(
            "Arrow IPC File RecordBatch bodyLength mismatch (message={}, block={})",
            msg.body_length, block.body_length
        )));
    }
    let batch_rows =
        parse_record_batch_length(&msg_bytes, msg.header_pos, msg.body_length, &mut msg_budget)
            .map_err(ArrowProfileError::IpcMalformed)?;
    Ok(Some(batch_rows))
}

/// Parses and validates an Arrow IPC File FlatBuffers `Footer` table in memory.
///
/// Accepts `footer_bytes`, `footer_offset`, and mutable [`FbWorkBudget`]. Validates the `Footer`
/// root table, `version` (`0..=4`), `schema`, `dictionaries`, `recordBatches`, disjoint block
/// spans, and optional `custom_metadata`. Returns `(schema_pos, schema_col_count,
/// record_batch_count, ordered_blocks)` or a diagnostic error string. Performs no I/O and uses
/// zero unsafe code.
fn parse_ipc_file_footer(
    footer_bytes: &[u8],
    footer_offset: u64,
    file_work: &mut FbWorkBudget,
) -> Result<(usize, usize, u64, Vec<IpcFileBlock>), String> {
    let mut footer_budget = file_work.for_buffer();
    let root_offset = read_u32_le(footer_bytes, 0)
        .map(|v| v as usize)
        .ok_or("truncated Arrow Footer root offset")?;
    if root_offset < 4 || root_offset >= footer_bytes.len() {
        return Err("out-of-bounds Arrow Footer root offset".into());
    }
    let (vt, vtl, obj) =
        validate_fb_table(footer_bytes, root_offset).ok_or("malformed Arrow Footer table")?;

    // Footer field 0 (slot 4, width 2): version (0..=4).
    let version = match fb_field_pos(footer_bytes, root_offset, vt, vtl, obj, 4, 2)
        .ok_or("malformed Footer.version slot")?
    {
        Some(pos) => read_i16_le(footer_bytes, pos).ok_or("truncated Footer.version")?,
        None => 0,
    };
    if !(0..=4).contains(&version) {
        return Err(format!(
            "unsupported Arrow Footer MetadataVersion ({version})"
        ));
    }

    // Footer field 1 (slot 6, width 4): schema: Schema table.
    let schema_uoff = fb_field_pos(footer_bytes, root_offset, vt, vtl, obj, 6, 4)
        .ok_or("malformed Footer.schema slot")?
        .ok_or("Arrow Footer missing schema table")?;
    let schema_pos =
        read_fb_uoffset_target(footer_bytes, schema_uoff).ok_or("invalid Footer.schema uoffset")?;
    if !validate_fb_schema_table(footer_bytes, schema_pos, &mut footer_budget) {
        return Err("malformed Arrow Footer Schema table".into());
    }
    let footer_schema_col_count = arrow_schema_field_count(footer_bytes, schema_pos)?;

    // Footer field 2 (slot 8, width 4): optional dictionaries: [Block].
    let dictionary_blocks = match fb_field_pos(footer_bytes, root_offset, vt, vtl, obj, 8, 4)
        .ok_or("malformed Footer.dictionaries slot")?
    {
        Some(dicts_uoff) => parse_ipc_blocks(footer_bytes, dicts_uoff, footer_offset)?,
        None => Vec::new(),
    };

    // Footer field 3 (slot 10, width 4): optional recordBatches: [Block].
    let record_batch_blocks = match fb_field_pos(footer_bytes, root_offset, vt, vtl, obj, 10, 4)
        .ok_or("malformed Footer.recordBatches slot")?
    {
        Some(rb_uoff) => parse_ipc_blocks(footer_bytes, rb_uoff, footer_offset)?,
        None => Vec::new(),
    };

    // Merge dictionaries + recordBatches in ascending physical order and reject overlaps.
    let ordered_blocks =
        merge_and_validate_disjoint_ipc_blocks(&dictionary_blocks, &record_batch_blocks)?;

    // Footer field 4 (slot 12, width 4): optional custom_metadata (validate only, never emit).
    if let Some(meta_uoff) = fb_field_pos(footer_bytes, root_offset, vt, vtl, obj, 12, 4)
        .ok_or("malformed Footer.custom_metadata slot")?
        && !validate_fb_custom_metadata_vec(footer_bytes, meta_uoff, &mut footer_budget)
    {
        return Err("malformed Arrow Footer.custom_metadata".into());
    }

    Ok((
        schema_pos,
        footer_schema_col_count,
        record_batch_blocks.len() as u64,
        ordered_blocks,
    ))
}

/// Profiles an Arrow IPC File (`ARROW1`) whose 8-byte header has already been verified.
///
/// Accepts an [`ArrowSeekReader`] positioned right after the 8-byte `ARROW1\0\0` header
/// (bounded to `4 MiB + 18 B` and `8` total seeks). Reads the 10-byte trailer and exact
/// `Footer`, validates all `dictionaries` and `recordBatches` block spans together for
/// bounds and mutual disjointness in ascending physical order, and enforces the strict
/// 5-record-batch cutoff (`recordBatches.len() <= ARROW_IPC_FILE_MAX_ROW_COUNT_BATCHES`)
/// BEFORE scanning blocks. When `recordBatches.len() <= 5`, anchors the scan at the
/// embedded `Schema` message at offset `8`, enforces contiguous frame boundaries
/// (`block.offset == expected_offset`) and exact framing/buffer spans for every dictionary
/// and record-batch block in physical order using fresh per-buffer memos sharing one
/// cumulative [`FbWorkBudget`], and requires only an optional 0/4/8-byte EOS gap before
/// `footer_offset`. Above 5 record batches (or when dictionaries + batches exhaust the
/// `8`-seek / `4 MiB` budget), retains exact `columns` and `record_batches`, sets
/// `rows = None`, and records [`CapHit::ScanBytes`].
fn profile_ipc_file_after_header<R: Read + Seek>(
    mut reader: ArrowSeekReader<R>,
) -> Result<ArrowShapeOutput, ArrowProfileError> {
    let file_len = reader.file_len();
    if file_len < ARROW_FILE_MIN_BYTES {
        return Err(ArrowProfileError::FooterMalformed(format!(
            "Arrow IPC File too short ({file_len} bytes; minimum is {ARROW_FILE_MIN_BYTES})"
        )));
    }

    // Read exact 10-byte trailer `[file_len - 10 .. file_len]`.
    let mut trailer = [0u8; 10];
    reader
        .seek_and_read_into(file_len - 10, &mut trailer)
        .map_err(map_footer_io_error)?;
    if &trailer[4..10] != ARROW_FILE_MAGIC {
        return Err(ArrowProfileError::FooterMalformed(
            "invalid Arrow IPC File trailing ARROW1 magic".to_owned(),
        ));
    }
    let footer_len = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]) as usize;
    if footer_len > ARROW_MAX_MESSAGE_BYTES {
        return Err(ArrowProfileError::MetadataCapExceeded(format!(
            "Arrow IPC Footer length ({footer_len} bytes) exceeds 4 MiB cap ({ARROW_MAX_MESSAGE_BYTES} bytes)"
        )));
    }
    let max_in_file = file_len - ARROW_FILE_MIN_BYTES;
    if footer_len == 0 || (footer_len as u64) > max_in_file {
        return Err(ArrowProfileError::FooterMalformed(format!(
            "invalid Arrow IPC Footer length ({footer_len} bytes; available payload is {max_in_file} bytes)"
        )));
    }

    // Read exact `footer_len` bytes `[file_len - 10 - footer_len .. file_len - 10]`.
    let footer_offset = file_len - 10 - (footer_len as u64);
    let footer_bytes = reader
        .seek_and_read_vec(footer_offset, footer_len)
        .map_err(map_footer_io_error)?;

    let mut file_work = FbWorkBudget::new();
    let (schema_pos, footer_schema_col_count, record_batch_count, ordered_blocks) =
        parse_ipc_file_footer(&footer_bytes, footer_offset, &mut file_work)
            .map_err(ArrowProfileError::FooterMalformed)?;

    let mut ast_budget = AstBudget::new();
    let rows = if record_batch_count > ARROW_IPC_FILE_MAX_ROW_COUNT_BATCHES as u64 {
        // Strict 5-record-batch cutoff BEFORE scanning any blocks ([W2-B2]); dictionaries are
        // charged against the actual 8-seek / 4 MiB ArrowSeekReader budget when <= 5 batches.
        ast_budget.record_cap(CapHit::ScanBytes);
        None
    } else if let Some(mut expected_offset) = read_ipc_file_embedded_schema(
        &mut reader,
        footer_offset,
        ordered_blocks.first().map(|entry| entry.block.offset),
        footer_schema_col_count,
        &mut file_work,
    )? {
        // Anchor scan at embedded Schema (offset 8) and enforce contiguous frame boundaries ([W2-B1]).
        let mut total_rows: u64 = 0;
        let mut capped = false;
        for entry in &ordered_blocks {
            // Require strict contiguity BEFORE seeking or reading a single byte of the block.
            if entry.block.offset != expected_offset {
                return Err(ArrowProfileError::IpcMalformed(format!(
                    "non-contiguous Arrow IPC File block offset {} (expected {expected_offset})",
                    entry.block.offset
                )));
            }
            match entry.kind {
                IpcFileBlockKind::Dictionary => {
                    if !validate_ipc_file_dictionary_block(
                        &mut reader,
                        entry.block,
                        &mut file_work,
                    )? {
                        capped = true;
                        break;
                    }
                }
                IpcFileBlockKind::RecordBatch => {
                    match read_ipc_file_record_batch_rows(&mut reader, entry.block, &mut file_work)?
                    {
                        Some(batch_rows) => {
                            total_rows = total_rows.checked_add(batch_rows).ok_or_else(|| {
                                ArrowProfileError::IpcMalformed(
                                    "Arrow IPC File total row count overflow".to_owned(),
                                )
                            })?;
                        }
                        None => {
                            capped = true;
                            break;
                        }
                    }
                }
            }
            expected_offset = entry.end;
        }
        if capped {
            ast_budget.record_cap(CapHit::ScanBytes);
            None
        } else {
            // Gap between last block (or embedded Schema) and Footer may ONLY be 0 (no EOS),
            // 4 (legacy EOS), or 8 (continuation EOS) bytes ([W2-B1]).
            match footer_offset.checked_sub(expected_offset) {
                Some(0 | 4 | 8) => Some(total_rows),
                _ => {
                    return Err(ArrowProfileError::IpcMalformed(format!(
                        "unindexed gap between Arrow IPC File stream end ({expected_offset}) and footer ({footer_offset})"
                    )));
                }
            }
        }
    } else {
        ast_budget.record_cap(CapHit::ScanBytes);
        None
    };

    build_arrow_shape_output(
        &footer_bytes,
        schema_pos,
        ArrowFormatKind::IpcFile,
        rows,
        Some(record_batch_count),
        &mut ast_budget,
        &mut file_work,
    )
}

/// Outcome of reading the next framed IPC Stream message prefix (`0xFFFFFFFF` + `u32` or legacy `u32`).
enum StreamFramePrefix {
    /// Clean end-of-stream marker (`meta_len == 0`) or exact EOF at frame boundary.
    EndOfStream,
    /// Declared byte length of the upcoming FlatBuffers `Message`.
    MessageLen(usize),
    /// Cumulative `4 MiB` metadata scan budget reached before the next frame.
    CapExceeded,
}

/// Reads the next Arrow IPC Stream message framing prefix at the current reader position.
///
/// Accepts a mutable [`ArrowSeekReader`], optional already-read leading `initial_first4`
/// bytes (passed for Message 0 without rewinding), and `allow_eof` (false for Message 0).
/// Supports modern `0xFFFFFFFF` continuation (`[0xFF; 4]` + `u32 meta_len`) and legacy
/// pre-0.15 `u32 meta_len`. Returns [`StreamFramePrefix`] or [`ArrowProfileError`] on
/// truncated prefixes, oversized single messages (`> 4 MiB`), or out-of-bounds lengths.
fn read_ipc_stream_frame_prefix<R: Read + Seek>(
    reader: &mut ArrowSeekReader<R>,
    initial_first4: Option<[u8; 4]>,
    allow_eof: bool,
) -> Result<StreamFramePrefix, ArrowProfileError> {
    let first4 = match initial_first4 {
        Some(bytes) => bytes,
        None => {
            if reader.position() == reader.file_len() {
                return if allow_eof {
                    Ok(StreamFramePrefix::EndOfStream)
                } else {
                    Err(ArrowProfileError::IpcMalformed(
                        "empty Arrow IPC Stream missing initial Schema message".to_owned(),
                    ))
                };
            }
            let mut buf = [0u8; 4];
            match reader.read_exact(&mut buf) {
                Ok(()) => buf,
                Err(ShapeIoError::SeekByteBudgetExceeded { .. }) if allow_eof => {
                    return Ok(StreamFramePrefix::CapExceeded);
                }
                Err(err) => return Err(map_ipc_io_error(err, !allow_eof)),
            }
        }
    };

    let has_continuation = first4 == IPC_CONTINUATION_TOKEN;
    let meta_len_u32 = if has_continuation {
        let mut len4 = [0u8; 4];
        match reader.read_exact(&mut len4) {
            Ok(()) => u32::from_le_bytes(len4),
            Err(ShapeIoError::SeekByteBudgetExceeded { .. }) if allow_eof => {
                return Ok(StreamFramePrefix::CapExceeded);
            }
            Err(err) => return Err(map_ipc_io_error(err, !allow_eof)),
        }
    } else {
        u32::from_le_bytes(first4)
    };

    if meta_len_u32 == 0 {
        return if allow_eof {
            Ok(StreamFramePrefix::EndOfStream)
        } else {
            Err(ArrowProfileError::IpcMalformed(
                "Arrow IPC Stream starts with zero-length EOS instead of Schema".to_owned(),
            ))
        };
    }

    let meta_len = meta_len_u32 as usize;
    if meta_len > ARROW_MAX_MESSAGE_BYTES
        && (has_continuation || (meta_len as u64) <= reader.remaining())
    {
        return Err(ArrowProfileError::MetadataCapExceeded(format!(
            "Arrow IPC Stream message length ({meta_len} bytes) exceeds 4 MiB cap ({ARROW_MAX_MESSAGE_BYTES} bytes)"
        )));
    }
    if !(12..=ARROW_MAX_MESSAGE_BYTES).contains(&meta_len) {
        return Err(ArrowProfileError::IpcMalformed(format!(
            "invalid Arrow IPC Stream message length ({meta_len} bytes)"
        )));
    }
    if (meta_len as u64) > reader.remaining() {
        return Err(ArrowProfileError::IpcMalformed(
            "truncated Arrow IPC Stream message extending past EOF".to_owned(),
        ));
    }

    Ok(StreamFramePrefix::MessageLen(meta_len))
}

/// Profiles an Arrow IPC Stream (`.arrows` / `.ipc`) under a single unified `256`-seek / `4 MiB` budget.
///
/// Accepts an [`ArrowSeekReader`] (already positioned at offset `0` or offset `4` when
/// `initial_first4` carries the peeked leading 4 bytes, spending `0` initial seeks) and
/// optional `initial_first4`. Validates Message 0 as a `Schema` message (`header_type == 1`,
/// `bodyLength == 0`), then hops subsequent `RecordBatch` and `DictionaryBatch` frames via
/// `skip_payload(bodyLength)` without counting `DictionaryBatch`es in `record_batches`.
/// Emits exact `record_batches` and `rows` on clean EOS/EOF within budget, or preserves the
/// observed `record_batches` prefix with `rows = None`, `partial_cap_exceeded = true`, and
/// `shape_scan_cap_exceeded` when either the `256`-seek or `4 MiB` cap is hit.
fn profile_ipc_stream_with_reader<R: Read + Seek>(
    mut reader: ArrowSeekReader<R>,
    initial_first4: Option<[u8; 4]>,
) -> Result<ArrowShapeOutput, ArrowProfileError> {
    // Message 0 MUST be a valid Schema message (`header_type == 1`, `bodyLength == 0`).
    let schema_meta_len = match read_ipc_stream_frame_prefix(&mut reader, initial_first4, false)? {
        StreamFramePrefix::MessageLen(len) => len,
        StreamFramePrefix::EndOfStream | StreamFramePrefix::CapExceeded => {
            return Err(ArrowProfileError::IpcMalformed(
                "Arrow IPC Stream missing Schema message".to_owned(),
            ));
        }
    };
    let schema_msg_bytes = reader
        .read_exact_vec(schema_meta_len)
        .map_err(|err| map_ipc_io_error(err, true))?;
    let mut stream_work = FbWorkBudget::new();
    let schema_msg = {
        let mut schema_budget = stream_work.for_buffer();
        if !validate_ipc_stream_schema_message_with_budget(&schema_msg_bytes, &mut schema_budget) {
            return Err(ArrowProfileError::IpcMalformed(
                "Arrow IPC Stream Message 0 is not a valid Schema message".to_owned(),
            ));
        }
        let msg = parse_arrow_message(&schema_msg_bytes, &mut schema_budget)
            .map_err(ArrowProfileError::IpcMalformed)?;
        if msg.header_type != ARROW_MSG_SCHEMA || msg.body_length != 0 {
            return Err(ArrowProfileError::IpcMalformed(
                "Arrow IPC Stream Message 0 must be a zero-body Schema message".to_owned(),
            ));
        }
        msg
    };

    let mut record_batches: u64 = 0;
    let mut total_rows: u64 = 0;
    let mut capped = false;
    let mut msg_buf = Vec::new();

    loop {
        let meta_len = match read_ipc_stream_frame_prefix(&mut reader, None, true)? {
            StreamFramePrefix::EndOfStream => break,
            StreamFramePrefix::CapExceeded => {
                capped = true;
                break;
            }
            StreamFramePrefix::MessageLen(len) => len,
        };

        // Check cumulative metadata byte budget before resizing/reading `msg_buf`.
        if (meta_len as u64) > reader.remaining_bytes_budget() {
            capped = true;
            break;
        }
        msg_buf.resize(meta_len, 0);
        match reader.read_exact(&mut msg_buf) {
            Ok(()) => {}
            Err(ShapeIoError::SeekByteBudgetExceeded { .. }) => {
                capped = true;
                break;
            }
            Err(err) => return Err(map_ipc_io_error(err, false)),
        }

        // Fresh per-buffer memoization sharing cumulative `stream_work` ([W2-R14]).
        let mut msg_budget = stream_work.for_buffer();
        let msg = parse_arrow_message(&msg_buf, &mut msg_budget)
            .map_err(ArrowProfileError::IpcMalformed)?;
        if msg.body_length > reader.remaining() {
            return Err(ArrowProfileError::IpcMalformed(format!(
                "Arrow IPC Stream Message bodyLength ({}) exceeds remaining stream bytes ({})",
                msg.body_length,
                reader.remaining()
            )));
        }

        match msg.header_type {
            ARROW_MSG_RECORD_BATCH => {
                let batch_rows = parse_record_batch_length(
                    &msg_buf,
                    msg.header_pos,
                    msg.body_length,
                    &mut msg_budget,
                )
                .map_err(ArrowProfileError::IpcMalformed)?;
                record_batches = record_batches.checked_add(1).ok_or_else(|| {
                    ArrowProfileError::IpcMalformed(
                        "Arrow IPC Stream record_batches overflow".to_owned(),
                    )
                })?;
                total_rows = total_rows.checked_add(batch_rows).ok_or_else(|| {
                    ArrowProfileError::IpcMalformed(
                        "Arrow IPC Stream total row count overflow".to_owned(),
                    )
                })?;
            }
            ARROW_MSG_DICTIONARY_BATCH => {
                validate_dictionary_batch(
                    &msg_buf,
                    msg.header_pos,
                    msg.body_length,
                    &mut msg_budget,
                )
                .map_err(ArrowProfileError::IpcMalformed)?;
            }
            other => {
                return Err(ArrowProfileError::IpcMalformed(format!(
                    "unexpected Arrow IPC Stream Message header_type ({other}) after Schema"
                )));
            }
        }

        if msg.body_length > 0 {
            // If this batch's body terminates exactly at EOF, no further seek is needed.
            if msg.body_length == reader.remaining() {
                break;
            }
            match reader.skip_payload(msg.body_length) {
                Ok(()) => {}
                Err(ShapeIoError::SeekCountBudgetExceeded { .. }) => {
                    capped = true;
                    break;
                }
                Err(err) => return Err(map_ipc_io_error(err, false)),
            }
        }
    }

    let mut ast_budget = AstBudget::new();
    let rows = if capped {
        ast_budget.record_cap(CapHit::ScanBytes);
        None
    } else {
        Some(total_rows)
    };

    build_arrow_shape_output(
        &schema_msg_bytes,
        schema_msg.header_pos,
        ArrowFormatKind::IpcStream,
        rows,
        Some(record_batches),
        &mut ast_budget,
        &mut stream_work,
    )
}

/// Maps a Feather v1 `fbs::Type` discriminator (`0..=18`) to `(CanonicalType, physical_type, logical_type)`.
///
/// Accepts the byte discriminator from `PrimitiveArray.type`. Returns canonical,
/// physical, and optional logical type labels, or an error for unknown values.
/// Performs no I/O and uses zero unsafe code.
fn map_feather_v1_type(
    ty: u8,
) -> Result<(CanonicalType, &'static str, Option<&'static str>), String> {
    Ok(match ty {
        FEATHER_TYPE_BOOL => (CanonicalType::Boolean, "BOOL", None),
        FEATHER_TYPE_INT8 => (CanonicalType::Integer, "INT8", None),
        FEATHER_TYPE_INT16 => (CanonicalType::Integer, "INT16", None),
        FEATHER_TYPE_INT32 => (CanonicalType::Integer, "INT32", None),
        FEATHER_TYPE_INT64 => (CanonicalType::Integer, "INT64", None),
        FEATHER_TYPE_UINT8 => (CanonicalType::Integer, "UINT8", None),
        FEATHER_TYPE_UINT16 => (CanonicalType::Integer, "UINT16", None),
        FEATHER_TYPE_UINT32 => (CanonicalType::Integer, "UINT32", None),
        FEATHER_TYPE_UINT64 => (CanonicalType::Integer, "UINT64", None),
        FEATHER_TYPE_FLOAT => (CanonicalType::Float, "FLOAT32", None),
        FEATHER_TYPE_DOUBLE => (CanonicalType::Float, "FLOAT64", None),
        FEATHER_TYPE_UTF8 => (CanonicalType::String, "UTF8", None),
        FEATHER_TYPE_BINARY => (CanonicalType::String, "BINARY", None),
        FEATHER_TYPE_CATEGORY => (CanonicalType::String, "CATEGORY", Some("dictionary")),
        FEATHER_TYPE_TIMESTAMP => (CanonicalType::String, "TIMESTAMP", Some("TIMESTAMP")),
        FEATHER_TYPE_DATE => (CanonicalType::String, "DATE", Some("DATE")),
        FEATHER_TYPE_TIME => (CanonicalType::String, "TIME", Some("TIME")),
        FEATHER_TYPE_LARGE_UTF8 => (CanonicalType::String, "LARGE_UTF8", None),
        FEATHER_TYPE_LARGE_BINARY => (CanonicalType::String, "LARGE_BINARY", None),
        other => return Err(format!("unknown Feather v1 Type discriminator ({other})")),
    })
}

/// Validates and decodes a Feather v1 `PrimitiveArray` table (`type`, `encoding`, `offset`, `length`, `null_count`, `total_bytes`).
///
/// Accepts `buf`, `pa_pos`, and the exclusive data upper bound `meta_offset`.
/// Validates all scalar slots and non-negative byte spans without reading column data.
/// Returns `(type_disc, null_count)` or an error on any FlatBuffers corruption.
fn parse_feather_v1_primitive_array(
    buf: &[u8],
    pa_pos: usize,
    meta_offset: u64,
) -> Result<(u8, u64), String> {
    let (vt, vtl, obj) =
        validate_fb_table(buf, pa_pos).ok_or("malformed Feather v1 PrimitiveArray table")?;

    // Field 0 (slot 4, width 1): type (default 0 = BOOL).
    let ty = match fb_field_pos(buf, pa_pos, vt, vtl, obj, 4, 1)
        .ok_or("malformed PrimitiveArray.type slot")?
    {
        Some(pos) => *buf.get(pos).ok_or("truncated PrimitiveArray.type")?,
        None => FEATHER_TYPE_BOOL,
    };
    if ty > FEATHER_MAX_TYPE_DISCRIMINATOR {
        return Err(format!("invalid Feather v1 PrimitiveArray.type ({ty})"));
    }

    // Field 1 (slot 6, width 1): encoding (0 = PLAIN, 1 = DICTIONARY).
    if let Some(pos) = fb_field_pos(buf, pa_pos, vt, vtl, obj, 6, 1)
        .ok_or("malformed PrimitiveArray.encoding slot")?
    {
        let enc = *buf.get(pos).ok_or("truncated PrimitiveArray.encoding")?;
        if enc > 1 {
            return Err(format!(
                "invalid Feather v1 PrimitiveArray.encoding ({enc})"
            ));
        }
    }

    // Field 2 (slot 8, width 8): offset (i64 >= 0).
    let offset = match fb_field_pos(buf, pa_pos, vt, vtl, obj, 8, 8)
        .ok_or("malformed PrimitiveArray.offset slot")?
    {
        Some(pos) => read_i64_le(buf, pos).ok_or("truncated PrimitiveArray.offset")?,
        None => 0,
    };
    // Field 3 (slot 10, width 8): length (i64 >= 0).
    let length = match fb_field_pos(buf, pa_pos, vt, vtl, obj, 10, 8)
        .ok_or("malformed PrimitiveArray.length slot")?
    {
        Some(pos) => read_i64_le(buf, pos).ok_or("truncated PrimitiveArray.length")?,
        None => 0,
    };
    // Field 4 (slot 12, width 8): null_count (i64 >= 0).
    let null_count = match fb_field_pos(buf, pa_pos, vt, vtl, obj, 12, 8)
        .ok_or("malformed PrimitiveArray.null_count slot")?
    {
        Some(pos) => read_i64_le(buf, pos).ok_or("truncated PrimitiveArray.null_count")?,
        None => 0,
    };
    // Field 5 (slot 14, width 8): total_bytes (i64 >= 0).
    let total_bytes = match fb_field_pos(buf, pa_pos, vt, vtl, obj, 14, 8)
        .ok_or("malformed PrimitiveArray.total_bytes slot")?
    {
        Some(pos) => read_i64_le(buf, pos).ok_or("truncated PrimitiveArray.total_bytes")?,
        None => 0,
    };

    if offset < 0 || length < 0 || null_count < 0 || total_bytes < 0 {
        return Err("negative Feather v1 PrimitiveArray bounds".into());
    }
    if total_bytes > 0 {
        let start = offset as u64;
        let end = start
            .checked_add(total_bytes as u64)
            .ok_or("overflow computing Feather v1 PrimitiveArray byte end")?;
        if start < 4 || end > meta_offset {
            return Err(format!(
                "Feather v1 PrimitiveArray span [{start}..{end}] outside data region [4..{meta_offset}]"
            ));
        }
    }

    Ok((ty, null_count as u64))
}

/// Parses and validates a Feather v1 FlatBuffers `CTable` footer buffer into [`ArrowShapeOutput`].
///
/// Accepts `ctable_bytes` and its starting offset `meta_offset` within the file. Validates
/// `num_rows`, `version`, optional metadata strings (never emitted), and all `Column` /
/// `PrimitiveArray` / `TypeMetadata` tables. Returns [`ArrowShapeOutput`] or a diagnostic
/// error string on any FlatBuffers corruption. Performs no I/O and uses zero unsafe code.
fn parse_feather_v1_ctable(
    ctable_bytes: &[u8],
    meta_offset: u64,
) -> Result<ArrowShapeOutput, String> {
    let mut file_work = FbWorkBudget::new();
    let mut fb_budget = file_work.for_buffer();
    let root_offset = read_u32_le(ctable_bytes, 0)
        .map(|v| v as usize)
        .ok_or("truncated Feather v1 CTable root offset")?;
    if root_offset < 4 || root_offset >= ctable_bytes.len() {
        return Err("out-of-bounds Feather v1 CTable root offset".into());
    }
    let (vt, vtl, obj) =
        validate_fb_table(ctable_bytes, root_offset).ok_or("malformed Feather v1 CTable")?;

    // CTable field 0 (slot 4, width 4): optional description (validate only, never emit).
    if let Some(desc_uoff) = fb_field_pos(ctable_bytes, root_offset, vt, vtl, obj, 4, 4)
        .ok_or("malformed CTable.description slot")?
        && !validate_fb_string_at(ctable_bytes, desc_uoff, &mut fb_budget)
    {
        return Err("malformed Feather v1 CTable.description string".into());
    }

    // CTable field 1 (slot 6, width 8): num_rows (i64 >= 0).
    let num_rows_i64 = match fb_field_pos(ctable_bytes, root_offset, vt, vtl, obj, 6, 8)
        .ok_or("malformed CTable.num_rows slot")?
    {
        Some(pos) => read_i64_le(ctable_bytes, pos).ok_or("truncated CTable.num_rows")?,
        None => 0,
    };
    if num_rows_i64 < 0 {
        return Err(format!(
            "negative Feather v1 CTable.num_rows ({num_rows_i64})"
        ));
    }
    let num_rows = num_rows_i64 as u64;

    // CTable field 3 (slot 10, width 4): version (i32 >= 0).
    let version = match fb_field_pos(ctable_bytes, root_offset, vt, vtl, obj, 10, 4)
        .ok_or("malformed CTable.version slot")?
    {
        Some(pos) => read_i32_le(ctable_bytes, pos).ok_or("truncated CTable.version")?,
        None => 0,
    };
    if version < 0 {
        return Err(format!("negative Feather v1 CTable.version ({version})"));
    }

    // CTable field 4 (slot 12, width 4): optional metadata string (validate only, never emit).
    if let Some(meta_uoff) = fb_field_pos(ctable_bytes, root_offset, vt, vtl, obj, 12, 4)
        .ok_or("malformed CTable.metadata slot")?
        && !validate_fb_string_at(ctable_bytes, meta_uoff, &mut fb_budget)
    {
        return Err("malformed Feather v1 CTable.metadata string".into());
    }

    // CTable field 2 (slot 8, width 4): columns: [Column].
    let mut ast_budget = AstBudget::new();
    let mut columns = Vec::new();
    let mut column_names = Vec::new();
    let mut total_column_count = 0usize;
    let mut retaining_columns = true;

    if let Some(cols_uoff) = fb_field_pos(ctable_bytes, root_offset, vt, vtl, obj, 8, 4)
        .ok_or("malformed CTable.columns slot")?
    {
        let (data_start, vec_len) =
            read_fb_vector_header(ctable_bytes, cols_uoff, 4, ARROW_MAX_COLUMNS)
                .ok_or("malformed CTable.columns vector")?;
        // Exact validated Feather v1 column count regardless of name-budget truncation ([W2-R13]).
        total_column_count = vec_len;
        for idx in 0..vec_len {
            if !fb_budget.charge_step() {
                return Err("Feather v1 CTable exceeded FlatBuffers validation step budget".into());
            }
            let col_pos = read_fb_table_vec_elem(ctable_bytes, data_start, idx)
                .ok_or("invalid CTable.columns element uoffset")?;
            let (cvt, cvtl, cobj) = validate_fb_table(ctable_bytes, col_pos)
                .ok_or("malformed Feather v1 Column table")?;

            // Column field 0 (slot 4, width 4): raw name bytes (check length BEFORE UTF-8/alloc).
            let raw_name = match fb_field_pos(ctable_bytes, col_pos, cvt, cvtl, cobj, 4, 4)
                .ok_or("malformed Feather v1 Column.name slot")?
            {
                Some(uoff) => read_fb_string_raw_bytes(ctable_bytes, uoff)
                    .ok_or("malformed Feather v1 Column.name")?,
                None => &[],
            };

            // Column field 1 (slot 6, width 4): values: PrimitiveArray.
            let values_uoff = fb_field_pos(ctable_bytes, col_pos, cvt, cvtl, cobj, 6, 4)
                .ok_or("malformed Feather v1 Column.values slot")?
                .ok_or("Feather v1 Column missing values PrimitiveArray")?;
            let values_pos = read_fb_uoffset_target(ctable_bytes, values_uoff)
                .ok_or("invalid Feather v1 Column.values uoffset")?;
            let (val_type, null_count) =
                parse_feather_v1_primitive_array(ctable_bytes, values_pos, meta_offset)?;

            // Column field 2 (slot 8, width 1): metadata_type; field 3 (slot 10, width 4): metadata.
            let meta_type = match fb_field_pos(ctable_bytes, col_pos, cvt, cvtl, cobj, 8, 1)
                .ok_or("malformed Feather v1 Column.metadata_type slot")?
            {
                Some(pos) => *ctable_bytes
                    .get(pos)
                    .ok_or("truncated Feather v1 Column.metadata_type")?,
                None => 0,
            };
            let meta_table_pos = match fb_field_pos(ctable_bytes, col_pos, cvt, cvtl, cobj, 10, 4)
                .ok_or("malformed Feather v1 Column.metadata slot")?
            {
                Some(uoff) => Some(
                    read_fb_uoffset_target(ctable_bytes, uoff)
                        .ok_or("invalid Feather v1 Column.metadata uoffset")?,
                ),
                None => {
                    if meta_type != 0 {
                        return Err("Feather v1 Column missing metadata union table".into());
                    }
                    None
                }
            };

            // Column field 4 (slot 12, width 4): optional user_metadata (validate only, never emit).
            if let Some(um_uoff) = fb_field_pos(ctable_bytes, col_pos, cvt, cvtl, cobj, 12, 4)
                .ok_or("malformed Feather v1 Column.user_metadata slot")?
                && !validate_fb_string_at(ctable_bytes, um_uoff, &mut fb_budget)
            {
                return Err("malformed Feather v1 Column.user_metadata string".into());
            }

            let (mut canonical_type, phys_str, opt_logical) = map_feather_v1_type(val_type)?;
            let mut physical_type = Some(phys_str.to_owned());
            let mut logical_type = opt_logical.map(str::to_owned);

            if let Some(mpos) = meta_table_pos {
                let (mvt, mvtl, mobj) = validate_fb_table(ctable_bytes, mpos)
                    .ok_or("malformed Feather v1 TypeMetadata table")?;
                match meta_type {
                    FEATHER_META_CATEGORY => {
                        if fb_field_pos(ctable_bytes, mpos, mvt, mvtl, mobj, 6, 1).is_none() {
                            return Err("malformed Feather v1 CategoryMetadata.ordered".into());
                        }
                        if let Some(levels_uoff) =
                            fb_field_pos(ctable_bytes, mpos, mvt, mvtl, mobj, 4, 4)
                                .ok_or("malformed CategoryMetadata.levels slot")?
                        {
                            let levels_pos = read_fb_uoffset_target(ctable_bytes, levels_uoff)
                                .ok_or("invalid CategoryMetadata.levels uoffset")?;
                            let (lvl_ty, _) = parse_feather_v1_primitive_array(
                                ctable_bytes,
                                levels_pos,
                                meta_offset,
                            )?;
                            let (lvl_canon, lvl_phys, _) = map_feather_v1_type(lvl_ty)?;
                            canonical_type = lvl_canon;
                            physical_type = Some(lvl_phys.to_owned());
                        }
                        logical_type = Some("dictionary".to_owned());
                    }
                    FEATHER_META_TIMESTAMP => {
                        let unit = match fb_field_pos(ctable_bytes, mpos, mvt, mvtl, mobj, 4, 1)
                            .ok_or("malformed TimestampMetadata.unit")?
                        {
                            Some(p) => i16::from(ctable_bytes.get(p).copied().unwrap_or(0)),
                            None => 0,
                        };
                        let has_tz = match fb_field_pos(ctable_bytes, mpos, mvt, mvtl, mobj, 6, 4)
                            .ok_or("malformed TimestampMetadata.timezone")?
                        {
                            Some(uoff) => {
                                if !validate_fb_string_at(ctable_bytes, uoff, &mut fb_budget) {
                                    return Err("malformed TimestampMetadata.timezone".into());
                                }
                                true
                            }
                            None => false,
                        };
                        canonical_type = CanonicalType::String;
                        physical_type = Some("TIMESTAMP".to_owned());
                        logical_type = Some(if has_tz {
                            format!("TIMESTAMP({},tz=true)", arrow_time_unit_name(unit))
                        } else {
                            format!("TIMESTAMP({})", arrow_time_unit_name(unit))
                        });
                    }
                    FEATHER_META_DATE => {
                        canonical_type = CanonicalType::String;
                        physical_type = Some("DATE".to_owned());
                        logical_type = Some("DATE".to_owned());
                    }
                    FEATHER_META_TIME => {
                        let unit = match fb_field_pos(ctable_bytes, mpos, mvt, mvtl, mobj, 4, 1)
                            .ok_or("malformed TimeMetadata.unit")?
                        {
                            Some(p) => i16::from(ctable_bytes.get(p).copied().unwrap_or(0)),
                            None => 0,
                        };
                        canonical_type = CanonicalType::String;
                        physical_type = Some("TIME".to_owned());
                        logical_type = Some(format!("TIME({})", arrow_time_unit_name(unit)));
                    }
                    0 => {}
                    other => {
                        return Err(format!(
                            "unknown Feather v1 TypeMetadata discriminator ({other})"
                        ));
                    }
                }
            }

            if !retaining_columns {
                continue;
            }
            let Some(name) = decode_budgeted_utf8_name(raw_name, &mut ast_budget, fb_budget.work)?
            else {
                retaining_columns = false;
                continue;
            };
            column_names.push(name.clone());
            columns.push(ColumnShape {
                name,
                canonical_type,
                physical_type,
                logical_type,
                nullable: (null_count > 0).then_some(true),
                telemetry: None,
            });
        }
    }

    let truncated = ast_budget.truncated();
    let profile = ShapeProfile::Table {
        table: TabShape {
            name: None,
            object_kind: Some(TabObjectKind::File),
            visibility: None,
            rows: Some(num_rows),
            row_groups: None,
            column_count: total_column_count,
            columns,
            root: None,
            truncated,
        },
        truncated,
    };

    Ok(ArrowShapeOutput {
        shape: ShapeResult::from_budget(profile, &ast_budget),
        format: ArrowFormatKind::FeatherV1,
        rows: Some(num_rows),
        record_batches: None,
        column_names,
        partial_cap_exceeded: truncated,
    })
}

/// Profiles a legacy Feather v1 (`FEA1`) file whose 4-byte header has already been verified.
///
/// Accepts an [`ArrowSeekReader`] positioned right after the 4-byte `FEA1` header
/// (bounded to `4 MiB + 12 B` and `8` total seeks). Reads the 8-byte trailer and
/// exact FlatBuffers `CTable`, decodes `num_rows` and all `Column` schemas into
/// [`ArrowShapeOutput`] with exact `rows = Some(num_rows)` and `record_batches = None`.
/// Returns typed [`ArrowProfileError`] (`FooterMalformed`, `MetadataCapExceeded`, or `Io`).
/// Never reads column data bytes and never emits `CTable.description`, `CTable.metadata`,
/// or `Column.user_metadata`.
fn profile_feather_v1_after_header<R: Read + Seek>(
    mut reader: ArrowSeekReader<R>,
) -> Result<ArrowShapeOutput, ArrowProfileError> {
    let file_len = reader.file_len();
    if file_len < FEATHER_V1_MIN_BYTES {
        return Err(ArrowProfileError::FooterMalformed(format!(
            "Feather v1 file too short ({file_len} bytes; minimum is {FEATHER_V1_MIN_BYTES})"
        )));
    }

    // Read exact 8-byte trailer `[file_len - 8 .. file_len]`.
    let mut trailer = [0u8; 8];
    reader
        .seek_and_read_into(file_len - 8, &mut trailer)
        .map_err(map_footer_io_error)?;
    if &trailer[4..8] != FEATHER_V1_MAGIC {
        return Err(ArrowProfileError::FooterMalformed(
            "invalid Feather v1 trailing FEA1 magic".to_owned(),
        ));
    }
    let meta_len = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]) as usize;
    if meta_len > ARROW_MAX_MESSAGE_BYTES {
        return Err(ArrowProfileError::MetadataCapExceeded(format!(
            "Feather v1 CTable length ({meta_len} bytes) exceeds 4 MiB cap ({ARROW_MAX_MESSAGE_BYTES} bytes)"
        )));
    }
    let max_in_file = file_len - FEATHER_V1_MIN_BYTES;
    if meta_len == 0 || (meta_len as u64) > max_in_file {
        return Err(ArrowProfileError::FooterMalformed(format!(
            "invalid Feather v1 CTable length ({meta_len} bytes; available payload is {max_in_file} bytes)"
        )));
    }

    // Read exact `meta_len` bytes of FlatBuffers `CTable`.
    let meta_offset = file_len - 8 - (meta_len as u64);
    let ctable_bytes = reader
        .seek_and_read_vec(meta_offset, meta_len)
        .map_err(map_footer_io_error)?;

    parse_feather_v1_ctable(&ctable_bytes, meta_offset).map_err(ArrowProfileError::FooterMalformed)
}

/// Profiles an Arrow IPC File, Arrow IPC Stream, or Feather v1 file from disk.
///
/// Accepts a filesystem path. Opens the file read-only without following symlinks
/// via [`open_regular_readonly`] and delegates to [`profile_arrow_seeker`]. Returns
/// [`ArrowShapeOutput`] or a typed [`ArrowProfileError`] on I/O, magic, budget, or
/// FlatBuffers failure. Never reads record-batch body or Feather column data bytes.
#[cfg(test)]
pub(crate) fn profile_arrow(path: &Path) -> Result<ArrowShapeOutput, ArrowProfileError> {
    let (file, file_len) = open_regular_readonly(path).map_err(ArrowProfileError::Io)?;
    profile_arrow_seeker(file, file_len)
}

/// Profiles an Arrow IPC File (`ARROW1`), Arrow IPC Stream, or Feather v1 (`FEA1`) source from any `Read + Seek`.
///
/// Accepts a seekable reader positioned at offset `0` and its declared `file_len`.
/// Reads the leading 4-byte magic prefix ONCE with `0` initial seeks (reading 4
/// additional sequential bytes only for `ARROW1\0\0`, so zero Feather v1 data bytes
/// are touched and zero rewind seeks occur), then hands the already-read prefix and
/// stream directly to the Feather v1 (`8`-seek / `4 MiB + 12 B`), Arrow IPC File
/// (`8`-seek / `4 MiB + 18 B`), or Arrow IPC Stream (`256`-seek / `4 MiB`) decoder.
/// Returns [`ArrowShapeOutput`] or a typed [`ArrowProfileError`] on invalid magic,
/// oversized metadata, out-of-bounds offsets, or corrupt FlatBuffers. Uses zero unsafe code.
pub(crate) fn profile_arrow_seeker<R: Read + Seek>(
    mut reader: R,
    file_len: u64,
) -> Result<ArrowShapeOutput, ArrowProfileError> {
    if file_len < 4 {
        return Err(ArrowProfileError::IpcMalformed(format!(
            "Arrow/Feather input too short ({file_len} bytes; minimum is {FEATHER_V1_MIN_BYTES})"
        )));
    }
    // Read leading 4 bytes directly from already-positioned offset 0 (0 initial seeks).
    let mut magic4 = [0u8; 4];
    reader.read_exact(&mut magic4)?;

    if &magic4 == FEATHER_V1_MAGIC {
        if file_len < FEATHER_V1_MIN_BYTES {
            return Err(ArrowProfileError::FooterMalformed(format!(
                "Feather v1 file too short ({file_len} bytes; minimum is {FEATHER_V1_MIN_BYTES})"
            )));
        }
        let seek_reader = ArrowSeekReader::new_at_offset(
            reader,
            file_len,
            4,
            4,
            (ARROW_MAX_MESSAGE_BYTES as u64) + FEATHER_V1_MIN_BYTES,
            0,
            ARROW_IPC_FILE_MAX_SEEKS,
        );
        return profile_feather_v1_after_header(seek_reader);
    }

    if &magic4 == b"ARRO" {
        if file_len < ARROW_FILE_MIN_BYTES {
            return Err(ArrowProfileError::FooterMalformed(format!(
                "Arrow IPC File too short ({file_len} bytes; minimum is {ARROW_FILE_MIN_BYTES})"
            )));
        }
        let mut rest4 = [0u8; 4];
        reader.read_exact(&mut rest4)?;
        if rest4 != ARROW_FILE_HEADER[4..8] {
            return Err(ArrowProfileError::IpcMalformed(
                "invalid Arrow IPC File 8-byte header padding".to_owned(),
            ));
        }
        let seek_reader = ArrowSeekReader::new_at_offset(
            reader,
            file_len,
            8,
            8,
            (ARROW_MAX_MESSAGE_BYTES as u64) + ARROW_FILE_MIN_BYTES,
            0,
            ARROW_IPC_FILE_MAX_SEEKS,
        );
        return profile_ipc_file_after_header(seek_reader);
    }

    if file_len < FEATHER_V1_MIN_BYTES {
        return Err(ArrowProfileError::IpcMalformed(format!(
            "Arrow IPC Stream too short ({file_len} bytes; minimum is {FEATHER_V1_MIN_BYTES})"
        )));
    }

    let seek_reader = ArrowSeekReader::new_at_offset(
        reader,
        file_len,
        4,
        4,
        ARROW_MAX_MESSAGE_BYTES as u64,
        0,
        ARROW_IPC_STREAM_MAX_SEEKS,
    );
    profile_ipc_stream_with_reader(seek_reader, Some(magic4))
}

/// Profiles a seekable Arrow/Feather source explicitly as the caller-specified [`ArrowFormatKind`].
///
/// Accepts `reader` positioned at offset `0`, `file_len`, and expected `format`. Verifies
/// the variant's leading magic bytes sequentially (`0` initial seeks) and returns
/// [`ArrowShapeOutput`] or a typed [`ArrowProfileError`] on mismatch, cap violation, or
/// corruption. Uses zero unsafe code.
pub(crate) fn profile_arrow_seeker_as<R: Read + Seek>(
    mut reader: R,
    file_len: u64,
    format: ArrowFormatKind,
) -> Result<ArrowShapeOutput, ArrowProfileError> {
    match format {
        ArrowFormatKind::IpcFile => {
            if file_len < ARROW_FILE_MIN_BYTES {
                return Err(ArrowProfileError::FooterMalformed(format!(
                    "Arrow IPC File too short ({file_len} bytes; minimum is {ARROW_FILE_MIN_BYTES})"
                )));
            }
            let mut header = [0u8; 8];
            reader.read_exact(&mut header)?;
            if &header != ARROW_FILE_HEADER {
                return Err(ArrowProfileError::IpcMalformed(
                    "invalid Arrow IPC File leading ARROW1\\0\\0 header".to_owned(),
                ));
            }
            let seek_reader = ArrowSeekReader::new_at_offset(
                reader,
                file_len,
                8,
                8,
                (ARROW_MAX_MESSAGE_BYTES as u64) + ARROW_FILE_MIN_BYTES,
                0,
                ARROW_IPC_FILE_MAX_SEEKS,
            );
            profile_ipc_file_after_header(seek_reader)
        }
        ArrowFormatKind::FeatherV1 => {
            if file_len < FEATHER_V1_MIN_BYTES {
                return Err(ArrowProfileError::FooterMalformed(format!(
                    "Feather v1 file too short ({file_len} bytes; minimum is {FEATHER_V1_MIN_BYTES})"
                )));
            }
            let mut header = [0u8; 4];
            reader.read_exact(&mut header)?;
            if &header != FEATHER_V1_MAGIC {
                return Err(ArrowProfileError::IpcMalformed(
                    "invalid Feather v1 leading FEA1 header".to_owned(),
                ));
            }
            let seek_reader = ArrowSeekReader::new_at_offset(
                reader,
                file_len,
                4,
                4,
                (ARROW_MAX_MESSAGE_BYTES as u64) + FEATHER_V1_MIN_BYTES,
                0,
                ARROW_IPC_FILE_MAX_SEEKS,
            );
            profile_feather_v1_after_header(seek_reader)
        }
        ArrowFormatKind::IpcStream => {
            let seek_reader = ArrowSeekReader::new_at_offset(
                reader,
                file_len,
                0,
                0,
                ARROW_MAX_MESSAGE_BYTES as u64,
                0,
                ARROW_IPC_STREAM_MAX_SEEKS,
            );
            profile_ipc_stream_with_reader(seek_reader, None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a valid minimal 44-byte FlatBuffers Arrow `Message(Schema)` buffer for testing.
    ///
    /// Accepts no parameters. Returns a 44-byte FlatBuffers `Message` with `version = V5 (4)`,
    /// `header_type = Schema (1)`, and a non-overlapping forward `Schema` table at offset 36.
    fn valid_schema_message() -> Vec<u8> {
        let mut fb = vec![0u8; 44];
        fb[0..4].copy_from_slice(&4u32.to_le_bytes()); // root_offset = 4
        fb[4..8].copy_from_slice(&(-16i32).to_le_bytes()); // vtable at 4 - (-16) = 20
        fb[8..10].copy_from_slice(&4i16.to_le_bytes()); // version = V5 (4)
        fb[10] = 1u8; // header_type = Schema (1)
        fb[12..16].copy_from_slice(&24u32.to_le_bytes()); // header uoffset -> 12 + 24 = 36
        fb[20..22].copy_from_slice(&10u16.to_le_bytes()); // vtable_len = 10
        fb[22..24].copy_from_slice(&16u16.to_le_bytes()); // object_size = 16 (Message spans 4..20)
        fb[24..26].copy_from_slice(&4u16.to_le_bytes()); // field 0 (version) rel = 4
        fb[26..28].copy_from_slice(&6u16.to_le_bytes()); // field 1 (header_type) rel = 6
        fb[28..30].copy_from_slice(&8u16.to_le_bytes()); // field 2 (header) rel = 8
        fb[36..40].copy_from_slice(&(-4i32).to_le_bytes()); // Schema vtable at 40
        fb[40..42].copy_from_slice(&4u16.to_le_bytes()); // Schema vtable_len = 4
        fb[42..44].copy_from_slice(&4u16.to_le_bytes()); // Schema object_size = 4
        fb
    }

    /// Verifies `is_valid_ipc_stream_schema_message` accepts valid messages and rejects
    /// width overflows, soffset overlaps, zero/overlapping `Schema` offsets, and truncated vtables ([B5]).
    #[test]
    fn ipc_stream_schema_validator_rejects_malformed_flatbuffers_edges() {
        let valid = valid_schema_message();
        assert!(is_valid_ipc_stream_schema_message(&valid));

        // 1. Multi-byte field (`header` u32, width 4) extending past `object_size` (16 -> 10).
        let mut field_past_object = valid.clone();
        field_past_object[22..24].copy_from_slice(&10u16.to_le_bytes()); // rel=8 + width=4 = 12 > 10
        assert!(!is_valid_ipc_stream_schema_message(&field_past_object));

        // 2. Field overlapping leading i32 soffset word (`rel = 2 < 4`).
        let mut soffset_overlap = valid.clone();
        soffset_overlap[24..26].copy_from_slice(&2u16.to_le_bytes());
        assert!(!is_valid_ipc_stream_schema_message(&soffset_overlap));

        // 3. `rel_off == 0` (self-referential Schema offset).
        let mut zero_rel = valid.clone();
        zero_rel[12..16].copy_from_slice(&0u32.to_le_bytes());
        assert!(!is_valid_ipc_stream_schema_message(&zero_rel));

        // 4. Forward but overlapping Schema reference (`rel_off = 4` -> schema_pos = 16 < message_end = 20).
        let mut overlapping_schema = valid.clone();
        overlapping_schema[12..16].copy_from_slice(&4u32.to_le_bytes());
        assert!(!is_valid_ipc_stream_schema_message(&overlapping_schema));

        // 5. Truncated Schema vtable (drop last 2 bytes).
        let mut truncated_vtable = valid.clone();
        truncated_vtable.truncate(42);
        assert!(!is_valid_ipc_stream_schema_message(&truncated_vtable));

        // 6. Schema with out-of-bounds `fields` vector length.
        let mut bad_fields_vec = vec![0u8; 64];
        bad_fields_vec[..36].copy_from_slice(&valid[..36]);
        // Schema table at 36 (object_size = 8): soffset -> vtable at 44; field 1 (fields) at rel=4 -> offset 40
        bad_fields_vec[36..40].copy_from_slice(&(-8i32).to_le_bytes()); // vtable at 44
        bad_fields_vec[40..44].copy_from_slice(&16u32.to_le_bytes()); // vec_pos = 40 + 16 = 56
        bad_fields_vec[44..46].copy_from_slice(&8u16.to_le_bytes()); // s_vtable_len = 8
        bad_fields_vec[46..48].copy_from_slice(&8u16.to_le_bytes()); // s_object_size = 8
        bad_fields_vec[48..50].copy_from_slice(&0u16.to_le_bytes()); // endianness omitted
        bad_fields_vec[50..52].copy_from_slice(&4u16.to_le_bytes()); // fields rel = 4
        bad_fields_vec[56..60].copy_from_slice(&50u32.to_le_bytes()); // claims 50 elements (200 B > remaining 4 B)
        assert!(!is_valid_ipc_stream_schema_message(&bad_fields_vec));

        // 7. Schema with 1 `fields` element whose relative offset points outside `meta_bytes` ([B5]).
        let mut oob_field_elem = vec![0u8; 64];
        oob_field_elem[..36].copy_from_slice(&valid[..36]);
        oob_field_elem[36..40].copy_from_slice(&(-8i32).to_le_bytes()); // Schema vtable at 44
        oob_field_elem[40..44].copy_from_slice(&16u32.to_le_bytes()); // vec_pos = 40 + 16 = 56
        oob_field_elem[44..46].copy_from_slice(&8u16.to_le_bytes()); // s_vtable_len = 8
        oob_field_elem[46..48].copy_from_slice(&8u16.to_le_bytes()); // s_object_size = 8
        oob_field_elem[48..50].copy_from_slice(&0u16.to_le_bytes()); // endianness omitted
        oob_field_elem[50..52].copy_from_slice(&4u16.to_le_bytes()); // fields rel = 4
        oob_field_elem[56..60].copy_from_slice(&1u32.to_le_bytes()); // vec_len = 1
        oob_field_elem[60..64].copy_from_slice(&100u32.to_le_bytes()); // elem 0 -> offset 160 > 64!
        assert!(!is_valid_ipc_stream_schema_message(&oob_field_elem));

        // 8. Schema with 1 `fields` element pointing to a truncated/invalid `Field` table ([B5]).
        let mut bad_field_table = vec![0u8; 72];
        bad_field_table[..60].copy_from_slice(&oob_field_elem[..60]);
        bad_field_table[60..64].copy_from_slice(&4u32.to_le_bytes()); // elem 0 -> Field table at 64
        bad_field_table[64..68].copy_from_slice(&(-4i32).to_le_bytes()); // Field vtable at 68
        bad_field_table[68..70].copy_from_slice(&12u16.to_le_bytes()); // Field vtable_len = 12 (extends past 72!)
        bad_field_table[70..72].copy_from_slice(&4u16.to_le_bytes());
        assert!(!is_valid_ipc_stream_schema_message(&bad_field_table));

        // 9. Positive: Schema with 1 valid `Field` table passes cleanly ([B5]).
        let mut good_field_table = bad_field_table;
        good_field_table[68..70].copy_from_slice(&4u16.to_le_bytes()); // valid vtable_len = 4
        assert!(is_valid_ipc_stream_schema_message(&good_field_table));

        // 10. `Field` with out-of-bounds `name` string offset -> rejected ([B5]).
        let mut bad_field_name = vec![0u8; 96];
        bad_field_name[..60].copy_from_slice(&oob_field_elem[..60]);
        bad_field_name[60..64].copy_from_slice(&4u32.to_le_bytes()); // Field table at 64 (object_size = 8)
        bad_field_name[64..68].copy_from_slice(&(-8i32).to_le_bytes()); // Field vtable at 72
        bad_field_name[68..72].copy_from_slice(&200u32.to_le_bytes()); // name uoffset -> 268 > 96!
        bad_field_name[72..74].copy_from_slice(&6u16.to_le_bytes()); // vtable_len = 6 (slot 0)
        bad_field_name[74..76].copy_from_slice(&8u16.to_le_bytes()); // object_size = 8
        bad_field_name[76..78].copy_from_slice(&4u16.to_le_bytes()); // slot 0 (name) rel = 4
        assert!(!is_valid_ipc_stream_schema_message(&bad_field_name));

        // 11. `Field` with out-of-bounds `type` table offset -> rejected ([B5]).
        let mut bad_field_type = vec![0u8; 96];
        bad_field_type[..60].copy_from_slice(&oob_field_elem[..60]);
        bad_field_type[60..64].copy_from_slice(&4u32.to_le_bytes()); // Field table at 64 (object_size = 12)
        bad_field_type[64..68].copy_from_slice(&(-12i32).to_le_bytes()); // Field vtable at 76
        bad_field_type[68] = 2u8; // type_type = Int (2)
        bad_field_type[72..76].copy_from_slice(&200u32.to_le_bytes()); // type uoffset -> 272 > 96!
        bad_field_type[76..78].copy_from_slice(&12u16.to_le_bytes()); // vtable_len = 12 (slots 0..3)
        bad_field_type[78..80].copy_from_slice(&12u16.to_le_bytes()); // object_size = 12
        bad_field_type[84..86].copy_from_slice(&4u16.to_le_bytes()); // slot 2 (type_type) rel = 4
        bad_field_type[86..88].copy_from_slice(&8u16.to_le_bytes()); // slot 3 (type) rel = 8
        assert!(!is_valid_ipc_stream_schema_message(&bad_field_type));

        // 12. `Field` with out-of-bounds `children[0]` element offset -> rejected ([B5]).
        let mut bad_field_child = vec![0u8; 112];
        bad_field_child[..60].copy_from_slice(&oob_field_elem[..60]);
        bad_field_child[60..64].copy_from_slice(&4u32.to_le_bytes()); // Field table at 64 (object_size = 8)
        bad_field_child[64..68].copy_from_slice(&(-8i32).to_le_bytes()); // Field vtable at 72
        bad_field_child[68..72].copy_from_slice(&28u32.to_le_bytes()); // children vec_pos = 68 + 28 = 96
        bad_field_child[72..74].copy_from_slice(&16u16.to_le_bytes()); // vtable_len = 16 (slots 0..5)
        bad_field_child[74..76].copy_from_slice(&8u16.to_le_bytes()); // object_size = 8
        bad_field_child[86..88].copy_from_slice(&4u16.to_le_bytes()); // slot 5 (children) rel = 4
        bad_field_child[96..100].copy_from_slice(&1u32.to_le_bytes()); // children vec_len = 1
        bad_field_child[100..104].copy_from_slice(&500u32.to_le_bytes()); // children[0] -> 600 > 112!
        assert!(!is_valid_ipc_stream_schema_message(&bad_field_child));

        // 13. Non-NUL-terminated `Field.name` string -> rejected; with NUL byte -> accepted ([B5]).
        let mut non_nul_name = vec![0u8; 90];
        non_nul_name[..60].copy_from_slice(&oob_field_elem[..60]);
        non_nul_name[60..64].copy_from_slice(&4u32.to_le_bytes()); // Field table at 64 (object_size = 8)
        non_nul_name[64..68].copy_from_slice(&(-8i32).to_le_bytes()); // Field vtable at 72
        non_nul_name[68..72].copy_from_slice(&12u32.to_le_bytes()); // name string at 68 + 12 = 80
        non_nul_name[72..74].copy_from_slice(&6u16.to_le_bytes()); // vtable_len = 6 (slot 0)
        non_nul_name[74..76].copy_from_slice(&8u16.to_le_bytes()); // object_size = 8
        non_nul_name[76..78].copy_from_slice(&4u16.to_le_bytes()); // slot 0 (name) rel = 4
        non_nul_name[80..84].copy_from_slice(&4u32.to_le_bytes()); // string len = 4
        non_nul_name[84..88].copy_from_slice(b"col1");
        non_nul_name[88] = b'X'; // missing FlatBuffers NUL terminator!
        assert!(!is_valid_ipc_stream_schema_message(&non_nul_name));
        non_nul_name[88] = 0; // restore NUL terminator -> valid!
        assert!(is_valid_ipc_stream_schema_message(&non_nul_name));

        // 14. `Union` type (`type_type == 14`) with out-of-frame `typeIds` vector -> rejected ([B5]).
        let mut bad_union_ids = vec![0u8; 128];
        bad_union_ids[..60].copy_from_slice(&oob_field_elem[..60]);
        bad_union_ids[60..64].copy_from_slice(&4u32.to_le_bytes()); // Field table at 64 (object_size = 12)
        bad_union_ids[64..68].copy_from_slice(&(-12i32).to_le_bytes()); // Field vtable at 76
        bad_union_ids[68] = 14u8; // type_type = Union (14)
        bad_union_ids[72..76].copy_from_slice(&20u32.to_le_bytes()); // Union table at 72 + 20 = 92
        bad_union_ids[76..78].copy_from_slice(&12u16.to_le_bytes()); // Field vtable_len = 12
        bad_union_ids[78..80].copy_from_slice(&12u16.to_le_bytes()); // Field object_size = 12
        bad_union_ids[84..86].copy_from_slice(&4u16.to_le_bytes()); // slot 2 (type_type) rel = 4
        bad_union_ids[86..88].copy_from_slice(&8u16.to_le_bytes()); // slot 3 (type) rel = 8
        // Union table at 92 (object_size = 8): soffset -> vtable at 100; slot 1 (`typeIds`) at rel=4 -> offset 96
        bad_union_ids[92..96].copy_from_slice(&(-8i32).to_le_bytes()); // Union vtable at 100
        bad_union_ids[96..100].copy_from_slice(&16u32.to_le_bytes()); // typeIds vec at 96 + 16 = 112
        bad_union_ids[100..102].copy_from_slice(&8u16.to_le_bytes()); // Union vtable_len = 8 (slots 0..1)
        bad_union_ids[102..104].copy_from_slice(&8u16.to_le_bytes()); // Union object_size = 8
        bad_union_ids[104..106].copy_from_slice(&0u16.to_le_bytes()); // mode omitted
        bad_union_ids[106..108].copy_from_slice(&4u16.to_le_bytes()); // slot 1 (typeIds) rel = 4
        bad_union_ids[112..116].copy_from_slice(&100u32.to_le_bytes()); // claims 100 i32s (400 B > remaining 12 B!)
        assert!(!is_valid_ipc_stream_schema_message(&bad_union_ids));

        // 15. Malformed `Decimal` (`type_type == ARROW_TYPE_DECIMAL == 7`) with truncated
        //     `scale`/`bitWidth` slot (`rel = 8 + width = 4 = 12 > object_size = 10`) -> rejected ([B5]).
        let mut bad_decimal = vec![0u8; 128];
        bad_decimal[..60].copy_from_slice(&oob_field_elem[..60]);
        bad_decimal[60..64].copy_from_slice(&4u32.to_le_bytes()); // Field table at 64 (object_size = 12)
        bad_decimal[64..68].copy_from_slice(&(-12i32).to_le_bytes()); // Field vtable at 76
        bad_decimal[68] = ARROW_TYPE_DECIMAL; // type_type = Decimal (7)
        bad_decimal[72..76].copy_from_slice(&20u32.to_le_bytes()); // Decimal table at 72 + 20 = 92
        bad_decimal[76..78].copy_from_slice(&12u16.to_le_bytes()); // Field vtable_len = 12
        bad_decimal[78..80].copy_from_slice(&12u16.to_le_bytes()); // Field object_size = 12
        bad_decimal[84..86].copy_from_slice(&4u16.to_le_bytes()); // slot 2 (type_type) rel = 4
        bad_decimal[86..88].copy_from_slice(&8u16.to_le_bytes()); // slot 3 (type) rel = 8
        // Decimal table at 92: vtable at 108 (rel = -16), precision at rel=4, scale at rel=8 (truncated!).
        bad_decimal[92..96].copy_from_slice(&(-16i32).to_le_bytes()); // Decimal vtable at 108
        bad_decimal[108..110].copy_from_slice(&10u16.to_le_bytes()); // vtable_len = 10 (slots 0..2)
        bad_decimal[110..112].copy_from_slice(&10u16.to_le_bytes()); // object_size = 10 (too small for scale/bitWidth!)
        bad_decimal[112..114].copy_from_slice(&4u16.to_le_bytes()); // slot 0 (precision) rel = 4
        bad_decimal[114..116].copy_from_slice(&8u16.to_le_bytes()); // slot 1 (scale) rel = 8 -> 8 + 4 > 10!
        bad_decimal[116..118].copy_from_slice(&12u16.to_le_bytes()); // slot 2 (bitWidth) rel = 12 -> 12 + 4 > 10!
        assert!(!is_valid_ipc_stream_schema_message(&bad_decimal));
        bad_decimal[110..112].copy_from_slice(&16u16.to_le_bytes()); // restore object_size = 16 -> valid!
        assert!(is_valid_ipc_stream_schema_message(&bad_decimal));

        // 16. Malformed `FixedSizeBinary` (`type_type == ARROW_TYPE_FIXED_SIZE_BINARY == 15`)
        //     with truncated `byteWidth` slot (`rel = 4 + width = 4 = 8 > object_size = 6`) -> rejected ([B5]).
        let mut bad_fixed_bin = vec![0u8; 120];
        bad_fixed_bin[..60].copy_from_slice(&oob_field_elem[..60]);
        bad_fixed_bin[60..64].copy_from_slice(&4u32.to_le_bytes()); // Field table at 64 (object_size = 12)
        bad_fixed_bin[64..68].copy_from_slice(&(-12i32).to_le_bytes()); // Field vtable at 76
        bad_fixed_bin[68] = ARROW_TYPE_FIXED_SIZE_BINARY; // type_type = FixedSizeBinary (15)
        bad_fixed_bin[72..76].copy_from_slice(&20u32.to_le_bytes()); // FixedSizeBinary table at 92
        bad_fixed_bin[76..78].copy_from_slice(&12u16.to_le_bytes()); // Field vtable_len = 12
        bad_fixed_bin[78..80].copy_from_slice(&12u16.to_le_bytes()); // Field object_size = 12
        bad_fixed_bin[84..86].copy_from_slice(&4u16.to_le_bytes()); // slot 2 (type_type) rel = 4
        bad_fixed_bin[86..88].copy_from_slice(&8u16.to_le_bytes()); // slot 3 (type) rel = 8
        // FixedSizeBinary table at 92: vtable at 100 (rel = -8), byteWidth (i32) at rel = 4.
        bad_fixed_bin[92..96].copy_from_slice(&(-8i32).to_le_bytes()); // vtable at 100
        bad_fixed_bin[100..102].copy_from_slice(&6u16.to_le_bytes()); // vtable_len = 6 (slot 0)
        bad_fixed_bin[102..104].copy_from_slice(&6u16.to_le_bytes()); // object_size = 6 (rel=4 + width=4 = 8 > 6!)
        bad_fixed_bin[104..106].copy_from_slice(&4u16.to_le_bytes()); // slot 0 (byteWidth) rel = 4
        assert!(!is_valid_ipc_stream_schema_message(&bad_fixed_bin));
        bad_fixed_bin[102..104].copy_from_slice(&8u16.to_le_bytes()); // restore object_size = 8 -> valid!
        assert!(is_valid_ipc_stream_schema_message(&bad_fixed_bin));

        // 17. Out-of-frame `Message.custom_metadata` (slot 4, vtable offset 12) -> rejected ([B5]).
        let mut bad_msg_meta = vec![0u8; 72];
        bad_msg_meta[0..4].copy_from_slice(&4u32.to_le_bytes()); // root_offset = 4
        bad_msg_meta[4..8].copy_from_slice(&(-28i32).to_le_bytes()); // vtable at 4 - (-28) = 32
        bad_msg_meta[8..10].copy_from_slice(&4i16.to_le_bytes()); // version = V5 (4)
        bad_msg_meta[10] = 1u8; // header_type = Schema (1)
        bad_msg_meta[12..16].copy_from_slice(&40u32.to_le_bytes()); // header -> 12 + 40 = 52
        bad_msg_meta[16..24].copy_from_slice(&0i64.to_le_bytes()); // bodyLength = 0
        bad_msg_meta[24..28].copy_from_slice(&500u32.to_le_bytes()); // custom_metadata -> 524 > 72!
        // Message vtable at 32 (vtable_len = 14 -> slots 0..4, object_size = 24 -> spans 4..28).
        bad_msg_meta[32..34].copy_from_slice(&14u16.to_le_bytes()); // vtable_len = 14
        bad_msg_meta[34..36].copy_from_slice(&24u16.to_le_bytes()); // object_size = 24
        bad_msg_meta[36..38].copy_from_slice(&4u16.to_le_bytes()); // slot 0 (version) rel = 4
        bad_msg_meta[38..40].copy_from_slice(&6u16.to_le_bytes()); // slot 1 (header_type) rel = 6
        bad_msg_meta[40..42].copy_from_slice(&8u16.to_le_bytes()); // slot 2 (header) rel = 8
        bad_msg_meta[42..44].copy_from_slice(&12u16.to_le_bytes()); // slot 3 (bodyLength) rel = 12
        bad_msg_meta[44..46].copy_from_slice(&20u16.to_le_bytes()); // slot 4 (custom_metadata) rel = 20
        // Valid empty Schema table at 52 (vtable at 56).
        bad_msg_meta[52..56].copy_from_slice(&(-4i32).to_le_bytes());
        bad_msg_meta[56..58].copy_from_slice(&4u16.to_le_bytes());
        bad_msg_meta[58..60].copy_from_slice(&4u16.to_le_bytes());
        // Valid empty vector at offset 64 (for positive flip check).
        bad_msg_meta[64..68].copy_from_slice(&0u32.to_le_bytes());
        assert!(!is_valid_ipc_stream_schema_message(&bad_msg_meta));
        bad_msg_meta[24..28].copy_from_slice(&40u32.to_le_bytes()); // 24 + 40 = 64 -> valid 0-len vec!
        assert!(is_valid_ipc_stream_schema_message(&bad_msg_meta));

        // 18. Out-of-frame `Schema.features` (`[i64]` at slot 3, vtable offset 10) -> rejected ([B5]).
        let mut bad_features = vec![0u8; 80];
        bad_features[..36].copy_from_slice(&valid[..36]);
        // Schema table at 36 (object_size = 8): soffset -> vtable at 44; slot 3 (features) rel = 4 -> offset 40.
        bad_features[36..40].copy_from_slice(&(-8i32).to_le_bytes()); // Schema vtable at 44
        bad_features[40..44].copy_from_slice(&24u32.to_le_bytes()); // features vec at 40 + 24 = 64
        bad_features[44..46].copy_from_slice(&12u16.to_le_bytes()); // s_vtable_len = 12 (slots 0..3)
        bad_features[46..48].copy_from_slice(&8u16.to_le_bytes()); // s_object_size = 8
        bad_features[54..56].copy_from_slice(&4u16.to_le_bytes()); // slot 3 (features) rel = 4
        bad_features[64..68].copy_from_slice(&10u32.to_le_bytes()); // claims 10 i64s (80 B > remaining 12 B!)
        assert!(!is_valid_ipc_stream_schema_message(&bad_features));
        bad_features[64..68].copy_from_slice(&1u32.to_le_bytes()); // 1 i64 (8 B -> ends at 76 <= 80) -> valid!
        assert!(is_valid_ipc_stream_schema_message(&bad_features));

        // 19. Non-zero `Message.bodyLength` (`-1` or `16`) on a `Schema` message -> rejected ([B5]).
        let mut bad_body_len = bad_msg_meta;
        bad_body_len[16..24].copy_from_slice(&(-1i64).to_le_bytes());
        assert!(!is_valid_ipc_stream_schema_message(&bad_body_len));
        bad_body_len[16..24].copy_from_slice(&16i64.to_le_bytes());
        assert!(!is_valid_ipc_stream_schema_message(&bad_body_len));
        bad_body_len[16..24].copy_from_slice(&0i64.to_le_bytes());
        assert!(is_valid_ipc_stream_schema_message(&bad_body_len));
    }

    /// Shared log of byte spans `(start, end)` read by [`TrackedCursor`].
    type SpanLog = std::rc::Rc<std::cell::RefCell<Vec<(u64, u64)>>>;
    /// Shared counter of explicit seek operations issued on [`TrackedCursor`].
    type SeekCounter = std::rc::Rc<std::cell::RefCell<usize>>;

    /// Instrumented `Read + Seek` wrapper proving zero payload bytes are ever read.
    struct TrackedCursor {
        inner: std::io::Cursor<Vec<u8>>,
        spans: SpanLog,
        seeks: SeekCounter,
    }

    impl TrackedCursor {
        /// Creates a tracked cursor over `bytes` with shared span and seek counters.
        ///
        /// Accepts an owned byte buffer. Returns `(TrackedCursor, SpanLog, SeekCounter)`.
        /// Performs no I/O and cannot fail.
        fn new(bytes: Vec<u8>) -> (Self, SpanLog, SeekCounter) {
            let spans = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
            let seeks = std::rc::Rc::new(std::cell::RefCell::new(0));
            (
                Self {
                    inner: std::io::Cursor::new(bytes),
                    spans: std::rc::Rc::clone(&spans),
                    seeks: std::rc::Rc::clone(&seeks),
                },
                spans,
                seeks,
            )
        }
    }

    impl Read for TrackedCursor {
        /// Reads bytes from the underlying cursor and records the exact `[start, end)` span.
        ///
        /// Accepts `&mut self` and destination buffer `buf`. Returns bytes read or I/O error.
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let start = self.inner.position();
            let n = self.inner.read(buf)?;
            if n > 0 {
                self.spans.borrow_mut().push((start, start + n as u64));
            }
            Ok(n)
        }
    }

    impl Seek for TrackedCursor {
        /// Seeks the underlying cursor and increments the recorded seek counter.
        ///
        /// Accepts `&mut self` and `pos`. Returns the new stream offset or I/O error.
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            *self.seeks.borrow_mut() += 1;
            self.inner.seek(pos)
        }
    }

    /// Asserts that no recorded read span overlaps any forbidden payload byte range `[start, end)`.
    ///
    /// Accepts recorded read spans and forbidden payload intervals. Panics with span details
    /// if any byte inside a forbidden payload range was touched.
    fn assert_no_payload_overlap(spans: &[(u64, u64)], forbidden_ranges: &[(u64, u64)]) {
        for &(r_start, r_end) in spans {
            for &(f_start, f_end) in forbidden_ranges {
                assert!(
                    r_end <= f_start || r_start >= f_end,
                    "read span [{r_start}..{r_end}) overlapped forbidden payload [{f_start}..{f_end})"
                );
            }
        }
    }

    /// Hand-encoded Feather v1 (`FEA1`) reference byte fixture (`num_rows = 19`, `"score": DOUBLE`,
    /// 16-byte sentinel data at `[4..20]`, 120-byte `CTable` at `[20..140]`, 8-byte trailer at `[140..148]`).
    const REF_FEATHER_V1_FILE: &[u8] = &[
        // 0..4: leading FEA1 magic
        b'F', b'E', b'A', b'1',
        // 4..20: 16-byte sentinel column data (must NEVER be read)
        b'S', b'E', b'N', b'T', b'I', b'N', b'E', b'L', b'_', b'F', b'E', b'A', b'T', b'H', b'R',
        b'1',
        // 20..140: 120-byte FlatBuffers CTable (local offsets 0..120)
        // 0..4: root_offset = 4
        4, 0, 0, 0,
        // 4..24: CTable (soffset = -20 -> vtable at 24; num_rows = 19; columns uoff = 24 -> 40; version = 2)
        0xEC, 0xFF, 0xFF, 0xFF, 19, 0, 0, 0, 0, 0, 0, 0, 24, 0, 0, 0, 2, 0, 0, 0,
        // 24..36: CTable vtable (len=12, obj=20, desc=0, num_rows=4, columns=12, version=16) + 4B pad
        12, 0, 20, 0, 0, 0, 4, 0, 12, 0, 16, 0, 0, 0, 0, 0,
        // 40..48: columns vector (len=1, elem[0] uoff=4 -> Column at 48)
        1, 0, 0, 0, 4, 0, 0, 0,
        // 48..60: Column (soffset = -12 -> vtable at 60; name uoff=16 -> 68; values uoff=24 -> 80)
        0xF4, 0xFF, 0xFF, 0xFF, 16, 0, 0, 0, 24, 0, 0, 0,
        // 60..68: Column vtable (len=8, obj=12, name=4, values=8)
        8, 0, 12, 0, 4, 0, 8, 0, // 68..80: string "score" (len=5 + bytes + NUL + 2B pad)
        5, 0, 0, 0, b's', b'c', b'o', b'r', b'e', 0, 0, 0,
        // 80..104: PrimitiveArray (soffset=-24 -> vtable at 104; type=10 DOUBLE; pad; offset=4; total_bytes=16)
        0xE8, 0xFF, 0xFF, 0xFF, 10, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0,
        // 104..120: PrimitiveArray vtable (len=16, obj=24, type=4, enc=0, offset=8, len=0, null=0, total_bytes=16)
        16, 0, 24, 0, 4, 0, 0, 0, 8, 0, 0, 0, 0, 0, 16, 0,
        // 140..148: trailer (meta_len = 120 + "FEA1")
        120, 0, 0, 0, b'F', b'E', b'A', b'1',
    ];

    /// Hand-encoded Arrow IPC Stream reference byte fixture (`Schema("id": INT64)` +
    /// `RecordBatch(length=7, bodyLength=16)` with sentinel body at `[200..216]` + EOS).
    const REF_ARROW_IPC_STREAM: &[u8] = &[
        // 0..8: continuation + meta_len = 120
        0xFF, 0xFF, 0xFF, 0xFF, 120, 0, 0, 0,
        // 8..128: Message(Schema) (120 bytes, local 0..120)
        // 0..4: root_offset = 4
        4, 0, 0, 0,
        // 4..20: Message (soffset=-16 -> 20; version=4; header_type=1 Schema; header uoff=24 -> 36)
        0xF0, 0xFF, 0xFF, 0xFF, 4, 0, 1, 0, 24, 0, 0, 0, 0, 0, 0, 0,
        // 20..36: Message vtable (len=10, obj=16, ver=4, ht=6, hdr=8) + 6B pad
        10, 0, 16, 0, 4, 0, 6, 0, 8, 0, 0, 0, 0, 0, 0, 0,
        // 36..44: Schema (soffset=-8 -> 44; fields uoff=12 -> 52)
        0xF8, 0xFF, 0xFF, 0xFF, 12, 0, 0, 0,
        // 44..52: Schema vtable (len=8, obj=8, endian=0, fields=4)
        8, 0, 8, 0, 0, 0, 4, 0, // 52..60: fields vec (len=1, elem[0] uoff=4 -> Field at 60)
        1, 0, 0, 0, 4, 0, 0, 0,
        // 60..76: Field (soffset=-16 -> 76; name uoff=24 -> 88; nullable=1; type_type=2 Int; type uoff=24 -> 96)
        0xF0, 0xFF, 0xFF, 0xFF, 24, 0, 0, 0, 1, 2, 0, 0, 24, 0, 0, 0,
        // 76..88: Field vtable (len=12, obj=16, name=4, null=8, tt=9, t=12)
        12, 0, 16, 0, 4, 0, 8, 0, 9, 0, 12, 0,
        // 88..96: string "id" (len=2 + "id" + NUL + pad)
        2, 0, 0, 0, b'i', b'd', 0, 0,
        // 96..108: Int table (soffset=-12 -> 108; bitWidth=64; is_signed=1)
        0xF4, 0xFF, 0xFF, 0xFF, 64, 0, 0, 0, 1, 0, 0, 0,
        // 108..120: Int vtable (len=8, obj=12, bw=4, signed=8) + 4B pad
        8, 0, 12, 0, 4, 0, 8, 0, 0, 0, 0, 0, // 128..136: continuation + meta_len = 64
        0xFF, 0xFF, 0xFF, 0xFF, 64, 0, 0, 0,
        // 136..200: Message(RecordBatch) (64 bytes, local 0..64)
        // 0..4: root_offset = 4
        4, 0, 0, 0,
        // 4..24: Message (soffset=-20 -> 24; ver=4; ht=3 RecordBatch; hdr uoff=28 -> 40; bodyLength=16)
        0xEC, 0xFF, 0xFF, 0xFF, 4, 0, 3, 0, 28, 0, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0,
        // 24..40: Message vtable (len=12, obj=20, ver=4, ht=6, hdr=8, bodyLen=12) + 4B pad
        12, 0, 20, 0, 4, 0, 6, 0, 8, 0, 12, 0, 0, 0, 0, 0,
        // 40..52: RecordBatch (soffset=-12 -> 52; length=7)
        0xF4, 0xFF, 0xFF, 0xFF, 7, 0, 0, 0, 0, 0, 0, 0,
        // 52..64: RecordBatch vtable (len=6, obj=12, length=4) + 6B pad
        6, 0, 12, 0, 4, 0, 0, 0, 0, 0, 0, 0,
        // 200..216: 16-byte sentinel RecordBatch body (must NEVER be read)
        b'S', b'E', b'N', b'T', b'I', b'N', b'E', b'L', b'_', b'S', b'T', b'R', b'M', b'_', b'0',
        b'1', // 216..224: EOS marker
        0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0,
    ];

    /// Hand-encoded Arrow IPC File (`ARROW1\0\0`) reference byte fixture (embedded `Schema`
    /// `"id": INT64` at `[8..136]`, 1 `RecordBatch` of 42 rows at `[136..208]` with 16-byte
    /// sentinel body at `[208..224]`, 8-byte continuation EOS at `[224..232]`, 160-byte
    /// `Footer` at `[232..392]`, 10-byte trailer at `[392..402]`).
    const REF_ARROW_IPC_FILE: &[u8] = &[
        // 0..8: leading ARROW1\0\0 magic
        b'A', b'R', b'R', b'O', b'W', b'1', 0, 0,
        // 8..136: framed embedded Schema("id": INT64) (8B prefix + 120B Message)
        0xFF, 0xFF, 0xFF, 0xFF, 120, 0, 0, 0, 4, 0, 0, 0, 0xF0, 0xFF, 0xFF, 0xFF, 4, 0, 1, 0, 24, 0,
        0, 0, 0, 0, 0, 0, 10, 0, 16, 0, 4, 0, 6, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0xF8, 0xFF, 0xFF, 0xFF,
        12, 0, 0, 0, 8, 0, 8, 0, 0, 0, 4, 0, 1, 0, 0, 0, 4, 0, 0, 0, 0xF0, 0xFF, 0xFF, 0xFF, 24, 0,
        0, 0, 1, 2, 0, 0, 24, 0, 0, 0, 12, 0, 16, 0, 4, 0, 8, 0, 9, 0, 12, 0, 2, 0, 0, 0, b'i',
        b'd', 0, 0, 0xF4, 0xFF, 0xFF, 0xFF, 64, 0, 0, 0, 1, 0, 0, 0, 8, 0, 12, 0, 4, 0, 8, 0, 0, 0,
        0, 0,
        // 136..208: framed RecordBatch message (8B prefix + 64B Message => metaDataLength = 72)
        0xFF, 0xFF, 0xFF, 0xFF, 64, 0, 0, 0,
        // Message(RecordBatch) (local 0..64): length=42, bodyLength=16
        4, 0, 0, 0, 0xEC, 0xFF, 0xFF, 0xFF, 4, 0, 3, 0, 28, 0, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0, 12, 0,
        20, 0, 4, 0, 6, 0, 8, 0, 12, 0, 0, 0, 0, 0, 0xF4, 0xFF, 0xFF, 0xFF, 42, 0, 0, 0, 0, 0, 0,
        0, 6, 0, 12, 0, 4, 0, 0, 0, 0, 0, 0, 0,
        // 208..224: 16-byte sentinel RecordBatch body (must NEVER be read)
        b'S', b'E', b'N', b'T', b'I', b'N', b'E', b'L', b'_', b'I', b'P', b'C', b'_', b'B', b'D',
        b'Y', // 224..232: 8-byte continuation EOS marker
        0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0,
        // 232..392: 160-byte FlatBuffers Footer (local 0..160)
        // 0..4: root_offset = 4
        4, 0, 0, 0,
        // 4..20: Footer (soffset=-16 -> 20; ver=4; schema uoff=24 -> 36; recordBatches uoff=112 -> 128)
        0xF0, 0xFF, 0xFF, 0xFF, 4, 0, 0, 0, 24, 0, 0, 0, 112, 0, 0, 0,
        // 20..36: Footer vtable (len=12, obj=16, ver=4, schema=8, dicts=0, rbs=12) + 4B pad
        12, 0, 16, 0, 4, 0, 8, 0, 0, 0, 12, 0, 0, 0, 0, 0,
        // 36..128: Schema("id": INT64) (local 36..116) + 12B pad to 128
        0xF8, 0xFF, 0xFF, 0xFF, 12, 0, 0, 0, 8, 0, 8, 0, 0, 0, 4, 0, 1, 0, 0, 0, 4, 0, 0, 0, 0xF0,
        0xFF, 0xFF, 0xFF, 24, 0, 0, 0, 1, 2, 0, 0, 24, 0, 0, 0, 12, 0, 16, 0, 4, 0, 8, 0, 9, 0, 12,
        0, 2, 0, 0, 0, b'i', b'd', 0, 0, 0xF4, 0xFF, 0xFF, 0xFF, 64, 0, 0, 0, 1, 0, 0, 0, 8, 0, 12,
        0, 4, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        // 128..160: recordBatches vector (len=1; Block{offset=136, metaDataLength=72, pad=0, bodyLength=16}) + 4B pad
        1, 0, 0, 0, 136, 0, 0, 0, 0, 0, 0, 0, 72, 0, 0, 0, 0, 0, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, // 392..402: trailer (footer_len=160 + "ARROW1")
        160, 0, 0, 0, b'A', b'R', b'R', b'O', b'W', b'1',
    ];

    /// Verifies all three independent hand-encoded reference byte fixtures (Feather v1,
    /// Arrow IPC Stream, and Arrow IPC File) with strict zero-payload-read proofs.
    #[test]
    fn reference_byte_fixtures_profile_all_three_variants_without_reading_payloads() {
        // 1. Hand-encoded Feather v1 reference fixture.
        let (cursor, spans, _) = TrackedCursor::new(REF_FEATHER_V1_FILE.to_vec());
        let out = profile_arrow_seeker(cursor, REF_FEATHER_V1_FILE.len() as u64).unwrap();
        assert_eq!(out.format, ArrowFormatKind::FeatherV1);
        assert_eq!(out.rows, Some(19));
        assert_eq!(out.record_batches, None);
        assert_eq!(out.column_names, vec!["score"]);
        assert!(!out.partial_cap_exceeded);
        assert_no_payload_overlap(&spans.borrow(), &[(4, 20)]);
        if let ShapeProfile::Table { table, truncated } = &out.shape.profile {
            assert!(!truncated);
            assert_eq!(table.rows, Some(19));
            assert_eq!(table.columns.len(), 1);
            assert_eq!(table.columns[0].canonical_type, CanonicalType::Float);
            assert_eq!(table.columns[0].physical_type.as_deref(), Some("FLOAT64"));
            assert!(table.root.is_none());
        } else {
            panic!("expected Table profile");
        }

        // 2. Hand-encoded Arrow IPC Stream reference fixture.
        let (cursor, spans, _) = TrackedCursor::new(REF_ARROW_IPC_STREAM.to_vec());
        let out = profile_arrow_seeker(cursor, REF_ARROW_IPC_STREAM.len() as u64).unwrap();
        assert_eq!(out.format, ArrowFormatKind::IpcStream);
        assert_eq!(out.rows, Some(7));
        assert_eq!(out.record_batches, Some(1));
        assert_eq!(out.column_names, vec!["id"]);
        assert!(!out.partial_cap_exceeded);
        assert_no_payload_overlap(&spans.borrow(), &[(200, 216)]);

        // 3. Hand-encoded Arrow IPC File reference fixture.
        let (cursor, spans, seeks) = TrackedCursor::new(REF_ARROW_IPC_FILE.to_vec());
        let out = profile_arrow_seeker(cursor, REF_ARROW_IPC_FILE.len() as u64).unwrap();
        assert_eq!(out.format, ArrowFormatKind::IpcFile);
        assert_eq!(out.rows, Some(42));
        assert_eq!(out.record_batches, Some(1));
        assert_eq!(out.column_names, vec!["id"]);
        assert!(!out.partial_cap_exceeded);
        assert!(*seeks.borrow() <= ARROW_IPC_FILE_MAX_SEEKS);
        assert_no_payload_overlap(&spans.borrow(), &[(208, 224)]);
        if let ShapeProfile::Table { table, .. } = &out.shape.profile {
            assert_eq!(table.columns[0].canonical_type, CanonicalType::Integer);
            assert_eq!(table.columns[0].physical_type.as_deref(), Some("INT64"));
            assert_eq!(table.columns[0].nullable, Some(true));
        } else {
            panic!("expected Table profile");
        }
    }

    // ---- Programmatic FlatBuffers test builder (forward-emitting, 8-byte aligned) ----

    /// Minimal forward-emitting FlatBuffers writer used solely by unit tests.
    struct TestFbBuilder {
        buf: Vec<u8>,
    }

    impl TestFbBuilder {
        /// Creates a new builder reserving bytes `0..4` for the root table uoffset.
        ///
        /// Accepts no parameters. Returns a fresh [`TestFbBuilder`]. Cannot fail.
        fn new() -> Self {
            Self { buf: vec![0u8; 4] }
        }

        /// Pads the internal buffer to an `align`-byte boundary.
        ///
        /// Accepts `&mut self` and power-of-two `align`. Cannot fail.
        fn align(&mut self, align: usize) {
            let rem = self.buf.len() % align;
            if rem != 0 {
                self.buf.resize(self.buf.len() + (align - rem), 0);
            }
        }

        /// Appends a NUL-terminated FlatBuffers string and returns its starting byte offset.
        ///
        /// Accepts `&mut self` and `text`. Returns the byte offset of the length prefix.
        fn write_string(&mut self, text: &str) -> usize {
            self.align(4);
            let pos = self.buf.len();
            self.buf
                .extend_from_slice(&(text.len() as u32).to_le_bytes());
            self.buf.extend_from_slice(text.as_bytes());
            self.buf.push(0);
            self.align(4);
            pos
        }

        /// Appends a FlatBuffers table whose slots are pre-built as `(slot_idx, payload_bytes)`.
        ///
        /// Accepts `&mut self`, total `num_slots`, and slice of `(slot_idx, inline_bytes)`
        /// where inline offsets to child objects are patched by the caller via `patch_uoff`.
        /// Returns `(table_pos, slot_positions)` with `slot_positions[slot_idx] = Some(abs_pos)`.
        fn write_table(
            &mut self,
            num_slots: usize,
            fields: &[(usize, &[u8])],
        ) -> (usize, Vec<Option<usize>>) {
            self.align(8);
            let table_pos = self.buf.len();
            self.buf.extend_from_slice(&0i32.to_le_bytes()); // soffset placeholder
            let mut rels = vec![0u16; num_slots];
            let mut abs_positions = vec![None; num_slots];
            for &(slot, data) in fields {
                let field_align = data.len().clamp(1, 8);
                self.align(field_align);
                let fpos = self.buf.len();
                rels[slot] = (fpos - table_pos) as u16;
                abs_positions[slot] = Some(fpos);
                self.buf.extend_from_slice(data);
            }
            self.align(4);
            let object_size = (self.buf.len() - table_pos) as u16;
            let vtable_pos = self.buf.len();
            let vtable_len = (4 + 2 * num_slots) as u16;
            self.buf.extend_from_slice(&vtable_len.to_le_bytes());
            self.buf.extend_from_slice(&object_size.to_le_bytes());
            for r in rels {
                self.buf.extend_from_slice(&r.to_le_bytes());
            }
            let soffset = (table_pos as i32) - (vtable_pos as i32);
            self.buf[table_pos..table_pos + 4].copy_from_slice(&soffset.to_le_bytes());
            self.align(4);
            (table_pos, abs_positions)
        }

        /// Patches a `u32` relative uoffset stored at `uoff_pos` to point forward to `target_pos`.
        ///
        /// Accepts `&mut self`, `uoff_pos`, and `target_pos` (`target_pos >= uoff_pos + 4`).
        fn patch_uoff(&mut self, uoff_pos: usize, target_pos: usize) {
            assert!(target_pos >= uoff_pos + 4);
            let rel = (target_pos - uoff_pos) as u32;
            self.buf[uoff_pos..uoff_pos + 4].copy_from_slice(&rel.to_le_bytes());
        }

        /// Reserves a FlatBuffers vector of `count` table uoffsets and returns `(vec_pos, elem_positions)`.
        ///
        /// Accepts `&mut self` and `count`. Caller patches each `elem_pos` forward to its child table.
        fn reserve_table_vec(&mut self, count: usize) -> (usize, Vec<usize>) {
            self.align(4);
            let vec_pos = self.buf.len();
            self.buf.extend_from_slice(&(count as u32).to_le_bytes());
            let mut elems = Vec::with_capacity(count);
            for _ in 0..count {
                elems.push(self.buf.len());
                self.buf.extend_from_slice(&0u32.to_le_bytes());
            }
            (vec_pos, elems)
        }

        /// Writes an inline `[Block]` vector for an Arrow IPC `Footer` and returns `vec_pos`.
        ///
        /// Accepts `&mut self` and slice of `(offset, meta_len, body_len)` tuples.
        fn write_blocks_vec(&mut self, blocks: &[(i64, i32, i64)]) -> usize {
            self.align(8);
            // Place u32 length at +4 so element 0 is 8-byte aligned.
            self.buf.extend_from_slice(&0u32.to_le_bytes());
            let vec_pos = self.buf.len();
            self.buf
                .extend_from_slice(&(blocks.len() as u32).to_le_bytes());
            for &(off, meta_len, body_len) in blocks {
                self.buf.extend_from_slice(&off.to_le_bytes());
                self.buf.extend_from_slice(&meta_len.to_le_bytes());
                self.buf.extend_from_slice(&0u32.to_le_bytes()); // struct alignment pad
                self.buf.extend_from_slice(&body_len.to_le_bytes());
            }
            vec_pos
        }

        /// Sets the root table offset at bytes `0..4`, pads to 8 bytes, and returns the bytes.
        ///
        /// Accepts `self` and `root_pos`. Returns the finished FlatBuffers byte vector.
        fn finish(mut self, root_pos: usize) -> Vec<u8> {
            self.align(8);
            self.buf[0..4].copy_from_slice(&(root_pos as u32).to_le_bytes());
            self.buf
        }
    }

    /// Recursive test specification for constructing Arrow `Field` tables.
    struct TestArrowFieldSpec {
        name: &'static str,
        nullable: bool,
        type_type: u8,
        /// Optional extra scalar specs for parameterized Arrow types:
        /// Int => (bit_width, is_signed as i32, 0),
        /// Float/Date/Timestamp => (enum_val, 0, 0),
        /// Decimal => (precision, scale, bit_width).
        type_params: (i32, i32, i32),
        dictionary: bool,
        children: Vec<TestArrowFieldSpec>,
        custom_meta: Option<(&'static str, &'static str)>,
    }

    impl TestArrowFieldSpec {
        /// Creates a simple non-dictionary Arrow field specification for test fixtures.
        ///
        /// Accepts field `name`, `type_type` discriminator, and `nullable` flag.
        /// Returns a [`TestArrowFieldSpec`] with default 64-bit signed int params and no children. Cannot fail.
        fn simple(name: &'static str, type_type: u8, nullable: bool) -> Self {
            Self {
                name,
                nullable,
                type_type,
                type_params: (64, 1, 128),
                dictionary: false,
                children: Vec::new(),
                custom_meta: None,
            }
        }
    }

    /// Writes a FlatBuffers `[KeyValue]` vector into `fb` and returns its starting byte offset.
    ///
    /// Accepts mutable `fb` and slice of `(key, value)` pairs. Returns the vector byte offset.
    /// Panics only if test builder invariants are violated.
    fn write_test_kv_vec(fb: &mut TestFbBuilder, kvs: &[(&str, &str)]) -> usize {
        let (vec_pos, elems) = fb.reserve_table_vec(kvs.len());
        for (idx, &(k, v)) in kvs.iter().enumerate() {
            let (kv_pos, slots) = fb.write_table(2, &[(0, &[0u8; 4]), (1, &[0u8; 4])]);
            let k_pos = fb.write_string(k);
            let v_pos = fb.write_string(v);
            fb.patch_uoff(slots[0].unwrap(), k_pos);
            fb.patch_uoff(slots[1].unwrap(), v_pos);
            fb.patch_uoff(elems[idx], kv_pos);
        }
        vec_pos
    }

    /// Writes one Arrow `Field` table (and its type, dictionary, children, and metadata) into `fb`.
    ///
    /// Accepts mutable `fb` and `spec`. Returns the `Field` table byte offset inside `fb`.
    /// Panics only if internal test builder uoffset patching is invalid.
    fn write_test_arrow_field(fb: &mut TestFbBuilder, spec: &TestArrowFieldSpec) -> usize {
        let mut fields: Vec<(usize, Vec<u8>)> = vec![
            (0, vec![0u8; 4]), // name uoff
            (1, vec![u8::from(spec.nullable)]),
            (2, vec![spec.type_type]),
            (3, vec![0u8; 4]), // type table uoff
        ];
        if spec.dictionary {
            fields.push((4, vec![0u8; 4]));
        }
        if !spec.children.is_empty() {
            fields.push((5, vec![0u8; 4]));
        }
        if spec.custom_meta.is_some() {
            fields.push((6, vec![0u8; 4]));
        }
        let field_refs: Vec<(usize, &[u8])> = fields.iter().map(|(s, b)| (*s, &b[..])).collect();
        let (fpos, slots) = fb.write_table(7, &field_refs);

        let name_pos = fb.write_string(spec.name);
        fb.patch_uoff(slots[0].unwrap(), name_pos);

        let type_pos = match spec.type_type {
            ARROW_TYPE_INT => {
                let bw = spec.type_params.0.to_le_bytes();
                let signed = [u8::from(spec.type_params.1 != 0)];
                fb.write_table(2, &[(0, &bw), (1, &signed)]).0
            }
            ARROW_TYPE_FLOATING_POINT
            | ARROW_TYPE_DATE
            | ARROW_TYPE_TIMESTAMP
            | ARROW_TYPE_DURATION => {
                let ev = (spec.type_params.0 as i16).to_le_bytes();
                fb.write_table(1, &[(0, &ev)]).0
            }
            ARROW_TYPE_DECIMAL => {
                let p = spec.type_params.0.to_le_bytes();
                let s = spec.type_params.1.to_le_bytes();
                let bw = spec.type_params.2.to_le_bytes();
                fb.write_table(3, &[(0, &p), (1, &s), (2, &bw)]).0
            }
            _ => fb.write_table(0, &[]).0,
        };
        fb.patch_uoff(slots[3].unwrap(), type_pos);

        if spec.dictionary {
            let id_bytes = 0i64.to_le_bytes();
            let (dpos, dslots) = fb.write_table(4, &[(0, &id_bytes), (1, &[0u8; 4])]);
            let bw = 32i32.to_le_bytes();
            let (ipos, _) = fb.write_table(2, &[(0, &bw), (1, &[1u8])]);
            fb.patch_uoff(dslots[1].unwrap(), ipos);
            fb.patch_uoff(slots[4].unwrap(), dpos);
        }

        if !spec.children.is_empty() {
            let (cvec_pos, celems) = fb.reserve_table_vec(spec.children.len());
            for (idx, child) in spec.children.iter().enumerate() {
                let cpos = write_test_arrow_field(fb, child);
                fb.patch_uoff(celems[idx], cpos);
            }
            fb.patch_uoff(slots[5].unwrap(), cvec_pos);
        }

        if let Some((k, v)) = spec.custom_meta {
            let kv_vec = write_test_kv_vec(fb, &[(k, v)]);
            fb.patch_uoff(slots[6].unwrap(), kv_vec);
        }

        fpos
    }

    /// Writes a FlatBuffers `Schema` table into `fb` and returns its table offset.
    ///
    /// Accepts mutable `fb`, top-level `fields`, and optional `custom_meta` pairs.
    /// Returns the `Schema` table byte offset. Panics only if builder patching fails.
    fn write_test_schema(
        fb: &mut TestFbBuilder,
        fields: &[TestArrowFieldSpec],
        custom_meta: &[(&str, &str)],
    ) -> usize {
        let mut sfields: Vec<(usize, &[u8])> = vec![(0, &[0u8, 0u8]), (1, &[0u8; 4])];
        if !custom_meta.is_empty() {
            sfields.push((2, &[0u8; 4]));
        }
        let (spos, slots) = fb.write_table(4, &sfields);
        let (fvec_pos, felems) = fb.reserve_table_vec(fields.len());
        for (idx, field) in fields.iter().enumerate() {
            let fpos = write_test_arrow_field(fb, field);
            fb.patch_uoff(felems[idx], fpos);
        }
        fb.patch_uoff(slots[1].unwrap(), fvec_pos);
        if !custom_meta.is_empty() {
            let kv_pos = write_test_kv_vec(fb, custom_meta);
            fb.patch_uoff(slots[2].unwrap(), kv_pos);
        }
        spos
    }

    /// Builds a FlatBuffers `Message(Schema)` byte vector for test streams.
    ///
    /// Accepts top-level `fields` and optional `custom_meta` pairs. Returns the finished
    /// FlatBuffers `Message` bytes (`header_type = Schema`, `bodyLength = 0`). Cannot fail.
    fn build_schema_message(
        fields: &[TestArrowFieldSpec],
        custom_meta: &[(&str, &str)],
    ) -> Vec<u8> {
        let mut fb = TestFbBuilder::new();
        let ver = 4i16.to_le_bytes();
        let body = 0i64.to_le_bytes();
        let (mpos, slots) = fb.write_table(
            4,
            &[
                (0, &ver),
                (1, &[ARROW_MSG_SCHEMA]),
                (2, &[0u8; 4]),
                (3, &body),
            ],
        );
        let spos = write_test_schema(&mut fb, fields, custom_meta);
        fb.patch_uoff(slots[2].unwrap(), spos);
        fb.finish(mpos)
    }

    /// Builds a FlatBuffers `Message(RecordBatch)` byte vector with `row_count` and `body_length`.
    ///
    /// Accepts `row_count` and `body_length` (allowing negative values for adversarial tests).
    /// Returns the finished FlatBuffers `Message` bytes. Cannot fail.
    fn build_record_batch_message(row_count: i64, body_length: i64) -> Vec<u8> {
        let mut fb = TestFbBuilder::new();
        let ver = 4i16.to_le_bytes();
        let body = body_length.to_le_bytes();
        let (mpos, slots) = fb.write_table(
            4,
            &[
                (0, &ver),
                (1, &[ARROW_MSG_RECORD_BATCH]),
                (2, &[0u8; 4]),
                (3, &body),
            ],
        );
        let len_bytes = row_count.to_le_bytes();
        let (rb_pos, _) = fb.write_table(1, &[(0, &len_bytes)]);
        fb.patch_uoff(slots[2].unwrap(), rb_pos);
        fb.finish(mpos)
    }

    /// Builds a FlatBuffers `Message(DictionaryBatch)` byte vector with `dict_rows` and `body_length`.
    ///
    /// Accepts `dict_id`, `dict_rows`, and `body_length`. Returns the finished FlatBuffers
    /// `Message` bytes (`header_type = DictionaryBatch`). Cannot fail.
    fn build_dictionary_batch_message(dict_id: i64, dict_rows: i64, body_length: i64) -> Vec<u8> {
        let mut fb = TestFbBuilder::new();
        let ver = 4i16.to_le_bytes();
        let body = body_length.to_le_bytes();
        let (mpos, slots) = fb.write_table(
            4,
            &[
                (0, &ver),
                (1, &[ARROW_MSG_DICTIONARY_BATCH]),
                (2, &[0u8; 4]),
                (3, &body),
            ],
        );
        let id_bytes = dict_id.to_le_bytes();
        let (db_pos, dslots) = fb.write_table(3, &[(0, &id_bytes), (1, &[0u8; 4]), (2, &[0u8])]);
        let len_bytes = dict_rows.to_le_bytes();
        let (rb_pos, _) = fb.write_table(1, &[(0, &len_bytes)]);
        fb.patch_uoff(dslots[1].unwrap(), rb_pos);
        fb.patch_uoff(slots[2].unwrap(), db_pos);
        fb.finish(mpos)
    }

    /// Builds a complete Arrow IPC File (`ARROW1`) with `(row_count, body_len)` per batch.
    ///
    /// Accepts `fields`, `custom_meta`, and `batches`. Returns `(file_bytes, body_ranges)`
    /// so tracked-range tests can prove zero record-batch body bytes are ever read. Cannot fail.
    fn build_ipc_file(
        fields: &[TestArrowFieldSpec],
        custom_meta: &[(&str, &str)],
        batches: &[(i64, usize)],
    ) -> (Vec<u8>, Vec<(u64, u64)>) {
        let mut out = Vec::new();
        out.extend_from_slice(ARROW_FILE_HEADER);

        // Embedded Schema message at offset 8 per Arrow IPC File format.
        let schema_msg = build_schema_message(fields, custom_meta);
        out.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        out.extend_from_slice(&(schema_msg.len() as u32).to_le_bytes());
        out.extend_from_slice(&schema_msg);

        let mut blocks = Vec::new();
        let mut body_ranges = Vec::new();
        for &(rows, body_len) in batches {
            let offset = out.len() as i64;
            let msg = build_record_batch_message(rows, body_len as i64);
            out.extend_from_slice(&IPC_CONTINUATION_TOKEN);
            out.extend_from_slice(&(msg.len() as u32).to_le_bytes());
            out.extend_from_slice(&msg);
            let meta_len = (out.len() as i64 - offset) as i32;
            let body_start = out.len() as u64;
            out.resize(out.len() + body_len, 0xAB);
            if body_len > 0 {
                body_ranges.push((body_start, out.len() as u64));
            }
            blocks.push((offset, meta_len, body_len as i64));
        }

        // Standard 8-byte continuation EOS marker before Footer.
        out.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        out.extend_from_slice(&0u32.to_le_bytes());

        // Build Footer.
        let mut fb = TestFbBuilder::new();
        let ver = 4i16.to_le_bytes();
        let (fpos, slots) = fb.write_table(
            4,
            &[
                (0, &ver),
                (1, &[0u8; 4]), // schema
                (3, &[0u8; 4]), // recordBatches
            ],
        );
        let spos = write_test_schema(&mut fb, fields, custom_meta);
        let bvec = fb.write_blocks_vec(&blocks);
        fb.patch_uoff(slots[1].unwrap(), spos);
        fb.patch_uoff(slots[3].unwrap(), bvec);
        let footer = fb.finish(fpos);

        out.extend_from_slice(&footer);
        out.extend_from_slice(&(footer.len() as u32).to_le_bytes());
        out.extend_from_slice(ARROW_FILE_MAGIC);
        (out, body_ranges)
    }

    /// Tests Arrow IPC File with 0, 3, and 5 batches (exact rows within 8 seeks), 10 non-empty
    /// batches, and 6 zero-body batches proving the strict 5-batch cutoff (`[W2-B16]`) fires
    /// before scanning any batch headers with zero body bytes read.
    #[test]
    fn ipc_file_handles_zero_three_five_and_strict_five_batch_cutoff_with_zero_body_reads() {
        let fields = vec![
            TestArrowFieldSpec::simple("id", ARROW_TYPE_INT, false),
            TestArrowFieldSpec::simple("label", ARROW_TYPE_UTF8, true),
        ];

        // 1. 0 batches -> exact rows = Some(0), record_batches = Some(0).
        let (bytes0, ranges0) = build_ipc_file(&fields, &[], &[]);
        let (cur0, spans0, seeks0) = TrackedCursor::new(bytes0.clone());
        let out0 = profile_arrow_seeker(cur0, bytes0.len() as u64).unwrap();
        assert_eq!(out0.format, ArrowFormatKind::IpcFile);
        assert_eq!(out0.rows, Some(0));
        assert_eq!(out0.record_batches, Some(0));
        assert_eq!(out0.column_names, vec!["id", "label"]);
        assert!(!out0.partial_cap_exceeded);
        assert!(!out0.shape.truncated);
        assert!(*seeks0.borrow() <= ARROW_IPC_FILE_MAX_SEEKS);
        assert_no_payload_overlap(&spans0.borrow(), &ranges0);

        // 2. 3 non-empty batches -> fits in 5 seeks (<= 8), exact rows = Some(60), 0 body bytes read.
        let (bytes3, ranges3) = build_ipc_file(&fields, &[], &[(10, 64), (20, 128), (30, 64)]);
        let (cur3, spans3, seeks3) = TrackedCursor::new(bytes3.clone());
        let out3 = profile_arrow_seeker(cur3, bytes3.len() as u64).unwrap();
        assert_eq!(out3.rows, Some(60));
        assert_eq!(out3.record_batches, Some(3));
        assert!(!out3.partial_cap_exceeded);
        assert!(!out3.shape.truncated);
        assert!(*seeks3.borrow() <= ARROW_IPC_FILE_MAX_SEEKS);
        assert_no_payload_overlap(&spans3.borrow(), &ranges3);

        // 3. 5 non-empty batches -> exact boundary within 8-seek cap, exact rows = Some(75).
        let five_batches: Vec<(i64, usize)> = (1..=5).map(|i| (i * 5, 64)).collect();
        let (bytes5, ranges5) = build_ipc_file(&fields, &[], &five_batches);
        let (cur5, spans5, seeks5) = TrackedCursor::new(bytes5.clone());
        let out5 = profile_arrow_seeker(cur5, bytes5.len() as u64).unwrap();
        assert_eq!(out5.rows, Some(75));
        assert_eq!(out5.record_batches, Some(5));
        assert!(!out5.partial_cap_exceeded);
        assert!(!out5.shape.truncated);
        assert!(*seeks5.borrow() <= ARROW_IPC_FILE_MAX_SEEKS);
        assert_no_payload_overlap(&spans5.borrow(), &ranges5);

        // 4. 10 non-empty batches -> strict 5-batch cutoff fires BEFORE scanning any batch header:
        //    exact columns & record_batches=10, rows=None, partial=true, shape_scan_cap_exceeded.
        let ten_batches: Vec<(i64, usize)> = (1..=10).map(|i| (i * 5, 64)).collect();
        let (bytes10, ranges10) = build_ipc_file(&fields, &[], &ten_batches);
        let (cur10, spans10, seeks10) = TrackedCursor::new(bytes10.clone());
        let out10 = profile_arrow_seeker(cur10, bytes10.len() as u64).unwrap();
        assert_eq!(out10.rows, None);
        assert_eq!(out10.record_batches, Some(10));
        assert_eq!(out10.column_names, vec!["id", "label"]);
        assert!(out10.partial_cap_exceeded);
        assert!(out10.shape.truncated);
        assert!(out10.shape.scan_cap_hit);
        assert!(
            out10
                .shape
                .diagnostics
                .iter()
                .any(|d| d.code == "shape_scan_cap_exceeded")
        );
        assert_eq!(*seeks10.borrow(), 2); // trailer + footer only; 0 batch headers scanned!
        assert_no_payload_overlap(&spans10.borrow(), &ranges10);

        // 5. 6 contiguous zero-body batches -> ALSO respects strict 5-batch cutoff ([W2-B16])!
        let six_zero_body: Vec<(i64, usize)> = (1..=6).map(|i| (i, 0)).collect();
        let (bytes6, _) = build_ipc_file(&fields, &[], &six_zero_body);
        let (cur6, _, seeks6) = TrackedCursor::new(bytes6.clone());
        let out6 = profile_arrow_seeker(cur6, bytes6.len() as u64).unwrap();
        assert_eq!(out6.rows, None);
        assert_eq!(out6.record_batches, Some(6));
        assert!(out6.partial_cap_exceeded);
        assert!(out6.shape.truncated);
        assert!(out6.shape.scan_cap_hit);
        assert!(
            out6.shape
                .diagnostics
                .iter()
                .any(|d| d.code == "shape_scan_cap_exceeded")
        );
        assert_eq!(*seeks6.borrow(), 2); // trailer + footer only; 0 batch headers scanned!
    }

    /// Tests Arrow IPC Stream with `Schema` + `DictionaryBatch` + `2` `RecordBatch`es + EOS,
    /// legacy pre-0.15 `u32` framing, and a `> 256`-batch stream hitting the 256-seek cap cleanly.
    #[test]
    fn ipc_stream_skips_dictionary_batches_supports_legacy_and_caps_at_256_seeks() {
        let fields = vec![TestArrowFieldSpec {
            name: "category",
            nullable: true,
            type_type: ARROW_TYPE_UTF8,
            type_params: (0, 0, 0),
            dictionary: true,
            children: Vec::new(),
            custom_meta: None,
        }];

        // 1. Modern 0xFFFFFFFF stream: Schema + DictionaryBatch(999 rows) + 2 RecordBatches(11, 29) + EOS.
        let mut stream = Vec::new();
        let mut body_ranges = Vec::new();
        let schema_msg = build_schema_message(&fields, &[]);
        stream.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        stream.extend_from_slice(&(schema_msg.len() as u32).to_le_bytes());
        stream.extend_from_slice(&schema_msg);

        let dict_msg = build_dictionary_batch_message(0, 999, 48);
        stream.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        stream.extend_from_slice(&(dict_msg.len() as u32).to_le_bytes());
        stream.extend_from_slice(&dict_msg);
        let b0 = stream.len() as u64;
        stream.resize(stream.len() + 48, 0xDD);
        body_ranges.push((b0, stream.len() as u64));

        for (rows, blen) in [(11i64, 64usize), (29i64, 80usize)] {
            let rb_msg = build_record_batch_message(rows, blen as i64);
            stream.extend_from_slice(&IPC_CONTINUATION_TOKEN);
            stream.extend_from_slice(&(rb_msg.len() as u32).to_le_bytes());
            stream.extend_from_slice(&rb_msg);
            let bs = stream.len() as u64;
            stream.resize(stream.len() + blen, 0xEE);
            body_ranges.push((bs, stream.len() as u64));
        }
        stream.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        stream.extend_from_slice(&0u32.to_le_bytes());

        let (cur, spans, seeks) = TrackedCursor::new(stream.clone());
        let out = profile_arrow_seeker(cur, stream.len() as u64).unwrap();
        assert_eq!(out.format, ArrowFormatKind::IpcStream);
        assert_eq!(out.record_batches, Some(2)); // DictionaryBatch NOT counted!
        assert_eq!(out.rows, Some(40)); // DictionaryBatch 999 rows NOT summed!
        assert!(!out.partial_cap_exceeded);
        assert_eq!(*seeks.borrow(), 3); // 0 initial seeks + 3 payload skips (1 dict + 2 record batches)
        assert_no_payload_overlap(&spans.borrow(), &body_ranges);
        if let ShapeProfile::Table { table, .. } = &out.shape.profile {
            assert_eq!(table.columns[0].canonical_type, CanonicalType::String);
            assert_eq!(table.columns[0].logical_type.as_deref(), Some("dictionary"));
        } else {
            panic!("expected Table profile");
        }

        // 2. Legacy pre-0.15 u32 framing (no 0xFFFFFFFF continuation) with clean EOF.
        let mut legacy = Vec::new();
        let mut legacy_bodies = Vec::new();
        legacy.extend_from_slice(&(schema_msg.len() as u32).to_le_bytes());
        legacy.extend_from_slice(&schema_msg);
        let rb_msg = build_record_batch_message(15, 32);
        legacy.extend_from_slice(&(rb_msg.len() as u32).to_le_bytes());
        legacy.extend_from_slice(&rb_msg);
        let lbs = legacy.len() as u64;
        legacy.resize(legacy.len() + 32, 0xCC);
        legacy_bodies.push((lbs, legacy.len() as u64));

        let (cur_leg, spans_leg, _) = TrackedCursor::new(legacy.clone());
        let out_leg = profile_arrow_seeker(cur_leg, legacy.len() as u64).unwrap();
        assert_eq!(out_leg.format, ArrowFormatKind::IpcStream);
        assert_eq!(out_leg.record_batches, Some(1));
        assert_eq!(out_leg.rows, Some(15));
        assert!(!out_leg.partial_cap_exceeded);
        assert_no_payload_overlap(&spans_leg.borrow(), &legacy_bodies);

        // 3. > 256-batch stream (260 RecordBatches with 32-byte bodies + EOS) -> hits 256-seek cap.
        let mut big = Vec::new();
        let mut big_bodies = Vec::new();
        big.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        big.extend_from_slice(&(schema_msg.len() as u32).to_le_bytes());
        big.extend_from_slice(&schema_msg);
        let batch_msg = build_record_batch_message(4, 32);
        for _ in 0..260 {
            big.extend_from_slice(&IPC_CONTINUATION_TOKEN);
            big.extend_from_slice(&(batch_msg.len() as u32).to_le_bytes());
            big.extend_from_slice(&batch_msg);
            let bs = big.len() as u64;
            big.resize(big.len() + 32, 0x77);
            big_bodies.push((bs, big.len() as u64));
        }
        big.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        big.extend_from_slice(&0u32.to_le_bytes());

        let (cur_big, spans_big, seeks_big) = TrackedCursor::new(big.clone());
        let out_big = profile_arrow_seeker(cur_big, big.len() as u64).unwrap();
        assert_eq!(out_big.format, ArrowFormatKind::IpcStream);
        assert_eq!(out_big.record_batches, Some(257));
        assert_eq!(out_big.rows, None);
        assert!(out_big.partial_cap_exceeded);
        assert!(out_big.shape.truncated);
        assert!(out_big.shape.scan_cap_hit);
        assert!(
            out_big
                .shape
                .diagnostics
                .iter()
                .any(|d| d.code == "shape_scan_cap_exceeded")
        );
        // Single unified 256-seek ceiling across the ENTIRE profile_arrow_seeker call ([W2-B17]).
        assert!(*seeks_big.borrow() <= ARROW_IPC_STREAM_MAX_SEEKS);
        assert_eq!(*seeks_big.borrow(), ARROW_IPC_STREAM_MAX_SEEKS);
        assert_no_payload_overlap(&spans_big.borrow(), &big_bodies);
    }

    /// Tests Feather v1 (`FEA1`) with multiple primitive, UTF8, TIMESTAMP, DATE, and CATEGORY
    /// columns, verifying exact `num_rows`, zero column-data reads, and zero metadata-value leaks.
    #[test]
    fn feather_v1_profiles_all_column_types_with_zero_data_reads_and_no_metadata_leaks() {
        let mut out = Vec::new();
        out.extend_from_slice(FEATHER_V1_MAGIC);
        let data_start = out.len() as u64;
        out.extend_from_slice(&[0x5A; 128]); // 128 bytes of sentinel column data [4..132]
        let data_end = out.len() as u64;

        let mut fb = TestFbBuilder::new();
        let num_rows = 123_456i64.to_le_bytes();
        let version = 2i32.to_le_bytes();
        let (ct_pos, ct_slots) = fb.write_table(
            5,
            &[
                (0, &[0u8; 4]), // description (secret sentinel - must never emit)
                (1, &num_rows),
                (2, &[0u8; 4]), // columns
                (3, &version),
                (4, &[0u8; 4]), // metadata (secret sentinel - must never emit)
            ],
        );
        let desc_pos = fb.write_string("SECRET_FEATHER_DESCRIPTION");
        let meta_pos = fb.write_string("SECRET_FEATHER_TABLE_META");
        fb.patch_uoff(ct_slots[0].unwrap(), desc_pos);
        fb.patch_uoff(ct_slots[4].unwrap(), meta_pos);

        let col_specs: &[(&str, u8, u8, u64)] = &[
            ("flag", FEATHER_TYPE_BOOL, 0, 0),
            ("count", FEATHER_TYPE_INT64, 0, 0),
            ("ratio", FEATHER_TYPE_FLOAT, 0, 2),
            ("name", FEATHER_TYPE_UTF8, 0, 0),
            (
                "created_at",
                FEATHER_TYPE_TIMESTAMP,
                FEATHER_META_TIMESTAMP,
                0,
            ),
            ("birth_date", FEATHER_TYPE_DATE, FEATHER_META_DATE, 0),
            ("tier", FEATHER_TYPE_INT32, FEATHER_META_CATEGORY, 1),
        ];
        let (cvec_pos, celems) = fb.reserve_table_vec(col_specs.len());
        for (idx, &(cname, ftype, mtype, nulls)) in col_specs.iter().enumerate() {
            let mut cf: Vec<(usize, Vec<u8>)> = vec![
                (0, vec![0u8; 4]), // name
                (1, vec![0u8; 4]), // values
                (4, vec![0u8; 4]), // user_metadata (secret sentinel)
            ];
            if mtype != 0 {
                cf.push((2, vec![mtype]));
                cf.push((3, vec![0u8; 4]));
            }
            let refs: Vec<(usize, &[u8])> = cf.iter().map(|(s, b)| (*s, &b[..])).collect();
            let (col_pos, cslots) = fb.write_table(5, &refs);

            let npos = fb.write_string(cname);
            let umpos = fb.write_string("SECRET_COLUMN_USER_META");
            fb.patch_uoff(cslots[0].unwrap(), npos);
            fb.patch_uoff(cslots[4].unwrap(), umpos);

            let off = 4i64.to_le_bytes();
            let len = 123_456i64.to_le_bytes();
            let nc = (nulls as i64).to_le_bytes();
            let tb = 16i64.to_le_bytes();
            let (pa_pos, _) = fb.write_table(
                6,
                &[
                    (0, &[ftype]),
                    (1, &[0u8]),
                    (2, &off),
                    (3, &len),
                    (4, &nc),
                    (5, &tb),
                ],
            );
            fb.patch_uoff(cslots[1].unwrap(), pa_pos);

            if mtype == FEATHER_META_TIMESTAMP {
                let (tm_pos, tmslots) = fb.write_table(2, &[(0, &[2u8]), (1, &[0u8; 4])]);
                let tz_pos = fb.write_string("America/New_York_SECRET_TZ");
                fb.patch_uoff(tmslots[1].unwrap(), tz_pos);
                fb.patch_uoff(cslots[3].unwrap(), tm_pos);
            } else if mtype == FEATHER_META_DATE {
                let (dm_pos, _) = fb.write_table(0, &[]);
                fb.patch_uoff(cslots[3].unwrap(), dm_pos);
            } else if mtype == FEATHER_META_CATEGORY {
                let (cm_pos, cmslots) = fb.write_table(2, &[(0, &[0u8; 4]), (1, &[1u8])]);
                let (lvl_pos, _) = fb.write_table(6, &[(0, &[FEATHER_TYPE_UTF8])]);
                fb.patch_uoff(cmslots[0].unwrap(), lvl_pos);
                fb.patch_uoff(cslots[3].unwrap(), cm_pos);
            }

            fb.patch_uoff(celems[idx], col_pos);
        }
        fb.patch_uoff(ct_slots[2].unwrap(), cvec_pos);

        let ctable = fb.finish(ct_pos);
        out.extend_from_slice(&ctable);
        out.extend_from_slice(&(ctable.len() as u32).to_le_bytes());
        out.extend_from_slice(FEATHER_V1_MAGIC);

        let (cur, spans, seeks) = TrackedCursor::new(out.clone());
        let res = profile_arrow_seeker(cur, out.len() as u64).unwrap();
        assert_eq!(res.format, ArrowFormatKind::FeatherV1);
        assert_eq!(res.rows, Some(123_456));
        assert_eq!(res.record_batches, None);
        assert!(!res.partial_cap_exceeded);
        assert!(*seeks.borrow() <= ARROW_IPC_FILE_MAX_SEEKS);
        assert_no_payload_overlap(&spans.borrow(), &[(data_start, data_end)]);

        let json = serde_json::to_string(&res.shape.profile).unwrap();
        assert!(!json.contains("SECRET_FEATHER_DESCRIPTION"));
        assert!(!json.contains("SECRET_FEATHER_TABLE_META"));
        assert!(!json.contains("SECRET_COLUMN_USER_META"));
        assert!(!json.contains("SECRET_TZ"));

        if let ShapeProfile::Table { table, .. } = &res.shape.profile {
            let by_name: BTreeMap<&str, &ColumnShape> =
                table.columns.iter().map(|c| (c.name.as_str(), c)).collect();
            assert_eq!(by_name["flag"].canonical_type, CanonicalType::Boolean);
            assert_eq!(by_name["count"].canonical_type, CanonicalType::Integer);
            assert_eq!(by_name["ratio"].canonical_type, CanonicalType::Float);
            assert_eq!(by_name["ratio"].nullable, Some(true));
            assert_eq!(by_name["name"].canonical_type, CanonicalType::String);
            assert_eq!(by_name["created_at"].canonical_type, CanonicalType::String);
            assert_eq!(
                by_name["created_at"].logical_type.as_deref(),
                Some("TIMESTAMP(MICROS,tz=true)")
            );
            assert_eq!(by_name["birth_date"].canonical_type, CanonicalType::String);
            assert_eq!(by_name["tier"].canonical_type, CanonicalType::String);
            assert_eq!(by_name["tier"].logical_type.as_deref(), Some("dictionary"));
        } else {
            panic!("expected Table profile");
        }
    }

    /// Tests nested `Struct`, `List`, `Map`, `Decimal`, `Union`, and `Dictionary` Arrow columns
    /// projecting into `TabShape.root: Some(ShapeNode::Object { ... })` with zero `custom_metadata` leakage.
    #[test]
    fn nested_struct_list_map_columns_project_into_tab_shape_root_without_leaking_metadata() {
        let fields = vec![
            TestArrowFieldSpec {
                name: "user",
                nullable: true,
                type_type: ARROW_TYPE_STRUCT,
                type_params: (0, 0, 0),
                dictionary: false,
                children: vec![
                    TestArrowFieldSpec::simple("id", ARROW_TYPE_INT, false),
                    TestArrowFieldSpec::simple("handle", ARROW_TYPE_UTF8, true),
                ],
                custom_meta: Some(("field_secret_k", "FIELD_SECRET_VAL")),
            },
            TestArrowFieldSpec {
                name: "tags",
                nullable: true,
                type_type: ARROW_TYPE_LIST,
                type_params: (0, 0, 0),
                dictionary: false,
                children: vec![TestArrowFieldSpec::simple("item", ARROW_TYPE_UTF8, true)],
                custom_meta: None,
            },
            TestArrowFieldSpec {
                name: "scores",
                nullable: true,
                type_type: ARROW_TYPE_MAP,
                type_params: (0, 0, 0),
                dictionary: false,
                children: vec![TestArrowFieldSpec {
                    name: "entries",
                    nullable: false,
                    type_type: ARROW_TYPE_STRUCT,
                    type_params: (0, 0, 0),
                    dictionary: false,
                    children: vec![
                        TestArrowFieldSpec::simple("key", ARROW_TYPE_UTF8, false),
                        TestArrowFieldSpec {
                            name: "value",
                            nullable: true,
                            type_type: ARROW_TYPE_FLOATING_POINT,
                            type_params: (2, 0, 0), // DOUBLE
                            dictionary: false,
                            children: Vec::new(),
                            custom_meta: None,
                        },
                    ],
                    custom_meta: None,
                }],
                custom_meta: None,
            },
            TestArrowFieldSpec {
                name: "price",
                nullable: false,
                type_type: ARROW_TYPE_DECIMAL,
                type_params: (12, 2, 128),
                dictionary: false,
                children: Vec::new(),
                custom_meta: None,
            },
            TestArrowFieldSpec {
                name: "payload",
                nullable: true,
                type_type: ARROW_TYPE_UNION,
                type_params: (0, 0, 0),
                dictionary: false,
                children: vec![
                    TestArrowFieldSpec::simple("i", ARROW_TYPE_INT, true),
                    TestArrowFieldSpec::simple("s", ARROW_TYPE_UTF8, true),
                ],
                custom_meta: None,
            },
        ];

        let (file_bytes, body_ranges) = build_ipc_file(
            &fields,
            &[("schema_secret", "SCHEMA_SECRET_VAL")],
            &[(8, 32)],
        );
        let (cur, spans, _) = TrackedCursor::new(file_bytes.clone());
        let out = profile_arrow_seeker(cur, file_bytes.len() as u64).unwrap();
        assert_eq!(out.rows, Some(8));
        assert_eq!(out.record_batches, Some(1));
        assert_no_payload_overlap(&spans.borrow(), &body_ranges);

        let json = serde_json::to_string(&out.shape.profile).unwrap();
        assert!(!json.contains("SCHEMA_SECRET_VAL"));
        assert!(!json.contains("FIELD_SECRET_VAL"));

        if let ShapeProfile::Table { table, .. } = &out.shape.profile {
            let cols: BTreeMap<&str, &ColumnShape> =
                table.columns.iter().map(|c| (c.name.as_str(), c)).collect();
            assert_eq!(cols["user"].canonical_type, CanonicalType::Object);
            assert_eq!(cols["tags"].canonical_type, CanonicalType::Array);
            assert_eq!(cols["scores"].canonical_type, CanonicalType::Map);
            assert_eq!(cols["price"].canonical_type, CanonicalType::Float);
            assert_eq!(cols["price"].logical_type.as_deref(), Some("DECIMAL(12,2)"));
            assert_eq!(cols["payload"].canonical_type, CanonicalType::Mixed);

            let Some(ShapeNode::Object {
                fields: root_fields,
                total_instances,
                ..
            }) = &table.root
            else {
                panic!("expected nested TabShape.root Object");
            };
            assert_eq!(*total_instances, 8);
            assert!(matches!(
                root_fields["user"].shape,
                ShapeNode::Object { ref fields, .. }
                if matches!(fields["id"].shape, ShapeNode::Scalar { value_type: CanonicalType::Integer, .. })
                && matches!(fields["handle"].shape, ShapeNode::Scalar { value_type: CanonicalType::String, .. })
            ));
            assert!(matches!(
                root_fields["tags"].shape,
                ShapeNode::Array {
                    element_shape: Some(ref elem),
                    ..
                } if matches!(**elem, ShapeNode::Scalar { value_type: CanonicalType::String, .. })
            ));
            assert!(matches!(
                root_fields["scores"].shape,
                ShapeNode::Map {
                    ref value_shape,
                    ..
                } if matches!(**value_shape, ShapeNode::Scalar { value_type: CanonicalType::Float, .. })
            ));
            assert!(matches!(
                root_fields["payload"].shape,
                ShapeNode::Mixed { ref observed_types, .. }
                if observed_types.contains(&CanonicalType::Integer)
                && observed_types.contains(&CanonicalType::String)
            ));
        } else {
            panic!("expected Table profile");
        }
    }

    /// Tests adversarial corrupt inputs across all three variants (negative bodyLength,
    /// out-of-bounds Block offsets, negative lengths, cyclic/truncated vtables, oversized
    /// headers, and invalid magic) proving clean `Err` returns with zero panics.
    #[test]
    fn adversarial_corrupt_arrow_and_feather_inputs_return_err_without_panics() {
        let fields = vec![TestArrowFieldSpec::simple("x", ARROW_TYPE_INT, false)];

        // 1. IPC Stream with negative Message.bodyLength (-16).
        let mut neg_body_stream = Vec::new();
        let smsg = build_schema_message(&fields, &[]);
        neg_body_stream.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        neg_body_stream.extend_from_slice(&(smsg.len() as u32).to_le_bytes());
        neg_body_stream.extend_from_slice(&smsg);
        let bad_rb = build_record_batch_message(5, -16);
        neg_body_stream.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        neg_body_stream.extend_from_slice(&(bad_rb.len() as u32).to_le_bytes());
        neg_body_stream.extend_from_slice(&bad_rb);
        assert!(
            profile_arrow_seeker(
                std::io::Cursor::new(neg_body_stream.clone()),
                neg_body_stream.len() as u64,
            )
            .is_err()
        );

        // 2. IPC Stream with negative RecordBatch.length (-1).
        let mut neg_rows_stream = Vec::new();
        neg_rows_stream.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        neg_rows_stream.extend_from_slice(&(smsg.len() as u32).to_le_bytes());
        neg_rows_stream.extend_from_slice(&smsg);
        let bad_rb_rows = build_record_batch_message(-1, 0);
        neg_rows_stream.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        neg_rows_stream.extend_from_slice(&(bad_rb_rows.len() as u32).to_le_bytes());
        neg_rows_stream.extend_from_slice(&bad_rb_rows);
        assert!(
            profile_arrow_seeker(
                std::io::Cursor::new(neg_rows_stream.clone()),
                neg_rows_stream.len() as u64,
            )
            .is_err()
        );

        // 3. IPC File with out-of-bounds Block offset pointing past footer_offset.
        let mut oob_block_file = REF_ARROW_IPC_FILE.to_vec();
        // Block.offset sits at footer_offset(232) + 132 = 364..372; set to 5000.
        oob_block_file[364..372].copy_from_slice(&5000i64.to_le_bytes());
        assert!(
            profile_arrow_seeker(
                std::io::Cursor::new(oob_block_file.clone()),
                oob_block_file.len() as u64,
            )
            .is_err()
        );

        // 4. IPC File with cyclic/self-referential Footer schema uoffset (rel = 0).
        let mut cyclic_footer = REF_ARROW_IPC_FILE.to_vec();
        // Footer.schema uoff sits at footer_offset(232) + 12 = 244..248.
        cyclic_footer[244..248].copy_from_slice(&0u32.to_le_bytes());
        assert!(
            profile_arrow_seeker(
                std::io::Cursor::new(cyclic_footer.clone()),
                cyclic_footer.len() as u64,
            )
            .is_err()
        );

        // 5. IPC File with truncated vtable length extending past footer buffer.
        let mut trunc_vtable = REF_ARROW_IPC_FILE.to_vec();
        // Footer vtable_len sits at footer_offset(232) + 20 = 252..254.
        trunc_vtable[252..254].copy_from_slice(&4000u16.to_le_bytes());
        assert!(
            profile_arrow_seeker(
                std::io::Cursor::new(trunc_vtable.clone()),
                trunc_vtable.len() as u64,
            )
            .is_err()
        );

        // 6. IPC File with oversized > 4 MiB footer length in trailer.
        let mut huge_footer = REF_ARROW_IPC_FILE.to_vec();
        let len_pos = huge_footer.len() - 10;
        huge_footer[len_pos..len_pos + 4]
            .copy_from_slice(&((ARROW_MAX_MESSAGE_BYTES as u32) + 16).to_le_bytes());
        assert!(
            profile_arrow_seeker(
                std::io::Cursor::new(huge_footer.clone()),
                huge_footer.len() as u64,
            )
            .is_err()
        );

        // 7. Feather v1 with negative CTable.num_rows (-5).
        let mut neg_feather = REF_FEATHER_V1_FILE.to_vec();
        // CTable starts at 20; num_rows is at 20 + 8 = 28..36.
        neg_feather[28..36].copy_from_slice(&(-5i64).to_le_bytes());
        assert!(
            profile_arrow_seeker(
                std::io::Cursor::new(neg_feather.clone()),
                neg_feather.len() as u64,
            )
            .is_err()
        );

        // 8. Feather v1 with corrupt trailing magic.
        let mut bad_feather_trailer = REF_FEATHER_V1_FILE.to_vec();
        let last = bad_feather_trailer.len() - 1;
        bad_feather_trailer[last] = b'2';
        assert!(
            profile_arrow_seeker(
                std::io::Cursor::new(bad_feather_trailer.clone()),
                bad_feather_trailer.len() as u64,
            )
            .is_err()
        );

        // 9. Garbage bytes / too-short buffers.
        for garbage in [
            Vec::new(),
            b"ARROW1\0\0".to_vec(),
            b"FEA1".to_vec(),
            b"NOT_ARROW_AT_ALL_0123456789".to_vec(),
        ] {
            assert!(
                profile_arrow_seeker(std::io::Cursor::new(garbage.clone()), garbage.len() as u64)
                    .is_err()
            );
        }
    }

    /// Tests [`profile_arrow`] end-to-end on a temporary disk file via `open_regular_readonly`.
    #[test]
    fn profile_arrow_reads_regular_file_from_disk() {
        let dir = crate::shape::io::canonical_temp_dir()
            .join(format!("glassbox_arrow_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sample.arrow");
        std::fs::write(&path, REF_ARROW_IPC_FILE).unwrap();

        let out = profile_arrow(&path).unwrap();
        assert_eq!(out.format, ArrowFormatKind::IpcFile);
        assert_eq!(out.rows, Some(42));
        assert_eq!(out.record_batches, Some(1));
        assert_eq!(out.column_names, vec!["id"]);

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    /// Tests `[W2-B15]`: overlapping `dictionaries` and `recordBatches` blocks are rejected, and
    /// an inflated `Block.metaDataLength` (`>= 8` bytes beyond `prefix_len + meta_len`) is
    /// rejected immediately after reading the framing prefix without touching any body bytes.
    #[test]
    fn ipc_file_rejects_overlapping_blocks_and_inflated_metadata_length_without_body_reads() {
        let fields = vec![TestArrowFieldSpec::simple("id", ARROW_TYPE_INT, false)];

        // (a) Overlapping `Footer.dictionaries` and `Footer.recordBatches` spans -> Err.
        let mut out = Vec::new();
        out.extend_from_slice(ARROW_FILE_HEADER);
        let offset = out.len() as i64;
        let msg = build_record_batch_message(5, 32);
        out.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        out.extend_from_slice(&(msg.len() as u32).to_le_bytes());
        out.extend_from_slice(&msg);
        let meta_len = (out.len() as i64 - offset) as i32;
        out.resize(out.len() + 32, 0xAB);

        let mut fb = TestFbBuilder::new();
        let ver = 4i16.to_le_bytes();
        let (fpos, slots) = fb.write_table(
            4,
            &[
                (0, &ver),
                (1, &[0u8; 4]), // schema
                (2, &[0u8; 4]), // dictionaries
                (3, &[0u8; 4]), // recordBatches
            ],
        );
        let spos = write_test_schema(&mut fb, &fields, &[]);
        // Dictionary block overlaps the exact same byte span as the recordBatch block!
        let dvec = fb.write_blocks_vec(&[(offset, meta_len, 16)]);
        let rbvec = fb.write_blocks_vec(&[(offset + 8, meta_len, 24)]);
        fb.patch_uoff(slots[1].unwrap(), spos);
        fb.patch_uoff(slots[2].unwrap(), dvec);
        fb.patch_uoff(slots[3].unwrap(), rbvec);
        let footer = fb.finish(fpos);
        out.extend_from_slice(&footer);
        out.extend_from_slice(&(footer.len() as u32).to_le_bytes());
        out.extend_from_slice(ARROW_FILE_MAGIC);

        assert!(
            profile_arrow_seeker(std::io::Cursor::new(out.clone()), out.len() as u64).is_err(),
            "overlapping dictionaries and recordBatches blocks must be rejected"
        );

        // (b) Corrupt `Block.metaDataLength` inflated by +16 bytes (swallowing the sentinel body
        //     `[208..224]` in `REF_ARROW_IPC_FILE` while decreasing `bodyLength` from 16 to 0).
        //     Must be rejected after reading ONLY the 8-byte framing prefix (0 body bytes read!).
        let mut inflated = REF_ARROW_IPC_FILE.to_vec();
        // Block sits at footer_offset(232) + 132:
        // offset=364..372 (136), metaDataLength=372..376 (72 -> 88), pad=376..380, bodyLength=380..388 (16 -> 0).
        inflated[372..376].copy_from_slice(&88i32.to_le_bytes());
        inflated[380..388].copy_from_slice(&0i64.to_le_bytes());

        let (cur, spans, _) = TrackedCursor::new(inflated.clone());
        assert!(
            profile_arrow_seeker(cur, inflated.len() as u64).is_err(),
            "inflated Block.metaDataLength (>= 8 bytes beyond prefix+meta_len) must be rejected"
        );
        assert_no_payload_overlap(&spans.borrow(), &[(208, 224)]);
    }

    /// Tests `[W2-B18]`: a Schema with 500 `Field`s sharing one 200-entry `custom_metadata` vector
    /// validates cleanly in milliseconds with `validated_metadata_vecs.len() == 1`, and exhausting
    /// `FbValidationBudget::remaining_steps` cleanly returns `false`.
    #[test]
    fn flatbuffers_validation_memoizes_shared_custom_metadata_and_enforces_step_budget() {
        let mut fb = TestFbBuilder::new();
        let ver = 4i16.to_le_bytes();
        let body = 0i64.to_le_bytes();
        let (mpos, mslots) = fb.write_table(
            4,
            &[
                (0, &ver),
                (1, &[ARROW_MSG_SCHEMA]),
                (2, &[0u8; 4]),
                (3, &body),
            ],
        );
        let (spos, sslots) = fb.write_table(2, &[(0, &[0u8, 0u8]), (1, &[0u8; 4])]);
        fb.patch_uoff(mslots[2].unwrap(), spos);

        let field_count = 500usize;
        let (fvec_pos, felems) = fb.reserve_table_vec(field_count);
        fb.patch_uoff(sslots[1].unwrap(), fvec_pos);

        // Emit 500 distinct Field tables first, recording their slot-6 custom_metadata uoffset positions.
        let mut meta_uoff_slots = Vec::with_capacity(field_count);
        for &felem in &felems {
            let (fpos, fslots) = fb.write_table(
                7,
                &[
                    (0, &[0u8; 4]), // name
                    (1, &[1u8]),    // nullable
                    (2, &[ARROW_TYPE_UTF8]),
                    (3, &[0u8; 4]), // type table
                    (6, &[0u8; 4]), // custom_metadata (shared!)
                ],
            );
            let npos = fb.write_string("f");
            let (tpos, _) = fb.write_table(0, &[]);
            fb.patch_uoff(fslots[0].unwrap(), npos);
            fb.patch_uoff(fslots[3].unwrap(), tpos);
            meta_uoff_slots.push(fslots[6].unwrap());
            fb.patch_uoff(felem, fpos);
        }

        // Emit ONE shared 200-entry custom_metadata vector AFTER all 500 Field tables so every
        // Field has a strictly forward uoffset (`rel >= 4`) to the exact same `vec_pos`.
        let kvs: Vec<(&str, &str)> = (0..200).map(|_| ("k", "v")).collect();
        let shared_meta_vec_pos = write_test_kv_vec(&mut fb, &kvs);
        for uoff_pos in meta_uoff_slots {
            fb.patch_uoff(uoff_pos, shared_meta_vec_pos);
        }

        let msg_bytes = fb.finish(mpos);

        let mut work = FbWorkBudget::new();
        let mut budget = work.for_buffer();
        assert!(validate_ipc_stream_schema_message_with_budget(
            &msg_bytes,
            &mut budget
        ));
        assert_eq!(budget.validated_metadata_vecs.len(), 1);
        assert!(is_valid_ipc_stream_schema_message(&msg_bytes));

        // Exhausting the step budget cleanly rejects without panicking.
        let mut tiny_work = FbWorkBudget { remaining_steps: 5 };
        let mut tiny_budget = tiny_work.for_buffer();
        assert!(!validate_ipc_stream_schema_message_with_budget(
            &msg_bytes,
            &mut tiny_budget
        ));

        // [W2-R14](b): DAG-aliased Field table (1,000 schema entries pointing to ONE leaf Field)
        // MUST charge work on EVERY traversed reference BEFORE returning on a memo hit!
        let mut dag_fb = TestFbBuilder::new();
        let (dmpos, dmslots) = dag_fb.write_table(
            4,
            &[
                (0, &ver),
                (1, &[ARROW_MSG_SCHEMA]),
                (2, &[0u8; 4]),
                (3, &body),
            ],
        );
        let (dspos, dsslots) = dag_fb.write_table(2, &[(0, &[0u8, 0u8]), (1, &[0u8; 4])]);
        dag_fb.patch_uoff(dmslots[2].unwrap(), dspos);
        let (dfvec_pos, dfelems) = dag_fb.reserve_table_vec(1_000);
        dag_fb.patch_uoff(dsslots[1].unwrap(), dfvec_pos);
        let (shared_fpos, shared_fslots) = dag_fb.write_table(
            4,
            &[
                (0, &[0u8; 4]),
                (1, &[1u8]),
                (2, &[ARROW_TYPE_UTF8]),
                (3, &[0u8; 4]),
            ],
        );
        let shared_npos = dag_fb.write_string("x");
        let (shared_tpos, _) = dag_fb.write_table(0, &[]);
        dag_fb.patch_uoff(shared_fslots[0].unwrap(), shared_npos);
        dag_fb.patch_uoff(shared_fslots[3].unwrap(), shared_tpos);
        for &felem in &dfelems {
            dag_fb.patch_uoff(felem, shared_fpos);
        }
        let dag_msg = dag_fb.finish(dmpos);

        // 500 steps is plenty for 1 Field table (~10 steps), but 1,000 aliased references MUST fail.
        let mut capped_work = FbWorkBudget {
            remaining_steps: 500,
        };
        let mut capped_budget = capped_work.for_buffer();
        assert!(!validate_ipc_stream_schema_message_with_budget(
            &dag_msg,
            &mut capped_budget
        ));

        // Default 250,000 budget succeeds and deducts >= 1,000 steps across memo hits.
        let mut full_work = FbWorkBudget::new();
        let mut full_budget = full_work.for_buffer();
        assert!(validate_ipc_stream_schema_message_with_budget(
            &dag_msg,
            &mut full_budget
        ));
        assert_eq!(full_budget.validated_tables.len(), 1);
        assert!(MAX_FB_VALIDATION_STEPS - full_work.remaining_steps >= 1_000);
    }

    /// Writes a FlatBuffers `Message(RecordBatch)` with explicit inline `[Buffer]` entries.
    ///
    /// Accepts `row_count`, `body_length`, and slice of `(offset, length)` buffer spans.
    /// Returns the finished FlatBuffers `Message` bytes. Cannot fail.
    fn build_record_batch_message_with_buffers(
        row_count: i64,
        body_length: i64,
        buffers: &[(i64, i64)],
    ) -> Vec<u8> {
        let mut fb = TestFbBuilder::new();
        let ver = 4i16.to_le_bytes();
        let body = body_length.to_le_bytes();
        let (mpos, slots) = fb.write_table(
            4,
            &[
                (0, &ver),
                (1, &[ARROW_MSG_RECORD_BATCH]),
                (2, &[0u8; 4]),
                (3, &body),
            ],
        );
        let len_bytes = row_count.to_le_bytes();
        let (rb_pos, rb_slots) = fb.write_table(3, &[(0, &len_bytes), (2, &[0u8; 4])]);
        fb.align(8);
        fb.buf.extend_from_slice(&0u32.to_le_bytes());
        let bvec_pos = fb.buf.len();
        fb.buf
            .extend_from_slice(&(buffers.len() as u32).to_le_bytes());
        for &(boff, blen) in buffers {
            fb.buf.extend_from_slice(&boff.to_le_bytes());
            fb.buf.extend_from_slice(&blen.to_le_bytes());
        }
        fb.patch_uoff(rb_slots[2].unwrap(), bvec_pos);
        fb.patch_uoff(slots[2].unwrap(), rb_pos);
        fb.finish(mpos)
    }

    /// Writes a FlatBuffers `Message(DictionaryBatch)` with explicit inline `[Buffer]` entries.
    ///
    /// Accepts `dict_id`, `dict_rows`, `body_length`, and slice of `(offset, length)` buffer spans.
    /// Returns the finished FlatBuffers `Message` bytes. Cannot fail.
    fn build_dictionary_batch_message_with_buffers(
        dict_id: i64,
        dict_rows: i64,
        body_length: i64,
        buffers: &[(i64, i64)],
    ) -> Vec<u8> {
        let mut fb = TestFbBuilder::new();
        let ver = 4i16.to_le_bytes();
        let body = body_length.to_le_bytes();
        let (mpos, slots) = fb.write_table(
            4,
            &[
                (0, &ver),
                (1, &[ARROW_MSG_DICTIONARY_BATCH]),
                (2, &[0u8; 4]),
                (3, &body),
            ],
        );
        let id_bytes = dict_id.to_le_bytes();
        let (db_pos, dslots) = fb.write_table(3, &[(0, &id_bytes), (1, &[0u8; 4]), (2, &[0u8])]);
        let len_bytes = dict_rows.to_le_bytes();
        let (rb_pos, rb_slots) = fb.write_table(3, &[(0, &len_bytes), (2, &[0u8; 4])]);
        fb.align(8);
        fb.buf.extend_from_slice(&0u32.to_le_bytes());
        let bvec_pos = fb.buf.len();
        fb.buf
            .extend_from_slice(&(buffers.len() as u32).to_le_bytes());
        for &(boff, blen) in buffers {
            fb.buf.extend_from_slice(&boff.to_le_bytes());
            fb.buf.extend_from_slice(&blen.to_le_bytes());
        }
        fb.patch_uoff(rb_slots[2].unwrap(), bvec_pos);
        fb.patch_uoff(dslots[1].unwrap(), rb_pos);
        fb.patch_uoff(slots[2].unwrap(), db_pos);
        fb.finish(mpos)
    }

    /// Tests `[W2-R12]`: exact `Block.metaDataLength == prefix_len + meta_len` enforcement (rejecting
    /// even 4 extra trailing bytes) and `Buffer` span validation in `RecordBatch` and `DictionaryBatch`
    /// across both Arrow IPC File and Arrow IPC Stream.
    #[test]
    fn ipc_file_and_stream_enforce_exact_metadata_length_and_buffer_spans() {
        let fields = vec![TestArrowFieldSpec::simple("id", ARROW_TYPE_INT, false)];

        // (a) IPC File: Block.metaDataLength inflated by +4 bytes (previously tolerated as < 8 pad!)
        //     must now be rejected fail-closed without reading body bytes.
        let mut extra4 = REF_ARROW_IPC_FILE.to_vec();
        // Original Block: offset=136, metaDataLength=72, bodyLength=16. Change to 76 & 12 (+4 extra).
        extra4[372..376].copy_from_slice(&76i32.to_le_bytes());
        extra4[380..388].copy_from_slice(&12i64.to_le_bytes());
        let (cur, spans, _) = TrackedCursor::new(extra4.clone());
        assert!(
            profile_arrow_seeker(cur, extra4.len() as u64).is_err(),
            "Block.metaDataLength with 4 extra trailing bytes must be rejected"
        );
        assert_no_payload_overlap(&spans.borrow(), &[(208, 224)]);

        // (b) IPC File: RecordBatch Buffer span [16..48] exceeding bodyLength=32 -> Err.
        let smsg = build_schema_message(&fields, &[]);
        let mut bad_ipc_file = Vec::new();
        bad_ipc_file.extend_from_slice(ARROW_FILE_HEADER);
        bad_ipc_file.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        bad_ipc_file.extend_from_slice(&(smsg.len() as u32).to_le_bytes());
        bad_ipc_file.extend_from_slice(&smsg);
        let rb_off = bad_ipc_file.len() as i64;
        let bad_rb_msg = build_record_batch_message_with_buffers(4, 32, &[(0, 16), (16, 32)]);
        bad_ipc_file.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        bad_ipc_file.extend_from_slice(&(bad_rb_msg.len() as u32).to_le_bytes());
        bad_ipc_file.extend_from_slice(&bad_rb_msg);
        let rb_meta_len = (bad_ipc_file.len() as i64 - rb_off) as i32;
        bad_ipc_file.resize(bad_ipc_file.len() + 32, 0xAA);
        let mut fb = TestFbBuilder::new();
        let ver = 4i16.to_le_bytes();
        let (fpos, slots) = fb.write_table(4, &[(0, &ver), (1, &[0u8; 4]), (3, &[0u8; 4])]);
        let spos = write_test_schema(&mut fb, &fields, &[]);
        let bvec = fb.write_blocks_vec(&[(rb_off, rb_meta_len, 32)]);
        fb.patch_uoff(slots[1].unwrap(), spos);
        fb.patch_uoff(slots[3].unwrap(), bvec);
        let footer = fb.finish(fpos);
        bad_ipc_file.extend_from_slice(&footer);
        bad_ipc_file.extend_from_slice(&(footer.len() as u32).to_le_bytes());
        bad_ipc_file.extend_from_slice(ARROW_FILE_MAGIC);
        assert!(
            profile_arrow_seeker(
                std::io::Cursor::new(bad_ipc_file.clone()),
                bad_ipc_file.len() as u64,
            )
            .is_err(),
            "IPC File RecordBatch with out-of-bounds Buffer span must be rejected"
        );

        // (c) IPC Stream: RecordBatch Buffer span exceeding bodyLength -> Err.
        let mut bad_rb_stream = Vec::new();
        bad_rb_stream.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        bad_rb_stream.extend_from_slice(&(smsg.len() as u32).to_le_bytes());
        bad_rb_stream.extend_from_slice(&smsg);
        bad_rb_stream.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        bad_rb_stream.extend_from_slice(&(bad_rb_msg.len() as u32).to_le_bytes());
        bad_rb_stream.extend_from_slice(&bad_rb_msg);
        bad_rb_stream.resize(bad_rb_stream.len() + 32, 0xBB);
        assert!(
            profile_arrow_seeker(
                std::io::Cursor::new(bad_rb_stream.clone()),
                bad_rb_stream.len() as u64,
            )
            .is_err(),
            "IPC Stream RecordBatch with out-of-bounds Buffer span must be rejected"
        );

        // (d) IPC Stream: DictionaryBatch inner RecordBatch Buffer span exceeding bodyLength -> Err.
        let bad_dict_msg =
            build_dictionary_batch_message_with_buffers(0, 3, 24, &[(0, 8), (16, 16)]);
        let mut bad_dict_stream = Vec::new();
        bad_dict_stream.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        bad_dict_stream.extend_from_slice(&(smsg.len() as u32).to_le_bytes());
        bad_dict_stream.extend_from_slice(&smsg);
        bad_dict_stream.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        bad_dict_stream.extend_from_slice(&(bad_dict_msg.len() as u32).to_le_bytes());
        bad_dict_stream.extend_from_slice(&bad_dict_msg);
        bad_dict_stream.resize(bad_dict_stream.len() + 24, 0xCC);
        assert!(
            profile_arrow_seeker(
                std::io::Cursor::new(bad_dict_stream.clone()),
                bad_dict_stream.len() as u64,
            )
            .is_err(),
            "IPC Stream DictionaryBatch with out-of-bounds Buffer span must be rejected"
        );
    }

    /// Tests `[W2-R13]` & `[W2-R14](c)`: when a column name exceeds `MAX_RETAINED_KEY_BYTES`
    /// (even filled with invalid UTF-8 bytes), BOTH Arrow IPC and Feather v1 stop before
    /// UTF-8 validation/allocation and still report the exact full `column_count`.
    #[test]
    fn column_name_budget_truncation_preserves_exact_column_count_before_utf8() {
        let oversized_len = crate::shape::ast::MAX_RETAINED_KEY_BYTES + 16;

        // 1. Arrow IPC File with 3 columns: "a", "b", and an oversized invalid-UTF-8 column name.
        let mut fb = TestFbBuilder::new();
        let ver = 4i16.to_le_bytes();
        let (fpos, fslots) = fb.write_table(4, &[(0, &ver), (1, &[0u8; 4])]);
        let (spos, sslots) = fb.write_table(2, &[(0, &[0u8, 0u8]), (1, &[0u8; 4])]);
        fb.patch_uoff(fslots[1].unwrap(), spos);
        let (fvec_pos, felems) = fb.reserve_table_vec(3);
        fb.patch_uoff(sslots[1].unwrap(), fvec_pos);

        for (idx, name_kind) in [Some("a"), Some("b"), None].into_iter().enumerate() {
            let (fld_pos, fld_slots) = fb.write_table(
                4,
                &[
                    (0, &[0u8; 4]),
                    (1, &[1u8]),
                    (2, &[ARROW_TYPE_UTF8]),
                    (3, &[0u8; 4]),
                ],
            );
            let npos = if let Some(valid_name) = name_kind {
                fb.write_string(valid_name)
            } else {
                // Emit > 1 MiB of invalid UTF-8 (0xFF) + NUL terminator.
                fb.align(4);
                let p = fb.buf.len();
                fb.buf
                    .extend_from_slice(&(oversized_len as u32).to_le_bytes());
                fb.buf.resize(fb.buf.len() + oversized_len, 0xFF);
                fb.buf.push(0);
                fb.align(4);
                p
            };
            let (tpos, _) = fb.write_table(0, &[]);
            fb.patch_uoff(fld_slots[0].unwrap(), npos);
            fb.patch_uoff(fld_slots[3].unwrap(), tpos);
            fb.patch_uoff(felems[idx], fld_pos);
        }
        let footer = fb.finish(fpos);
        let embedded_schema = build_schema_message(
            &[
                TestArrowFieldSpec::simple("a", ARROW_TYPE_UTF8, true),
                TestArrowFieldSpec::simple("b", ARROW_TYPE_UTF8, true),
                TestArrowFieldSpec::simple("c", ARROW_TYPE_UTF8, true),
            ],
            &[],
        );
        let mut arrow_file = Vec::new();
        arrow_file.extend_from_slice(ARROW_FILE_HEADER);
        arrow_file.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        arrow_file.extend_from_slice(&(embedded_schema.len() as u32).to_le_bytes());
        arrow_file.extend_from_slice(&embedded_schema);
        arrow_file.extend_from_slice(&footer);
        arrow_file.extend_from_slice(&(footer.len() as u32).to_le_bytes());
        arrow_file.extend_from_slice(ARROW_FILE_MAGIC);

        let out = profile_arrow_seeker(
            std::io::Cursor::new(arrow_file.clone()),
            arrow_file.len() as u64,
        )
        .expect(
            "oversized invalid-UTF-8 column name must hit key-byte cap before UTF-8 validation",
        );
        assert_eq!(out.column_names, vec!["a", "b"]);
        assert!(out.partial_cap_exceeded);
        assert!(out.shape.truncated);
        if let ShapeProfile::Table { table, truncated } = &out.shape.profile {
            assert!(truncated);
            assert_eq!(table.column_count, 3); // Exact schema count, NOT truncated 2!
            assert_eq!(table.columns.len(), 2);
        } else {
            panic!("expected Table profile");
        }

        // 2. Feather v1 (`FEA1`) with 3 columns: "a", "b", and an oversized invalid-UTF-8 name.
        let mut ffb = TestFbBuilder::new();
        let num_rows = 10i64.to_le_bytes();
        let fver = 2i32.to_le_bytes();
        let (ct_pos, ct_slots) = ffb.write_table(4, &[(1, &num_rows), (2, &[0u8; 4]), (3, &fver)]);
        let (cvec_pos, celems) = ffb.reserve_table_vec(3);
        ffb.patch_uoff(ct_slots[2].unwrap(), cvec_pos);

        for (idx, name_kind) in [Some("a"), Some("b"), None].into_iter().enumerate() {
            let (cpos, cslots) = ffb.write_table(2, &[(0, &[0u8; 4]), (1, &[0u8; 4])]);
            let npos = if let Some(valid_name) = name_kind {
                ffb.write_string(valid_name)
            } else {
                ffb.align(4);
                let p = ffb.buf.len();
                ffb.buf
                    .extend_from_slice(&(oversized_len as u32).to_le_bytes());
                ffb.buf.resize(ffb.buf.len() + oversized_len, 0xFF);
                ffb.buf.push(0);
                ffb.align(4);
                p
            };
            let (pa_pos, _) = ffb.write_table(6, &[(0, &[FEATHER_TYPE_INT64])]);
            ffb.patch_uoff(cslots[0].unwrap(), npos);
            ffb.patch_uoff(cslots[1].unwrap(), pa_pos);
            ffb.patch_uoff(celems[idx], cpos);
        }
        let ctable = ffb.finish(ct_pos);
        let mut feather_file = Vec::new();
        feather_file.extend_from_slice(FEATHER_V1_MAGIC);
        feather_file.extend_from_slice(&ctable);
        feather_file.extend_from_slice(&(ctable.len() as u32).to_le_bytes());
        feather_file.extend_from_slice(FEATHER_V1_MAGIC);

        let fout = profile_arrow_seeker(
            std::io::Cursor::new(feather_file.clone()),
            feather_file.len() as u64,
        )
        .expect(
            "Feather v1 oversized invalid-UTF-8 column name must hit key-byte cap before UTF-8",
        );
        assert_eq!(fout.column_names, vec!["a", "b"]);
        assert!(fout.partial_cap_exceeded);
        assert!(fout.shape.truncated);
        if let ShapeProfile::Table { table, truncated } = &fout.shape.profile {
            assert!(truncated);
            assert_eq!(table.column_count, 3); // Exact schema count, NOT truncated 2!
            assert_eq!(table.columns.len(), 2);
        } else {
            panic!("expected Table profile");
        }
    }

    /// Tests `[W2-R14](a)`: Arrow IPC File memoization is strictly buffer-scoped so a valid
    /// `Footer.custom_metadata` vector at offset `V` inside `footer_bytes` CANNOT bypass
    /// validation of a corrupt `Message.custom_metadata` vector at the same numeric offset `V`
    /// inside a `RecordBatch` message buffer.
    #[test]
    fn ipc_file_memoization_is_buffer_scoped_across_footer_and_batches() {
        let fields = vec![TestArrowFieldSpec::simple("id", ARROW_TYPE_INT, false)];

        // Build Footer first with a valid `Footer.custom_metadata` vector and record its exact offset `V`.
        let mut footer_fb = TestFbBuilder::new();
        let ver = 4i16.to_le_bytes();
        let (fpos, fslots) = footer_fb.write_table(
            5,
            &[
                (0, &ver),
                (1, &[0u8; 4]), // schema
                (3, &[0u8; 4]), // recordBatches
                (4, &[0u8; 4]), // custom_metadata
            ],
        );
        let spos = write_test_schema(&mut footer_fb, &fields, &[]);
        footer_fb.patch_uoff(fslots[1].unwrap(), spos);
        let shared_numeric_offset = write_test_kv_vec(&mut footer_fb, &[("ok", "1")]);
        footer_fb.patch_uoff(fslots[4].unwrap(), shared_numeric_offset);

        // Build a RecordBatch Message whose `Message.custom_metadata` vector starts at that EXACT
        // same numeric offset `shared_numeric_offset`, containing a CORRUPT vector length (`9999`)!
        let mut msg_fb = TestFbBuilder::new();
        let body0 = 0i64.to_le_bytes();
        let (mpos, mslots) = msg_fb.write_table(
            5,
            &[
                (0, &ver),
                (1, &[ARROW_MSG_RECORD_BATCH]),
                (2, &[0u8; 4]),
                (3, &body0),
                (4, &[0u8; 4]), // custom_metadata -> patched to shared_numeric_offset!
            ],
        );
        let rows3 = 3i64.to_le_bytes();
        let (rb_pos, _) = msg_fb.write_table(1, &[(0, &rows3)]);
        msg_fb.patch_uoff(mslots[2].unwrap(), rb_pos);
        assert!(
            msg_fb.buf.len() <= shared_numeric_offset,
            "message prefix must precede shared_numeric_offset"
        );
        msg_fb.buf.resize(shared_numeric_offset, 0);
        // Place CORRUPT `[KeyValue]` vector claiming 9,999 entries at `shared_numeric_offset`!
        msg_fb.buf.extend_from_slice(&9_999u32.to_le_bytes());
        msg_fb.patch_uoff(mslots[4].unwrap(), shared_numeric_offset);
        let corrupt_rb_msg = msg_fb.finish(mpos);

        // Assemble IPC File with embedded Schema, that corrupt RecordBatch, and the Footer whose valid memo hit `shared_numeric_offset`.
        let embedded_schema = build_schema_message(&fields, &[]);
        let mut file = Vec::new();
        file.extend_from_slice(ARROW_FILE_HEADER);
        file.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        file.extend_from_slice(&(embedded_schema.len() as u32).to_le_bytes());
        file.extend_from_slice(&embedded_schema);
        let rb_off = file.len() as i64;
        file.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        file.extend_from_slice(&(corrupt_rb_msg.len() as u32).to_le_bytes());
        file.extend_from_slice(&corrupt_rb_msg);
        let rb_meta_len = (file.len() as i64 - rb_off) as i32;

        let bvec = footer_fb.write_blocks_vec(&[(rb_off, rb_meta_len, 0)]);
        footer_fb.patch_uoff(fslots[3].unwrap(), bvec);
        let footer = footer_fb.finish(fpos);

        file.extend_from_slice(&footer);
        file.extend_from_slice(&(footer.len() as u32).to_le_bytes());
        file.extend_from_slice(ARROW_FILE_MAGIC);

        assert!(
            profile_arrow_seeker(std::io::Cursor::new(file.clone()), file.len() as u64).is_err(),
            "corrupt Message.custom_metadata at same numeric offset as Footer.custom_metadata must be rejected"
        );
    }

    /// Builds an Arrow IPC File containing explicit `dictionaries` and `recordBatches` messages
    /// for testing dictionary block framing, buffer-span validation, and combined seek budgets.
    ///
    /// Accepts `fields`, `dict_entries` (`(msg_bytes, body_len, meta_len_adjust)`), and
    /// `rb_entries` (`(msg_bytes, body_len)`). Returns `(file_bytes, body_ranges)`. Cannot fail.
    fn build_ipc_file_with_dictionaries(
        fields: &[TestArrowFieldSpec],
        dict_entries: &[(Vec<u8>, usize, i32)],
        rb_entries: &[(Vec<u8>, usize)],
    ) -> (Vec<u8>, Vec<(u64, u64)>) {
        let mut out = Vec::new();
        out.extend_from_slice(ARROW_FILE_HEADER);
        let schema_msg = build_schema_message(fields, &[]);
        out.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        out.extend_from_slice(&(schema_msg.len() as u32).to_le_bytes());
        out.extend_from_slice(&schema_msg);

        let mut dict_blocks = Vec::new();
        let mut rb_blocks = Vec::new();
        let mut body_ranges = Vec::new();

        for (msg, body_len, meta_adjust) in dict_entries {
            let offset = out.len() as i64;
            out.extend_from_slice(&IPC_CONTINUATION_TOKEN);
            out.extend_from_slice(&(msg.len() as u32).to_le_bytes());
            out.extend_from_slice(msg);
            let actual_meta_len = (out.len() as i64 - offset) as i32;
            let body_start = out.len() as u64;
            out.resize(out.len() + *body_len, 0xD1);
            if *body_len > 0 {
                body_ranges.push((body_start, out.len() as u64));
            }
            let declared_meta = actual_meta_len + *meta_adjust;
            let declared_body = (*body_len as i64) - i64::from(*meta_adjust);
            dict_blocks.push((offset, declared_meta, declared_body));
        }

        for (msg, body_len) in rb_entries {
            let offset = out.len() as i64;
            out.extend_from_slice(&IPC_CONTINUATION_TOKEN);
            out.extend_from_slice(&(msg.len() as u32).to_le_bytes());
            out.extend_from_slice(msg);
            let meta_len = (out.len() as i64 - offset) as i32;
            let body_start = out.len() as u64;
            out.resize(out.len() + *body_len, 0xB2);
            if *body_len > 0 {
                body_ranges.push((body_start, out.len() as u64));
            }
            rb_blocks.push((offset, meta_len, *body_len as i64));
        }

        out.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        out.extend_from_slice(&0u32.to_le_bytes());

        let mut fb = TestFbBuilder::new();
        let ver = 4i16.to_le_bytes();
        let (fpos, slots) = fb.write_table(
            4,
            &[
                (0, &ver),
                (1, &[0u8; 4]), // schema
                (2, &[0u8; 4]), // dictionaries
                (3, &[0u8; 4]), // recordBatches
            ],
        );
        let spos = write_test_schema(&mut fb, fields, &[]);
        let dvec = fb.write_blocks_vec(&dict_blocks);
        let rvec = fb.write_blocks_vec(&rb_blocks);
        fb.patch_uoff(slots[1].unwrap(), spos);
        fb.patch_uoff(slots[2].unwrap(), dvec);
        fb.patch_uoff(slots[3].unwrap(), rvec);
        let footer = fb.finish(fpos);

        out.extend_from_slice(&footer);
        out.extend_from_slice(&(footer.len() as u32).to_le_bytes());
        out.extend_from_slice(ARROW_FILE_MAGIC);
        (out, body_ranges)
    }

    /// Tests Arrow IPC File dictionary block validation: valid dictionary + record batches report
    /// exact rows with zero body reads; corrupt dictionary framing or out-of-bounds dictionary
    /// `Buffer` spans fail closed; and `dictionaries.len() + record_batches.len() > 5` cleanly
    /// omits `rows` with `partial_cap_exceeded = true` and `shape_scan_cap_exceeded`.
    #[test]
    fn ipc_file_validates_dictionary_blocks_framing_buffers_and_shared_seek_budget() {
        let fields = vec![TestArrowFieldSpec {
            name: "cat",
            nullable: true,
            type_type: ARROW_TYPE_UTF8,
            type_params: (0, 0, 0),
            dictionary: true,
            children: Vec::new(),
            custom_meta: None,
        }];

        // 1. Valid dictionary block (100 dict rows, 32 B body) + 2 record batches (12 & 18 rows)
        //    -> exact rows = Some(30), record_batches = Some(2), 0 body bytes read, <= 8 seeks.
        let good_dict =
            build_dictionary_batch_message_with_buffers(0, 100, 32, &[(0, 16), (16, 16)]);
        let good_rb1 = build_record_batch_message_with_buffers(12, 32, &[(0, 32)]);
        let good_rb2 = build_record_batch_message_with_buffers(18, 48, &[(0, 48)]);
        let (ok_file, ok_bodies) = build_ipc_file_with_dictionaries(
            &fields,
            &[(good_dict.clone(), 32, 0)],
            &[(good_rb1.clone(), 32), (good_rb2.clone(), 48)],
        );
        let (cur, spans, seeks) = TrackedCursor::new(ok_file.clone());
        let out = profile_arrow_seeker(cur, ok_file.len() as u64).unwrap();
        assert_eq!(out.format, ArrowFormatKind::IpcFile);
        assert_eq!(out.rows, Some(30)); // dictionary 100 rows NOT added!
        assert_eq!(out.record_batches, Some(2));
        assert!(!out.partial_cap_exceeded);
        assert!(*seeks.borrow() <= ARROW_IPC_FILE_MAX_SEEKS);
        assert_no_payload_overlap(&spans.borrow(), &ok_bodies);

        // 2. Corrupt dictionary block framing (`metaDataLength` inflated by +4 bytes) even when
        //    the record batch is completely valid -> fails closed with 0 body bytes read!
        let (bad_frame_file, bad_frame_bodies) = build_ipc_file_with_dictionaries(
            &fields,
            &[(good_dict.clone(), 32, 4)],
            &[(good_rb1.clone(), 32)],
        );
        let (cur_bf, spans_bf, _) = TrackedCursor::new(bad_frame_file.clone());
        assert!(
            profile_arrow_seeker(cur_bf, bad_frame_file.len() as u64).is_err(),
            "IPC File with inflated dictionary Block.metaDataLength must fail closed"
        );
        assert_no_payload_overlap(&spans_bf.borrow(), &bad_frame_bodies);

        // 3. Out-of-bounds Buffer span inside `DictionaryBatch.data` (span [16..48] > bodyLength=32)
        //    even when the record batch is completely valid -> fails closed!
        let bad_buf_dict =
            build_dictionary_batch_message_with_buffers(0, 50, 32, &[(0, 16), (16, 32)]);
        let (bad_buf_file, bad_buf_bodies) = build_ipc_file_with_dictionaries(
            &fields,
            &[(bad_buf_dict, 32, 0)],
            &[(good_rb1.clone(), 32)],
        );
        let (cur_bb, spans_bb, _) = TrackedCursor::new(bad_buf_file.clone());
        assert!(
            profile_arrow_seeker(cur_bb, bad_buf_file.len() as u64).is_err(),
            "IPC File with out-of-bounds DictionaryBatch.data Buffer span must fail closed"
        );
        assert_no_payload_overlap(&spans_bb.borrow(), &bad_buf_bodies);

        // 4. Dictionaries + record batches exceeding the actual 8-seek budget (4 dicts + 3 record
        //    batches = 7 non-empty blocks -> needs 9 seeks) stops cleanly on seek cap, returns
        //    partial=true, shape_scan_cap_exceeded, rows=None, exact record_batches=Some(3), and
        //    0 body bytes read!
        let (over_cap_file, over_cap_bodies) = build_ipc_file_with_dictionaries(
            &fields,
            &[
                (good_dict.clone(), 32, 0),
                (good_dict.clone(), 32, 0),
                (good_dict.clone(), 32, 0),
                (good_dict, 32, 0),
            ],
            &[
                (good_rb1.clone(), 32),
                (good_rb1.clone(), 32),
                (good_rb1, 32),
            ],
        );
        let (cur_cap, spans_cap, seeks_cap) = TrackedCursor::new(over_cap_file.clone());
        let out_cap = profile_arrow_seeker(cur_cap, over_cap_file.len() as u64).unwrap();
        assert_eq!(out_cap.format, ArrowFormatKind::IpcFile);
        assert_eq!(out_cap.rows, None);
        assert_eq!(out_cap.record_batches, Some(3));
        assert!(out_cap.partial_cap_exceeded);
        assert!(out_cap.shape.truncated);
        assert!(out_cap.shape.scan_cap_hit);
        assert!(
            out_cap
                .shape
                .diagnostics
                .iter()
                .any(|d| d.code == "shape_scan_cap_exceeded")
        );
        assert_eq!(*seeks_cap.borrow(), ARROW_IPC_FILE_MAX_SEEKS);
        assert_no_payload_overlap(&spans_cap.borrow(), &over_cap_bodies);
    }

    /// Tests physical-order IPC File block validation: a valid file with a `RecordBatch`
    /// physically BEFORE a `DictionaryBatch` reports exact `rows` with zero body reads; and
    /// when the footer understates the earlier `RecordBatch`'s `bodyLength` to place a
    /// purported later `DictionaryBatch` inside the true record-batch body, the earlier
    /// `RecordBatch` is validated FIRST, fails closed on `bodyLength` mismatch, and NEVER
    /// seeks to or reads the purported dictionary offset inside the record-batch body.
    #[test]
    fn ipc_file_validates_blocks_in_ascending_physical_order() {
        let fields = vec![TestArrowFieldSpec {
            name: "cat",
            nullable: true,
            type_type: ARROW_TYPE_UTF8,
            type_params: (0, 0, 0),
            dictionary: true,
            children: Vec::new(),
            custom_meta: None,
        }];

        // 1. Valid IPC File with RecordBatch physically BEFORE DictionaryBatch.
        let embedded_schema = build_schema_message(&fields, &[]);
        let mut valid_file = Vec::new();
        valid_file.extend_from_slice(ARROW_FILE_HEADER);
        valid_file.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        valid_file.extend_from_slice(&(embedded_schema.len() as u32).to_le_bytes());
        valid_file.extend_from_slice(&embedded_schema);
        let rb_off = valid_file.len() as i64;
        let rb_msg = build_record_batch_message_with_buffers(25, 32, &[(0, 32)]);
        valid_file.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        valid_file.extend_from_slice(&(rb_msg.len() as u32).to_le_bytes());
        valid_file.extend_from_slice(&rb_msg);
        let rb_meta_len = (valid_file.len() as i64 - rb_off) as i32;
        let rb_body_start = valid_file.len() as u64;
        valid_file.resize(valid_file.len() + 32, 0xB1);
        let rb_body_end = valid_file.len() as u64;

        let dict_off = valid_file.len() as i64;
        let dict_msg = build_dictionary_batch_message_with_buffers(0, 99, 32, &[(0, 16), (16, 16)]);
        valid_file.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        valid_file.extend_from_slice(&(dict_msg.len() as u32).to_le_bytes());
        valid_file.extend_from_slice(&dict_msg);
        let dict_meta_len = (valid_file.len() as i64 - dict_off) as i32;
        let dict_body_start = valid_file.len() as u64;
        valid_file.resize(valid_file.len() + 32, 0xD2);
        let dict_body_end = valid_file.len() as u64;

        let mut fb = TestFbBuilder::new();
        let ver = 4i16.to_le_bytes();
        let (fpos, slots) = fb.write_table(
            4,
            &[
                (0, &ver),
                (1, &[0u8; 4]), // schema
                (2, &[0u8; 4]), // dictionaries
                (3, &[0u8; 4]), // recordBatches
            ],
        );
        let spos = write_test_schema(&mut fb, &fields, &[]);
        let dvec = fb.write_blocks_vec(&[(dict_off, dict_meta_len, 32)]);
        let rvec = fb.write_blocks_vec(&[(rb_off, rb_meta_len, 32)]);
        fb.patch_uoff(slots[1].unwrap(), spos);
        fb.patch_uoff(slots[2].unwrap(), dvec);
        fb.patch_uoff(slots[3].unwrap(), rvec);
        let footer = fb.finish(fpos);
        valid_file.extend_from_slice(&footer);
        valid_file.extend_from_slice(&(footer.len() as u32).to_le_bytes());
        valid_file.extend_from_slice(ARROW_FILE_MAGIC);

        let (cur_ok, spans_ok, seeks_ok) = TrackedCursor::new(valid_file.clone());
        let out_ok = profile_arrow_seeker(cur_ok, valid_file.len() as u64).unwrap();
        assert_eq!(out_ok.format, ArrowFormatKind::IpcFile);
        assert_eq!(out_ok.rows, Some(25));
        assert_eq!(out_ok.record_batches, Some(1));
        assert!(!out_ok.partial_cap_exceeded);
        assert!(*seeks_ok.borrow() <= ARROW_IPC_FILE_MAX_SEEKS);
        assert_no_payload_overlap(
            &spans_ok.borrow(),
            &[
                (rb_body_start, rb_body_end),
                (dict_body_start, dict_body_end),
            ],
        );

        // 2. Adversarial: earlier RecordBatch has TRUE Message.bodyLength = 64, but Footer
        //    understates rb.bodyLength = 16 and points a later DictionaryBatch at `rb_body_start + 16`
        //    (inside the RecordBatch's true body!). Reader MUST validate RecordBatch FIRST, fail
        //    closed on bodyLength mismatch, and NEVER touch a single byte of `[rb_body_start..rb_body_end]`!
        let mut adv_file = Vec::new();
        adv_file.extend_from_slice(ARROW_FILE_HEADER);
        adv_file.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        adv_file.extend_from_slice(&(embedded_schema.len() as u32).to_le_bytes());
        adv_file.extend_from_slice(&embedded_schema);
        let adv_rb_off = adv_file.len() as i64;
        let adv_rb_msg = build_record_batch_message_with_buffers(10, 64, &[(0, 64)]);
        adv_file.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        adv_file.extend_from_slice(&(adv_rb_msg.len() as u32).to_le_bytes());
        adv_file.extend_from_slice(&adv_rb_msg);
        let adv_rb_meta_len = (adv_file.len() as i64 - adv_rb_off) as i32;
        let adv_body_start = adv_file.len() as u64;
        adv_file.resize(adv_file.len() + 64, 0xEE); // 64-byte true RecordBatch body!
        let adv_body_end = adv_file.len() as u64;

        let mut adv_fb = TestFbBuilder::new();
        let (afpos, aslots) = adv_fb.write_table(
            4,
            &[(0, &ver), (1, &[0u8; 4]), (2, &[0u8; 4]), (3, &[0u8; 4])],
        );
        let aspos = write_test_schema(&mut adv_fb, &fields, &[]);
        // Footer declares disjoint spans: rb [8 .. adv_body_start+16] and dict [adv_body_start+16 .. adv_body_end].
        let advec = adv_fb.write_blocks_vec(&[((adv_body_start + 16) as i64, 32, 16)]);
        let arvec = adv_fb.write_blocks_vec(&[(adv_rb_off, adv_rb_meta_len, 16)]);
        adv_fb.patch_uoff(aslots[1].unwrap(), aspos);
        adv_fb.patch_uoff(aslots[2].unwrap(), advec);
        adv_fb.patch_uoff(aslots[3].unwrap(), arvec);
        let adv_footer = adv_fb.finish(afpos);
        adv_file.extend_from_slice(&adv_footer);
        adv_file.extend_from_slice(&(adv_footer.len() as u32).to_le_bytes());
        adv_file.extend_from_slice(ARROW_FILE_MAGIC);

        let (cur_adv, spans_adv, seeks_adv) = TrackedCursor::new(adv_file.clone());
        assert!(
            profile_arrow_seeker(cur_adv, adv_file.len() as u64).is_err(),
            "understated earlier RecordBatch bodyLength must fail closed before probing later dictionary block"
        );
        // Must have issued only 3 seeks (trailer, footer, embedded schema@8; block 0 read
        // sequentially immediately after schema@8) — NEVER sought to dict inside rb body!
        assert_eq!(*seeks_adv.borrow(), 3);
        assert_no_payload_overlap(&spans_adv.borrow(), &[(adv_body_start, adv_body_end)]);
    }

    /// Tests `[W2-B1]`: Arrow IPC File anchors at the embedded `Schema` message at offset `8` and
    /// rejects any omitted frame or unindexed gap (after `Schema`, between blocks, or `> 8` bytes
    /// before `footer_offset`) fail-closed with zero body bytes read.
    #[test]
    fn ipc_file_rejects_omitted_frames_and_unindexed_gaps_without_reading_bodies() {
        let fields = vec![TestArrowFieldSpec::simple("id", ARROW_TYPE_INT, false)];
        let schema_msg = build_schema_message(&fields, &[]);
        let rb_msg = build_record_batch_message_with_buffers(10, 32, &[(0, 32)]);
        let ver = 4i16.to_le_bytes();

        // (a) Corrupt footer omits Block 0 after embedded Schema, leaving Block 1 pointing past
        //     the omitted frame (even landing inside Block 0's body): must fail BEFORE seeking!
        let mut omitted_first = Vec::new();
        omitted_first.extend_from_slice(ARROW_FILE_HEADER);
        omitted_first.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        omitted_first.extend_from_slice(&(schema_msg.len() as u32).to_le_bytes());
        omitted_first.extend_from_slice(&schema_msg);
        // Omitted frame 0:
        omitted_first.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        omitted_first.extend_from_slice(&(rb_msg.len() as u32).to_le_bytes());
        omitted_first.extend_from_slice(&rb_msg);
        let omitted_body_start = omitted_first.len() as u64;
        omitted_first.resize(omitted_first.len() + 32, 0xAA);
        let omitted_body_end = omitted_first.len() as u64;
        // Indexed frame 1:
        let b1_off = omitted_first.len() as i64;
        omitted_first.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        omitted_first.extend_from_slice(&(rb_msg.len() as u32).to_le_bytes());
        omitted_first.extend_from_slice(&rb_msg);
        let b1_meta_len = (omitted_first.len() as i64 - b1_off) as i32;
        let b1_body_start = omitted_first.len() as u64;
        omitted_first.resize(omitted_first.len() + 32, 0xBB);
        let b1_body_end = omitted_first.len() as u64;

        let mut fb_a = TestFbBuilder::new();
        let (fpos_a, slots_a) = fb_a.write_table(4, &[(0, &ver), (1, &[0u8; 4]), (3, &[0u8; 4])]);
        let spos_a = write_test_schema(&mut fb_a, &fields, &[]);
        let rvec_a = fb_a.write_blocks_vec(&[(b1_off, b1_meta_len, 32)]);
        fb_a.patch_uoff(slots_a[1].unwrap(), spos_a);
        fb_a.patch_uoff(slots_a[3].unwrap(), rvec_a);
        let footer_a = fb_a.finish(fpos_a);
        omitted_first.extend_from_slice(&footer_a);
        omitted_first.extend_from_slice(&(footer_a.len() as u32).to_le_bytes());
        omitted_first.extend_from_slice(ARROW_FILE_MAGIC);

        let (cur_a, spans_a, seeks_a) = TrackedCursor::new(omitted_first.clone());
        assert!(
            profile_arrow_seeker(cur_a, omitted_first.len() as u64).is_err(),
            "corrupt footer omitting frame after embedded Schema must fail closed"
        );
        assert_eq!(*seeks_a.borrow(), 3); // trailer, footer, embedded schema@8 only!
        assert_no_payload_overlap(
            &spans_a.borrow(),
            &[
                (omitted_body_start, omitted_body_end),
                (b1_body_start, b1_body_end),
            ],
        );

        // (b) Corrupt footer omits an intermediate frame between Block 0 and Block 2 -> Err with 0 body reads.
        let mut omitted_mid = Vec::new();
        omitted_mid.extend_from_slice(ARROW_FILE_HEADER);
        omitted_mid.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        omitted_mid.extend_from_slice(&(schema_msg.len() as u32).to_le_bytes());
        omitted_mid.extend_from_slice(&schema_msg);
        let m0_off = omitted_mid.len() as i64;
        omitted_mid.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        omitted_mid.extend_from_slice(&(rb_msg.len() as u32).to_le_bytes());
        omitted_mid.extend_from_slice(&rb_msg);
        let m0_meta_len = (omitted_mid.len() as i64 - m0_off) as i32;
        let m0_bstart = omitted_mid.len() as u64;
        omitted_mid.resize(omitted_mid.len() + 32, 0x11);
        let m0_bend = omitted_mid.len() as u64;
        // Unindexed gap (omitted middle frame):
        let mid_gap_start = omitted_mid.len() as u64;
        omitted_mid.resize(omitted_mid.len() + 64, 0x22);
        let mid_gap_end = omitted_mid.len() as u64;
        let m2_off = omitted_mid.len() as i64;
        omitted_mid.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        omitted_mid.extend_from_slice(&(rb_msg.len() as u32).to_le_bytes());
        omitted_mid.extend_from_slice(&rb_msg);
        let m2_meta_len = (omitted_mid.len() as i64 - m2_off) as i32;
        let m2_bstart = omitted_mid.len() as u64;
        omitted_mid.resize(omitted_mid.len() + 32, 0x33);
        let m2_bend = omitted_mid.len() as u64;

        let mut fb_b = TestFbBuilder::new();
        let (fpos_b, slots_b) = fb_b.write_table(4, &[(0, &ver), (1, &[0u8; 4]), (3, &[0u8; 4])]);
        let spos_b = write_test_schema(&mut fb_b, &fields, &[]);
        let rvec_b = fb_b.write_blocks_vec(&[(m0_off, m0_meta_len, 32), (m2_off, m2_meta_len, 32)]);
        fb_b.patch_uoff(slots_b[1].unwrap(), spos_b);
        fb_b.patch_uoff(slots_b[3].unwrap(), rvec_b);
        let footer_b = fb_b.finish(fpos_b);
        omitted_mid.extend_from_slice(&footer_b);
        omitted_mid.extend_from_slice(&(footer_b.len() as u32).to_le_bytes());
        omitted_mid.extend_from_slice(ARROW_FILE_MAGIC);

        let (cur_b, spans_b, seeks_b) = TrackedCursor::new(omitted_mid.clone());
        assert!(
            profile_arrow_seeker(cur_b, omitted_mid.len() as u64).is_err(),
            "gap between Block 0 and Block 1 must fail closed before seeking to Block 1"
        );
        assert_eq!(*seeks_b.borrow(), 3); // trailer, footer, schema@8 (Block 0 read sequentially)
        assert_no_payload_overlap(
            &spans_b.borrow(),
            &[
                (m0_bstart, m0_bend),
                (mid_gap_start, mid_gap_end),
                (m2_bstart, m2_bend),
            ],
        );

        // (c) Unindexed 32-byte gap (> 8B EOS) between last block and footer_offset -> Err.
        let mut trailing_gap = Vec::new();
        trailing_gap.extend_from_slice(ARROW_FILE_HEADER);
        trailing_gap.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        trailing_gap.extend_from_slice(&(schema_msg.len() as u32).to_le_bytes());
        trailing_gap.extend_from_slice(&schema_msg);
        let t0_off = trailing_gap.len() as i64;
        trailing_gap.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        trailing_gap.extend_from_slice(&(rb_msg.len() as u32).to_le_bytes());
        trailing_gap.extend_from_slice(&rb_msg);
        let t0_meta_len = (trailing_gap.len() as i64 - t0_off) as i32;
        let t0_bstart = trailing_gap.len() as u64;
        trailing_gap.resize(trailing_gap.len() + 32, 0x44);
        let t0_bend = trailing_gap.len() as u64;
        let extra_gap_start = trailing_gap.len() as u64;
        trailing_gap.resize(trailing_gap.len() + 32, 0x55); // > 8 bytes unindexed trailing frame!
        let extra_gap_end = trailing_gap.len() as u64;

        let mut fb_c = TestFbBuilder::new();
        let (fpos_c, slots_c) = fb_c.write_table(4, &[(0, &ver), (1, &[0u8; 4]), (3, &[0u8; 4])]);
        let spos_c = write_test_schema(&mut fb_c, &fields, &[]);
        let rvec_c = fb_c.write_blocks_vec(&[(t0_off, t0_meta_len, 32)]);
        fb_c.patch_uoff(slots_c[1].unwrap(), spos_c);
        fb_c.patch_uoff(slots_c[3].unwrap(), rvec_c);
        let footer_c = fb_c.finish(fpos_c);
        trailing_gap.extend_from_slice(&footer_c);
        trailing_gap.extend_from_slice(&(footer_c.len() as u32).to_le_bytes());
        trailing_gap.extend_from_slice(ARROW_FILE_MAGIC);

        let (cur_c, spans_c, _) = TrackedCursor::new(trailing_gap.clone());
        assert!(
            profile_arrow_seeker(cur_c, trailing_gap.len() as u64).is_err(),
            "gap > 8 bytes between last block and footer_offset must fail closed"
        );
        assert_no_payload_overlap(
            &spans_c.borrow(),
            &[(t0_bstart, t0_bend), (extra_gap_start, extra_gap_end)],
        );
    }

    /// Tests `[W2-B2]`: the 5-batch limit applies to `record_batches` only while dictionaries are
    /// charged against the actual `8`-seek / `4 MiB` budget: `5` record batches + `1` dictionary
    /// succeeds in exact `8` seeks with exact `rows`, whereas `5` record batches + `2` non-empty
    /// dictionaries hits the `8`-seek cap cleanly (`rows = None`, `partial = true`, `0` body reads).
    #[test]
    fn ipc_file_supports_five_record_batches_plus_one_dict_and_caps_at_eight_seeks() {
        let fields = vec![TestArrowFieldSpec {
            name: "cat",
            nullable: true,
            type_type: ARROW_TYPE_UTF8,
            type_params: (0, 0, 0),
            dictionary: true,
            children: Vec::new(),
            custom_meta: None,
        }];
        let dict_msg = build_dictionary_batch_message_with_buffers(0, 50, 32, &[(0, 16), (16, 16)]);
        let rb_msgs: Vec<(Vec<u8>, usize)> = (1..=5)
            .map(|i| {
                (
                    build_record_batch_message_with_buffers(i * 10, 32, &[(0, 32)]),
                    32,
                )
            })
            .collect();

        // (a) 5 record batches + 1 dictionary = 6 non-empty blocks -> exact 8 seeks!
        //     (1 trailer + 1 footer + 1 schema@8 + 0 block0 + 5 skips between blocks = 8 seeks).
        let (file_5_1, bodies_5_1) =
            build_ipc_file_with_dictionaries(&fields, &[(dict_msg.clone(), 32, 0)], &rb_msgs);
        let (cur_5_1, spans_5_1, seeks_5_1) = TrackedCursor::new(file_5_1.clone());
        let out_5_1 = profile_arrow_seeker(cur_5_1, file_5_1.len() as u64).unwrap();
        assert_eq!(out_5_1.format, ArrowFormatKind::IpcFile);
        assert_eq!(out_5_1.rows, Some(150)); // 10+20+30+40+50 (dict 50 NOT summed)
        assert_eq!(out_5_1.record_batches, Some(5));
        assert!(!out_5_1.partial_cap_exceeded);
        assert!(!out_5_1.shape.truncated);
        assert_eq!(*seeks_5_1.borrow(), ARROW_IPC_FILE_MAX_SEEKS);
        assert_no_payload_overlap(&spans_5_1.borrow(), &bodies_5_1);

        // (b) 5 record batches + 2 non-empty dictionaries = 7 non-empty blocks -> hits actual
        //     8-seek budget cleanly (partial=true, shape_scan_cap_exceeded, rows=None, 0 body reads).
        let (file_5_2, bodies_5_2) = build_ipc_file_with_dictionaries(
            &fields,
            &[(dict_msg.clone(), 32, 0), (dict_msg, 32, 0)],
            &rb_msgs,
        );
        let (cur_5_2, spans_5_2, seeks_5_2) = TrackedCursor::new(file_5_2.clone());
        let out_5_2 = profile_arrow_seeker(cur_5_2, file_5_2.len() as u64).unwrap();
        assert_eq!(out_5_2.format, ArrowFormatKind::IpcFile);
        assert_eq!(out_5_2.rows, None);
        assert_eq!(out_5_2.record_batches, Some(5));
        assert!(out_5_2.partial_cap_exceeded);
        assert!(out_5_2.shape.truncated);
        assert!(out_5_2.shape.scan_cap_hit);
        assert!(
            out_5_2
                .shape
                .diagnostics
                .iter()
                .any(|d| d.code == "shape_scan_cap_exceeded")
        );
        assert!(*seeks_5_2.borrow() <= ARROW_IPC_FILE_MAX_SEEKS);
        assert_no_payload_overlap(&spans_5_2.borrow(), &bodies_5_2);
    }

    /// Tests `[W2-B1]` embedded `Schema` read boundary: an overstated embedded `Schema` framing
    /// length extending into Block 0's body (or a mismatched empty-block embedded `Schema` length
    /// leaving an unindexed gap before `footer_offset`) fails closed BEFORE calling `read_exact`
    /// on the Schema metadata payload bytes, proving zero payload or body bytes are ever read.
    #[test]
    fn ipc_file_rejects_overstated_embedded_schema_length_before_reading_payload() {
        // (a) Non-empty blocks: mutate `REF_ARROW_IPC_FILE`'s embedded Schema length at `[12..16]`
        //     from `120` (schema_end = 136 == block0.offset) to `208` (schema_end = 224, extending
        //     all the way through Block 0's metadata `[136..208]` AND sentinel body `[208..224]`).
        let mut inflated_schema = REF_ARROW_IPC_FILE.to_vec();
        inflated_schema[12..16].copy_from_slice(&208u32.to_le_bytes());

        let (cur_a, spans_a, _) = TrackedCursor::new(inflated_schema.clone());
        assert!(
            profile_arrow_seeker(cur_a, inflated_schema.len() as u64).is_err(),
            "overstated embedded Schema length extending into Block 0 body must fail closed"
        );
        // Must have stopped after reading ONLY the 8-byte prefix `[8..16]` — zero bytes of
        // Schema metadata payload `[16..136]`, Block 0 `[136..208]`, or body `[208..224]` read!
        assert_no_payload_overlap(&spans_a.borrow(), &[(16, 224)]);

        // (b) Empty blocks (`ordered_blocks.is_empty()`): deflate embedded Schema length by 32
        //     bytes so `footer_offset - schema_end == 40` (not in `{0, 4, 8}`). Must fail closed
        //     BEFORE reading any Schema metadata payload bytes `[16..footer_offset]`.
        let fields = vec![TestArrowFieldSpec::simple("id", ARROW_TYPE_INT, false)];
        let (mut empty_file, _) = build_ipc_file(&fields, &[], &[]);
        let orig_len = u32::from_le_bytes([
            empty_file[12],
            empty_file[13],
            empty_file[14],
            empty_file[15],
        ]);
        let deflated_len = orig_len - 32;
        empty_file[12..16].copy_from_slice(&deflated_len.to_le_bytes());
        let footer_start = 8 + 8 + u64::from(orig_len) + 8;

        let (cur_b, spans_b, _) = TrackedCursor::new(empty_file.clone());
        assert!(
            profile_arrow_seeker(cur_b, empty_file.len() as u64).is_err(),
            "empty-block embedded Schema leaving > 8B gap before footer must fail before reading payload"
        );
        assert_no_payload_overlap(&spans_b.borrow(), &[(16, footer_start)]);
    }

    /// Tests [`ArrowProfileError`] variant classification and `diagnostic_code()` across Arrow IPC
    /// File footers, Feather v1 footers, `> 4 MiB` metadata caps, and malformed IPC Stream frames.
    #[test]
    fn typed_arrow_profile_error_maps_footer_cap_and_ipc_diagnostic_codes() {
        // 1. Corrupt IPC File trailer magic -> FooterMalformed ("arrow_footer_malformed").
        let mut bad_ipc_trailer = REF_ARROW_IPC_FILE.to_vec();
        let last = bad_ipc_trailer.len() - 1;
        bad_ipc_trailer[last] = b'9';
        let err = profile_arrow_seeker(
            std::io::Cursor::new(bad_ipc_trailer.clone()),
            bad_ipc_trailer.len() as u64,
        )
        .unwrap_err();
        assert!(matches!(err, ArrowProfileError::FooterMalformed(_)));
        assert_eq!(err.diagnostic_code(), "arrow_footer_malformed");

        // 2. Malformed IPC File FlatBuffers Footer -> FooterMalformed ("arrow_footer_malformed").
        let mut bad_ipc_footer = REF_ARROW_IPC_FILE.to_vec();
        bad_ipc_footer[244..248].copy_from_slice(&0u32.to_le_bytes());
        let err = profile_arrow_seeker(
            std::io::Cursor::new(bad_ipc_footer.clone()),
            bad_ipc_footer.len() as u64,
        )
        .unwrap_err();
        assert!(matches!(err, ArrowProfileError::FooterMalformed(_)));
        assert_eq!(err.diagnostic_code(), "arrow_footer_malformed");

        // 3. IPC File footer declared length > 4 MiB -> MetadataCapExceeded ("metadata_cap_exceeded").
        let mut huge_ipc_footer = REF_ARROW_IPC_FILE.to_vec();
        let ipc_len_pos = huge_ipc_footer.len() - 10;
        huge_ipc_footer[ipc_len_pos..ipc_len_pos + 4]
            .copy_from_slice(&((ARROW_MAX_MESSAGE_BYTES as u32) + 16).to_le_bytes());
        let err = profile_arrow_seeker(
            std::io::Cursor::new(huge_ipc_footer.clone()),
            huge_ipc_footer.len() as u64,
        )
        .unwrap_err();
        assert!(matches!(err, ArrowProfileError::MetadataCapExceeded(_)));
        assert_eq!(err.diagnostic_code(), "metadata_cap_exceeded");

        // 4. Corrupt Feather v1 trailer magic & malformed CTable -> FooterMalformed ("arrow_footer_malformed").
        let mut bad_feather_trailer = REF_FEATHER_V1_FILE.to_vec();
        let flast = bad_feather_trailer.len() - 1;
        bad_feather_trailer[flast] = b'9';
        let err = profile_arrow_seeker(
            std::io::Cursor::new(bad_feather_trailer.clone()),
            bad_feather_trailer.len() as u64,
        )
        .unwrap_err();
        assert!(matches!(err, ArrowProfileError::FooterMalformed(_)));
        assert_eq!(err.diagnostic_code(), "arrow_footer_malformed");

        let mut bad_feather_ctable = REF_FEATHER_V1_FILE.to_vec();
        bad_feather_ctable[28..36].copy_from_slice(&(-5i64).to_le_bytes());
        let err = profile_arrow_seeker(
            std::io::Cursor::new(bad_feather_ctable.clone()),
            bad_feather_ctable.len() as u64,
        )
        .unwrap_err();
        assert!(matches!(err, ArrowProfileError::FooterMalformed(_)));
        assert_eq!(err.diagnostic_code(), "arrow_footer_malformed");

        // 5. Feather v1 metadata declared length > 4 MiB -> MetadataCapExceeded ("metadata_cap_exceeded").
        let mut huge_feather_meta = REF_FEATHER_V1_FILE.to_vec();
        let f_len_pos = huge_feather_meta.len() - 8;
        huge_feather_meta[f_len_pos..f_len_pos + 4]
            .copy_from_slice(&((ARROW_MAX_MESSAGE_BYTES as u32) + 32).to_le_bytes());
        let err = profile_arrow_seeker(
            std::io::Cursor::new(huge_feather_meta.clone()),
            huge_feather_meta.len() as u64,
        )
        .unwrap_err();
        assert!(matches!(err, ArrowProfileError::MetadataCapExceeded(_)));
        assert_eq!(err.diagnostic_code(), "metadata_cap_exceeded");

        // 6. Corrupt IPC Stream RecordBatch -> IpcMalformed ("arrow_ipc_malformed").
        let fields = vec![TestArrowFieldSpec::simple("x", ARROW_TYPE_INT, false)];
        let smsg = build_schema_message(&fields, &[]);
        let bad_rb = build_record_batch_message(-1, 0);
        let mut bad_stream = Vec::new();
        bad_stream.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        bad_stream.extend_from_slice(&(smsg.len() as u32).to_le_bytes());
        bad_stream.extend_from_slice(&smsg);
        bad_stream.extend_from_slice(&IPC_CONTINUATION_TOKEN);
        bad_stream.extend_from_slice(&(bad_rb.len() as u32).to_le_bytes());
        bad_stream.extend_from_slice(&bad_rb);
        let err = profile_arrow_seeker(
            std::io::Cursor::new(bad_stream.clone()),
            bad_stream.len() as u64,
        )
        .unwrap_err();
        assert!(matches!(err, ArrowProfileError::IpcMalformed(_)));
        assert_eq!(err.diagnostic_code(), "arrow_ipc_malformed");
    }
}
