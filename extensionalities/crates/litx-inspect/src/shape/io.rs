//! Module: glassbox-inspect bounded streaming and seekable I/O seam for shape profiling.
//! File: shape/io.rs.
//! Responsibility: Open regular files read-only without physical size caps and enforce explicit byte and seek budgets for streaming and random-access profilers.

#![allow(dead_code)] // Consumed by Wave 2 format profilers (tasks 1.2.1-1.2.4).

use std::fmt;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

/// Default maximum bytes scanned sequentially by streaming format profilers (256 MiB).
pub(crate) const STREAM_SCAN_CAP_BYTES: u64 = 256 << 20;
/// Maximum UTF-8 bytes read for slice-parsed TOML inputs (16 MiB).
pub(crate) const TOML_SCAN_CAP_BYTES: u64 = 16 << 20;
/// Maximum Thrift footer byte length accepted for Parquet inspection (4 MiB).
pub(crate) const PARQUET_FOOTER_CAP_BYTES: usize = 4 << 20;
/// Maximum total bytes read during pure-Rust read-only SQLite catalog inspection (16 MiB).
pub(crate) const SQLITE_MAX_READ_BYTES: u64 = 16 << 20;
/// Maximum distinct B-tree / overflow pages visited during SQLite catalog inspection.
pub(crate) const SQLITE_MAX_PAGES: usize = 256;
/// Fixed internal buffer size for [`BoundedSeekCursor`] (32 KiB).
pub(crate) const CURSOR_BUF_SIZE: usize = 32 * 1024;

/// Marker error embedded inside [`std::io::Error`] when [`BoundedReader`] exceeds its byte cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScanCapExceededError {
    /// Configured byte ceiling that was exceeded.
    pub(crate) cap: u64,
}

impl fmt::Display for ScanCapExceededError {
    /// Formats the content-free scan-cap error message.
    ///
    /// Accepts `&self` and a formatter. Returns `fmt::Result`. Cannot fail on valid streams.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "shape scan byte cap ({} bytes) exceeded", self.cap)
    }
}

impl std::error::Error for ScanCapExceededError {}

/// Returns `true` when `error` originated from [`BoundedReader`] hitting its scan cap.
///
/// Accepts a reference to a [`std::io::Error`]. Returns `true` iff the inner
/// payload is [`ScanCapExceededError`]. Performs no I/O and cannot fail.
pub(crate) fn is_scan_cap_error(error: &io::Error) -> bool {
    error
        .get_ref()
        .is_some_and(|inner| inner.is::<ScanCapExceededError>())
}

/// Typed error surface for the `shape::io` regular-file, streaming, and seek seam.
#[derive(Debug, thiserror::Error)]
pub(crate) enum ShapeIoError {
    #[error("invalid or non-regular input file: {0}")]
    InvalidRegularFile(io::Error),
    #[error("failed to open input file: {0}")]
    OpenFailed(io::Error),
    #[error("failed to read file metadata: {0}")]
    MetadataFailed(io::Error),
    #[error("input is not a regular file")]
    NotRegularFile,
    #[error("seek read byte budget ({cap} bytes) exceeded")]
    SeekByteBudgetExceeded { cap: u64 },
    #[error("seek operation budget ({cap} seeks) exceeded")]
    SeekCountBudgetExceeded { cap: usize },
    #[error("requested range [{offset}..+{len}] exceeds file length {file_len}")]
    OutOfBounds {
        offset: u64,
        len: usize,
        file_len: u64,
    },
    #[error("submessage limit exceeded (requested {requested} bytes with {remaining} remaining)")]
    LimitExceeded { requested: u64, remaining: u64 },
    #[error("malformed base-128 varint")]
    MalformedVarint,
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
}

/// Opens a regular file read-only without following symlinks and without any physical file-size cap.
///
/// Accepts a caller-supplied path. Validates every path component against
/// symbolic links via [`crate::hashing::validate_regular_file`], opens via
/// [`crate::hashing::open_no_follow`], and re-verifies `metadata.is_file()` on
/// the opened descriptor. Returns `(file, file_len)` or a [`ShapeIoError`].
/// Callers remain responsible for bounding bytes read via [`BoundedReader`] or
/// [`SeekBudget`].
pub(crate) fn open_regular_readonly(path: &Path) -> Result<(File, u64), ShapeIoError> {
    let (absolute, _) =
        crate::hashing::validate_regular_file(path).map_err(ShapeIoError::InvalidRegularFile)?;
    let file = crate::hashing::open_no_follow(&absolute).map_err(ShapeIoError::OpenFailed)?;
    let metadata = file.metadata().map_err(ShapeIoError::MetadataFailed)?;
    if !metadata.is_file() {
        return Err(ShapeIoError::NotRegularFile);
    }
    Ok((file, metadata.len()))
}

/// Sequential [`Read`] adapter enforcing a hard byte scan cap with exact EOF detection.
///
/// Streams whose length equals `cap` finish cleanly with `cap_hit() == false`.
/// Any stream containing at least `cap + 1` bytes sets `cap_hit() == true` and
/// returns an [`io::Error`] wrapping [`ScanCapExceededError`] so callers can
/// stop cleanly and emit a `partial` prefix profile.
#[derive(Debug)]
pub(crate) struct BoundedReader<R> {
    inner: R,
    cap: u64,
    bytes_read: u64,
    cap_hit: bool,
}

impl<R> BoundedReader<R> {
    /// Wraps `inner` with an explicit sequential byte cap.
    ///
    /// Accepts any reader `R` and `cap` in bytes. Returns a fresh
    /// [`BoundedReader`] initialized at zero bytes read. Cannot fail.
    pub(crate) fn new(inner: R, cap: u64) -> Self {
        Self {
            inner,
            cap,
            bytes_read: 0,
            cap_hit: false,
        }
    }

    /// Wraps `inner` with the default 256 MiB streaming scan cap ([`STREAM_SCAN_CAP_BYTES`]).
    ///
    /// Accepts any reader `R`. Returns a [`BoundedReader`]. Cannot fail.
    pub(crate) fn with_default_cap(inner: R) -> Self {
        Self::new(inner, STREAM_SCAN_CAP_BYTES)
    }

    /// Returns the configured byte cap.
    pub(crate) fn cap(&self) -> u64 {
        self.cap
    }

    /// Returns the total number of bytes successfully delivered so far.
    pub(crate) fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    /// Returns `true` once reading attempted to cross `cap`.
    pub(crate) fn cap_hit(&self) -> bool {
        self.cap_hit
    }

    /// Consumes the adapter and returns the underlying reader.
    pub(crate) fn into_inner(self) -> R {
        self.inner
    }
}

impl<R: Read> Read for BoundedReader<R> {
    /// Reads up to the remaining byte budget, returning an explicit cap error if more bytes exist beyond `cap`.
    ///
    /// Accepts `&mut self` and destination buffer `buf`. Returns bytes read,
    /// `Ok(0)` at true EOF (including exact-length `== cap` streams), or an
    /// `io::Error` wrapping [`ScanCapExceededError`] when the stream exceeds `cap`.
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.cap_hit {
            return Err(io::Error::other(ScanCapExceededError { cap: self.cap }));
        }
        let remaining = self.cap.saturating_sub(self.bytes_read);
        if remaining == 0 {
            let mut probe = [0u8; 1];
            match self.inner.read(&mut probe) {
                Ok(0) => return Ok(0),
                Ok(_) => {
                    self.cap_hit = true;
                    return Err(io::Error::other(ScanCapExceededError { cap: self.cap }));
                }
                Err(err) => return Err(err),
            }
        }
        if buf.is_empty() {
            return Ok(0);
        }
        let allowed = (remaining.min(buf.len() as u64)) as usize;
        let read_now = self.inner.read(&mut buf[..allowed])?;
        self.bytes_read = self.bytes_read.saturating_add(read_now as u64);
        Ok(read_now)
    }
}

/// Random-access [`Read`] + [`Seek`] adapter enforcing strict byte and seek budgets.
#[derive(Debug)]
pub(crate) struct SeekBudget<R> {
    inner: R,
    file_len: u64,
    max_bytes_read: u64,
    max_seeks: usize,
    bytes_read: u64,
    seeks: usize,
}

impl<R> SeekBudget<R> {
    /// Creates a bounded seekable reader over `inner` with explicit file length, byte cap, and seek cap.
    ///
    /// Accepts `inner`, known `file_len`, `max_bytes_read`, and `max_seeks`.
    /// Returns a fresh [`SeekBudget`] starting at zero bytes read and zero seeks.
    /// Cannot fail.
    pub(crate) fn new(inner: R, file_len: u64, max_bytes_read: u64, max_seeks: usize) -> Self {
        Self {
            inner,
            file_len,
            max_bytes_read,
            max_seeks,
            bytes_read: 0,
            seeks: 0,
        }
    }

    /// Returns the declared byte length of the underlying file.
    pub(crate) fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Returns the cumulative bytes read across all completed seeks.
    pub(crate) fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    /// Returns the number of seek operations performed so far.
    pub(crate) fn seeks(&self) -> usize {
        self.seeks
    }

    /// Returns the configured total byte read cap.
    pub(crate) fn max_bytes_read(&self) -> u64 {
        self.max_bytes_read
    }

    /// Returns the configured seek count cap.
    pub(crate) fn max_seeks(&self) -> usize {
        self.max_seeks
    }
}

impl<R: Read + Seek> SeekBudget<R> {
    /// Seeks to `offset` and reads exactly `buf.len()` bytes into `buf` within configured budgets.
    ///
    /// Accepts `&mut self`, byte `offset`, and destination slice `buf`. Checks
    /// file bounds (overflow-free), `max_seeks`, and `max_bytes_read` before
    /// seeking or reading. Returns `Ok(())` or a [`ShapeIoError`].
    pub(crate) fn read_into_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), ShapeIoError> {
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
        if self.seeks >= self.max_seeks {
            return Err(ShapeIoError::SeekCountBudgetExceeded {
                cap: self.max_seeks,
            });
        }
        let next_bytes = self.bytes_read.checked_add(len as u64).ok_or(
            ShapeIoError::SeekByteBudgetExceeded {
                cap: self.max_bytes_read,
            },
        )?;
        if next_bytes > self.max_bytes_read {
            return Err(ShapeIoError::SeekByteBudgetExceeded {
                cap: self.max_bytes_read,
            });
        }
        self.seeks += 1;
        self.inner.seek(SeekFrom::Start(offset))?;
        if len > 0 {
            self.inner.read_exact(buf)?;
            self.bytes_read = next_bytes;
        }
        Ok(())
    }

    /// Seeks to `offset` and returns an allocated buffer of exactly `len` bytes within configured budgets.
    ///
    /// Accepts `&mut self`, byte `offset`, and byte length `len`. Validates file
    /// bounds, `max_seeks`, and `max_bytes_read` before allocating `vec![0u8; len]`.
    /// Returns the read bytes or a [`ShapeIoError`].
    pub(crate) fn read_exact_at(
        &mut self,
        offset: u64,
        len: usize,
    ) -> Result<Vec<u8>, ShapeIoError> {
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
        if self.seeks >= self.max_seeks {
            return Err(ShapeIoError::SeekCountBudgetExceeded {
                cap: self.max_seeks,
            });
        }
        let next_bytes = self.bytes_read.checked_add(len as u64).ok_or(
            ShapeIoError::SeekByteBudgetExceeded {
                cap: self.max_bytes_read,
            },
        )?;
        if next_bytes > self.max_bytes_read {
            return Err(ShapeIoError::SeekByteBudgetExceeded {
                cap: self.max_bytes_read,
            });
        }
        let mut buf = vec![0u8; len];
        self.seeks += 1;
        self.inner.seek(SeekFrom::Start(offset))?;
        if len > 0 {
            self.inner.read_exact(&mut buf)?;
            self.bytes_read = next_bytes;
        }
        Ok(buf)
    }
}

/// Seekable cursor enforcing separate metadata-byte and explicit-seek caps with exact-read default.
///
/// By default ([`Self::new`]), reads fetch ONLY the exact requested bytes from
/// `inner` (zero read-ahead), guaranteeing that reading metadata immediately
/// preceding an embedded ONNX `raw_data` or GGUF weight payload never touches a
/// single payload byte. Callers that already proved a metadata-only upper bound
/// (`safe_end_offset`) may opt into bounded [`CURSOR_BUF_SIZE`] buffering via
/// [`Self::new_buffered_within`], which never prefetches at or past
/// `safe_end_offset`. Sequential metadata spans with known length can be discarded
/// with zero heap allocations, zero OS seeks, and zero read-ahead via
/// [`Self::discard_metadata_exact`].
#[derive(Debug)]
pub(crate) struct BoundedSeekCursor<R> {
    inner: R,
    file_len: u64,
    max_read_bytes: u64,
    max_seeks: usize,
    metadata_bytes_read: u64,
    physical_bytes_read: u64,
    explicit_seeks: usize,
    buf: Box<[u8]>,
    buf_pos: usize,
    buf_len: usize,
    /// Upper byte offset below which read-ahead buffering is permitted (`0` disables prefetch).
    safe_buffer_end: u64,
    pos: u64,
    limits: Vec<u64>,
}

impl<R> BoundedSeekCursor<R> {
    /// Creates an exact-read bounded seek cursor positioned at offset `0` (zero read-ahead).
    ///
    /// Accepts `inner`, declared `file_len`, `max_read_bytes` cap for metadata reads,
    /// and `max_seeks` cap for explicit seek jumps. Returns a fresh exact-read cursor
    /// with a root limit equal to `file_len`, zero prefetch buffer allocation, and
    /// zero bytes examined or seeks issued. Performs no I/O and cannot fail.
    pub(crate) fn new(inner: R, file_len: u64, max_read_bytes: u64, max_seeks: usize) -> Self {
        Self {
            inner,
            file_len,
            max_read_bytes,
            max_seeks,
            metadata_bytes_read: 0,
            physical_bytes_read: 0,
            explicit_seeks: 0,
            buf: Box::default(),
            buf_pos: 0,
            buf_len: 0,
            safe_buffer_end: 0,
            pos: 0,
            limits: vec![file_len],
        }
    }

    /// Creates a bounded seek cursor permitted to prefetch up to [`CURSOR_BUF_SIZE`] strictly
    /// within `[0 .. safe_end_offset]`, never reading ahead at or past `safe_end_offset`.
    ///
    /// Accepts `inner`, declared `file_len`, `max_read_bytes`, `max_seeks`, and a
    /// caller-verified metadata-only boundary `safe_end_offset` (clamped to `file_len`).
    /// Returns a fresh cursor positioned at offset `0`. Performs no I/O and cannot fail.
    pub(crate) fn new_buffered_within(
        inner: R,
        file_len: u64,
        max_read_bytes: u64,
        max_seeks: usize,
        safe_end_offset: u64,
    ) -> Self {
        let clamped_end = safe_end_offset.min(file_len);
        let buf = if clamped_end > 0 {
            vec![0u8; CURSOR_BUF_SIZE].into_boxed_slice()
        } else {
            Box::default()
        };
        Self {
            inner,
            file_len,
            max_read_bytes,
            max_seeks,
            metadata_bytes_read: 0,
            physical_bytes_read: 0,
            explicit_seeks: 0,
            buf,
            buf_pos: 0,
            buf_len: 0,
            safe_buffer_end: clamped_end,
            pos: 0,
            limits: vec![file_len],
        }
    }

    /// Returns the cumulative metadata bytes examined through reads and buffered metadata skips.
    ///
    /// Accepts `&self`. Returns `metadata_bytes_read` (excluding payload skips).
    /// Performs no I/O and cannot fail.
    pub(crate) fn bytes_examined(&self) -> u64 {
        self.metadata_bytes_read
    }

    /// Returns the cumulative physical bytes fetched from the underlying reader across all buffered
    /// refills and direct reads (always `<= max_read_bytes`).
    ///
    /// Accepts `&self`. Returns `physical_bytes_read`. Performs no I/O and cannot fail.
    pub(crate) fn physical_bytes_fetched(&self) -> u64 {
        self.physical_bytes_read
    }

    /// Returns the total number of explicit OS seek operations issued so far.
    ///
    /// Accepts `&self`. Returns `explicit_seeks`. Performs no I/O and cannot fail.
    pub(crate) fn seeks_issued(&self) -> usize {
        self.explicit_seeks
    }

    /// Returns the current logical byte offset from the start of the stream.
    ///
    /// Accepts `&self`. Returns `pos`. Performs no I/O and cannot fail.
    pub(crate) fn position(&self) -> u64 {
        self.pos
    }

    /// Returns the declared total byte length of the underlying stream.
    ///
    /// Accepts `&self`. Returns `file_len`. Performs no I/O and cannot fail.
    pub(crate) fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Returns the active end-offset boundary from the top of the limit stack.
    ///
    /// Accepts `&self`. Returns the active byte end offset (at most `file_len`).
    /// Performs no I/O and cannot fail.
    pub(crate) fn active_limit(&self) -> u64 {
        self.limits.last().copied().unwrap_or(self.file_len)
    }

    /// Returns the number of bytes remaining between the current position and the active limit.
    ///
    /// Accepts `&self`. Returns `active_limit.saturating_sub(position)`.
    /// Performs no I/O and cannot fail.
    pub(crate) fn remaining_in_limit(&self) -> u64 {
        self.active_limit().saturating_sub(self.pos)
    }

    /// Pushes a nested submessage boundary of `len` bytes starting at the current position.
    ///
    /// Accepts `&mut self` and relative byte length `len`. Validates that
    /// `pos + len` does not overflow, exceed `file_len`, or cross the currently
    /// active limit. Returns a stack depth token to pass back to [`Self::pop_limit`],
    /// or [`ShapeIoError::OutOfBounds`] / [`ShapeIoError::LimitExceeded`] on violation.
    pub(crate) fn push_limit(&mut self, len: u64) -> Result<usize, ShapeIoError> {
        let target = self.validate_advance(len)?;
        let prev = self.limits.len();
        self.limits.push(target);
        Ok(prev)
    }

    /// Restores the limit stack to the previous depth token returned by [`Self::push_limit`].
    ///
    /// Accepts `&mut self` and the prior depth token `prev`. Never removes the root
    /// `file_len` sentinel. Performs no I/O and cannot fail.
    pub(crate) fn pop_limit(&mut self, prev: usize) {
        self.limits.truncate(prev.max(1));
    }

    /// Returns the remaining byte budget before [`ShapeIoError::SeekByteBudgetExceeded`]
    /// (accounting for both logical metadata reads and physical buffer fetches).
    ///
    /// Accepts `&self`. Returns `max_read_bytes.saturating_sub(max(metadata_bytes_read, physical_bytes_read))`.
    /// Performs no I/O and cannot fail.
    pub(crate) fn remaining_read_budget(&self) -> u64 {
        self.max_read_bytes
            .saturating_sub(self.metadata_bytes_read.max(self.physical_bytes_read))
    }

    /// Returns the end-offset boundary `levels_up` frames above the active submessage limit.
    ///
    /// Accepts `&self` and `levels_up` (`0` = active limit, `1` = parent limit, `2` = grandparent
    /// limit, etc.). Clamps to `file_len` if `levels_up` reaches or exceeds the root frame.
    /// Performs no I/O and cannot fail.
    pub(crate) fn ancestor_limit(&self, levels_up: usize) -> u64 {
        if levels_up >= self.limits.len() {
            self.file_len
        } else {
            self.limits[self.limits.len() - 1 - levels_up]
        }
    }

    /// Extends the caller-verified metadata-only prefetch boundary up to `min(end, active_limit)`.
    ///
    /// Accepts `&mut self` and an exclusive byte offset `end`. Lazily allocates the internal
    /// [`CURSOR_BUF_SIZE`] buffer on first activation so exact-read cursors can opt into
    /// provable non-payload lookahead windows without ever reading at or past
    /// `min(end, active_limit)`. Performs no I/O and cannot fail.
    pub(crate) fn extend_safe_buffer_end(&mut self, end: u64) {
        let limit = self.active_limit();
        self.extend_safe_buffer_end_within(end, limit);
    }

    /// Extends the caller-verified metadata-only prefetch boundary up to `min(end, bound, file_len)`,
    /// allowing the final read of a child submessage to coalesce proven non-payload prefix bytes
    /// of an enclosing ancestor message without relaxing [`Self::active_limit`] enforcement.
    ///
    /// Accepts `&mut self`, an exclusive byte offset `end`, and an explicit ancestor `bound`.
    /// Logical reads and skips still strictly enforce `active_limit` via [`Self::validate_advance`];
    /// only buffer refill may read up to `min(end, bound, file_len, max_read_bytes)`. Performs no
    /// I/O and cannot fail.
    pub(crate) fn extend_safe_buffer_end_within(&mut self, end: u64, bound: u64) {
        let clamped = end.min(bound).min(self.file_len);
        if clamped > self.safe_buffer_end {
            self.safe_buffer_end = clamped;
            if self.buf.is_empty() && clamped > self.pos {
                self.buf = vec![0u8; CURSOR_BUF_SIZE].into_boxed_slice();
            }
        }
    }

    /// Consumes the cursor and returns the underlying reader.
    ///
    /// Accepts `self`. Returns the wrapped `R`. Performs no I/O and cannot fail.
    pub(crate) fn into_inner(self) -> R {
        self.inner
    }

    /// Validates that advancing by `len` bytes stays within `file_len` and the active submessage limit.
    ///
    /// Accepts `&self` and byte advance `len`. Returns `Ok(pos + len)` or
    /// [`ShapeIoError::OutOfBounds`] / [`ShapeIoError::LimitExceeded`]. Performs no I/O.
    fn validate_advance(&self, len: u64) -> Result<u64, ShapeIoError> {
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
        if target > self.active_limit() {
            return Err(ShapeIoError::LimitExceeded {
                requested: len,
                remaining: self.remaining_in_limit(),
            });
        }
        Ok(target)
    }
}

impl<R: Read + Seek> BoundedSeekCursor<R> {
    /// Refills the empty internal buffer strictly within `min(file_len, safe_buffer_end)` and
    /// the remaining physical byte budget (`max_read_bytes - physical_bytes_read`).
    ///
    /// Accepts `&mut self` (requiring `buf_pos == buf_len` and `pos < safe_buffer_end`).
    /// Reads up to `min(buf.len(), min(file_len, safe_buffer_end) - pos, max_read_bytes - physical_bytes_read)`
    /// bytes and debits `physical_bytes_read` immediately on every successful read.
    /// Returns `Ok(())` when at least one byte is read, [`ShapeIoError::SeekByteBudgetExceeded`]
    /// when `physical_bytes_read >= max_read_bytes`, or [`ShapeIoError::Io`] on EOF/error.
    fn refill_buf(&mut self) -> Result<(), ShapeIoError> {
        let phys_rem = self.max_read_bytes.saturating_sub(self.physical_bytes_read);
        if phys_rem == 0 {
            return Err(ShapeIoError::SeekByteBudgetExceeded {
                cap: self.max_read_bytes,
            });
        }
        let bound = self.file_len.min(self.safe_buffer_end);
        let limit_rem = bound.saturating_sub(self.pos);
        let max_fetch = limit_rem.min(phys_rem);
        let to_read = self
            .buf
            .len()
            .min(usize::try_from(max_fetch).unwrap_or(self.buf.len()));
        if to_read == 0 {
            return Err(ShapeIoError::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected end of stream within safe buffer window",
            )));
        }
        let n = self.inner.read(&mut self.buf[..to_read])?;
        if n == 0 {
            return Err(ShapeIoError::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected end of stream",
            )));
        }
        self.physical_bytes_read = self.physical_bytes_read.saturating_add(n as u64);
        self.buf_pos = 0;
        self.buf_len = n;
        Ok(())
    }

    /// Reads exactly `buf.len()` metadata bytes, charging `metadata_bytes_read` and
    /// `physical_bytes_read` against `max_read_bytes`.
    ///
    /// Accepts `&mut self` and destination slice `buf`. Validates file bounds, active
    /// submessage limit, and both logical and physical byte caps before mutating stream position.
    /// When operating in exact-read mode (`safe_buffer_end == 0` or `pos >= safe_buffer_end`),
    /// fetches ONLY the exact requested bytes from `inner` with zero read-ahead.
    /// Returns `Ok(())` or a [`ShapeIoError`] on limit violation, byte-cap exhaustion,
    /// EOF, or I/O error.
    pub(crate) fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), ShapeIoError> {
        let len = buf.len() as u64;
        self.validate_advance(len)?;
        let next_bytes = self.metadata_bytes_read.checked_add(len).ok_or(
            ShapeIoError::SeekByteBudgetExceeded {
                cap: self.max_read_bytes,
            },
        )?;
        if next_bytes > self.max_read_bytes {
            return Err(ShapeIoError::SeekByteBudgetExceeded {
                cap: self.max_read_bytes,
            });
        }
        if buf.is_empty() {
            return Ok(());
        }
        let mut filled = 0usize;
        while filled < buf.len() {
            let avail = self.buf_len - self.buf_pos;
            if avail > 0 {
                let take = avail.min(buf.len() - filled);
                buf[filled..filled + take]
                    .copy_from_slice(&self.buf[self.buf_pos..self.buf_pos + take]);
                self.buf_pos += take;
                self.pos += take as u64;
                self.metadata_bytes_read += take as u64;
                filled += take;
            } else {
                let want = (buf.len() - filled) as u64;
                let phys_rem = self.max_read_bytes.saturating_sub(self.physical_bytes_read);
                if want > phys_rem {
                    return Err(ShapeIoError::SeekByteBudgetExceeded {
                        cap: self.max_read_bytes,
                    });
                }
                let can_buffer = !self.buf.is_empty()
                    && self.pos < self.file_len.min(self.safe_buffer_end)
                    && buf.len() - filled < self.buf.len();
                if can_buffer {
                    self.refill_buf()?;
                } else {
                    let n = self.inner.read(&mut buf[filled..])?;
                    if n == 0 {
                        return Err(ShapeIoError::Io(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "unexpected end of stream",
                        )));
                    }
                    self.physical_bytes_read = self.physical_bytes_read.saturating_add(n as u64);
                    self.pos += n as u64;
                    self.metadata_bytes_read += n as u64;
                    filled += n;
                }
            }
        }
        Ok(())
    }

    /// Reads one unsigned 8-bit metadata integer at the current cursor position.
    ///
    /// Accepts `&mut self`. Returns the next byte or a [`ShapeIoError`] on bounds,
    /// limit, byte-cap, or I/O failure.
    pub(crate) fn read_u8(&mut self) -> Result<u8, ShapeIoError> {
        if self.buf_pos < self.buf_len
            && self.pos < self.active_limit()
            && self.metadata_bytes_read < self.max_read_bytes
        {
            let byte = self.buf[self.buf_pos];
            self.buf_pos += 1;
            self.pos += 1;
            self.metadata_bytes_read += 1;
            return Ok(byte);
        }
        let mut byte = [0u8; 1];
        self.read_exact(&mut byte)?;
        Ok(byte[0])
    }

    /// Reads one little-endian `u32` metadata integer at the current cursor position.
    ///
    /// Accepts `&mut self`. Returns the decoded `u32` or a [`ShapeIoError`] on bounds,
    /// limit, byte-cap, or I/O failure.
    pub(crate) fn read_u32_le(&mut self) -> Result<u32, ShapeIoError> {
        let mut bytes = [0u8; 4];
        self.read_exact(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    /// Reads one little-endian `u64` metadata integer at the current cursor position.
    ///
    /// Accepts `&mut self`. Returns the decoded `u64` or a [`ShapeIoError`] on bounds,
    /// limit, byte-cap, or I/O failure.
    pub(crate) fn read_u64_le(&mut self) -> Result<u64, ShapeIoError> {
        let mut bytes = [0u8; 8];
        self.read_exact(&mut bytes)?;
        Ok(u64::from_le_bytes(bytes))
    }

    /// Reads one base-128 Protobuf/LEB128 unsigned 64-bit varint (at most 10 bytes).
    ///
    /// Accepts `&mut self`. Returns the decoded `u64`, or [`ShapeIoError::MalformedVarint`]
    /// if the varint exceeds 10 bytes or overflows 64 bits, or another [`ShapeIoError`]
    /// on bounds, limit, byte-cap, or EOF failure.
    pub(crate) fn read_varint_u64(&mut self) -> Result<u64, ShapeIoError> {
        let mut result: u64 = 0;
        let mut shift: u32 = 0;
        for index in 0..10 {
            let byte = self.read_u8()?;
            if index == 9 && byte > 1 {
                return Err(ShapeIoError::MalformedVarint);
            }
            result |= u64::from(byte & 0x7F) << shift;
            if (byte & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        Err(ShapeIoError::MalformedVarint)
    }

    /// Skips `len` payload bytes without charging `metadata_bytes_read`.
    ///
    /// Accepts `&mut self` and byte length `len`. Validates `pos + len <= file_len`
    /// and containment within the active submessage limit. If `len` fits inside
    /// resident buffer bytes, advances the buffer cursor with `0` OS seeks; otherwise
    /// issues `SeekFrom::Start(pos + len)` charging `1` explicit seek (bounded by
    /// `max_seeks`) and `0` metadata bytes. Returns `Ok(())` or a [`ShapeIoError`].
    pub(crate) fn skip_payload(&mut self, len: u64) -> Result<(), ShapeIoError> {
        let target = self.validate_advance(len)?;
        if len == 0 {
            return Ok(());
        }
        let avail = (self.buf_len - self.buf_pos) as u64;
        if len <= avail {
            self.buf_pos += len as usize;
            self.pos = target;
            return Ok(());
        }
        if self.explicit_seeks >= self.max_seeks {
            return Err(ShapeIoError::SeekCountBudgetExceeded {
                cap: self.max_seeks,
            });
        }
        self.inner.seek(SeekFrom::Start(target))?;
        self.explicit_seeks += 1;
        self.buf_pos = 0;
        self.buf_len = 0;
        self.pos = target;
        Ok(())
    }

    /// Discards exactly `len` metadata bytes sequentially into a 4 KiB stack scratch buffer
    /// with zero heap allocation, zero OS seeks, and zero read-ahead past `pos + len`.
    ///
    /// Accepts `&mut self` and byte length `len`. Validates file bounds, active
    /// submessage limit, and `max_read_bytes` cap before reading. Charges `len` against
    /// `metadata_bytes_read` and `0` against `explicit_seeks`. Returns `Ok(())` or a
    /// [`ShapeIoError`] on bounds, limit, byte-cap, EOF, or I/O failure.
    pub(crate) fn discard_metadata_exact(&mut self, len: u64) -> Result<(), ShapeIoError> {
        self.validate_advance(len)?;
        let next_bytes = self.metadata_bytes_read.checked_add(len).ok_or(
            ShapeIoError::SeekByteBudgetExceeded {
                cap: self.max_read_bytes,
            },
        )?;
        if next_bytes > self.max_read_bytes {
            return Err(ShapeIoError::SeekByteBudgetExceeded {
                cap: self.max_read_bytes,
            });
        }
        if len == 0 {
            return Ok(());
        }
        let mut remaining = len;
        let mut scratch = [0u8; 4096];
        while remaining > 0 {
            let avail = (self.buf_len - self.buf_pos) as u64;
            if avail > 0 {
                let take = avail.min(remaining);
                self.buf_pos += take as usize;
                self.pos += take;
                self.metadata_bytes_read += take;
                remaining -= take;
            } else {
                let phys_rem = self.max_read_bytes.saturating_sub(self.physical_bytes_read);
                if remaining > phys_rem {
                    return Err(ShapeIoError::SeekByteBudgetExceeded {
                        cap: self.max_read_bytes,
                    });
                }
                let can_buffer = !self.buf.is_empty()
                    && self.pos < self.file_len.min(self.safe_buffer_end)
                    && remaining < self.buf.len() as u64;
                if can_buffer {
                    self.refill_buf()?;
                } else {
                    let chunk = usize::try_from(remaining)
                        .unwrap_or(scratch.len())
                        .min(scratch.len());
                    let n = self.inner.read(&mut scratch[..chunk])?;
                    if n == 0 {
                        return Err(ShapeIoError::Io(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "unexpected end of stream while discarding metadata",
                        )));
                    }
                    self.physical_bytes_read = self.physical_bytes_read.saturating_add(n as u64);
                    self.pos += n as u64;
                    self.metadata_bytes_read += n as u64;
                    remaining -= n as u64;
                }
            }
        }
        Ok(())
    }

    /// Skips `len` metadata bytes, charging `metadata_bytes_read` on resident buffer skips or seeking when larger.
    ///
    /// Accepts `&mut self` and byte length `len`. Validates `pos + len <= file_len`
    /// and containment within the active submessage limit. If `len` fits inside
    /// resident buffer bytes, charges `len` against `max_read_bytes` and advances
    /// with `0` OS seeks; otherwise issues `SeekFrom::Start(pos + len)` charging `1`
    /// explicit seek (bounded by `max_seeks`) and `0` metadata bytes. Returns `Ok(())`
    /// or a [`ShapeIoError`].
    pub(crate) fn skip_metadata(&mut self, len: u64) -> Result<(), ShapeIoError> {
        let target = self.validate_advance(len)?;
        if len == 0 {
            return Ok(());
        }
        let avail = (self.buf_len - self.buf_pos) as u64;
        if len <= avail {
            let next_bytes = self.metadata_bytes_read.checked_add(len).ok_or(
                ShapeIoError::SeekByteBudgetExceeded {
                    cap: self.max_read_bytes,
                },
            )?;
            if next_bytes > self.max_read_bytes {
                return Err(ShapeIoError::SeekByteBudgetExceeded {
                    cap: self.max_read_bytes,
                });
            }
            self.metadata_bytes_read = next_bytes;
            self.buf_pos += len as usize;
            self.pos = target;
            return Ok(());
        }
        if self.explicit_seeks >= self.max_seeks {
            return Err(ShapeIoError::SeekCountBudgetExceeded {
                cap: self.max_seeks,
            });
        }
        self.inner.seek(SeekFrom::Start(target))?;
        self.explicit_seeks += 1;
        self.buf_pos = 0;
        self.buf_len = 0;
        self.pos = target;
        Ok(())
    }
}

#[cfg(test)]
/// Resolves the host temporary directory without symlinked ancestor components.
///
/// Accepts no arguments. Returns the canonical temporary directory path (for
/// example `/private/var/folders/...` on macOS where `/var` is a symlink),
/// falling back to `std::env::temp_dir()` if canonicalization fails.
pub(crate) fn canonical_temp_dir() -> std::path::PathBuf {
    let dir = std::env::temp_dir();
    std::fs::canonicalize(&dir).unwrap_or(dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// Verifies `BoundedReader` allows streams equal to `cap` and rejects streams exceeding `cap`.
    #[test]
    fn bounded_reader_enforces_exact_scan_cap() {
        let exact = vec![b'a'; 16];
        let mut reader = BoundedReader::new(Cursor::new(exact), 16);
        let mut out = Vec::new();
        reader.read_to_end(&mut out).unwrap();
        assert_eq!(out.len(), 16);
        assert_eq!(reader.bytes_read(), 16);
        assert!(!reader.cap_hit());

        let oversized = vec![b'b'; 17];
        let mut capped = BoundedReader::new(Cursor::new(oversized), 16);
        let mut partial = Vec::new();
        let err = capped.read_to_end(&mut partial).unwrap_err();
        assert!(is_scan_cap_error(&err));
        assert!(capped.cap_hit());
        assert_eq!(capped.bytes_read(), 16);
        assert_eq!(partial.len(), 16);

        // Subsequent reads continue returning the cap error cleanly.
        let mut again = [0u8; 4];
        let err2 = capped.read(&mut again).unwrap_err();
        assert!(is_scan_cap_error(&err2));
    }

    /// Verifies `SeekBudget` enforces byte caps, seek-count caps, and out-of-bounds checks.
    #[test]
    fn seek_budget_enforces_byte_seek_and_bounds_caps() {
        let data: Vec<u8> = (0u8..=63).collect();
        let mut budget = SeekBudget::new(Cursor::new(data.clone()), data.len() as u64, 12, 2);

        let first = budget.read_exact_at(4, 6).unwrap();
        assert_eq!(first, &data[4..10]);
        assert_eq!(budget.bytes_read(), 6);
        assert_eq!(budget.seeks(), 1);

        // Exceeding byte budget is rejected before mutating counters.
        let byte_err = budget.read_exact_at(10, 8).unwrap_err();
        assert!(matches!(
            byte_err,
            ShapeIoError::SeekByteBudgetExceeded { cap: 12 }
        ));
        assert_eq!(budget.bytes_read(), 6);
        assert_eq!(budget.seeks(), 1);

        // Out-of-bounds and offset-overflow requests fail cleanly before seeking.
        let oob_err = budget.read_exact_at(60, 8).unwrap_err();
        assert!(matches!(oob_err, ShapeIoError::OutOfBounds { .. }));
        let overflow_err = budget.read_exact_at(u64::MAX, 4).unwrap_err();
        assert!(matches!(overflow_err, ShapeIoError::OutOfBounds { .. }));

        // Second valid read consumes the remaining seek slot.
        let second = budget.read_exact_at(20, 6).unwrap();
        assert_eq!(second, &data[20..26]);
        assert_eq!(budget.bytes_read(), 12);
        assert_eq!(budget.seeks(), 2);

        // Third seek is rejected by max_seeks.
        let seek_err = budget.read_exact_at(0, 0).unwrap_err();
        assert!(matches!(
            seek_err,
            ShapeIoError::SeekCountBudgetExceeded { cap: 2 }
        ));
    }

    /// Verifies `open_regular_readonly` opens regular files and rejects directories and symlinks.
    #[test]
    fn open_regular_readonly_accepts_regular_file_and_rejects_non_regular() {
        let dir =
            canonical_temp_dir().join(format!("glassbox_shape_io_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let file_path = dir.join("sample.dat");
        std::fs::write(&file_path, b"hello-shape-io").unwrap();

        let (mut file, len) = open_regular_readonly(&file_path).unwrap();
        assert_eq!(len, 14);
        let mut buf = String::new();
        file.read_to_string(&mut buf).unwrap();
        assert_eq!(buf, "hello-shape-io");

        // Directory is rejected.
        assert!(open_regular_readonly(&dir).is_err());

        // Symlink is rejected on Unix hosts.
        #[cfg(unix)]
        {
            let link_path = dir.join("sample_link.dat");
            let _ = std::fs::remove_file(&link_path);
            std::os::unix::fs::symlink(&file_path, &link_path).unwrap();
            assert!(open_regular_readonly(&link_path).is_err());
            let _ = std::fs::remove_file(&link_path);
        }

        let _ = std::fs::remove_file(&file_path);
        let _ = std::fs::remove_dir(&dir);
    }

    /// Range-tracking `Read + Seek` reader for verifying zero-payload-read invariants on `BoundedSeekCursor`.
    struct RangeTrackingReader {
        inner: Cursor<Vec<u8>>,
        read_ranges: Vec<(u64, u64)>,
    }

    impl RangeTrackingReader {
        /// Creates a tracking reader over `bytes` with an empty read log.
        fn new(bytes: Vec<u8>) -> Self {
            Self {
                inner: Cursor::new(bytes),
                read_ranges: Vec::new(),
            }
        }

        /// Returns `true` if any recorded read overlapped `[start .. end)`.
        fn overlapped(&self, start: u64, end: u64) -> bool {
            self.read_ranges
                .iter()
                .any(|&(r_start, r_end)| r_start < end && start < r_end)
        }
    }

    impl Read for RangeTrackingReader {
        /// Reads into `buf` and records the exact `[start, end)` range touched.
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let start = self.inner.position();
            let n = self.inner.read(buf)?;
            if n > 0 {
                self.read_ranges.push((start, start + n as u64));
            }
            Ok(n)
        }
    }

    impl Seek for RangeTrackingReader {
        /// Seeks the wrapped cursor without recording any byte read.
        fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
            self.inner.seek(pos)
        }
    }

    /// Verifies exact-read `BoundedSeekCursor` skips payloads with zero bytes touched in
    /// `[payload_start .. payload_end]`, tracks metadata/seek caps independently, supports
    /// `discard_metadata_exact` with zero seeks and zero read-ahead, and respects `push_limit`/`pop_limit`.
    #[test]
    fn bounded_seek_cursor_tracks_metadata_seeks_limits_and_varints() {
        // Construct a 128 KiB synthetic stream with metadata immediately preceding a payload region.
        let mut data = vec![0u8; 128 * 1024];
        data[0..4].copy_from_slice(&0x1234_5678_u32.to_le_bytes());
        data[4..12].copy_from_slice(&0x0102_0304_0506_0708_u64.to_le_bytes());
        // Varint 300 = 0xAC 0x02 at offset 12..14.
        data[12] = 0xAC;
        data[13] = 0x02;
        // Payload region at [14 .. 14 + 65_536) — MUST NEVER BE READ!
        let payload_start = 14u64;
        let payload_len = 65_536u64;
        let payload_end = payload_start + payload_len;
        // Trailing metadata marker immediately after payload.
        data[payload_end as usize..payload_end as usize + 4].copy_from_slice(b"TAIL");

        let tracked = RangeTrackingReader::new(data.clone());
        let mut cursor = BoundedSeekCursor::new(tracked, data.len() as u64, 64, 2);
        assert_eq!(cursor.file_len(), data.len() as u64);
        assert_eq!(cursor.position(), 0);
        assert_eq!(cursor.bytes_examined(), 0);
        assert_eq!(cursor.seeks_issued(), 0);

        // Read u32 + u64 + varint (14 metadata bytes, 0 seeks, exact reads up to byte 14).
        assert_eq!(cursor.read_u32_le().unwrap(), 0x1234_5678);
        assert_eq!(cursor.read_u64_le().unwrap(), 0x0102_0304_0506_0708);
        assert_eq!(cursor.read_varint_u64().unwrap(), 300);
        assert_eq!(cursor.position(), payload_start);
        assert_eq!(cursor.bytes_examined(), 14);
        assert_eq!(cursor.seeks_issued(), 0);

        // Skip entire payload: 1 explicit seek, 0 metadata bytes charged, 0 payload bytes read!
        cursor.skip_payload(payload_len).unwrap();
        assert_eq!(cursor.position(), payload_end);
        assert_eq!(cursor.bytes_examined(), 14);
        assert_eq!(cursor.seeks_issued(), 1);

        // Read 4-byte marker inside a pushed 4-byte submessage limit.
        let prev = cursor.push_limit(4).unwrap();
        assert_eq!(cursor.remaining_in_limit(), 4);
        let mut marker = [0u8; 4];
        cursor.read_exact(&mut marker).unwrap();
        assert_eq!(&marker, b"TAIL");
        assert_eq!(cursor.remaining_in_limit(), 0);
        assert_eq!(cursor.bytes_examined(), 18);

        // Reading or skipping past the active submessage limit fails cleanly.
        assert!(matches!(
            cursor.read_u8().unwrap_err(),
            ShapeIoError::LimitExceeded {
                requested: 1,
                remaining: 0
            }
        ));
        assert!(matches!(
            cursor.skip_payload(1).unwrap_err(),
            ShapeIoError::LimitExceeded {
                requested: 1,
                remaining: 0
            }
        ));
        cursor.pop_limit(prev);
        assert!(cursor.remaining_in_limit() > 0);

        // `discard_metadata_exact` discards exact 10 metadata bytes with 0 seeks and 0 read-ahead.
        cursor.discard_metadata_exact(10).unwrap();
        assert_eq!(cursor.bytes_examined(), 28);
        assert_eq!(cursor.seeks_issued(), 1);

        // Out-of-bounds skip is rejected before seeking.
        assert!(matches!(
            cursor.skip_payload(data.len() as u64).unwrap_err(),
            ShapeIoError::OutOfBounds { .. }
        ));
        assert_eq!(cursor.seeks_issued(), 1);

        // Metadata byte cap rejection (remaining cap is 64 - 28 = 36 bytes).
        let mut too_big = [0u8; 40];
        assert!(matches!(
            cursor.read_exact(&mut too_big).unwrap_err(),
            ShapeIoError::SeekByteBudgetExceeded { cap: 64 }
        ));

        // Second explicit seek hits max_seeks == 2 without charging metadata bytes; third fails.
        cursor.skip_metadata(40_000).unwrap();
        assert_eq!(cursor.bytes_examined(), 28);
        assert_eq!(cursor.seeks_issued(), 2);
        assert!(matches!(
            cursor.skip_payload(1_000).unwrap_err(),
            ShapeIoError::SeekCountBudgetExceeded { cap: 2 }
        ));

        // Prove ZERO bytes were ever read from `[payload_start .. payload_end)`.
        let inner = cursor.into_inner();
        assert!(
            !inner.overlapped(payload_start, payload_end),
            "exact-read cursor touched payload range [{payload_start}..{payload_end}): {:?}",
            inner.read_ranges
        );
    }

    /// Verifies `new_buffered_within` prefetches inside `[0 .. safe_end_offset)` with zero seeks
    /// and never reads a single byte at or past `safe_end_offset` ([B4]).
    #[test]
    fn bounded_seek_cursor_buffered_within_never_crosses_safe_end_offset() {
        let data = vec![0xABu8; 64 * 1024];
        let safe_end = 100u64;
        let tracked = RangeTrackingReader::new(data.clone());
        let mut cursor =
            BoundedSeekCursor::new_buffered_within(tracked, data.len() as u64, 1024, 2, safe_end);

        let _ = cursor.read_u32_le().unwrap();
        cursor.skip_payload(20).unwrap(); // Resident inside safe_end -> 0 seeks!
        assert_eq!(cursor.seeks_issued(), 0);
        assert_eq!(cursor.bytes_examined(), 4);
        cursor.skip_metadata(10).unwrap(); // Resident inside safe_end -> 0 seeks, +10 bytes!
        assert_eq!(cursor.seeks_issued(), 0);
        assert_eq!(cursor.bytes_examined(), 14);

        // Even after reading inside safe_end, ZERO bytes at or past `safe_end` were fetched.
        let inner = cursor.into_inner();
        assert!(
            !inner.overlapped(safe_end, data.len() as u64),
            "buffered cursor read past safe_end_offset {safe_end}: {:?}",
            inner.read_ranges
        );
    }

    /// Verifies `BoundedSeekCursor::read_varint_u64` rejects overlong/overflowing varints.
    #[test]
    fn bounded_seek_cursor_rejects_malformed_varint() {
        let overlong = [0x80u8; 11];
        let mut cursor = BoundedSeekCursor::new(
            Cursor::new(overlong.as_slice()),
            overlong.len() as u64,
            64,
            4,
        );
        assert!(matches!(
            cursor.read_varint_u64().unwrap_err(),
            ShapeIoError::MalformedVarint
        ));
    }

    /// Verifies `extend_safe_buffer_end`, `extend_safe_buffer_end_within`, `ancestor_limit`,
    /// and buffered `discard_metadata_exact` respect submessage bounds, payload boundaries,
    /// and `max_read_bytes` without ever touching bytes past the proven safe window.
    #[test]
    fn bounded_seek_cursor_extend_safe_buffer_respects_bounds_and_budget() {
        let mut data = vec![0x11u8; 64];
        data[40..56].fill(0xEE); // Simulated payload window `[40..56)` that must never be read.
        let tracked = RangeTrackingReader::new(data.clone());
        let mut cursor = BoundedSeekCursor::new(tracked, data.len() as u64, 30, 4);

        let outer = cursor.push_limit(40).unwrap();
        let inner = cursor.push_limit(16).unwrap();
        assert_eq!(cursor.ancestor_limit(0), 16);
        assert_eq!(cursor.ancestor_limit(1), 40);
        assert_eq!(cursor.ancestor_limit(2), 64);

        // Extending within active limit clamps to 16; reading 4 bytes + discarding 12 stays in 1 read.
        cursor.extend_safe_buffer_end(32);
        let _ = cursor.read_u32_le().unwrap();
        cursor.discard_metadata_exact(12).unwrap();
        assert_eq!(cursor.position(), 16);
        assert_eq!(cursor.bytes_examined(), 16);
        assert_eq!(cursor.seeks_issued(), 0);

        // Coalescing into parent limit up to 28 clamps strictly to `min(end, parent_limit, max_read_bytes)`.
        cursor.pop_limit(inner);
        let child2 = cursor.push_limit(8).unwrap(); // `[16..24)` inside outer `[0..40)`
        cursor.extend_safe_buffer_end_within(36, cursor.ancestor_limit(1));
        cursor.discard_metadata_exact(8).unwrap();
        // Logical limit still blocks reading past 24 even though buffer prefetched up to budget (30).
        assert!(matches!(
            cursor.read_u8().unwrap_err(),
            ShapeIoError::LimitExceeded {
                requested: 1,
                remaining: 0
            }
        ));
        cursor.pop_limit(child2);

        // Remaining budget is 30 - 24 = 6 bytes; buffer must never have fetched past byte 30 or into [40..56).
        let mut tail = [0u8; 6];
        cursor.read_exact(&mut tail).unwrap();
        assert_eq!(cursor.bytes_examined(), 30);
        assert!(matches!(
            cursor.read_u8().unwrap_err(),
            ShapeIoError::SeekByteBudgetExceeded { cap: 30 }
        ));
        cursor.pop_limit(outer);

        let inner_reader = cursor.into_inner();
        assert_eq!(
            inner_reader.read_ranges.len(),
            2,
            "expected only 2 buffered reads across [0..16) and [16..30), got {:?}",
            inner_reader.read_ranges
        );
        assert!(
            !inner_reader.overlapped(30, 64),
            "cursor prefetched past max_read_bytes/safe boundary: {:?}",
            inner_reader.read_ranges
        );
    }

    /// Verifies repeated 4 KiB refill-and-skip cycles cannot physically fetch more than
    /// `max_read_bytes` (`64 KiB`), debiting `physical_bytes_fetched()` on every underlying read
    /// and failing cleanly with [`ShapeIoError::SeekByteBudgetExceeded`].
    #[test]
    fn bounded_seek_cursor_physical_budget_blocks_repeated_refill_and_skip_cycles() {
        const CAP: u64 = 64 * 1024;
        const CHUNK: u64 = 4 * 1024;
        const CYCLES: usize = 20;

        let data = vec![0x5Au8; (CHUNK as usize) * CYCLES];
        let tracked = RangeTrackingReader::new(data.clone());
        let mut cursor = BoundedSeekCursor::new(tracked, data.len() as u64, CAP, 32);

        let mut hit_budget_err = false;
        let mut completed_cycles = 0usize;
        for cycle in 0..CYCLES {
            let next_end = ((cycle + 1) as u64) * CHUNK;
            cursor.extend_safe_buffer_end(next_end);
            match cursor.read_u8() {
                Ok(b) => {
                    assert_eq!(b, 0x5A);
                    cursor.skip_payload(CHUNK - 1).unwrap();
                    completed_cycles += 1;
                }
                Err(ShapeIoError::SeekByteBudgetExceeded { cap }) => {
                    assert_eq!(cap, CAP);
                    hit_budget_err = true;
                    break;
                }
                Err(other) => panic!("unexpected error on cycle {cycle}: {other:?}"),
            }
        }

        assert!(
            hit_budget_err,
            "expected SeekByteBudgetExceeded before completing all {CYCLES} 4 KiB refill-and-skip cycles"
        );
        assert_eq!(completed_cycles, 16);
        assert_eq!(cursor.bytes_examined(), 16);
        assert_eq!(cursor.physical_bytes_fetched(), CAP);
        assert!(cursor.physical_bytes_fetched() <= CAP);
        assert_eq!(cursor.seeks_issued(), 0);

        let inner = cursor.into_inner();
        let total_physical: u64 = inner.read_ranges.iter().map(|(s, e)| e - s).sum();
        assert_eq!(total_physical, CAP);
        assert!(!inner.overlapped(CAP, data.len() as u64));
    }
}
