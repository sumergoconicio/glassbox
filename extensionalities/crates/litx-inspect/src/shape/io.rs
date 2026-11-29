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
}
