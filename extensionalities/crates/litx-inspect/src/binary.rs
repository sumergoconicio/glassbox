//! Module: glassbox-inspect bounded binary source reader.
//! File: binary.rs.
//! Responsibility: Provide bounded random-access range reads and separate bounded full-stream reads over pinned regular-file descriptors or seekable byte cursors.

use crate::hashing::{FileIdentity, PinnedFile};
use crate::xml;
use std::{
    fmt,
    fs::File,
    io::{Cursor, Read, Seek, SeekFrom},
    path::Path,
};

/// Maximum physical regular-file length admitted for bounded binary and full-file reads (256 MiB).
pub(crate) const MAX_PHYSICAL_BYTES: u64 = 256 << 20;
/// Maximum single range read permitted by [`Source::range`] (16 MiB).
pub(crate) const MAX_RANGE_BYTES: usize = 16 << 20;
/// Maximum cumulative bytes permitted across [`Source::range`] calls on one [`Source`] (64 MiB).
pub(crate) const MAX_CUMULATIVE_RANGE_BYTES: usize = 64 << 20;

/// Verifies that an in-memory byte slice length satisfies the exact physical and
/// single-range bounds enforced by [`Source::from_file`] followed by [`Source::range`].
///
/// Accepts `len` in bytes. Returns `Ok(())` when `len <= MAX_RANGE_BYTES` (16 MiB)
/// and `len as u64 <= MAX_PHYSICAL_BYTES` (256 MiB), or the exact same byte-cap error
/// strings emitted by [`Source::from_reader`] and [`Source::range`]. Performs no
/// allocation or I/O.
pub(crate) fn check_admitted_range_len(len: usize) -> xml::Result<()> {
    if len as u64 > MAX_PHYSICAL_BYTES {
        return Err("container physical byte cap exceeded".into());
    }
    if len > MAX_RANGE_BYTES {
        return Err("container truncated or per-range byte cap exceeded".into());
    }
    Ok(())
}

/// Failure modes for bounded full-file reads on an admitted descriptor.
#[derive(Debug)]
pub(crate) enum BoundedReadError {
    /// Physical length or read byte count exceeded the configured cap.
    PhysicalCapExceeded { limit: u64 },
    /// Descriptor metadata or byte count mutated before or during the read.
    IdentityChanged(&'static str),
    /// Underlying seek, read, or descriptor metadata I/O error.
    Io(std::io::Error),
}

impl fmt::Display for BoundedReadError {
    /// Formats a content-free description of a bounded full-file read failure.
    ///
    /// Accepts `&self` and a formatter. Returns `fmt::Result`. Never includes file contents.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PhysicalCapExceeded { limit } => {
                write!(f, "container physical byte cap ({limit} bytes) exceeded")
            }
            Self::IdentityChanged(reason) => write!(f, "{reason}"),
            Self::Io(err) => write!(f, "bounded descriptor read failed: {err}"),
        }
    }
}

impl std::error::Error for BoundedReadError {
    /// Returns the underlying I/O error source when present.
    ///
    /// Accepts `&self`. Returns `Some(&dyn Error)` for [`Self::Io`] and `None` otherwise.
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::PhysicalCapExceeded { .. } | Self::IdentityChanged(_) => None,
        }
    }
}

/// Bounded random-access and full-stream reader over an admitted seekable source
/// (defaulting to a pinned regular [`File`] descriptor, or [`Cursor<&[u8]>`] for byte inputs).
pub(crate) struct Source<R = File> {
    reader: R,
    pub len: u64,
    read: usize,
}

impl<R: Read + Seek> Source<R> {
    /// Wraps any seekable reader as a bounded binary source.
    ///
    /// Accepts an owned seekable `reader` and its verified byte length `len`. Rewinds the stream
    /// to offset `0` and enforces the 256 MiB physical byte cap. Returns [`Source<R>`] or an I/O /
    /// byte-cap error.
    pub fn from_reader(mut reader: R, len: u64) -> xml::Result<Self> {
        if len > MAX_PHYSICAL_BYTES {
            return Err("container physical byte cap exceeded".into());
        }
        reader.seek(SeekFrom::Start(0))?;
        Ok(Self {
            reader,
            len,
            read: 0,
        })
    }

    /// Reads one bounded byte range `[offset, offset + size)` from the underlying stream.
    ///
    /// Accepts starting byte `offset` and byte count `size`. Enforces the 16 MiB per-range cap
    /// and 64 MiB cumulative range-read cap independently of full-stream reads. Returns the exact
    /// bytes read, or an out-of-bounds, cap-exceeded, or I/O error.
    pub fn range(&mut self, offset: u64, size: usize) -> xml::Result<Vec<u8>> {
        if size > MAX_RANGE_BYTES
            || offset
                .checked_add(size as u64)
                .is_none_or(|end| end > self.len)
        {
            return Err("container truncated or per-range byte cap exceeded".into());
        }
        self.read = self
            .read
            .checked_add(size)
            .ok_or("container read overflow")?;
        if self.read > MAX_CUMULATIVE_RANGE_BYTES {
            return Err("container cumulative read byte cap exceeded".into());
        }
        self.reader.seek(SeekFrom::Start(offset))?;
        let mut bytes = vec![0; size];
        self.reader.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    /// Reads the entire seekable stream up to `max_bytes` (clamped to [`MAX_PHYSICAL_BYTES`])
    /// without consuming [`Self::range`]'s 16 MiB/64 MiB range budget.
    ///
    /// Accepts `max_bytes`. Rewinds to offset `0`, reads up to `cap + 1` bytes, and verifies the
    /// delivered byte count matches `self.len`. Returns the exact bytes or [`BoundedReadError`]
    /// on physical cap overflow, length mismatch, or I/O failure.
    #[allow(dead_code)]
    pub fn read_all_bounded_reader(&mut self, max_bytes: u64) -> Result<Vec<u8>, BoundedReadError> {
        let cap = max_bytes.min(MAX_PHYSICAL_BYTES);
        if self.len > cap {
            return Err(BoundedReadError::PhysicalCapExceeded { limit: cap });
        }
        self.reader
            .seek(SeekFrom::Start(0))
            .map_err(BoundedReadError::Io)?;
        let initial_capacity = usize::try_from(self.len).unwrap_or(0).min(MAX_RANGE_BYTES);
        let mut bytes = Vec::with_capacity(initial_capacity);
        (&mut self.reader)
            .take(cap.saturating_add(1))
            .read_to_end(&mut bytes)
            .map_err(BoundedReadError::Io)?;
        if bytes.len() as u64 > cap {
            return Err(BoundedReadError::PhysicalCapExceeded { limit: cap });
        }
        if bytes.len() as u64 != self.len {
            return Err(BoundedReadError::IdentityChanged(
                "source stream byte count changed during bounded read",
            ));
        }
        Ok(bytes)
    }
}

impl<'a> Source<Cursor<&'a [u8]>> {
    /// Wraps a borrowed byte slice as a bounded binary source over [`Cursor<&[u8]>`].
    ///
    /// Accepts a borrowed byte slice `bytes`. Enforces [`MAX_PHYSICAL_BYTES`] identically to
    /// [`Source::from_file`]. Returns `Source<Cursor<&[u8]>>` or a byte-cap error.
    #[allow(dead_code)]
    pub fn from_bytes(bytes: &'a [u8]) -> xml::Result<Self> {
        Self::from_reader(Cursor::new(bytes), bytes.len() as u64)
    }
}

impl Source<File> {
    /// Wraps an already-opened regular [`File`] handle as a bounded reader.
    ///
    /// Accepts an owned regular file descriptor and its verified byte length `len`.
    /// Rewinds the descriptor to offset `0` and enforces the 256 MiB physical byte cap
    /// without reopening any pathname. Returns `Source` or an I/O / byte-cap error.
    pub fn from_file(file: File, len: u64) -> xml::Result<Self> {
        Self::from_reader(file, len)
    }

    /// Clones and wraps an already-admitted [`PinnedFile`] as a bounded reader without reopening
    /// its pathname.
    ///
    /// Accepts a shared [`PinnedFile`] reference. Returns a rewound [`Source`] capped at
    /// [`MAX_PHYSICAL_BYTES`], or an I/O / byte-cap error.
    #[allow(dead_code)]
    pub fn from_pinned(pinned: &PinnedFile) -> xml::Result<Self> {
        let file = pinned.try_clone_rewound()?;
        Self::from_file(file, pinned.len())
    }

    /// Opens one validated regular file through the shared no-follow guard.
    ///
    /// Accepts a source path. Rejects every symbolic-link component and non-regular input,
    /// opens the final component without following links or blocking on FIFOs/devices, re-checks
    /// descriptor metadata against regular files, and enforces the 256 MiB physical byte cap.
    /// Returns [`Source`] or an admission/I/O/cap error.
    pub fn open(path: &Path) -> xml::Result<Self> {
        let (absolute, _) = crate::hashing::validate_regular_file(path)?;
        let file = crate::hashing::open_no_follow(&absolute)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err("input is not a regular file".into());
        }
        Self::from_file(file, metadata.len())
    }

    /// Reads the entire pinned descriptor up to `max_bytes` (clamped to 256 MiB) without tripping
    /// [`Self::range`]'s 16 MiB per-range or 64 MiB cumulative limits.
    ///
    /// Accepts `max_bytes`. Captures pre-read descriptor [`FileIdentity`], verifies descriptor
    /// stability before and after reading (never reopening any pathname), and returns the exact
    /// file bytes or a [`BoundedReadError`] on physical cap overflow, in-place mutation, or I/O error.
    #[allow(dead_code)]
    pub fn read_all_bounded(&mut self, max_bytes: u64) -> Result<Vec<u8>, BoundedReadError> {
        let cap = max_bytes.min(MAX_PHYSICAL_BYTES);
        if self.len > cap {
            return Err(BoundedReadError::PhysicalCapExceeded { limit: cap });
        }
        let pre_identity = FileIdentity::from_file(&self.reader).map_err(BoundedReadError::Io)?;
        if pre_identity.length() > cap {
            return Err(BoundedReadError::PhysicalCapExceeded { limit: cap });
        }
        if pre_identity.length() != self.len {
            return Err(BoundedReadError::IdentityChanged(
                "source descriptor length changed before bounded read",
            ));
        }
        self.read_all_bounded_verified(&pre_identity, cap)
    }

    /// Reads the entire pinned descriptor up to `max_bytes` (clamped to 256 MiB) and verifies
    /// descriptor identity against an admission-captured [`FileIdentity`] before and after reading.
    ///
    /// Accepts the admission [`FileIdentity`] `expected` and maximum physical limit `max_bytes`.
    /// Never reopens any pathname and never consumes [`Self::range`]'s 16 MiB/64 MiB budget.
    /// Returns the exact bytes or [`BoundedReadError`] on physical cap overflow, in-place
    /// truncation/growth/mutation, or I/O error.
    pub fn read_all_bounded_verified(
        &mut self,
        expected: &FileIdentity,
        max_bytes: u64,
    ) -> Result<Vec<u8>, BoundedReadError> {
        let cap = max_bytes.min(MAX_PHYSICAL_BYTES);
        if self.len > cap || expected.length() > cap {
            return Err(BoundedReadError::PhysicalCapExceeded { limit: cap });
        }
        if self.len != expected.length() {
            return Err(BoundedReadError::IdentityChanged(
                "source descriptor length disagrees with admitted identity",
            ));
        }
        if !expected
            .matches_file(&self.reader)
            .map_err(BoundedReadError::Io)?
        {
            return Err(BoundedReadError::IdentityChanged(
                "source descriptor identity changed before bounded read",
            ));
        }
        self.reader
            .seek(SeekFrom::Start(0))
            .map_err(BoundedReadError::Io)?;
        let initial_capacity = usize::try_from(self.len).unwrap_or(0).min(MAX_RANGE_BYTES);
        let mut bytes = Vec::with_capacity(initial_capacity);
        (&mut self.reader)
            .take(cap.saturating_add(1))
            .read_to_end(&mut bytes)
            .map_err(BoundedReadError::Io)?;
        if bytes.len() as u64 > cap {
            return Err(BoundedReadError::PhysicalCapExceeded { limit: cap });
        }
        if bytes.len() as u64 != expected.length() {
            return Err(BoundedReadError::IdentityChanged(
                "source descriptor byte count changed during bounded read",
            ));
        }
        if !expected
            .matches_file(&self.reader)
            .map_err(BoundedReadError::Io)?
        {
            return Err(BoundedReadError::IdentityChanged(
                "source descriptor identity changed during bounded read",
            ));
        }
        Ok(bytes)
    }
}

/// Returns a checked subslice `bytes[offset..offset + len]` without panicking on overflow or EOF.
///
/// Accepts a byte slice, `offset`, and `len`. Returns the borrowed subslice or a truncation/overflow error.
pub(crate) fn slice(bytes: &[u8], offset: usize, len: usize) -> xml::Result<&[u8]> {
    bytes
        .get(offset..offset.checked_add(len).ok_or("binary offset overflow")?)
        .ok_or_else(|| "truncated binary field".into())
}

/// Decodes a big-endian `u16` at byte offset `i` inside `b`.
///
/// Accepts a byte slice `b` and starting offset `i`. Returns the decoded `u16` or a bounds error.
pub(crate) fn be16(b: &[u8], i: usize) -> xml::Result<u16> {
    Ok(u16::from_be_bytes(slice(b, i, 2)?.try_into()?))
}

/// Decodes a big-endian `u32` at byte offset `i` inside `b`.
///
/// Accepts a byte slice `b` and starting offset `i`. Returns the decoded `u32` or a bounds error.
pub(crate) fn be32(b: &[u8], i: usize) -> xml::Result<u32> {
    Ok(u32::from_be_bytes(slice(b, i, 4)?.try_into()?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;

    /// Creates a unique scratch directory under `extensionalities/target/tests`.
    ///
    /// Accepts a test label. Returns the created directory path; panics on filesystem failure.
    fn scratch_dir(label: &str) -> PathBuf {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tests")
            .join(format!(
                "binary-{label}-{}",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Verifies `Source::read_all_bounded` reads regular files larger than 16 MiB cleanly while
    /// `Source::range` continues to reject per-range reads larger than 16 MiB.
    ///
    /// Accepts no parameters. Cleans up the 16 MiB+ scratch file before returning.
    #[test]
    fn read_all_bounded_exceeds_range_cap_while_range_cap_stays_enforced() {
        let dir = scratch_dir("over-16mib");
        let path = dir.join("over-16mib.bin");
        let size = (16 << 20) + 1024;
        let mut payload = vec![0x5Au8; size];
        payload[..8].copy_from_slice(b"HEADMARK");
        payload[size - 8..].copy_from_slice(b"TAILMARK");
        std::fs::write(&path, &payload).unwrap();

        let pinned = PinnedFile::open(&path).unwrap();
        let mut source = Source::from_pinned(&pinned).unwrap();

        let range_err = source.range(0, (16 << 20) + 1).unwrap_err();
        assert!(
            range_err.to_string().contains("per-range byte cap"),
            "Source::range must keep enforcing 16 MiB per-range cap: {range_err}"
        );

        let full = source.read_all_bounded(MAX_PHYSICAL_BYTES).unwrap();
        assert_eq!(full.len(), size);
        assert_eq!(&full[..8], b"HEADMARK");
        assert_eq!(&full[size - 8..], b"TAILMARK");

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    /// Verifies `Source::read_all_bounded_verified` detects in-place mutation of the pinned inode.
    ///
    /// Accepts no parameters. Panics if in-place append goes undetected.
    #[test]
    fn read_all_bounded_verified_detects_in_place_mutation() {
        let dir = scratch_dir("in-place-mutation");
        let path = dir.join("mutable.bin");
        std::fs::write(&path, b"original-bytes").unwrap();

        let pinned = PinnedFile::open(&path).unwrap();
        let expected = pinned.identity().clone();
        let mut source = Source::from_pinned(&pinned).unwrap();

        // Mutate the exact same inode in place without unlinking or replacing the path.
        let mut writer = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        writer.write_all(b"-appended").unwrap();
        writer.sync_all().unwrap();
        drop(writer);

        let err = source
            .read_all_bounded_verified(&expected, MAX_PHYSICAL_BYTES)
            .unwrap_err();
        assert!(
            matches!(err, BoundedReadError::IdentityChanged(_)),
            "expected IdentityChanged on in-place mutation, got: {err}"
        );

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }
}
