//! Module: glassbox-inspect pinned and byte-backed Office admission and ADR-004 terminal outcomes.
//! File: office_admission.rs.
//! Responsibility: Enforce single-descriptor regular-file and validated byte-buffer admission, bounded ZIP auditing, bounded full-source reads, and typed ADR-004 terminal outcomes.

use crate::archive::{Archive, ArchiveError, ArchiveErrorClass};
use crate::binary::{BoundedReadError, Source};
use crate::hashing::{AdmitOpenError, PinnedFile, admit_regular_file};
use crate::reports::{
    Diagnostic, DiagnosticSeverity, DiagnosticStage, EncryptionStatus, OperationStatus,
};
use std::borrow::Cow;
use std::fmt;
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub use crate::archive::ZipAuditSummary;
pub use crate::hashing::FileIdentity;

/// Maximum admitted physical regular-file length for Office/container conversion (256 MiB).
pub const MAX_PHYSICAL_BYTES: u64 = 256 << 20;
/// Maximum cumulative declared uncompressed byte total across all ZIP entries (256 MiB).
pub const MAX_DECLARED_EXPANSION_BYTES: u64 = 256 << 20;
/// Maximum central-directory entry count permitted in one admitted ZIP package.
pub const MAX_ARCHIVE_ENTRIES: usize = 4_096;

/// Maximum sanitized diagnostic message length in Unicode scalar values.
const MAX_DIAGNOSTIC_CHARS: usize = 240;

/// Typed ADR-004 terminal outcomes separating admission rejection, confirmed encryption,
/// resource-cap stops, eligible modern fallback, and legacy reader failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TerminalOutcome {
    /// Admission failed before conversion (symlink, non-regular, identity drift, duplicate or
    /// unsafe ZIP entries, malformed container, or I/O error). Stops immediately before any parser runs.
    AdmissionRejected {
        /// Stable machine-readable diagnostic code.
        code: &'static str,
        /// Content-free structural explanation.
        message: String,
    },
    /// Structural evidence confirmed inaccessible encryption. Stops immediately while preserving
    /// `readiness.encrypted = locked` and format capability in `readiness.extractable`.
    ConfirmedEncrypted {
        /// Stable machine-readable diagnostic code.
        code: &'static str,
        /// Content-free structural explanation.
        message: String,
    },
    /// A physical, declared-expansion, entry-count, or extraction work cap stopped processing.
    /// Callers retain verified units, report partial coverage (exit 2), and never retry on a looser engine.
    ResourceCap {
        /// Stable machine-readable diagnostic code.
        code: &'static str,
        /// Content-free structural explanation.
        message: String,
    },
    /// Conversion or unit correspondence failed on an already-admitted modern package.
    /// Eligible for at most one bounded native recovery within the remaining budget.
    RecoverableModernFailure {
        /// Stable machine-readable diagnostic code.
        code: &'static str,
        /// Content-free structural explanation.
        message: String,
    },
    /// A legacy binary reader failed; preserves the legacy error or verified partial result.
    LegacyFailure {
        /// Stable machine-readable diagnostic code.
        code: &'static str,
        /// Content-free structural explanation.
        message: String,
    },
}

impl TerminalOutcome {
    /// Reports whether this outcome authorizes a single bounded native recovery on an admitted
    /// modern package under ADR-004.
    ///
    /// Accepts `&self`. Returns `true` ONLY for [`Self::RecoverableModernFailure`]; returns
    /// `false` for [`Self::AdmissionRejected`], [`Self::ConfirmedEncrypted`],
    /// [`Self::ResourceCap`], and [`Self::LegacyFailure`]. Performs no I/O and cannot fail.
    pub fn allows_modern_recovery(&self) -> bool {
        matches!(self, Self::RecoverableModernFailure { .. })
    }

    /// Reports whether this outcome stops conversion immediately before any parser or fallback runs.
    ///
    /// Accepts `&self`. Returns `true` for admission rejections, confirmed encryption, and
    /// resource caps. Performs no I/O and cannot fail.
    pub fn stops_before_parser(&self) -> bool {
        matches!(
            self,
            Self::AdmissionRejected { .. }
                | Self::ConfirmedEncrypted { .. }
                | Self::ResourceCap { .. }
        )
    }

    /// Reports whether this outcome is a terminal [`Self::ResourceCap`].
    ///
    /// Accepts `&self`. Returns `bool`. Performs no I/O and cannot fail.
    pub fn is_resource_cap(&self) -> bool {
        matches!(self, Self::ResourceCap { .. })
    }

    /// Reports whether this outcome is [`Self::ConfirmedEncrypted`].
    ///
    /// Accepts `&self`. Returns `bool`. Performs no I/O and cannot fail.
    pub fn is_confirmed_encrypted(&self) -> bool {
        matches!(self, Self::ConfirmedEncrypted { .. })
    }

    /// Returns the stable machine-readable diagnostic code for this outcome.
    ///
    /// Accepts `&self`. Returns `&'static str`. Performs no I/O and cannot fail.
    pub fn code(&self) -> &'static str {
        match self {
            Self::AdmissionRejected { code, .. }
            | Self::ConfirmedEncrypted { code, .. }
            | Self::ResourceCap { code, .. }
            | Self::RecoverableModernFailure { code, .. }
            | Self::LegacyFailure { code, .. } => code,
        }
    }

    /// Returns the content-free diagnostic message for this outcome.
    ///
    /// Accepts `&self`. Returns `&str`. Performs no I/O and cannot fail.
    pub fn message(&self) -> &str {
        match self {
            Self::AdmissionRejected { message, .. }
            | Self::ConfirmedEncrypted { message, .. }
            | Self::ResourceCap { message, .. }
            | Self::RecoverableModernFailure { message, .. }
            | Self::LegacyFailure { message, .. } => message,
        }
    }

    /// Maps this outcome to the public [`OperationStatus`] contract.
    ///
    /// Accepts `&self` and `has_verified_units` indicating whether verified units were retained.
    /// Resource caps always yield [`OperationStatus::Partial`] (exit 2); admission rejections and
    /// confirmed encryption always yield [`OperationStatus::Failed`]; recoverable modern and
    /// legacy failures yield `Partial` when verified units exist and `Failed` otherwise.
    pub fn operation_status(&self, has_verified_units: bool) -> OperationStatus {
        match self {
            Self::ResourceCap { .. } => OperationStatus::Partial,
            Self::AdmissionRejected { .. } | Self::ConfirmedEncrypted { .. } => {
                OperationStatus::Failed
            }
            Self::RecoverableModernFailure { .. } | Self::LegacyFailure { .. } => {
                if has_verified_units {
                    OperationStatus::Partial
                } else {
                    OperationStatus::Failed
                }
            }
        }
    }

    /// Converts this outcome into a sanitized, content-free [`Diagnostic`] entry.
    ///
    /// Accepts `&self` and an optional one-based `unit_index`. Returns [`Diagnostic`] with
    /// control characters stripped and length bounded so no body prose or cell data leaks.
    pub fn to_diagnostic(&self, unit_index: Option<u64>) -> Diagnostic {
        let (stage, severity) = match self {
            Self::AdmissionRejected { .. } => (DiagnosticStage::Input, DiagnosticSeverity::Error),
            Self::ConfirmedEncrypted { .. } => {
                (DiagnosticStage::Extraction, DiagnosticSeverity::Error)
            }
            Self::ResourceCap { .. } => (DiagnosticStage::Extraction, DiagnosticSeverity::Warning),
            Self::RecoverableModernFailure { .. } => {
                (DiagnosticStage::Extraction, DiagnosticSeverity::Warning)
            }
            Self::LegacyFailure { .. } => (DiagnosticStage::Extraction, DiagnosticSeverity::Error),
        };
        Diagnostic {
            stage,
            severity,
            code: self.code().to_owned(),
            message: sanitize_diagnostic_message(self.message()),
            unit_index,
        }
    }
}

impl fmt::Display for TerminalOutcome {
    /// Formats `[code] message` without exposing source body contents.
    ///
    /// Accepts `&self` and formatter. Returns `fmt::Result`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.code(), self.message())
    }
}

impl std::error::Error for TerminalOutcome {}

/// Sanitizes a structural diagnostic string by replacing control characters and collapsing
/// whitespace within a fixed character budget.
///
/// Accepts a raw diagnostic message slice. Returns a single-line bounded `String` containing
/// zero raw control sequences. Performs no I/O and cannot fail.
pub fn sanitize_diagnostic_message(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(MAX_DIAGNOSTIC_CHARS));
    let mut prev_space = false;
    let mut count = 0usize;
    for ch in raw.chars() {
        let mapped = if ch.is_control() || ch.is_whitespace() {
            ' '
        } else {
            ch
        };
        if mapped == ' ' {
            if prev_space || out.is_empty() {
                continue;
            }
            prev_space = true;
        } else {
            prev_space = false;
        }
        if count >= MAX_DIAGNOSTIC_CHARS {
            break;
        }
        out.push(mapped);
        count += 1;
    }
    while out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Evaluates metadata-stage encryption readiness before extraction begins.
///
/// Accepts [`EncryptionStatus`] from content-free metadata inspection. Returns
/// `Err(TerminalOutcome::ConfirmedEncrypted)` when encryption is confirmed inaccessible
/// (`readiness.encrypted = locked`), stopping conversion before any parser runs while keeping
/// format capability untouched. Returns `Ok(())` for `NotEncrypted`, `EncryptedAccessible`,
/// and `Unknown`. Performs no I/O.
pub fn check_encryption_readiness(status: EncryptionStatus) -> Result<(), TerminalOutcome> {
    if status == EncryptionStatus::EncryptedInaccessible {
        return Err(TerminalOutcome::ConfirmedEncrypted {
            code: "confirmed_encrypted_package",
            message: "confirmed encryption prevents offline content extraction".to_owned(),
        });
    }
    Ok(())
}

/// Maps a structured regular-file admission failure into a content-free [`TerminalOutcome`].
///
/// Accepts [`AdmitOpenError`]. Returns [`TerminalOutcome::AdmissionRejected`] with a stable code
/// and fixed structural message. Performs no I/O and cannot fail.
fn map_admit_error(error: AdmitOpenError) -> TerminalOutcome {
    match error {
        AdmitOpenError::Symlink(_) => TerminalOutcome::AdmissionRejected {
            code: "input_symlink_rejected",
            message: "symbolic-link path component rejected during admission".to_owned(),
        },
        AdmitOpenError::NotRegularFile => TerminalOutcome::AdmissionRejected {
            code: "input_not_regular_file",
            message: "input is not a regular file".to_owned(),
        },
        AdmitOpenError::Dataless(_) => TerminalOutcome::AdmissionRejected {
            code: "input_dataless_rejected",
            message: "cloud placeholder (dataless) rejected without hydrating".to_owned(),
        },
        AdmitOpenError::Path(_) => TerminalOutcome::AdmissionRejected {
            code: "input_path_failed",
            message: "source path validation failed".to_owned(),
        },
        AdmitOpenError::Io(_) => TerminalOutcome::AdmissionRejected {
            code: "input_open_failed",
            message: "source file could not be opened for admission".to_owned(),
        },
    }
}

/// Maps a ZIP central-directory [`ArchiveError`] into a content-free [`TerminalOutcome`].
///
/// Accepts [`ArchiveError`]. Returns [`TerminalOutcome::ResourceCap`] for physical,
/// declared-expansion, entry-count, directory, or entry-name limits, and
/// [`TerminalOutcome::AdmissionRejected`] for duplicate names, path traversal, non-regular
/// handles, malformed ZIP structure, or I/O errors. Never leaks ZIP entry payloads.
pub(crate) fn map_archive_error(error: ArchiveError) -> TerminalOutcome {
    let class = error.classify();
    match (class, &error) {
        (ArchiveErrorClass::ResourceCap(code), ArchiveError::Limit(static_msg)) => {
            TerminalOutcome::ResourceCap {
                code,
                message: (*static_msg).to_owned(),
            }
        }
        (ArchiveErrorClass::ResourceCap(code), _) => TerminalOutcome::ResourceCap {
            code,
            message: "ZIP resource cap exceeded during admission".to_owned(),
        },
        (ArchiveErrorClass::AdmissionRejected(code), ArchiveError::Limit(static_msg)) => {
            TerminalOutcome::AdmissionRejected {
                code,
                message: (*static_msg).to_owned(),
            }
        }
        (ArchiveErrorClass::AdmissionRejected(code), ArchiveError::Zip(_)) => {
            TerminalOutcome::AdmissionRejected {
                code,
                message: "ZIP container is malformed or unreadable".to_owned(),
            }
        }
        (ArchiveErrorClass::AdmissionRejected(code), ArchiveError::Io(_)) => {
            TerminalOutcome::AdmissionRejected {
                code,
                message: "ZIP descriptor I/O failed during admission".to_owned(),
            }
        }
    }
}

/// Maps a bounded full-file read error into a content-free [`TerminalOutcome`].
///
/// Accepts [`BoundedReadError`]. Returns [`TerminalOutcome::ResourceCap`] on physical byte-cap
/// overflow and [`TerminalOutcome::AdmissionRejected`] on descriptor mutation or I/O failure.
fn map_bounded_read_error(error: BoundedReadError) -> TerminalOutcome {
    match error {
        BoundedReadError::PhysicalCapExceeded { limit } => TerminalOutcome::ResourceCap {
            code: "physical_byte_cap_exceeded",
            message: format!("source physical length exceeds {limit}-byte cap"),
        },
        BoundedReadError::IdentityChanged(reason) => TerminalOutcome::AdmissionRejected {
            code: "source_changed_during_read",
            message: reason.to_owned(),
        },
        BoundedReadError::Io(_) => TerminalOutcome::AdmissionRejected {
            code: "source_read_failed",
            message: "pinned source descriptor read failed".to_owned(),
        },
    }
}

/// One admitted, descriptor-pinned Office/ODF/EPUB/OLE/RTF source bound to a single regular file.
///
/// Guarantees that metadata auditing, ZIP preflight, bounded full-file byte reads, and modern
/// recovery all operate on the exact admitted file descriptor without reopening the pathname.
#[derive(Debug)]
pub struct PinnedSource {
    pinned: PinnedFile,
    len: u64,
}

impl PinnedSource {
    /// Opens and admits one regular file via anchored no-follow opening, enforcing the 256 MiB
    /// physical byte cap before any parser runs.
    ///
    /// Accepts a source `path`. Returns [`PinnedSource`] on success,
    /// `Err(TerminalOutcome::ResourceCap)` when physical length exceeds [`MAX_PHYSICAL_BYTES`],
    /// or `Err(TerminalOutcome::AdmissionRejected)` on symlinks, non-regular files, dataless
    /// placeholders, or filesystem I/O failures.
    pub fn open(path: &Path) -> Result<Self, TerminalOutcome> {
        let pinned = admit_regular_file(path).map_err(map_admit_error)?;
        Self::from_pinned_file(pinned)
    }

    /// Wraps an already-admitted [`File`] descriptor, verifying its length cap and descriptor
    /// [`FileIdentity`] without reopening any pathname.
    ///
    /// Accepts the opened `file`, canonical `path`, admission `identity`, and verified byte
    /// length `len`. Returns [`PinnedSource`], `Err(TerminalOutcome::ResourceCap)` when `len` or
    /// `identity.length()` exceeds [`MAX_PHYSICAL_BYTES`], or
    /// `Err(TerminalOutcome::AdmissionRejected)` when `len` disagrees with `identity` or `fstat`
    /// reports a non-regular or mutated descriptor.
    pub fn from_admitted(
        file: File,
        path: PathBuf,
        identity: FileIdentity,
        len: u64,
    ) -> Result<Self, TerminalOutcome> {
        if len > MAX_PHYSICAL_BYTES || identity.length() > MAX_PHYSICAL_BYTES {
            return Err(TerminalOutcome::ResourceCap {
                code: "physical_byte_cap_exceeded",
                message: format!("source physical length exceeds {MAX_PHYSICAL_BYTES}-byte cap"),
            });
        }
        if len != identity.length() {
            return Err(TerminalOutcome::AdmissionRejected {
                code: "admitted_length_mismatch",
                message: "admitted byte length disagrees with descriptor identity".to_owned(),
            });
        }
        let pinned = PinnedFile::from_admitted(path, file, identity).map_err(|err| {
            let code = if err.kind() == std::io::ErrorKind::InvalidData {
                "source_identity_changed"
            } else {
                "input_not_regular_file"
            };
            TerminalOutcome::AdmissionRejected {
                code,
                message: sanitize_diagnostic_message(&err.to_string()),
            }
        })?;
        Ok(Self { pinned, len })
    }

    /// Wraps an already-opened [`PinnedFile`] for container/Office admission, enforcing the
    /// 256 MiB physical length cap and verifying descriptor stability via `fstat`.
    ///
    /// Accepts an owned [`PinnedFile`]. Returns [`PinnedSource`] or [`TerminalOutcome`].
    pub fn from_pinned_file(pinned: PinnedFile) -> Result<Self, TerminalOutcome> {
        let len = pinned.len();
        if len > MAX_PHYSICAL_BYTES {
            return Err(TerminalOutcome::ResourceCap {
                code: "physical_byte_cap_exceeded",
                message: format!("source physical length exceeds {MAX_PHYSICAL_BYTES}-byte cap"),
            });
        }
        match pinned.verify_descriptor_identity() {
            Ok(true) => Ok(Self { pinned, len }),
            Ok(false) => Err(TerminalOutcome::AdmissionRejected {
                code: "source_identity_changed",
                message: "pinned descriptor identity changed during admission".to_owned(),
            }),
            Err(_) => Err(TerminalOutcome::AdmissionRejected {
                code: "input_metadata_failed",
                message: "pinned descriptor metadata query failed".to_owned(),
            }),
        }
    }

    /// Consumes this [`PinnedSource`] and returns its underlying [`PinnedFile`].
    ///
    /// Accepts `self`. Returns [`PinnedFile`]. Performs no I/O and cannot fail.
    pub fn into_pinned_file(self) -> PinnedFile {
        self.pinned
    }

    /// Returns a shared reference to the underlying [`PinnedFile`].
    ///
    /// Accepts `&self`. Returns `&PinnedFile`. Performs no I/O and cannot fail.
    pub fn pinned_file(&self) -> &PinnedFile {
        &self.pinned
    }

    /// Returns the validated canonical path recorded at admission.
    ///
    /// Accepts `&self`. Returns `&Path`. Performs no I/O and cannot fail.
    pub fn path(&self) -> &Path {
        self.pinned.path()
    }

    /// Returns the verified regular-file byte length recorded at admission.
    ///
    /// Accepts `&self`. Returns `u64`. Performs no I/O and cannot fail.
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Reports whether the admitted file has zero bytes.
    ///
    /// Accepts `&self`. Returns `bool`. Performs no I/O and cannot fail.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the [`FileIdentity`] captured at admission.
    ///
    /// Accepts `&self`. Returns `&FileIdentity`. Performs no I/O and cannot fail.
    pub fn identity(&self) -> &FileIdentity {
        self.pinned.identity()
    }

    /// Returns a shared reference to the pinned regular [`File`] descriptor.
    ///
    /// Accepts `&self`. Returns `&File`. Performs no I/O and cannot fail.
    pub fn file(&self) -> &File {
        self.pinned.file()
    }

    /// Verifies via `fstat` that the pinned descriptor still matches its admission identity
    /// without reopening any pathname.
    ///
    /// Accepts `&self`. Returns `Ok(())` when unchanged, or
    /// `Err(TerminalOutcome::AdmissionRejected)` on mutation or metadata failure.
    pub fn verify_descriptor(&self) -> Result<(), TerminalOutcome> {
        match self.pinned.verify_descriptor_identity() {
            Ok(true) => Ok(()),
            Ok(false) => Err(TerminalOutcome::AdmissionRejected {
                code: "source_changed_during_read",
                message: "pinned descriptor identity changed during processing".to_owned(),
            }),
            Err(_) => Err(TerminalOutcome::AdmissionRejected {
                code: "input_metadata_failed",
                message: "pinned descriptor metadata query failed".to_owned(),
            }),
        }
    }

    /// Clones the pinned descriptor and rewinds it to byte offset `0` without reopening any path.
    ///
    /// Accepts `&self`. Returns an owned [`File`] positioned at byte `0`, or
    /// `Err(TerminalOutcome::AdmissionRejected)` on descriptor duplication or seek failure.
    pub fn try_clone(&self) -> Result<File, TerminalOutcome> {
        self.pinned
            .try_clone_rewound()
            .map_err(|_| TerminalOutcome::AdmissionRejected {
                code: "source_clone_failed",
                message: "failed to clone or rewind pinned descriptor".to_owned(),
            })
    }

    /// Audits a pinned ZIP container's central directory before any parser runs, without
    /// reopening any pathname.
    ///
    /// Accepts `&self`. Clones and rewinds the pinned descriptor, runs [`Archive::audit_file`]
    /// enforcing physical length `<= 256 MiB`, separate declared expansion `<= 256 MiB`,
    /// entry count `<= 4,096`, raw and normalized duplicate-name rejection, and fail-closed
    /// safe-path validation, and re-verifies descriptor identity post-audit. Returns
    /// [`ZipAuditSummary`] or a typed [`TerminalOutcome`].
    pub fn audit_zip(&self) -> Result<ZipAuditSummary, TerminalOutcome> {
        if self.len > MAX_PHYSICAL_BYTES {
            return Err(TerminalOutcome::ResourceCap {
                code: "zip_physical_cap_exceeded",
                message: format!("ZIP physical length exceeds {MAX_PHYSICAL_BYTES}-byte cap"),
            });
        }
        self.verify_descriptor()?;
        let cloned = self.try_clone()?;
        let (_archive, summary) =
            Archive::audit_file(cloned, self.len).map_err(map_archive_error)?;
        self.verify_descriptor()?;
        Ok(summary)
    }

    /// Reads the exact admitted bytes from the pinned descriptor up to [`MAX_PHYSICAL_BYTES`]
    /// (256 MiB), verifying descriptor identity before and after reading without reopening any path.
    ///
    /// Accepts `&self`. Uses [`Source::read_all_bounded_verified`], so files above 16 MiB read
    /// cleanly without tripping `Source::range`'s 16 MiB/64 MiB range caps. Returns the admitted
    /// byte buffer or a typed [`TerminalOutcome`].
    pub fn read_admitted_bytes(&self) -> Result<Vec<u8>, TerminalOutcome> {
        self.read_admitted_bytes_with_limit(MAX_PHYSICAL_BYTES)
    }

    /// Reads the exact admitted bytes from the pinned descriptor up to `max_bytes` (clamped to
    /// [`MAX_PHYSICAL_BYTES`]), verifying descriptor identity before and after reading without
    /// reopening any pathname.
    ///
    /// Accepts `&self` and caller physical limit `max_bytes`. Returns the admitted byte buffer,
    /// `Err(TerminalOutcome::ResourceCap)` when length exceeds `max_bytes.min(MAX_PHYSICAL_BYTES)`,
    /// or `Err(TerminalOutcome::AdmissionRejected)` on in-place mutation or I/O failure.
    pub fn read_admitted_bytes_with_limit(
        &self,
        max_bytes: u64,
    ) -> Result<Vec<u8>, TerminalOutcome> {
        let cap = max_bytes.min(MAX_PHYSICAL_BYTES);
        if self.len > cap {
            return Err(TerminalOutcome::ResourceCap {
                code: "physical_byte_cap_exceeded",
                message: format!("source physical length exceeds {cap}-byte cap"),
            });
        }
        self.verify_descriptor()?;
        let cloned = self.try_clone()?;
        let mut source =
            Source::from_file(cloned, self.len).map_err(|_| TerminalOutcome::ResourceCap {
                code: "physical_byte_cap_exceeded",
                message: format!("source physical length exceeds {MAX_PHYSICAL_BYTES}-byte cap"),
            })?;
        source
            .read_all_bounded_verified(self.identity(), cap)
            .map_err(map_bounded_read_error)
    }
}

/// Validates a caller-supplied logical filename for byte-backed admission.
///
/// Accepts `filename`. Delegates directly to [`crate::validate_logical_filename`] so every
/// byte entry point enforces identical host-independent basename rules (rejecting empty
/// strings, `> 1024` UTF-8 bytes, `.` / `..`, `/` or `\`, `:`, control characters, and
/// Unicode line separators). Returns the validated `&str` slice or
/// [`TerminalOutcome::AdmissionRejected`]. Performs no I/O.
pub fn validate_logical_filename(filename: &str) -> Result<&str, TerminalOutcome> {
    crate::validate_logical_filename(filename).map_err(|message| {
        TerminalOutcome::AdmissionRejected {
            code: "invalid_logical_filename",
            message,
        }
    })
}

/// Transport-neutral seekable reader backed either by a cloned rewound pinned [`File`]
/// descriptor or by a [`Cursor`] over a borrowed byte slice.
#[derive(Debug)]
pub enum AdmittedReader<'a> {
    /// Cloned rewound native regular-file descriptor (never reopened by pathname).
    File(File),
    /// Borrowed in-memory byte cursor.
    Bytes(Cursor<&'a [u8]>),
}

impl Read for AdmittedReader<'_> {
    /// Reads bytes from the underlying file descriptor or byte cursor into `buf`.
    ///
    /// Accepts `&mut self` and mutable destination slice `buf`. Returns the number of bytes read
    /// or an underlying [`std::io::Error`].
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::File(file) => file.read(buf),
            Self::Bytes(cursor) => cursor.read(buf),
        }
    }
}

impl Seek for AdmittedReader<'_> {
    /// Seeks to `pos` in the underlying file descriptor or byte cursor.
    ///
    /// Accepts `&mut self` and [`SeekFrom`] position. Returns the new byte offset from stream
    /// start or an underlying [`std::io::Error`].
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        match self {
            Self::File(file) => file.seek(pos),
            Self::Bytes(cursor) => cursor.seek(pos),
        }
    }
}

/// Transport-neutral admitted document source wrapping either a descriptor-pinned native file
/// ([`PinnedSource`]) or a validated borrowed byte slice (`&[u8]`) with a logical filename.
///
/// Both transports share identical physical caps, ZIP central-directory auditing, OLE/BIFF/XLSB
/// inspection, workbook preview bounds, and native recovery paths without reopening pathnames
/// on native hosts or touching the filesystem on byte inputs.
#[derive(Debug, Clone, Copy)]
pub enum AdmittedSource<'a> {
    /// Native filesystem source bound to a verified regular-file descriptor.
    Pinned(&'a PinnedSource),
    /// In-memory borrowed byte slice with a validated logical basename.
    Bytes {
        /// Validated logical basename (no path separators or control characters).
        filename: &'a str,
        /// Borrowed immutable source bytes verified within the physical byte ceiling.
        bytes: &'a [u8],
    },
}

impl<'a> From<&'a PinnedSource> for AdmittedSource<'a> {
    /// Wraps a borrowed [`PinnedSource`] as an [`AdmittedSource::Pinned`].
    ///
    /// Accepts `&'a PinnedSource`. Returns [`AdmittedSource<'a>`]. Performs no I/O and cannot fail.
    fn from(pinned: &'a PinnedSource) -> Self {
        Self::Pinned(pinned)
    }
}

impl<'a> AdmittedSource<'a> {
    /// Wraps a borrowed [`PinnedSource`] as a transport-neutral [`AdmittedSource`].
    ///
    /// Accepts `&'a PinnedSource`. Returns [`AdmittedSource::Pinned`]. Performs no I/O and cannot fail.
    pub fn from_pinned(pinned: &'a PinnedSource) -> Self {
        Self::Pinned(pinned)
    }

    /// Admits a borrowed byte slice with a logical filename under [`MAX_PHYSICAL_BYTES`] (256 MiB).
    ///
    /// Accepts `bytes` and logical `filename`. Validates `filename` via
    /// [`validate_logical_filename`] and enforces `bytes.len() <= MAX_PHYSICAL_BYTES`. Returns
    /// [`AdmittedSource::Bytes`], `Err(TerminalOutcome::AdmissionRejected)` on an invalid
    /// filename, or `Err(TerminalOutcome::ResourceCap)` when `bytes` exceeds 256 MiB.
    pub fn from_bytes(bytes: &'a [u8], filename: &'a str) -> Result<Self, TerminalOutcome> {
        Self::from_bytes_with_limit(bytes, filename, MAX_PHYSICAL_BYTES)
    }

    /// Admits a borrowed byte slice with a logical filename under an explicit byte ceiling
    /// clamped to [`MAX_PHYSICAL_BYTES`] (256 MiB).
    ///
    /// Accepts `bytes`, logical `filename`, and caller ceiling `max_bytes`. Validates `filename`
    /// and rejects lengths above `max_bytes.min(MAX_PHYSICAL_BYTES)` with
    /// [`TerminalOutcome::ResourceCap`]. Returns [`AdmittedSource::Bytes`] or [`TerminalOutcome`].
    pub fn from_bytes_with_limit(
        bytes: &'a [u8],
        filename: &'a str,
        max_bytes: u64,
    ) -> Result<Self, TerminalOutcome> {
        let filename = validate_logical_filename(filename)?;
        let cap = max_bytes.min(MAX_PHYSICAL_BYTES);
        if bytes.len() as u64 > cap {
            return Err(TerminalOutcome::ResourceCap {
                code: "physical_byte_cap_exceeded",
                message: format!("source physical length exceeds {cap}-byte cap"),
            });
        }
        Ok(Self::Bytes { filename, bytes })
    }

    /// Returns the verified physical byte length of this admitted source.
    ///
    /// Accepts `&self`. Returns `u64`. Performs no I/O and cannot fail.
    pub fn len(&self) -> u64 {
        match self {
            Self::Pinned(pinned) => pinned.len(),
            Self::Bytes { bytes, .. } => bytes.len() as u64,
        }
    }

    /// Reports whether this admitted source has zero bytes.
    ///
    /// Accepts `&self`. Returns `bool`. Performs no I/O and cannot fail.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the validated logical basename for byte inputs or the filename component for pinned files.
    ///
    /// Accepts `&self`. Returns `Option<&str>`. Performs no I/O and cannot fail.
    pub fn logical_filename(&self) -> Option<&'a str> {
        match self {
            Self::Pinned(pinned) => pinned.path().file_name().and_then(|name| name.to_str()),
            Self::Bytes { filename, .. } => Some(filename),
        }
    }

    /// Returns the underlying [`PinnedSource`] when backed by a native descriptor.
    ///
    /// Accepts `&self`. Returns `Some(&PinnedSource)` for native sources and `None` for bytes.
    pub fn pinned(&self) -> Option<&'a PinnedSource> {
        match self {
            Self::Pinned(pinned) => Some(pinned),
            Self::Bytes { .. } => None,
        }
    }

    /// Returns the borrowed byte slice when backed by in-memory bytes.
    ///
    /// Accepts `&self`. Returns `Some(&[u8])` for byte sources and `None` for native files.
    pub fn borrowed_bytes(&self) -> Option<&'a [u8]> {
        match self {
            Self::Pinned(_) => None,
            Self::Bytes { bytes, .. } => Some(bytes),
        }
    }

    /// Revalidates source stability (running `fstat` descriptor identity verification on native
    /// files; immutable byte slices always verify cleanly).
    ///
    /// Accepts `&self`. Returns `Ok(())` when unchanged or [`TerminalOutcome::AdmissionRejected`]
    /// on descriptor mutation or metadata failure.
    pub fn verify_source(&self) -> Result<(), TerminalOutcome> {
        match self {
            Self::Pinned(pinned) => pinned.verify_descriptor(),
            Self::Bytes { .. } => Ok(()),
        }
    }

    /// Opens a fresh rewound [`AdmittedReader`] without reopening any filesystem pathname.
    ///
    /// Accepts `&self`. For native files, revalidates the descriptor and returns a cloned rewound
    /// [`File`]; for byte inputs, returns a zero-copy [`Cursor<&[u8]>`]. Returns
    /// [`AdmittedReader`] or [`TerminalOutcome`].
    pub fn open_reader(&self) -> Result<AdmittedReader<'a>, TerminalOutcome> {
        match self {
            Self::Pinned(pinned) => {
                pinned.verify_descriptor()?;
                Ok(AdmittedReader::File(pinned.try_clone()?))
            }
            Self::Bytes { bytes, .. } => Ok(AdmittedReader::Bytes(Cursor::new(bytes))),
        }
    }

    /// Reports whether the source begins with the exact byte `prefix`.
    ///
    /// Accepts `&self` and `prefix`. For native files, reads from a cloned rewound descriptor
    /// without reopening any pathname; for bytes, checks slice prefix directly. Returns
    /// `Ok(bool)` or [`TerminalOutcome`] on descriptor failure.
    pub fn starts_with_prefix(&self, prefix: &[u8]) -> Result<bool, TerminalOutcome> {
        if self.len() < prefix.len() as u64 {
            return Ok(false);
        }
        match self {
            Self::Pinned(pinned) => {
                let mut file = pinned.try_clone()?;
                let mut head = vec![0u8; prefix.len()];
                let matched = file.seek(SeekFrom::Start(0)).is_ok()
                    && file.read_exact(&mut head).is_ok()
                    && head.as_slice() == prefix;
                let _ = file.seek(SeekFrom::Start(0));
                Ok(matched)
            }
            Self::Bytes { bytes, .. } => Ok(bytes.starts_with(prefix)),
        }
    }

    /// Audits a ZIP container's central directory before any parser runs, sharing the exact same
    /// physical, declared-expansion, entry-count, duplicate-name, and safe-path checks across
    /// native files and borrowed byte slices.
    ///
    /// Accepts `&self`. Returns [`ZipAuditSummary`] or a typed [`TerminalOutcome`].
    pub fn audit_zip(&self) -> Result<ZipAuditSummary, TerminalOutcome> {
        match self {
            Self::Pinned(pinned) => pinned.audit_zip(),
            Self::Bytes { bytes, .. } => {
                if bytes.len() as u64 > MAX_PHYSICAL_BYTES {
                    return Err(TerminalOutcome::ResourceCap {
                        code: "zip_physical_cap_exceeded",
                        message: format!(
                            "ZIP physical length exceeds {MAX_PHYSICAL_BYTES}-byte cap"
                        ),
                    });
                }
                Archive::audit_bytes(bytes)
                    .map(|(_, summary)| summary)
                    .map_err(map_archive_error)
            }
        }
    }

    /// Strictly audits and opens a ZIP [`Archive`] over [`AdmittedReader`] without reopening any
    /// pathname or copying byte buffers.
    ///
    /// Accepts `&self`. For native files, verifies regular-file descriptor stability before and
    /// after central-directory auditing; for bytes, runs [`Archive::audit_reader`] over
    /// [`Cursor<&[u8]>`]. Returns `(Archive<AdmittedReader<'a>>, ZipAuditSummary)` or
    /// [`TerminalOutcome`].
    pub(crate) fn open_audited_archive(
        &self,
    ) -> Result<(Archive<AdmittedReader<'a>>, ZipAuditSummary), TerminalOutcome> {
        match self {
            Self::Pinned(pinned) => {
                if pinned.len() > MAX_PHYSICAL_BYTES {
                    return Err(TerminalOutcome::ResourceCap {
                        code: "zip_physical_cap_exceeded",
                        message: format!(
                            "ZIP physical length exceeds {MAX_PHYSICAL_BYTES}-byte cap"
                        ),
                    });
                }
                pinned.verify_descriptor()?;
                let cloned = pinned.try_clone()?;
                let meta = cloned
                    .metadata()
                    .map_err(|_| TerminalOutcome::AdmissionRejected {
                        code: "input_metadata_failed",
                        message: "pinned descriptor metadata query failed".to_owned(),
                    })?;
                if !meta.is_file() {
                    return Err(TerminalOutcome::AdmissionRejected {
                        code: "zip_not_regular_file",
                        message: "ZIP input is not a regular file".to_owned(),
                    });
                }
                if meta.len() > MAX_PHYSICAL_BYTES {
                    return Err(TerminalOutcome::ResourceCap {
                        code: "zip_physical_cap_exceeded",
                        message: "ZIP physical byte cap exceeded".to_owned(),
                    });
                }
                let result = Archive::audit_reader(AdmittedReader::File(cloned), pinned.len())
                    .map_err(map_archive_error)?;
                pinned.verify_descriptor()?;
                Ok(result)
            }
            Self::Bytes { bytes, .. } => {
                if bytes.len() as u64 > MAX_PHYSICAL_BYTES {
                    return Err(TerminalOutcome::ResourceCap {
                        code: "zip_physical_cap_exceeded",
                        message: format!(
                            "ZIP physical length exceeds {MAX_PHYSICAL_BYTES}-byte cap"
                        ),
                    });
                }
                Archive::audit_reader(
                    AdmittedReader::Bytes(Cursor::new(bytes)),
                    bytes.len() as u64,
                )
                .map_err(map_archive_error)
            }
        }
    }

    /// Opens a ZIP [`Archive`] over [`AdmittedReader`] populating `report` entries while retaining
    /// unsafe entry names as reported data warnings (matching [`Archive::open_file`]).
    ///
    /// Accepts `&self` and mutable `report`. Returns `Archive<AdmittedReader<'a>>` or
    /// [`ArchiveError`]. Never reopens any pathname.
    pub(crate) fn open_archive(
        &self,
        report: &mut crate::InspectReport,
    ) -> Result<Archive<AdmittedReader<'a>>, ArchiveError> {
        match self {
            Self::Pinned(pinned) => {
                let cloned = pinned
                    .pinned_file()
                    .try_clone_rewound()
                    .map_err(ArchiveError::Io)?;
                let meta = cloned.metadata()?;
                if !meta.is_file() {
                    return Err(ArchiveError::Limit("ZIP input is not a regular file"));
                }
                if meta.len() > MAX_PHYSICAL_BYTES {
                    return Err(ArchiveError::Limit("ZIP physical byte cap exceeded"));
                }
                Archive::open_reader(AdmittedReader::File(cloned), pinned.len(), report)
            }
            Self::Bytes { bytes, .. } => Archive::open_reader(
                AdmittedReader::Bytes(Cursor::new(bytes)),
                bytes.len() as u64,
                report,
            ),
        }
    }

    /// Returns the admitted bytes up to [`MAX_PHYSICAL_BYTES`] (256 MiB), borrowing zero-copy for
    /// byte inputs and performing descriptor-verified bounded reads for native files.
    ///
    /// Accepts `&self`. Returns `Ok(Cow<'a, [u8]>)` or a typed [`TerminalOutcome`].
    pub fn read_admitted_bytes(&self) -> Result<Cow<'a, [u8]>, TerminalOutcome> {
        self.read_admitted_bytes_with_limit(MAX_PHYSICAL_BYTES)
    }

    /// Returns the admitted bytes up to `max_bytes` (clamped to [`MAX_PHYSICAL_BYTES`]),
    /// borrowing zero-copy for byte inputs and performing descriptor-verified bounded reads for
    /// native files.
    ///
    /// Accepts `&self` and caller physical ceiling `max_bytes`. Returns `Ok(Cow<'a, [u8]>)`,
    /// `Err(TerminalOutcome::ResourceCap)` on overflow, or `Err(TerminalOutcome::AdmissionRejected)`
    /// on descriptor mutation or I/O failure.
    pub fn read_admitted_bytes_with_limit(
        &self,
        max_bytes: u64,
    ) -> Result<Cow<'a, [u8]>, TerminalOutcome> {
        match self {
            Self::Pinned(pinned) => pinned
                .read_admitted_bytes_with_limit(max_bytes)
                .map(Cow::Owned),
            Self::Bytes { bytes, .. } => {
                let cap = max_bytes.min(MAX_PHYSICAL_BYTES);
                if bytes.len() as u64 > cap {
                    return Err(TerminalOutcome::ResourceCap {
                        code: "physical_byte_cap_exceeded",
                        message: format!("source physical length exceeds {cap}-byte cap"),
                    });
                }
                Ok(Cow::Borrowed(bytes))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Builds a minimal ZIP container in memory from `(name, body)` pairs.
    fn make_zip_bytes(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut buf = Vec::new();
        {
            let mut writer = zip::ZipWriter::new(Cursor::new(&mut buf));
            let opts = zip::write::SimpleFileOptions::default();
            for (name, body) in entries {
                writer.start_file(*name, opts).unwrap();
                writer.write_all(body).unwrap();
            }
            writer.finish().unwrap();
        }
        buf
    }

    /// ADR-004 / V-PWA-05: verifies `validate_logical_filename` accepts safe basenames and
    /// rejects empty names, separators, control characters, and `.`/`..` segments.
    #[test]
    fn validate_logical_filename_enforces_basename_safety() {
        assert_eq!(
            validate_logical_filename("quarterly-report.docx").unwrap(),
            "quarterly-report.docx"
        );
        for bad in [
            "",
            "dir/file.docx",
            "dir\\file.docx",
            "bad\0name.docx",
            "bad\nname.docx",
            ".",
            "..",
        ] {
            let err = validate_logical_filename(bad).unwrap_err();
            assert_eq!(err.code(), "invalid_logical_filename", "input: {bad:?}");
            assert!(matches!(err, TerminalOutcome::AdmissionRejected { .. }));
        }
    }

    /// V-PWA-04 / V-PWA-05: verifies `AdmittedSource::Bytes` and `AdmittedSource::Pinned`
    /// produce identical ZIP audit summaries, byte reads, and physical-cap rejections.
    #[test]
    fn admitted_source_bytes_and_pinned_parity_on_zip_audit_and_caps() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tests/office-admission-parity");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sample.docx");
        let zip_bytes = make_zip_bytes(&[
            ("[Content_Types].xml", b"<Types/>"),
            ("word/document.xml", b"<w:document/>"),
        ]);
        std::fs::write(&path, &zip_bytes).unwrap();

        let pinned = PinnedSource::open(&path).unwrap();
        let pinned_src = AdmittedSource::from_pinned(&pinned);
        let bytes_src = AdmittedSource::from_bytes(&zip_bytes, "sample.docx").unwrap();

        assert_eq!(pinned_src.len(), bytes_src.len());
        assert_eq!(pinned_src.logical_filename(), Some("sample.docx"));
        assert_eq!(bytes_src.logical_filename(), Some("sample.docx"));
        assert_eq!(
            pinned_src.audit_zip().unwrap(),
            bytes_src.audit_zip().unwrap()
        );
        assert_eq!(
            pinned_src.read_admitted_bytes().unwrap().as_ref(),
            bytes_src.read_admitted_bytes().unwrap().as_ref()
        );
        assert!(bytes_src.starts_with_prefix(b"PK\x03\x04").unwrap());
        assert!(pinned_src.starts_with_prefix(b"PK\x03\x04").unwrap());

        // Tight physical cap fails identically on both transports.
        let tight_cap = (zip_bytes.len() as u64).saturating_sub(1);
        let pinned_cap_err = pinned_src
            .read_admitted_bytes_with_limit(tight_cap)
            .unwrap_err();
        let bytes_cap_err =
            AdmittedSource::from_bytes_with_limit(&zip_bytes, "sample.docx", tight_cap)
                .unwrap_err();
        assert_eq!(pinned_cap_err.code(), "physical_byte_cap_exceeded");
        assert_eq!(bytes_cap_err.code(), "physical_byte_cap_exceeded");
        assert!(pinned_cap_err.is_resource_cap());
        assert!(bytes_cap_err.is_resource_cap());

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }
}
