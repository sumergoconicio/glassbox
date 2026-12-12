//! Module: glassbox-inspect pinned Office admission and ADR-004 terminal outcomes.
//! File: office_admission.rs.
//! Responsibility: Enforce single-descriptor regular-file admission, bounded ZIP auditing, bounded full-file reads, and typed ADR-004 terminal outcomes.

use crate::archive::{Archive, ArchiveError, ArchiveErrorClass};
use crate::binary::{BoundedReadError, Source};
use crate::hashing::{AdmitOpenError, PinnedFile, admit_regular_file};
use crate::reports::{
    Diagnostic, DiagnosticSeverity, DiagnosticStage, EncryptionStatus, OperationStatus,
};
use std::fmt;
use std::fs::File;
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
fn map_archive_error(error: ArchiveError) -> TerminalOutcome {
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
