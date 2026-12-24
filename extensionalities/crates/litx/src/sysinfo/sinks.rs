//! Module: glassbox-cli `sysinfo` private transition alert publication (`--alert-dir`) and sink seam.
//! File: sysinfo/sinks.rs.
//! Responsibility: Publish one immutable private (`0700`/`0600`) transition JSON file per safe event ID via `output::publish_single_file`, support crash-safe byte-identical idempotent replay while rejecting conflicting content without overwriting, return explicit `Unsupported` on non-Unix hosts, and expose a clean extension seam for Wave 5 (`--on-alert`, `--webhook-url`).

use crate::sysinfo::frame::{ERR_DELIVERY_FAILED, ERR_PUBLICATION_FAILED, Frame, sanitize_message};
use crate::sysinfo::render::encode_json;
use crate::sysinfo::rules::Transition;
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};

/// Maximum permitted byte size for one immutable alert transition JSON file (`256 KiB`).
pub const MAX_ALERT_FILE_BYTES: usize = 256 * 1024;

/// Active transition delivery sink configuration (extended with `--on-alert` and `--webhook-url` in Wave 5).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AlertSinks {
    /// Optional private directory receiving one immutable `<event_id>.json` per transition.
    pub alert_dir: Option<PathBuf>,
}

impl AlertSinks {
    /// Reports whether at least one explicit alert delivery sink is configured.
    ///
    /// Accepts `&self`. Returns `bool`. Performs no I/O and cannot fail.
    pub fn has_any(&self) -> bool {
        self.alert_dir.is_some()
    }
}

/// Outcome of publishing one transition JSON file into `--alert-dir`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PublishOutcome {
    /// Transition file was freshly created with exclusive `0600` no-overwrite semantics.
    Published(PathBuf),
    /// Existing target file had byte-identical content for the same event ID (idempotent crash replay).
    ReplayedIdentical(PathBuf),
}

/// Structured failure returned while publishing or delivering a transition event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SinkError {
    /// Existing target file for the same event ID had conflicting bytes (preserved untouched).
    Collision(String),
    /// Private directory/file publication failed (symlink, broad mode, I/O error).
    Publication(String),
    /// Private publication is unsupported on this host platform (for example Windows before IDEA-016).
    Unsupported(String),
    /// Bounded delivery queue overflow or sink dispatch failure (extended in Wave 5).
    #[allow(dead_code)]
    Delivery(String),
}

impl SinkError {
    /// Returns the stable `glassbox.sysinfo/v1` wire error code for this sink failure.
    ///
    /// Accepts `&self`. Returns `"publication_failed"` or `"delivery_failed"`. Cannot fail.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Collision(_) | Self::Publication(_) | Self::Unsupported(_) => {
                ERR_PUBLICATION_FAILED
            }
            Self::Delivery(_) => ERR_DELIVERY_FAILED,
        }
    }

    /// Returns the sanitized diagnostic message capped at 256 UTF-8 bytes.
    ///
    /// Accepts `&self`. Returns `&str`. Cannot fail.
    pub fn message(&self) -> &str {
        match self {
            Self::Collision(m)
            | Self::Publication(m)
            | Self::Unsupported(m)
            | Self::Delivery(m) => m.as_str(),
        }
    }
}

impl fmt::Display for SinkError {
    /// Formats this sink error without exposing sensitive contents.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code(), self.message())
    }
}

impl std::error::Error for SinkError {}

/// Validates that a transition event ID is safe as a single filename stem (`^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$`).
///
/// Prevents path traversal, dots, slashes, and control characters in `<event_id>.json`.
/// Accepts `event_id: &str`. Returns `Ok(())` or [`SinkError::Publication`]. Performs no I/O.
pub fn validate_safe_event_id(event_id: &str) -> Result<(), SinkError> {
    let bytes = event_id.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 {
        return Err(SinkError::Publication(
            "Invalid transition event ID length.".to_string(),
        ));
    }
    let valid = bytes[0].is_ascii_alphanumeric()
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'));
    if !valid {
        return Err(SinkError::Publication(
            "Invalid transition event ID characters.".to_string(),
        ));
    }
    Ok(())
}

/// Encodes one [`Transition`] into its canonical deterministic `glassbox.sysinfo/v1` `kind: "alert"` JSON bytes.
///
/// Replaying the same [`Transition`] always yields byte-identical output so `--alert-dir` replay
/// verification is exact.
/// Accepts `transition: &Transition`. Returns `Ok(Vec<u8>)` (LF-terminated, `<= 256 KiB`) or [`SinkError`].
pub fn encode_transition_payload(transition: &Transition) -> Result<Vec<u8>, SinkError> {
    let alert_frame = Frame::from_transition(transition);
    let bytes = encode_json(&alert_frame, false).map_err(|err| {
        SinkError::Publication(sanitize_message(&format!(
            "Failed to encode alert transition payload: {err}"
        )))
    })?;
    if bytes.len() > MAX_ALERT_FILE_BYTES {
        return Err(SinkError::Publication(
            "Encoded alert transition payload exceeds 256 KiB limit.".to_string(),
        ));
    }
    Ok(bytes)
}

/// Publishes one immutable private transition JSON file into `--alert-dir` via `output::publish_single_file`.
///
/// On Linux and macOS, ensures `dir` is an anchored `0700` directory with no symlinks and publishes
/// `<event_id>.json` with exclusive `0600` no-overwrite semantics. If `<event_id>.json` already
/// exists, reads it safely without following symlinks: byte-identical content succeeds as an
/// idempotent crash replay (`PublishOutcome::ReplayedIdentical`), whereas any differing bytes fail
/// safely (`SinkError::Collision`, exit `1`) without modifying the existing file.
/// On Windows / unsupported hosts, delegates directly to `output::publish_single_file` which
/// returns `Unsupported` without writing any directory or file.
/// Accepts `dir: &Path` and `transition: &Transition`. Returns [`PublishOutcome`] or [`SinkError`].
pub fn publish_transition_to_dir(
    dir: &Path,
    transition: &Transition,
) -> Result<PublishOutcome, SinkError> {
    validate_safe_event_id(&transition.id)?;
    let bytes = encode_transition_payload(transition)?;
    let filename = format!("{}.json", transition.id);

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        let validated_dir = crate::output::initialize_output_directory(dir)
            .map_err(|err| map_io_sink_error(&err))?;
        let target = validated_dir.join(&filename);
        match crate::output::publish_single_file(&target, &bytes) {
            Ok(published) => Ok(PublishOutcome::Published(published)),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                let existing = unix_replay::read_existing_private_file(&validated_dir, &filename)?;
                if existing == bytes {
                    Ok(PublishOutcome::ReplayedIdentical(target))
                } else {
                    Err(SinkError::Collision(sanitize_message(&format!(
                        "Alert file '{filename}' already exists with conflicting content; refusing to overwrite."
                    ))))
                }
            }
            Err(err) => Err(map_io_sink_error(&err)),
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        match crate::output::publish_single_file(&dir.join(&filename), &bytes) {
            Ok(published) => Ok(PublishOutcome::Published(published)),
            Err(err) => Err(map_io_sink_error(&err)),
        }
    }
}

/// Dispatches one transition through all configured explicit sinks (Wave 4: `--alert-dir`).
///
/// Accepts `sinks: &AlertSinks` and `transition: &Transition`.
/// Returns `Ok(())` when every configured sink succeeded, or the first [`SinkError`].
pub fn deliver_transition(sinks: &AlertSinks, transition: &Transition) -> Result<(), SinkError> {
    if let Some(dir) = sinks.alert_dir.as_deref() {
        let _ = publish_transition_to_dir(dir, transition)?;
    }
    Ok(())
}

/// Maps a raw `output.rs` [`io::Error`] into a sanitized [`SinkError`].
fn map_io_sink_error(err: &io::Error) -> SinkError {
    match err.kind() {
        io::ErrorKind::Unsupported => SinkError::Unsupported(
            "Private alert-dir publication is unsupported on this platform.".to_string(),
        ),
        io::ErrorKind::PermissionDenied => SinkError::Publication(
            "Alert directory permission denied or mode is broader than 0700.".to_string(),
        ),
        io::ErrorKind::InvalidInput => {
            let detail = err.to_string();
            if detail.contains("symbolic-link") {
                SinkError::Publication(
                    "Symbolic-link alert-dir path component or target rejected.".to_string(),
                )
            } else {
                SinkError::Publication(sanitize_message(&format!(
                    "Invalid alert-dir publication path: {detail}"
                )))
            }
        }
        _ => SinkError::Publication(sanitize_message(&format!(
            "Failed to publish alert transition file: {err}"
        ))),
    }
}

/// Unix anchored no-follow reader verifying existing alert files during idempotent crash replay.
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod unix_replay {
    use super::*;
    use std::ffi::CString;
    use std::fs::File;
    use std::io::Read;
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::ffi::OsStrExt;

    /// Reads an existing `<event_id>.json` inside the already-validated private `dir` without
    /// following symlinks, verifying regular file, owner-only `0600`, `nlink == 1`, and size bound.
    pub(super) fn read_existing_private_file(
        dir: &Path,
        filename: &str,
    ) -> Result<Vec<u8>, SinkError> {
        let dir_c = CString::new(dir.as_os_str().as_bytes())
            .map_err(|_| SinkError::Publication("NUL byte in alert-dir path.".to_string()))?;
        let file_c = CString::new(filename.as_bytes())
            .map_err(|_| SinkError::Publication("NUL byte in alert filename.".to_string()))?;

        // SAFETY: opens already-validated directory with O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC.
        let dir_fd = unsafe {
            libc::open(
                dir_c.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if dir_fd < 0 {
            return Err(map_io_sink_error(&io::Error::last_os_error()));
        }
        // SAFETY: owns freshly opened directory FD.
        let dir_file = unsafe { File::from_raw_fd(dir_fd) };

        // SAFETY: anchored openat without following symlinks.
        let fd = unsafe {
            libc::openat(
                dir_file.as_raw_fd(),
                file_c.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ELOOP) {
                return Err(SinkError::Publication(
                    "Symbolic-link alert target rejected.".to_string(),
                ));
            }
            return Err(map_io_sink_error(&err));
        }
        // SAFETY: owns freshly opened file FD.
        let file = unsafe { File::from_raw_fd(fd) };

        let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `file` is open and `st` is writable.
        if unsafe { libc::fstat(file.as_raw_fd(), st.as_mut_ptr()) } != 0 {
            return Err(map_io_sink_error(&io::Error::last_os_error()));
        }
        // SAFETY: `fstat` succeeded.
        let st = unsafe { st.assume_init() };
        if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
            return Err(SinkError::Publication(
                "Existing alert target is not a regular file.".to_string(),
            ));
        }
        // SAFETY: `geteuid` has no preconditions.
        let euid = unsafe { libc::geteuid() };
        if st.st_uid != euid || (st.st_mode & 0o077) != 0 || u64::from(st.st_nlink) != 1 {
            return Err(SinkError::Publication(
                "Existing alert file failed private ownership/permission/link checks.".to_string(),
            ));
        }
        let size = u64::try_from(st.st_size).unwrap_or(u64::MAX);
        if size > MAX_ALERT_FILE_BYTES as u64 {
            return Err(SinkError::Collision(
                "Existing alert file exceeds maximum size and conflicts with replay payload."
                    .to_string(),
            ));
        }

        let mut buf = Vec::with_capacity((size as usize).min(MAX_ALERT_FILE_BYTES));
        file.take((MAX_ALERT_FILE_BYTES as u64) + 1)
            .read_to_end(&mut buf)
            .map_err(|err| map_io_sink_error(&err))?;
        Ok(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sysinfo::frame::MetricValue;
    use crate::sysinfo::rules::TransitionState;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Creates an isolated scratch directory under `extensionalities/sandbox/`.
    fn scratch_dir(label: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../sandbox")
            .join(format!(
                "test-sinks-unit-{label}-{}-{id}",
                std::process::id()
            ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create sinks scratch dir");
        std::fs::canonicalize(&dir).unwrap_or(dir)
    }

    fn sample_transition(id: &str, observed: f64) -> Transition {
        Transition {
            id: id.to_string(),
            rule_id: "hot".to_string(),
            name: "GPU hot".to_string(),
            fleet: "local".to_string(),
            host: "local".to_string(),
            address: "hw:local:L2:gpu:local:gpu0:val".to_string(),
            state: TransitionState::Firing,
            at: "2026-12-24T13:20:00Z".to_string(),
            at_unix_ms: 1_798_118_400_000,
            observed: Some(MetricValue::Float(observed)),
            threshold: Some(MetricValue::Float(85.0)),
            unit: "celsius".to_string(),
            stale: false,
            suppressed_by_cooldown: false,
        }
    }

    /// Verifies private `0700`/`0600` creation, byte-identical replay success, collision refusal without overwrite,
    /// and unsafe event ID rejection.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn alert_dir_private_publish_replay_and_collision_safety() {
        use std::os::unix::fs::PermissionsExt;

        let root = scratch_dir("alert-dir");
        let alert_dir = root.join("alerts");

        let tr1 = sample_transition("evt-0123456789abcdef01234567", 91.5);
        let out1 = publish_transition_to_dir(&alert_dir, &tr1).expect("initial publish");
        let published_path = match out1 {
            PublishOutcome::Published(p) => p,
            PublishOutcome::ReplayedIdentical(_) => panic!("first publish must be fresh"),
        };

        let dir_mode = std::fs::metadata(&alert_dir)
            .expect("dir meta")
            .permissions()
            .mode()
            & 0o777;
        let file_mode = std::fs::metadata(&published_path)
            .expect("file meta")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(dir_mode, 0o700);
        assert_eq!(file_mode, 0o600);

        let original_bytes = std::fs::read(&published_path).expect("read original");

        // Idempotent replay with exact same transition succeeds without mutating bytes!
        let out2 = publish_transition_to_dir(&alert_dir, &tr1).expect("byte-identical replay");
        assert!(matches!(out2, PublishOutcome::ReplayedIdentical(_)));
        assert_eq!(
            std::fs::read(&published_path).expect("read after replay"),
            original_bytes
        );

        // Conflicting content for the SAME event ID fails safely WITHOUT overwriting!
        let conflicting = sample_transition("evt-0123456789abcdef01234567", 99.9);
        let err = publish_transition_to_dir(&alert_dir, &conflicting)
            .expect_err("conflicting replay must fail");
        assert_eq!(err.code(), ERR_PUBLICATION_FAILED);
        assert_eq!(
            std::fs::read(&published_path).expect("read after conflict"),
            original_bytes,
            "existing file must remain completely untouched on collision"
        );

        // Path-traversal event ID rejected.
        let traversal = sample_transition("../escape", 91.5);
        assert!(publish_transition_to_dir(&alert_dir, &traversal).is_err());

        // Broad directory permissions (`0755`) rejected.
        let public_dir = root.join("public_alerts");
        std::fs::create_dir(&public_dir).expect("mkdir");
        std::fs::set_permissions(&public_dir, std::fs::Permissions::from_mode(0o755))
            .expect("chmod 0755");
        assert!(publish_transition_to_dir(&public_dir, &tr1).is_err());

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Verifies `map_io_sink_error` surfaces `io::ErrorKind::Unsupported` cleanly as `SinkError::Unsupported`.
    #[test]
    fn maps_unsupported_platform_error_cleanly() {
        let io_err = io::Error::new(
            io::ErrorKind::Unsupported,
            "windows private write unsupported",
        );
        let sink_err = map_io_sink_error(&io_err);
        assert!(matches!(sink_err, SinkError::Unsupported(_)));
        assert_eq!(sink_err.code(), ERR_PUBLICATION_FAILED);
    }
}
