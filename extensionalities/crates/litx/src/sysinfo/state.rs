//! Module: glassbox-cli `sysinfo` locked atomic `--state-file` checkpoint storage.
//! File: sysinfo/state.rs.
//! Responsibility: Provide exclusive nonblocking sibling-locked persistence for scheduled one-shot `RuleState` (`schema_version: 1`, `<= 1 MiB`), enforcing non-symlink owner-only single-link regular files, rejecting corruption unchanged, and persisting bounded pending delivery IDs atomically via `0600` temp + `sync_data()` + `rename()` + parent `sync_all()`.

use crate::sysinfo::config::validate_unique_json_keys;
use crate::sysinfo::frame::{ERR_INVALID_CONFIG, ERR_STATE_CONFLICT, sanitize_message};
use crate::sysinfo::rules::{
    EntryState, MAX_PENDING_DELIVERIES, MAX_SLOPE_SAMPLES, MAX_STATE_KEYS, PendingDelivery,
    RuleState, SlopeSample,
};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::Path;

/// Supported checkpoint schema version (`1`).
pub const STATE_SCHEMA_VERSION: u32 = 1;

/// Maximum permitted checkpoint file size (`1 MiB`).
pub const MAX_STATE_BYTES: usize = 1_048_576;

/// Persisted per-host 3-point slope sample series inside `--state-file`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PersistedSlopeSeries {
    fleet: String,
    host: String,
    points: Vec<SlopeSample>,
}

/// On-disk version-1 JSON schema stored in `--state-file`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PersistedState {
    schema_version: u32,
    #[serde(default)]
    entries: Vec<EntryState>,
    #[serde(default)]
    slope_samples: Vec<PersistedSlopeSeries>,
    #[serde(default)]
    pending_deliveries: Vec<PendingDelivery>,
}

/// Structured error returned while locking, loading, validating, or saving `--state-file`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateError {
    /// Lock contention, symlink, hardlink, unsafe permissions, or I/O conflict (`state_conflict`, exit `1`).
    Conflict(String),
    /// Corrupt JSON, duplicate keys, unsupported version, or oversize state file (`invalid_config`, exit `1`).
    Invalid(String),
    /// Private anchored state checkpoint unsupported on this platform (`state_conflict`, exit `1`).
    #[allow(dead_code)]
    Unsupported(String),
}

impl StateError {
    /// Returns the stable `glassbox.sysinfo/v1` wire error code for this error.
    ///
    /// Accepts `&self`. Returns `"state_conflict"` or `"invalid_config"`. Cannot fail.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Conflict(_) | Self::Unsupported(_) => ERR_STATE_CONFLICT,
            Self::Invalid(_) => ERR_INVALID_CONFIG,
        }
    }

    /// Returns the sanitized diagnostic message capped at 256 bytes.
    ///
    /// Accepts `&self`. Returns `&str`. Cannot fail.
    pub fn message(&self) -> &str {
        match self {
            Self::Conflict(m) | Self::Invalid(m) | Self::Unsupported(m) => m.as_str(),
        }
    }

    /// Constructs a sanitized [`StateError::Conflict`].
    fn conflict(msg: impl AsRef<str>) -> Self {
        Self::Conflict(sanitize_message(msg.as_ref()))
    }

    /// Constructs a sanitized [`StateError::Invalid`].
    fn invalid(msg: impl AsRef<str>) -> Self {
        Self::Invalid(sanitize_message(msg.as_ref()))
    }
}

impl fmt::Display for StateError {
    /// Formats this state error without exposing any sensitive contents.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code(), self.message())
    }
}

impl std::error::Error for StateError {}

/// Serializes a [`RuleState`] into a compact version-1 JSON byte buffer (`<= 1 MiB`, LF-terminated).
///
/// Accepts `state: &RuleState`. Returns `Ok(Vec<u8>)` or [`StateError::Invalid`]. Performs no I/O.
fn encode_persisted_state(state: &RuleState) -> Result<Vec<u8>, StateError> {
    if state.entries.len() > MAX_STATE_KEYS {
        return Err(StateError::invalid(format!(
            "Rule state entries ({}) exceed maximum of {MAX_STATE_KEYS}.",
            state.entries.len()
        )));
    }
    if state.pending_deliveries.len() > MAX_PENDING_DELIVERIES {
        return Err(StateError::invalid(format!(
            "Pending deliveries ({}) exceed maximum of {MAX_PENDING_DELIVERIES}.",
            state.pending_deliveries.len()
        )));
    }

    let entries: Vec<EntryState> = state.entries.values().cloned().collect();
    let slope_samples: Vec<PersistedSlopeSeries> = state
        .slope_samples
        .iter()
        .map(|((fleet, host), points)| PersistedSlopeSeries {
            fleet: fleet.clone(),
            host: host.clone(),
            points: points
                .iter()
                .rev()
                .take(MAX_SLOPE_SAMPLES)
                .rev()
                .cloned()
                .collect(),
        })
        .collect();

    let persisted = PersistedState {
        schema_version: STATE_SCHEMA_VERSION,
        entries,
        slope_samples,
        pending_deliveries: state.pending_deliveries.clone(),
    };

    let mut bytes = serde_json::to_vec(&persisted)
        .map_err(|err| StateError::invalid(format!("Failed to encode state checkpoint: {err}")))?;
    bytes.push(b'\n');

    if bytes.len() > MAX_STATE_BYTES {
        return Err(StateError::invalid(
            "Encoded state checkpoint exceeds maximum size of 1 MiB.",
        ));
    }
    Ok(bytes)
}

/// Decodes and validates version-1 checkpoint bytes into a [`RuleState`] in [`StateMode::Persistent`].
///
/// Rejects oversize buffers, duplicate JSON keys, unknown fields, unsupported versions, and
/// out-of-bounds entry or pending-delivery counts.
/// Accepts `raw_bytes: &[u8]`. Returns [`RuleState`] or [`StateError::Invalid`]. Performs no I/O.
fn decode_persisted_state(raw_bytes: &[u8]) -> Result<RuleState, StateError> {
    if raw_bytes.len() > MAX_STATE_BYTES {
        return Err(StateError::invalid(
            "State checkpoint exceeds maximum size of 1 MiB.",
        ));
    }
    let raw = std::str::from_utf8(raw_bytes)
        .map_err(|_| StateError::invalid("State checkpoint is not valid UTF-8."))?;
    validate_unique_json_keys(raw).map_err(|err| {
        StateError::invalid(format!("Corrupt state checkpoint: {}", err.message()))
    })?;
    let persisted: PersistedState = serde_json::from_str(raw)
        .map_err(|err| StateError::invalid(format!("Corrupt state checkpoint: {err}")))?;

    if persisted.schema_version != STATE_SCHEMA_VERSION {
        return Err(StateError::invalid(format!(
            "Unsupported state checkpoint schema_version {} (expected {STATE_SCHEMA_VERSION}).",
            persisted.schema_version
        )));
    }
    if persisted.entries.len() > MAX_STATE_KEYS {
        return Err(StateError::invalid(format!(
            "State checkpoint contains {} entries, exceeding maximum of {MAX_STATE_KEYS}.",
            persisted.entries.len()
        )));
    }
    if persisted.pending_deliveries.len() > MAX_PENDING_DELIVERIES {
        return Err(StateError::invalid(format!(
            "State checkpoint contains {} pending deliveries, exceeding maximum of {MAX_PENDING_DELIVERIES}.",
            persisted.pending_deliveries.len()
        )));
    }

    let mut state = RuleState::persistent();
    for entry in persisted.entries {
        if state.entries.insert(entry.key.clone(), entry).is_some() {
            return Err(StateError::invalid(
                "State checkpoint contains duplicate rule state keys.",
            ));
        }
    }
    for series in persisted.slope_samples {
        if series.points.len() > MAX_SLOPE_SAMPLES {
            return Err(StateError::invalid(format!(
                "State checkpoint slope series exceeds {MAX_SLOPE_SAMPLES} samples."
            )));
        }
        state
            .slope_samples
            .insert((series.fleet, series.host), series.points);
    }
    state.pending_deliveries = persisted.pending_deliveries;
    Ok(state)
}

/// Exclusive sibling-locked checkpoint handle for atomic `--state-file` read/modify/write cycles.
///
/// The sibling lock file (`LOCK_EX | LOCK_NB`) remains held for the entire lifetime of this guard
/// and releases automatically on drop.
pub struct StateCheckpoint {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    inner: unix_state::UnixCheckpoint,
}

impl StateCheckpoint {
    /// Acquires the exclusive nonblocking sibling lock and reads/validates the state file if present.
    ///
    /// If the state file does not yet exist, returns a fresh empty persistent [`RuleState`].
    /// Any lock contention, symlink, hardlink, broad permissions, oversize file, or corrupt JSON
    /// fails closed WITHOUT modifying or replacing the existing file.
    /// Accepts `path: &Path`. Returns `(StateCheckpoint, RuleState)` or [`StateError`].
    pub fn open(path: &Path) -> Result<(Self, RuleState), StateError> {
        if path.as_os_str().is_empty() {
            return Err(StateError::invalid("State file path must not be empty."));
        }

        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            let (inner, state) = unix_state::open_locked_checkpoint(path)?;
            Ok((Self { inner }, state))
        }

        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            let _ = path;
            Err(StateError::Unsupported(
                "Private anchored state-file checkpoints are unsupported on this platform."
                    .to_string(),
            ))
        }
    }

    /// Atomically persists `state` through a private `0600` temp file + `sync_data()` + `rename()` + dir `sync_all()`.
    ///
    /// Must be called while the exclusive sibling lock held by `self` is active.
    /// Accepts `&mut self` and `state: &RuleState`. Returns `Ok(())` or [`StateError`].
    pub fn save(&mut self, state: &RuleState) -> Result<(), StateError> {
        let bytes = encode_persisted_state(state)?;

        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            self.inner.write_atomic(&bytes)
        }

        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            let _ = bytes;
            Err(StateError::Unsupported(
                "Private anchored state-file checkpoints are unsupported on this platform."
                    .to_string(),
            ))
        }
    }
}

/// Unix anchored `O_NOFOLLOW` lock + validate + atomic `renameat` checkpoint implementation.
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod unix_state {
    use super::*;
    use std::ffi::{CStr, CString, OsStr, OsString};
    use std::fs::File;
    use std::io::{self, Read, Write};
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::ffi::OsStrExt;
    use std::path::{Component, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    /// Owns the anchored parent directory descriptor and active exclusive sibling lock file.
    pub(super) struct UnixCheckpoint {
        dir_file: File,
        file_name_c: CString,
        file_name_bytes: Vec<u8>,
        /// Unlocked explicitly on drop so concurrent `fork()` windows cannot hold the `flock` open.
        lock_file: File,
    }

    impl Drop for UnixCheckpoint {
        /// Explicitly unlocks the sibling advisory lock before closing its descriptor.
        fn drop(&mut self) {
            // SAFETY: `lock_file` is an open owned file descriptor holding an advisory BSD flock.
            let _ = unsafe { libc::flock(self.lock_file.as_raw_fd(), libc::LOCK_UN) };
        }
    }

    /// Normalizes `path` lexically to `(parent_dir, file_name)` without resolving symlinks.
    fn split_lexical(path: &Path) -> Result<(PathBuf, OsString), StateError> {
        let supplied = if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()
                .map_err(|err| StateError::conflict(format!("Cannot resolve cwd: {err}")))?
                .join(path)
        };
        let mut normalized = PathBuf::new();
        for component in supplied.components() {
            match component {
                Component::RootDir | Component::Prefix(_) => normalized.push(component.as_os_str()),
                Component::CurDir => {}
                Component::ParentDir => {
                    if !normalized.pop() {
                        return Err(StateError::conflict(
                            "State file path escapes filesystem root.",
                        ));
                    }
                }
                Component::Normal(part) => normalized.push(part),
            }
        }
        let file_name = normalized
            .file_name()
            .map(OsStr::to_os_string)
            .ok_or_else(|| {
                StateError::invalid("State file path must end in a regular filename.")
            })?;
        let parent = normalized
            .parent()
            .map(Path::to_path_buf)
            .ok_or_else(|| StateError::invalid("State file path has no parent directory."))?;
        Ok((parent, file_name))
    }

    /// Opens one child directory relative to `parent_fd` with `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`.
    fn open_dir_at(parent_fd: i32, name: &CStr) -> io::Result<File> {
        // SAFETY: `parent_fd` is an open directory descriptor and `name` is NUL-terminated.
        let fd = unsafe {
            libc::openat(
                parent_fd,
                name.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            Err(io::Error::last_os_error())
        } else {
            // SAFETY: owns freshly opened descriptor.
            Ok(unsafe { File::from_raw_fd(fd) })
        }
    }

    /// Resolves macOS root-owned OS symlinks (`/var -> private/var`, `/tmp -> private/tmp`).
    #[cfg(target_os = "macos")]
    fn try_open_macos_root_symlink(
        root_fd: i32,
        part: &[u8],
        name: &CStr,
    ) -> io::Result<Option<File>> {
        if !matches!(part, b"var" | b"tmp") {
            return Ok(None);
        }
        let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `root_fd` is `/` and `name` is NUL-terminated.
        if unsafe {
            libc::fstatat(
                root_fd,
                name.as_ptr(),
                st.as_mut_ptr(),
                libc::AT_SYMLINK_NOFOLLOW,
            )
        } != 0
        {
            return Ok(None);
        }
        // SAFETY: `fstatat` succeeded.
        let st = unsafe { st.assume_init() };
        if (st.st_mode & libc::S_IFMT) != libc::S_IFLNK || st.st_uid != 0 {
            return Ok(None);
        }
        let mut buf = [0u8; 64];
        // SAFETY: `root_fd` and `name` are valid and `buf` is writable.
        let len = unsafe {
            libc::readlinkat(
                root_fd,
                name.as_ptr(),
                buf.as_mut_ptr().cast::<libc::c_char>(),
                buf.len(),
            )
        };
        if len <= 0 || (len as usize) >= buf.len() {
            return Ok(None);
        }
        let target = &buf[..len as usize];
        let valid = matches!(
            (part, target),
            (b"var", b"private/var" | b"/private/var") | (b"tmp", b"private/tmp" | b"/private/tmp")
        );
        if !valid {
            return Ok(None);
        }
        let private_c = CStr::from_bytes_with_nul(b"private\0").expect("static cstr");
        let private_dir = match open_dir_at(root_fd, private_c) {
            Ok(f) => f,
            Err(e) if e.raw_os_error() == Some(libc::ELOOP) => return Ok(None),
            Err(e) => return Err(e),
        };
        let target_dir = match open_dir_at(private_dir.as_raw_fd(), name) {
            Ok(f) => f,
            Err(e) if e.raw_os_error() == Some(libc::ELOOP) => return Ok(None),
            Err(e) => return Err(e),
        };
        Ok(Some(target_dir))
    }

    /// Walks an absolute directory path from `/` via `O_NOFOLLOW`, creating missing `0700` dirs.
    fn open_anchored_parent(path: &Path) -> Result<File, StateError> {
        let root_c = CString::new("/").expect("static root");
        // SAFETY: opens `/` with `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`.
        let root_fd = unsafe {
            libc::open(
                root_c.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if root_fd < 0 {
            return Err(StateError::conflict(format!(
                "Cannot open root directory: {}",
                io::Error::last_os_error()
            )));
        }
        // SAFETY: owns freshly opened root FD.
        let mut current = unsafe { File::from_raw_fd(root_fd) };
        #[cfg(target_os = "macos")]
        let mut at_root = true;

        for component in path.components() {
            match component {
                Component::RootDir | Component::CurDir => continue,
                Component::ParentDir | Component::Prefix(_) => {
                    return Err(StateError::conflict(
                        "Unnormalized state-file parent path rejected.",
                    ));
                }
                Component::Normal(part) => {
                    let name = CString::new(part.as_bytes()).map_err(|_| {
                        StateError::invalid("NUL byte in state-file directory component.")
                    })?;
                    let next = match open_dir_at(current.as_raw_fd(), &name) {
                        Ok(handle) => handle,
                        Err(err) if err.raw_os_error() == Some(libc::ENOENT) => {
                            // SAFETY: anchored mkdirat with 0700.
                            let rc = unsafe {
                                libc::mkdirat(
                                    current.as_raw_fd(),
                                    name.as_ptr(),
                                    0o700 as libc::mode_t,
                                )
                            };
                            let created = if rc == 0 {
                                true
                            } else {
                                let mk_err = io::Error::last_os_error();
                                if mk_err.raw_os_error() == Some(libc::EEXIST) {
                                    false
                                } else {
                                    return Err(StateError::conflict(format!(
                                        "Cannot create state parent directory: {mk_err}"
                                    )));
                                }
                            };
                            let handle = open_dir_at(current.as_raw_fd(), &name).map_err(|e| {
                                if e.raw_os_error() == Some(libc::ELOOP) {
                                    StateError::conflict(
                                        "Symbolic-link state parent component rejected.",
                                    )
                                } else {
                                    StateError::conflict(format!(
                                        "Cannot open state parent directory: {e}"
                                    ))
                                }
                            })?;
                            if created {
                                // SAFETY: restores exact 0700 on our newly created directory FD.
                                if unsafe {
                                    libc::fchmod(handle.as_raw_fd(), 0o700 as libc::mode_t)
                                } != 0
                                {
                                    return Err(StateError::conflict(format!(
                                        "Cannot chmod state parent directory: {}",
                                        io::Error::last_os_error()
                                    )));
                                }
                            }
                            handle
                        }
                        #[cfg(target_os = "macos")]
                        Err(err) if at_root && err.raw_os_error() == Some(libc::ELOOP) => {
                            match try_open_macos_root_symlink(
                                current.as_raw_fd(),
                                part.as_bytes(),
                                &name,
                            )
                            .map_err(|e| {
                                StateError::conflict(format!(
                                    "Cannot open state parent directory: {e}"
                                ))
                            })? {
                                Some(handle) => handle,
                                None => {
                                    return Err(StateError::conflict(
                                        "Symbolic-link state parent component rejected.",
                                    ));
                                }
                            }
                        }
                        Err(err) if err.raw_os_error() == Some(libc::ELOOP) => {
                            return Err(StateError::conflict(
                                "Symbolic-link state parent component rejected.",
                            ));
                        }
                        Err(err) => {
                            return Err(StateError::conflict(format!(
                                "Cannot open state parent directory: {err}"
                            )));
                        }
                    };
                    #[cfg(target_os = "macos")]
                    {
                        at_root = false;
                    }
                    current = next;
                }
            }
        }
        Ok(current)
    }

    /// Validates that an open FD is a regular, single-link, owner-only (`0600`) file.
    fn validate_private_regular_file(fd: i32, label: &str) -> Result<libc::stat, StateError> {
        let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `fd` is open and `st` is writable.
        if unsafe { libc::fstat(fd, st.as_mut_ptr()) } != 0 {
            return Err(StateError::conflict(format!(
                "Cannot stat {label}: {}",
                io::Error::last_os_error()
            )));
        }
        // SAFETY: `fstat` succeeded.
        let st = unsafe { st.assume_init() };
        if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
            return Err(StateError::conflict(format!(
                "{label} must be a regular file."
            )));
        }
        // SAFETY: `geteuid` has no preconditions.
        let euid = unsafe { libc::geteuid() };
        if st.st_uid != euid {
            return Err(StateError::conflict(format!(
                "{label} must be owned by the current user."
            )));
        }
        if (st.st_mode & 0o077) != 0 {
            return Err(StateError::conflict(format!(
                "{label} must have owner-only permissions (0600)."
            )));
        }
        if u64::from(st.st_nlink) != 1 {
            return Err(StateError::conflict(format!(
                "{label} must be a single-link regular file (nlink == 1)."
            )));
        }
        Ok(st)
    }

    /// Opens/creates the private sibling lock `.<filename>.lock` and acquires `LOCK_EX | LOCK_NB`.
    fn acquire_exclusive_lock(dir_fd: i32, file_name: &OsStr) -> Result<File, StateError> {
        let mut lock_bytes = Vec::with_capacity(file_name.len() + 6);
        lock_bytes.push(b'.');
        lock_bytes.extend_from_slice(file_name.as_bytes());
        lock_bytes.extend_from_slice(b".lock");
        let lock_c = CString::new(lock_bytes)
            .map_err(|_| StateError::invalid("NUL byte in state lock filename."))?;

        // SAFETY: anchored openat without following symlinks and 0600 mode.
        let fd = unsafe {
            libc::openat(
                dir_fd,
                lock_c.as_ptr(),
                libc::O_RDWR | libc::O_CREAT | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600 as libc::c_uint,
            )
        };
        if fd < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ELOOP) {
                return Err(StateError::conflict(
                    "Symbolic-link state lock file rejected.",
                ));
            }
            return Err(StateError::conflict(format!(
                "Cannot open state lock file: {err}"
            )));
        }
        // SAFETY: owns freshly opened lock FD.
        let lock_file = unsafe { File::from_raw_fd(fd) };
        let _ = validate_private_regular_file(lock_file.as_raw_fd(), "State lock file")?;

        // SAFETY: nonblocking exclusive advisory flock.
        if unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::WouldBlock {
                return Err(StateError::conflict(
                    "State file is locked by another process.",
                ));
            }
            return Err(StateError::conflict(format!(
                "Failed to acquire state file lock: {err}"
            )));
        }
        Ok(lock_file)
    }

    /// Locks the sibling lock, then reads and validates any existing state file.
    pub(super) fn open_locked_checkpoint(
        path: &Path,
    ) -> Result<(UnixCheckpoint, RuleState), StateError> {
        let (parent, file_name) = split_lexical(path)?;
        let file_name_bytes = file_name.as_bytes().to_vec();
        let file_name_c = CString::new(file_name_bytes.clone())
            .map_err(|_| StateError::invalid("NUL byte in state filename."))?;

        let dir_file = open_anchored_parent(&parent)?;
        let dir_fd = dir_file.as_raw_fd();
        let lock_file = acquire_exclusive_lock(dir_fd, &file_name)?;

        // Open target state file read-only without following symlinks.
        // SAFETY: anchored openat with O_RDONLY | O_NOFOLLOW | O_CLOEXEC.
        let fd = unsafe {
            libc::openat(
                dir_fd,
                file_name_c.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };

        let state = if fd < 0 {
            let err = io::Error::last_os_error();
            match err.raw_os_error() {
                Some(libc::ENOENT) => RuleState::persistent(),
                Some(libc::ELOOP) => {
                    return Err(StateError::conflict("Symbolic-link state file rejected."));
                }
                _ => {
                    return Err(StateError::conflict(format!(
                        "Cannot open state file: {err}"
                    )));
                }
            }
        } else {
            // SAFETY: owns freshly opened descriptor.
            let file = unsafe { File::from_raw_fd(fd) };
            let st = validate_private_regular_file(file.as_raw_fd(), "State file")?;
            let size = u64::try_from(st.st_size).unwrap_or(u64::MAX);
            if size > MAX_STATE_BYTES as u64 {
                return Err(StateError::invalid(
                    "State file exceeds maximum size of 1 MiB.",
                ));
            }
            let mut buf = Vec::with_capacity((size as usize).min(MAX_STATE_BYTES));
            file.take((MAX_STATE_BYTES as u64) + 1)
                .read_to_end(&mut buf)
                .map_err(|err| StateError::conflict(format!("Cannot read state file: {err}")))?;
            decode_persisted_state(&buf)?
        };

        Ok((
            UnixCheckpoint {
                dir_file,
                file_name_c,
                file_name_bytes,
                lock_file,
            },
            state,
        ))
    }

    impl UnixCheckpoint {
        /// Atomically replaces the checkpoint file using a private `0600` temp file + `sync_data()`
        /// + `renameat()` + parent directory `sync_all()`.
        pub(super) fn write_atomic(&mut self, bytes: &[u8]) -> Result<(), StateError> {
            let dir_fd = self.dir_file.as_raw_fd();
            let pid = std::process::id();

            let (tmp_c, mut tmp_file) = loop {
                let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
                let mut tmp_bytes = Vec::with_capacity(self.file_name_bytes.len() + 32);
                tmp_bytes.push(b'.');
                tmp_bytes.extend_from_slice(&self.file_name_bytes);
                tmp_bytes.extend_from_slice(format!(".tmp.{pid}.{seq}").as_bytes());
                let cand_c = CString::new(tmp_bytes)
                    .map_err(|_| StateError::invalid("Invalid temporary state filename."))?;
                // SAFETY: exclusive private 0600 temp file creation inside anchored `dir_fd`.
                let fd = unsafe {
                    libc::openat(
                        dir_fd,
                        cand_c.as_ptr(),
                        libc::O_WRONLY
                            | libc::O_CREAT
                            | libc::O_EXCL
                            | libc::O_NOFOLLOW
                            | libc::O_CLOEXEC,
                        0o600 as libc::c_uint,
                    )
                };
                if fd >= 0 {
                    // SAFETY: owns freshly created temp FD.
                    let file = unsafe { File::from_raw_fd(fd) };
                    // SAFETY: ensure exact 0600 permissions regardless of umask.
                    if unsafe { libc::fchmod(file.as_raw_fd(), 0o600 as libc::mode_t) } != 0 {
                        let err = io::Error::last_os_error();
                        drop(file);
                        let _ = unsafe { libc::unlinkat(dir_fd, cand_c.as_ptr(), 0) };
                        return Err(StateError::conflict(format!(
                            "Cannot chmod temporary state file: {err}"
                        )));
                    }
                    break (cand_c, file);
                }
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EEXIST) {
                    continue;
                }
                return Err(StateError::conflict(format!(
                    "Cannot create temporary state file: {err}"
                )));
            };

            let write_res = (|| -> io::Result<()> {
                tmp_file.write_all(bytes)?;
                tmp_file.sync_data()?;
                Ok(())
            })();
            drop(tmp_file);

            if let Err(err) = write_res {
                // SAFETY: clean up unlinked temp file on write/sync failure.
                let _ = unsafe { libc::unlinkat(dir_fd, tmp_c.as_ptr(), 0) };
                return Err(StateError::conflict(format!(
                    "Failed writing state checkpoint: {err}"
                )));
            }

            // SAFETY: atomic replacement within the same anchored directory descriptor.
            if unsafe { libc::renameat(dir_fd, tmp_c.as_ptr(), dir_fd, self.file_name_c.as_ptr()) }
                != 0
            {
                let err = io::Error::last_os_error();
                // SAFETY: remove temp file if rename failed.
                let _ = unsafe { libc::unlinkat(dir_fd, tmp_c.as_ptr(), 0) };
                return Err(StateError::conflict(format!(
                    "Failed atomically replacing state checkpoint: {err}"
                )));
            }

            // Durable parent directory metadata sync before lock release.
            self.dir_file.sync_all().map_err(|err| {
                StateError::conflict(format!("Failed syncing state parent directory: {err}"))
            })?;

            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sysinfo::config::{RuleConfig, RuleKind, RuleOp};
    use crate::sysinfo::frame::{
        CollectorKind, Frame, FrameKind, HealthStatus, HostFrame, HostStatus, MetricEntry,
        MetricSource, MetricValue, SCHEMA_NAME, SCHEMA_VERSION, format_utc_rfc3339,
    };
    use crate::sysinfo::rules::{compile_rules, evaluate};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Creates an isolated scratch directory under `extensionalities/sandbox/`.
    fn scratch_dir(label: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../sandbox")
            .join(format!(
                "test-state-unit-{label}-{}-{id}",
                std::process::id()
            ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create state scratch dir");
        std::fs::canonicalize(&dir).unwrap_or(dir)
    }

    /// Verifies locked checkpoint round-trip, contention failure, corrupt-file preservation, and mode/symlink/nlink rejection.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn checkpoint_roundtrip_contention_corruption_and_guards() {
        use std::os::unix::fs::PermissionsExt;

        let dir = scratch_dir("checkpoint");
        let state_path = dir.join("alerts.state.json");

        let rules = compile_rules(&[RuleConfig {
            id: "hot".to_string(),
            name: "GPU hot".to_string(),
            select: "hw:*:L2:temp:*:*:val".to_string(),
            field: "temp_c".to_string(),
            kind: RuleKind::Threshold,
            op: RuleOp::Gt,
            value: serde_json::json!(85.0),
            unit: "C".to_string(),
            immediate: Some(true),
            for_duration: None,
            cooldown: None,
            max_gap: None,
        }])
        .expect("rule compiles");

        let ts = 1_798_118_400_000u64;
        let at = format_utc_rfc3339(ts);
        let frame = Frame {
            schema: SCHEMA_NAME.to_string(),
            schema_version: SCHEMA_VERSION,
            kind: FrameKind::Snapshot,
            at: at.clone(),
            ok: true,
            health: HealthStatus::Ok,
            warnings: Vec::new(),
            error: None,
            hosts: vec![HostFrame {
                id: "local".to_string(),
                collector: CollectorKind::Local,
                status: HostStatus::Ok,
                at: at.clone(),
                boot_id: Some("boot-1".to_string()),
                elapsed_ms: 1,
                metrics: vec![MetricEntry {
                    address: "hw:local:L2:temp:local:gpu0:val".to_string(),
                    field: "temp_c".to_string(),
                    value: Some(MetricValue::Float(91.0)),
                    unit: "celsius".to_string(),
                    unavailable: None,
                    source: MetricSource {
                        provider: "fixture".to_string(),
                        class: "observed".to_string(),
                        scope: None,
                        at,
                        elapsed_ms: Some(1),
                        sample_count: 1,
                        estimated: false,
                        partial: false,
                    },
                }],
                error: None,
            }],
            alerts: Vec::new(),
            run_id: None,
            sequence: None,
            interval_ms: None,
            report: None,
        };

        // 1. Open absent state -> starts empty; evaluate & enqueue pending -> save atomically with 0600.
        let (mut ckpt, mut st) = StateCheckpoint::open(&state_path).expect("open fresh");
        let trs = evaluate(&frame, &rules, &mut st);
        assert_eq!(trs.len(), 1);
        st.enqueue_pending_deliveries(&trs).expect("enqueue");
        ckpt.save(&st).expect("save");

        // Contention while first checkpoint holds lock must fail fast with `state_conflict`!
        let contended = StateCheckpoint::open(&state_path);
        match contended {
            Err(err) => assert_eq!(err.code(), ERR_STATE_CONFLICT),
            Ok(_) => panic!("concurrent open must fail while locked"),
        }
        drop(ckpt);

        let mode = std::fs::metadata(&state_path)
            .expect("meta")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);

        // 2. Reopen and confirm pending delivery survived + acknowledge clears it.
        let (mut ckpt2, mut st2) = StateCheckpoint::open(&state_path).expect("reopen");
        assert_eq!(st2.pending_deliveries().len(), 1);
        assert_eq!(st2.pending_deliveries()[0].event_id, trs[0].id);
        st2.acknowledge_deliveries(&[trs[0].id.clone()]);
        ckpt2.save(&st2).expect("save ack");
        drop(ckpt2);

        let (_ckpt3, st3) = StateCheckpoint::open(&state_path).expect("reopen after ack");
        assert!(st3.pending_deliveries().is_empty());
        drop(_ckpt3);

        // 3. Hardlink (`nlink > 1`) rejected without modifying file.
        let hard = dir.join("hard.state.json");
        std::fs::hard_link(&state_path, &hard).expect("hardlink");
        assert!(StateCheckpoint::open(&state_path).is_err());
        std::fs::remove_file(&hard).expect("unlink hardlink");

        // 4. Broad permissions (`0644`) rejected without modifying file.
        std::fs::set_permissions(&state_path, std::fs::Permissions::from_mode(0o644))
            .expect("chmod");
        assert!(StateCheckpoint::open(&state_path).is_err());
        std::fs::set_permissions(&state_path, std::fs::Permissions::from_mode(0o600))
            .expect("chmod");

        // 5. Corrupt JSON rejected WITHOUT overwriting or replacing the corrupt file!
        let corrupt_bytes = b"{corrupt_state_bytes!!!";
        std::fs::write(&state_path, corrupt_bytes).expect("write corrupt");
        let corrupt_err = match StateCheckpoint::open(&state_path) {
            Err(err) => err,
            Ok(_) => panic!("corrupt state must fail"),
        };
        assert_eq!(corrupt_err.code(), ERR_INVALID_CONFIG);
        assert_eq!(
            std::fs::read(&state_path).expect("read corrupt"),
            corrupt_bytes,
            "corrupt state file must remain completely untouched"
        );

        // 6. Symlink target rejected.
        let sym = dir.join("sym.state.json");
        std::os::unix::fs::symlink(&state_path, &sym).expect("symlink");
        assert!(StateCheckpoint::open(&sym).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
