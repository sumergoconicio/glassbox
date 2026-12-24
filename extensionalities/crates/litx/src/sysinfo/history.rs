//! Module: glassbox-cli `sysinfo` opt-in append-only UTC JSONL history and exclusive segment rotation.
//! File: sysinfo/history.rs.
//! Responsibility: Pre-encode compact single-host `glassbox.sysinfo/v1` snapshots (`<= 1 MiB` including LF, excluding credentials, config, and L5 internals), enforce local anchored `0600` single-link regular storage with nonblocking sibling locking, handle short writes and `sync_data()`, seal torn tails or cap-crossing segments via exclusive UTC/sequence rotation, and provide shared-locked opening-length readers for offline `report`.

use crate::sysinfo::frame::{
    Frame, FrameKind, FrameWarning, HealthStatus, HostFrame, HostStatus, SCHEMA_NAME,
    SCHEMA_VERSION, format_utc_rfc3339, now_utc_unix_ms, sanitize_message,
};
use crate::sysinfo::render::encode_json;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Take, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Maximum permitted byte length for one encoded JSONL history line including trailing LF (`1 MiB`).
pub const MAX_LINE_BYTES: usize = 1_048_576;

/// Bounded buffer size (`64 KiB`) for offline report streaming reads.
const REPORT_READ_BUF_BYTES: usize = 64 * 1024;

/// Maximum sequence suffixes tried when rotating exclusively within the same UTC second.
const MAX_ROTATE_SEQ: u32 = 9_999;

/// Monotonic counter helping synthesize unique default run identifiers within one process.
static RUN_ID_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Recording metadata attached to persisted per-host JSONL lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppendContext<'a> {
    /// Stable run identifier shared across frames recorded in one invocation.
    pub run_id: &'a str,
    /// Monotonic sequence number for the current recording tick.
    pub sequence: u64,
    /// Optional nominal sampling/watch interval in milliseconds when known.
    pub interval_ms: Option<u64>,
}

/// Summary of one [`append_with_context`] call, including any rotation path and non-fatal warnings.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AppendReport {
    /// Number of host JSONL lines written and synced.
    pub lines_written: usize,
    /// Sibling archive path created when rotation occurred (cap or torn tail).
    pub rotated_to: Option<PathBuf>,
    /// Non-fatal warnings (for example `"torn_tail_rotated"`).
    pub warnings: Vec<FrameWarning>,
}

/// Stateful per-invocation recorder that assigns one `run_id` and monotonic `sequence` numbers.
#[derive(Debug, Clone)]
pub struct HistoryRecorder {
    path: PathBuf,
    max_file_bytes: Option<u64>,
    run_id: String,
    next_sequence: u64,
    interval_ms: Option<u64>,
}

impl HistoryRecorder {
    /// Creates a new [`HistoryRecorder`] targeting `path` with optional byte cap and nominal cadence.
    ///
    /// Accepts target `path`, optional `max_file_bytes` (`max_file_mb * 2^20`), and optional
    /// `interval_ms`. Generates a sanitized unique `run_id` for this recording session.
    /// Performs no disk I/O until [`Self::record_frame`] is invoked. Cannot fail.
    pub fn new(path: PathBuf, max_file_bytes: Option<u64>, interval_ms: Option<u64>) -> Self {
        Self {
            path,
            max_file_bytes,
            run_id: generate_run_id(),
            next_sequence: 0,
            interval_ms,
        }
    }

    /// Appends one completed [`Frame`] to the configured history path and advances `sequence`.
    ///
    /// Accepts `&mut self` and `frame: &Frame`.
    /// Returns [`AppendReport`] on success or [`io::Error`] on lock contention, symlink/storage
    /// violation, oversize line, or I/O failure.
    pub fn record_frame(&mut self, frame: &Frame) -> io::Result<AppendReport> {
        let ctx = AppendContext {
            run_id: &self.run_id,
            sequence: self.next_sequence,
            interval_ms: self.interval_ms,
        };
        let report = append_with_context(&self.path, frame, self.max_file_bytes, &ctx)?;
        self.next_sequence = self.next_sequence.saturating_add(1);
        Ok(report)
    }
}

/// Generates a compact deterministic-format run identifier (`run-<pid>-<unix_ms>-<counter>`).
///
/// Accepts no arguments. Returns a sanitized ASCII [`String`]. Performs only a clock read.
pub fn generate_run_id() -> String {
    let seq = RUN_ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("run-{}-{}-{seq}", std::process::id(), now_utc_unix_ms())
}

/// Appends one `glassbox.sysinfo/v1` [`Frame`] to `path` as compact per-host UTC JSONL lines.
///
/// Enforces local anchored storage, `0600` owner-only single-link regular files, nonblocking
/// exclusive sibling locking, `<= 1 MiB` pre-encoded lines excluding L5 internals, short-write
/// completion, `sync_data()`, and exclusive UTC/sequence rotation on torn tails or before crossing
/// `limit` bytes (`max_file_mb * 2^20`).
/// Accepts `path: &Path`, `frame: &Frame`, and optional byte `limit: Option<u64>`.
/// Returns `Ok(())` on success or [`io::Error`] on contention, invalid storage, oversize lines,
/// unsupported platform, or I/O failure.
#[allow(dead_code)]
pub fn append(path: &Path, frame: &Frame, limit: Option<u64>) -> io::Result<()> {
    let fallback_run = frame.run_id.clone().unwrap_or_else(generate_run_id);
    let ctx = AppendContext {
        run_id: &fallback_run,
        sequence: frame.sequence.unwrap_or(0),
        interval_ms: frame.interval_ms,
    };
    let _ = append_with_context(path, frame, limit, &ctx)?;
    Ok(())
}

/// Appends one [`Frame`] with explicit recording context (`run_id`, `sequence`, `interval_ms`).
///
/// Pre-encodes and validates all host lines before opening or mutating disk state.
/// Accepts `path`, `frame`, optional byte cap `limit`, and `ctx`.
/// Returns [`AppendReport`] describing written lines, rotation target, and warnings, or [`io::Error`].
pub fn append_with_context(
    path: &Path,
    frame: &Frame,
    limit: Option<u64>,
    ctx: &AppendContext<'_>,
) -> io::Result<AppendReport> {
    if let Some(0) = limit {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "History segment byte limit must be positive.",
        ));
    }

    let lines = prepare_host_records(frame, ctx)?;
    if lines.is_empty() {
        return Ok(AppendReport::default());
    }

    if let Some(cap) = limit {
        for line in &lines {
            if (line.len() as u64) > cap {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Encoded history line exceeds configured segment size limit.",
                ));
            }
        }
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        unix_impl::append_locked_lines(path, &lines, limit)
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = (path, lines, limit);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Private anchored history recording is unsupported on this platform.",
        ))
    }
}

/// Pre-encodes `frame` into one compact `<= 1 MiB` UTC JSONL line per host (including error rows).
///
/// Strips any `L5` internal metrics (for example ring or poll summaries) and `L3` addresses,
/// attaches `run_id`, `sequence`, and `interval_ms`, and verifies that every line ends with a
/// single LF (`\n`), contains no embedded newlines, and does not exceed [`MAX_LINE_BYTES`].
/// Accepts `frame: &Frame` and `ctx: &AppendContext<'_>`.
/// Returns `Ok(Vec<Vec<u8>>)` on success or `Err(InvalidData)` if any line exceeds `1 MiB` or fails encoding.
pub fn prepare_host_records(frame: &Frame, ctx: &AppendContext<'_>) -> io::Result<Vec<Vec<u8>>> {
    let mut encoded_lines = Vec::with_capacity(frame.hosts.len());

    for host in &frame.hosts {
        let sanitized_host = strip_non_history_metrics(host);
        let host_ok =
            host.error.is_none() && !matches!(host.status, HostStatus::Error | HostStatus::Offline);
        let host_health = match host.status {
            HostStatus::Ok => HealthStatus::Ok,
            HostStatus::Degraded => HealthStatus::Degraded,
            HostStatus::Offline | HostStatus::Skipped | HostStatus::Error => HealthStatus::Unknown,
        };
        let host_warnings: Vec<FrameWarning> = frame
            .warnings
            .iter()
            .filter(|w| w.host.is_none() || w.host.as_deref() == Some(host.id.as_str()))
            .cloned()
            .collect();
        let host_alerts = frame
            .alerts
            .iter()
            .filter(|a| a.host == host.id)
            .cloned()
            .collect();

        let single_host_frame = Frame {
            schema: SCHEMA_NAME.to_string(),
            schema_version: SCHEMA_VERSION,
            kind: FrameKind::Snapshot,
            at: host.at.clone(),
            ok: host_ok,
            health: host_health,
            warnings: host_warnings,
            error: host.error.clone(),
            hosts: vec![sanitized_host],
            alerts: host_alerts,
            run_id: Some(sanitize_message(ctx.run_id)),
            sequence: Some(ctx.sequence),
            interval_ms: ctx.interval_ms,
            report: None,
        };

        let bytes = encode_json(&single_host_frame, false)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;

        if bytes.len() > MAX_LINE_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Encoded history line ({} bytes) exceeds 1 MiB limit.",
                    bytes.len()
                ),
            ));
        }
        if !bytes.ends_with(b"\n") || bytes[..bytes.len() - 1].contains(&b'\n') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Encoded history line is not a single compact LF-terminated JSON line.",
            ));
        }

        encoded_lines.push(bytes);
    }

    Ok(encoded_lines)
}

/// Removes `L5` internal metrics and any `L3` addresses from a [`HostFrame`] prior to disk recording.
///
/// Accepts `host: &HostFrame`. Returns a cloned [`HostFrame`] with disallowed layer entries filtered out.
/// Performs no I/O and cannot fail.
fn strip_non_history_metrics(host: &HostFrame) -> HostFrame {
    let mut cloned = host.clone();
    cloned.metrics.retain(|entry| {
        let layer = entry.address.split(':').nth(2).unwrap_or("");
        !matches!(layer, "L3" | "L5")
    });
    cloned
}

/// Writes `buf` completely to `writer`, looping cleanly across short writes and `EINTR` interruptions.
///
/// Accepts mutable `writer: &mut W` and byte slice `buf: &[u8]`.
/// Returns `Ok(total_bytes_written)` once every byte has been accepted by `writer`.
/// Returns `Err(WriteZero)` if `writer.write` returns `Ok(0)` before completion, or propagates
/// non-interrupted OS write errors.
pub fn write_all_handling_short_writes<W: Write>(writer: &mut W, buf: &[u8]) -> io::Result<usize> {
    let mut written = 0usize;
    while written < buf.len() {
        match writer.write(&buf[written..]) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "History writer returned zero bytes before completing line.",
                ));
            }
            Ok(n) => {
                written += n;
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(written)
}

/// Formats a UTC Unix epoch timestamp as compact `YYYYMMDDTHHMMSSZ` for rotation sibling filenames.
///
/// Accepts `unix_ms: u64`. Returns a 16-byte ASCII timestamp string without colons or dashes.
/// Performs no I/O and cannot fail.
pub(crate) fn format_utc_compact(unix_ms: u64) -> String {
    let rfc = format_utc_rfc3339(unix_ms);
    rfc.chars().filter(|&ch| ch != '-' && ch != ':').collect()
}

/// Builds a rotated sibling filename `<stem>.<YYYYMMDDTHHMMSSZ>.<seq:03><ext>` from `file_name`.
///
/// Accepts original `file_name: &str`, compact UTC stamp `stamp: &str`, and 1-based `seq: u32`.
/// Returns the sibling filename string. Performs no I/O and cannot fail.
pub(crate) fn rotated_sibling_name(file_name: &str, stamp: &str, seq: u32) -> String {
    match file_name.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() && !ext.is_empty() => {
            format!("{stem}.{stamp}.{seq:03}.{ext}")
        }
        _ => format!("{file_name}.{stamp}.{seq:03}"),
    }
}

/// Normalizes a user path lexically to an absolute path without resolving symbolic links,
/// splitting it into `(parent_dir_path, file_name)`.
///
/// Accepts `path: &Path`.
/// Returns `Ok((PathBuf, std::ffi::OsString))` on success, or `Err(InvalidInput)` if the path is
/// empty, escapes filesystem root, or does not end in a normal filename component.
fn split_lexical_path(path: &Path) -> io::Result<(PathBuf, std::ffi::OsString)> {
    if path.as_os_str().is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "History path must not be empty.",
        ));
    }

    let supplied = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };

    let mut normalized = PathBuf::new();
    for component in supplied.components() {
        match component {
            Component::RootDir | Component::Prefix(_) => normalized.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "History path escapes filesystem root.",
                    ));
                }
            }
            Component::Normal(part) => normalized.push(part),
        }
    }

    let file_name = normalized
        .file_name()
        .map(std::ffi::OsStr::to_os_string)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "History path must end in a regular file name.",
            )
        })?;
    let parent = normalized.parent().map(Path::to_path_buf).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "History path has no parent directory.",
        )
    })?;

    Ok((parent, file_name))
}

/// Owned sibling advisory lock guard that explicitly invokes `flock(LOCK_UN)` before closing
/// its file descriptor so concurrent `fork()` windows cannot hold the BSD flock past drop.
pub(crate) struct SiblingLockGuard(File);

#[cfg(any(target_os = "linux", target_os = "macos"))]
impl Drop for SiblingLockGuard {
    /// Explicitly unlocks the sibling advisory flock before dropping the underlying descriptor.
    fn drop(&mut self) {
        use std::os::fd::AsRawFd;
        // SAFETY: `self.0` is an open owned file descriptor holding an advisory BSD flock.
        let _ = unsafe { libc::flock(self.0.as_raw_fd(), libc::LOCK_UN) };
    }
}

/// Bounded buffered reader over one history file up to its opening byte length, holding an
/// optional shared advisory lock for the lifetime of the read.
pub struct ReportReader {
    reader: BufReader<Take<File>>,
    #[allow(dead_code)]
    lock_guard: Option<SiblingLockGuard>,
    opening_len: u64,
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
impl Drop for ReportReader {
    /// Unlocks any fallback shared advisory lock placed on the history file descriptor itself.
    fn drop(&mut self) {
        use std::os::fd::AsRawFd;
        if self.lock_guard.is_none() {
            // SAFETY: underlying file descriptor is open and owned by `self.reader`.
            let _ =
                unsafe { libc::flock(self.reader.get_ref().get_ref().as_raw_fd(), libc::LOCK_UN) };
        }
    }
}

impl ReportReader {
    /// Returns the snapshotted opening byte length of the history file.
    ///
    /// Accepts `&self`. Returns `u64`. Cannot fail.
    #[allow(dead_code)]
    pub fn opening_len(&self) -> u64 {
        self.opening_len
    }
}

impl Read for ReportReader {
    /// Reads bounded bytes up to the file's opening length.
    ///
    /// Accepts `&mut self` and `buf: &mut [u8]`. Returns `io::Result<usize>`.
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.reader.read(buf)
    }
}

impl BufRead for ReportReader {
    /// Returns the internal buffered slice up to the file's opening length.
    ///
    /// Accepts `&mut self`. Returns `io::Result<&[u8]>`.
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        self.reader.fill_buf()
    }

    /// Marks `amt` bytes as consumed from the internal buffer.
    ///
    /// Accepts `&mut self` and `amt: usize`. Returns `()`.
    fn consume(&mut self, amt: usize) {
        self.reader.consume(amt);
    }
}

/// Opens a history JSONL file offline for `glassbox sysinfo report`, snapshotting its opening
/// byte length under a shared advisory lock when available and rejecting symlinks.
///
/// Accepts `path: &Path`.
/// Returns [`ReportReader`] bounded to `opening_len` bytes on success, or [`io::Error`] if the
/// path is missing, is a symlink, is not a regular file, or cannot be opened/locked.
pub fn open_for_report(path: &Path) -> io::Result<ReportReader> {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        unix_impl::open_for_report_unix(path)
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let meta = std::fs::symlink_metadata(path)?;
        if meta.file_type().is_symlink() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Symbolic-link history path rejected.",
            ));
        }
        if !meta.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "History path is not a regular file.",
            ));
        }
        let file = File::open(path)?;
        let opening_len = file.metadata()?.len();
        Ok(ReportReader {
            reader: BufReader::with_capacity(REPORT_READ_BUF_BYTES, file.take(opening_len)),
            lock_guard: None,
            opening_len,
        })
    }
}

/// Unix-specific anchored descriptor walk, local-storage check, sibling `flock`, `0600`/`O_APPEND`,
/// torn-tail detection, and exclusive no-replace rotation.
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod unix_impl {
    use super::*;
    use std::ffi::{CStr, CString};
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::ffi::OsStrExt;

    /// Opens one single-component child directory relative to an anchored parent FD without following symlinks.
    ///
    /// Accepts `parent_fd: i32` and `name: &CStr`. Returns an owned directory [`File`] or [`io::Error`].
    fn open_dir_at(parent_fd: i32, name: &CStr) -> io::Result<File> {
        // SAFETY: `parent_fd` is a valid anchored directory FD and `name` is NUL-terminated.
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
            // SAFETY: owns the freshly returned unique descriptor.
            Ok(unsafe { File::from_raw_fd(fd) })
        }
    }

    /// Maps anchored `openat` directory errors (`ELOOP`/`ENOTDIR`) to clear symlink/non-dir `InvalidInput`.
    ///
    /// Accepts `parent_fd`, `name`, display `walked` path, and raw `error`. Returns classified [`io::Error`].
    fn classify_dir_open_error(
        parent_fd: i32,
        name: &CStr,
        walked: &Path,
        error: io::Error,
    ) -> io::Error {
        match error.raw_os_error() {
            Some(libc::ELOOP) => io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "symbolic-link history path component rejected: {}",
                    walked.display()
                ),
            ),
            Some(libc::ENOTDIR) => {
                let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
                // SAFETY: `parent_fd` is valid and `name` is NUL-terminated.
                let is_symlink = unsafe {
                    libc::fstatat(
                        parent_fd,
                        name.as_ptr(),
                        st.as_mut_ptr(),
                        libc::AT_SYMLINK_NOFOLLOW,
                    ) == 0
                        && (st.assume_init().st_mode & libc::S_IFMT) == libc::S_IFLNK
                };
                if is_symlink {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "symbolic-link history path component rejected: {}",
                            walked.display()
                        ),
                    )
                } else {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "history path component is not a directory: {}",
                            walked.display()
                        ),
                    )
                }
            }
            _ => error,
        }
    }

    /// Resolves macOS root-owned OS symlinks (`/var -> private/var`, `/tmp -> private/tmp`) atomically.
    ///
    /// Accepts `root_fd`, component `part`, and `name`. Returns `Ok(Some(File))` for verified OS
    /// root symlinks, `Ok(None)` for all other symlinks, or OS error.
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
        // SAFETY: `root_fd` is an open `/` descriptor and `name` is NUL-terminated.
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

    /// Walks an absolute directory path from `/` via `O_NOFOLLOW`, optionally creating missing `0700` components.
    ///
    /// Accepts `path: &Path` and `create_missing: bool`. Returns the anchored directory [`File`].
    /// Rejects any symlink or non-directory component with `InvalidInput`.
    fn open_anchored_parent(path: &Path, create_missing: bool) -> io::Result<File> {
        let root_c = CString::new("/").expect("static root");
        // SAFETY: opens `/` with `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`.
        let root_fd = unsafe {
            libc::open(
                root_c.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if root_fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: owns freshly opened root descriptor.
        let mut current = unsafe { File::from_raw_fd(root_fd) };
        let mut walked = PathBuf::from("/");
        #[cfg(target_os = "macos")]
        let mut at_root = true;

        for component in path.components() {
            match component {
                Component::RootDir | Component::CurDir => continue,
                Component::ParentDir | Component::Prefix(_) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "Unnormalized history directory path rejected.",
                    ));
                }
                Component::Normal(part) => {
                    walked.push(part);
                    let name = CString::new(part.as_bytes()).map_err(|_| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "NUL byte in history path component.",
                        )
                    })?;
                    let next = match open_dir_at(current.as_raw_fd(), &name) {
                        Ok(handle) => handle,
                        Err(err) if create_missing && err.raw_os_error() == Some(libc::ENOENT) => {
                            // SAFETY: `current` is an open directory FD and `name` is NUL-terminated.
                            let rc = unsafe {
                                libc::mkdirat(
                                    current.as_raw_fd(),
                                    name.as_ptr(),
                                    0o700 as libc::mode_t,
                                )
                            };
                            let created_by_us = if rc == 0 {
                                true
                            } else {
                                let mk_err = io::Error::last_os_error();
                                if mk_err.raw_os_error() == Some(libc::EEXIST) {
                                    false
                                } else {
                                    return Err(mk_err);
                                }
                            };
                            let handle = open_dir_at(current.as_raw_fd(), &name).map_err(|e| {
                                classify_dir_open_error(current.as_raw_fd(), &name, &walked, e)
                            })?;
                            if created_by_us {
                                // SAFETY: restores 0700 directly on our newly created directory FD.
                                if unsafe {
                                    libc::fchmod(handle.as_raw_fd(), 0o700 as libc::mode_t)
                                } != 0
                                {
                                    return Err(io::Error::last_os_error());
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
                            )? {
                                Some(handle) => handle,
                                None => {
                                    return Err(classify_dir_open_error(
                                        current.as_raw_fd(),
                                        &name,
                                        &walked,
                                        err,
                                    ));
                                }
                            }
                        }
                        Err(err) => {
                            return Err(classify_dir_open_error(
                                current.as_raw_fd(),
                                &name,
                                &walked,
                                err,
                            ));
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

    /// Rejects known remote/network filesystems on the anchored directory FD via `fstatfs`.
    ///
    /// Accepts `dir_fd: i32`. Returns `Ok(())` on local storage or `Err(PermissionDenied)` on
    /// network/remote mounts (such as NFS, SMB/CIFS, AFS, Ceph, 9P, or autofs).
    fn verify_local_storage(dir_fd: i32) -> io::Result<()> {
        let mut sfs = std::mem::MaybeUninit::<libc::statfs>::uninit();
        // SAFETY: `dir_fd` is an open directory FD and `sfs` is writable.
        if unsafe { libc::fstatfs(dir_fd, sfs.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `fstatfs` succeeded.
        let sfs = unsafe { sfs.assume_init() };

        #[cfg(target_os = "linux")]
        {
            let ftype = sfs.f_type as u64;
            const REMOTE_MAGICS: &[u64] = &[
                0x6969,     // NFS_SUPER_MAGIC
                0x517B,     // SMB_SUPER_MAGIC
                0xFE534D42, // SMB2_SUPER_MAGIC
                0xFF534D42, // CIFS_SUPER_MAGIC
                0x564C,     // NCP_SUPER_MAGIC
                0x5346414F, // AFS_SUPER_MAGIC
                0x00C36400, // CEPH_SUPER_MAGIC
                0x0BD00BD0, // LUSTRE_SUPER_MAGIC
                0x01021997, // V9FS_MAGIC
                0x0187,     // AUTOFS_SUPER_MAGIC
                0x73757245, // CODA_SUPER_MAGIC
                0x7461636F, // OCFS2_SUPER_MAGIC
            ];
            if REMOTE_MAGICS.contains(&ftype) {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "History recording requires local storage; remote or network filesystem rejected.",
                ));
            }
        }

        #[cfg(target_os = "macos")]
        {
            if (sfs.f_flags & (libc::MNT_LOCAL as u32)) == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "History recording requires local storage; non-local filesystem rejected.",
                ));
            }
        }

        Ok(())
    }

    /// Validates via `fstat` that an open FD is a regular, single-link, owner-only (`0600`) file.
    ///
    /// Accepts `fd: i32` and `label: &str`. Returns `Ok(libc::stat)` on success or an `io::Error`
    /// describing the violated security invariant.
    fn validate_private_regular_file(fd: i32, label: &str) -> io::Result<libc::stat> {
        let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `fd` is an open file descriptor and `st` is writable.
        if unsafe { libc::fstat(fd, st.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `fstat` succeeded.
        let st = unsafe { st.assume_init() };
        if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{label} must be a regular file."),
            ));
        }
        // SAFETY: `geteuid` has no preconditions.
        let euid = unsafe { libc::geteuid() };
        if st.st_uid != euid {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("{label} must be owned by the current user."),
            ));
        }
        if (st.st_mode & 0o077) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("{label} must have owner-only permissions (0600)."),
            ));
        }
        if u64::from(st.st_nlink) != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{label} must be a single-link regular file (nlink == 1)."),
            ));
        }
        Ok(st)
    }

    /// Opens or creates the stable sibling lock file `.<filename>.lock` and acquires `LOCK_EX | LOCK_NB`.
    ///
    /// Accepts `dir_fd: i32` and target `file_name: &std::ffi::OsStr`.
    /// Returns a [`SiblingLockGuard`] that explicitly calls `flock(LOCK_UN)` on drop before closing
    /// the descriptor, or `WouldBlock` on contention.
    fn acquire_exclusive_sibling_lock(
        dir_fd: i32,
        file_name: &std::ffi::OsStr,
    ) -> io::Result<SiblingLockGuard> {
        let mut lock_bytes = Vec::with_capacity(file_name.len() + 6);
        lock_bytes.push(b'.');
        lock_bytes.extend_from_slice(file_name.as_bytes());
        lock_bytes.extend_from_slice(b".lock");
        let lock_c = CString::new(lock_bytes).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "NUL byte in history lock filename.",
            )
        })?;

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
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Symbolic-link history lock file rejected.",
                ));
            }
            return Err(err);
        }
        // SAFETY: owns the newly opened lock file descriptor.
        let lock_file = unsafe { File::from_raw_fd(fd) };
        let _ = validate_private_regular_file(lock_file.as_raw_fd(), "History lock file")?;

        // SAFETY: nonblocking exclusive BSD flock on open file description.
        if unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::WouldBlock {
                return Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "History file is locked by another writer.",
                ));
            }
            return Err(err);
        }
        Ok(SiblingLockGuard(lock_file))
    }

    /// Creates a brand-new `0600` regular history segment with `O_CREAT | O_EXCL | O_APPEND | O_NOFOLLOW`.
    ///
    /// Accepts `dir_fd: i32` and `file_c: &CStr`. Returns the open [`File`] or [`io::Error`].
    fn create_fresh_segment(dir_fd: i32, file_c: &CStr) -> io::Result<File> {
        // SAFETY: exclusive private creation relative to anchored directory FD.
        let fd = unsafe {
            libc::openat(
                dir_fd,
                file_c.as_ptr(),
                libc::O_RDWR
                    | libc::O_CREAT
                    | libc::O_EXCL
                    | libc::O_APPEND
                    | libc::O_NOFOLLOW
                    | libc::O_CLOEXEC,
                0o600 as libc::c_uint,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: owns the freshly created descriptor.
        let file = unsafe { File::from_raw_fd(fd) };
        // Ensure exact 0600 even under restrictive umask (never widens).
        // SAFETY: valid owned regular file FD.
        if unsafe { libc::fchmod(file.as_raw_fd(), 0o600 as libc::mode_t) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(file)
    }

    /// Reads the final byte of an existing non-empty file via `pread` without altering the file offset.
    ///
    /// Accepts `fd: i32` and `size: u64` (`> 0`). Returns `Ok(u8)` or [`io::Error`].
    fn read_last_byte(fd: i32, size: u64) -> io::Result<u8> {
        let mut byte = [0u8; 1];
        let offset = libc::off_t::try_from(size - 1).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "History file offset overflow.")
        })?;
        // SAFETY: reads 1 byte from valid open FD at `size - 1`.
        let n = unsafe { libc::pread(fd, byte.as_mut_ptr().cast(), 1, offset) };
        if n < 0 {
            Err(io::Error::last_os_error())
        } else if n == 0 {
            Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Unexpected EOF reading history file tail.",
            ))
        } else {
            Ok(byte[0])
        }
    }

    /// Moves `file_c` to a unique UTC/sequence sibling exclusively (`linkat` + `unlinkat` + `fsync(dir)`).
    ///
    /// Never overwrites, truncates, or deletes an existing sibling segment.
    /// Accepts `dir_fd`, `parent_path`, `file_c`, and `file_name_str`.
    /// Returns the rotated sibling [`PathBuf`] on success or [`io::Error`].
    fn rotate_exclusively(
        dir_fd: i32,
        parent_path: &Path,
        file_c: &CStr,
        file_name_str: &str,
    ) -> io::Result<PathBuf> {
        let stamp = format_utc_compact(now_utc_unix_ms());
        for seq in 1..=MAX_ROTATE_SEQ {
            let candidate = rotated_sibling_name(file_name_str, &stamp, seq);
            let cand_c = CString::new(candidate.as_bytes()).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Invalid rotated segment filename.",
                )
            })?;
            // SAFETY: `linkat` atomically fails with EEXIST if `cand_c` already exists.
            let link_rc =
                unsafe { libc::linkat(dir_fd, file_c.as_ptr(), dir_fd, cand_c.as_ptr(), 0) };
            if link_rc == 0 {
                // Detach original active name now that the rotated link is durably established.
                // SAFETY: `file_c` is the active segment currently held under exclusive lock.
                if unsafe { libc::unlinkat(dir_fd, file_c.as_ptr(), 0) } != 0 {
                    return Err(io::Error::last_os_error());
                }
                // SAFETY: sync parent directory entries before returning.
                let _ = unsafe { libc::fsync(dir_fd) };
                return Ok(parent_path.join(candidate));
            }
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EEXIST) {
                continue;
            }
            return Err(err);
        }

        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "Exhausted exclusive rotation sequence numbers within current UTC second.",
        ))
    }

    /// Executes the full locked validation, torn-tail/cap rotation, short-write append, and `sync_data()`.
    ///
    /// Accepts `path`, pre-encoded `lines`, and optional byte `limit`.
    /// Returns [`AppendReport`] or [`io::Error`].
    pub(super) fn append_locked_lines(
        path: &Path,
        lines: &[Vec<u8>],
        limit: Option<u64>,
    ) -> io::Result<AppendReport> {
        let (parent_path, file_name) = split_lexical_path(path)?;
        let file_name_str = file_name.to_str().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "History filename must be valid UTF-8.",
            )
        })?;
        let file_c = CString::new(file_name.as_bytes()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "NUL byte in history filename.")
        })?;

        let dir_file = open_anchored_parent(&parent_path, true)?;
        let dir_fd = dir_file.as_raw_fd();
        verify_local_storage(dir_fd)?;

        let _lock_guard = acquire_exclusive_sibling_lock(dir_fd, &file_name)?;

        let mut report = AppendReport::default();
        let mut need_dir_sync = false;

        // Open existing active segment without creating first so we can inspect & validate it.
        // SAFETY: anchored openat without following symlinks.
        let open_fd = unsafe {
            libc::openat(
                dir_fd,
                file_c.as_ptr(),
                libc::O_RDWR | libc::O_APPEND | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };

        let (mut active_file, mut current_size) = if open_fd >= 0 {
            // SAFETY: owns the opened descriptor.
            let existing = unsafe { File::from_raw_fd(open_fd) };
            let st = validate_private_regular_file(existing.as_raw_fd(), "History file")?;
            let size = u64::try_from(st.st_size).unwrap_or(0);

            if size > 0 {
                let last_byte = read_last_byte(existing.as_raw_fd(), size)?;
                if last_byte != b'\n' {
                    let _ = existing.sync_data();
                    drop(existing);
                    let rotated = rotate_exclusively(dir_fd, &parent_path, &file_c, file_name_str)?;
                    report.rotated_to = Some(rotated);
                    report.warnings.push(FrameWarning {
                        code: "torn_tail_rotated".to_string(),
                        message: "Detected interrupted trailing line without LF; rotated damaged segment before appending.".to_string(),
                        host: None,
                    });
                    let fresh = create_fresh_segment(dir_fd, &file_c)?;
                    need_dir_sync = true;
                    (fresh, 0u64)
                } else {
                    (existing, size)
                }
            } else {
                (existing, 0u64)
            }
        } else {
            let err = io::Error::last_os_error();
            match err.raw_os_error() {
                Some(libc::ENOENT) => {
                    let fresh = create_fresh_segment(dir_fd, &file_c)?;
                    need_dir_sync = true;
                    (fresh, 0u64)
                }
                Some(libc::ELOOP) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "Symbolic-link history file rejected.",
                    ));
                }
                _ => return Err(err),
            }
        };

        for line in lines {
            let line_len = line.len() as u64;
            if let Some(cap) = limit
                && current_size > 0
                && current_size.saturating_add(line_len) > cap
            {
                active_file.sync_data()?;
                drop(active_file);
                let rotated = rotate_exclusively(dir_fd, &parent_path, &file_c, file_name_str)?;
                report.rotated_to = Some(rotated);
                active_file = create_fresh_segment(dir_fd, &file_c)?;
                current_size = 0;
                need_dir_sync = true;
            }

            let written = write_all_handling_short_writes(&mut active_file, line)?;
            current_size = current_size.saturating_add(written as u64);
            report.lines_written += 1;
        }

        active_file.sync_data()?;
        if need_dir_sync {
            let _ = dir_file.sync_all();
        }
        Ok(report)
    }

    /// Opens an existing history file read-only without following symlinks, acquires a shared lock
    /// when available, and snapshots its opening byte length for bounded offline reading.
    ///
    /// Accepts `path: &Path`. Returns [`ReportReader`] or [`io::Error`].
    pub(super) fn open_for_report_unix(path: &Path) -> io::Result<ReportReader> {
        let (parent_path, file_name) = split_lexical_path(path)?;
        let file_c = CString::new(file_name.as_bytes()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "NUL byte in history filename.")
        })?;

        let dir_file = open_anchored_parent(&parent_path, false)?;
        let dir_fd = dir_file.as_raw_fd();

        // Try acquiring a shared advisory lock on the sibling `.lock` file if it already exists.
        let mut lock_bytes = Vec::with_capacity(file_name.len() + 6);
        lock_bytes.push(b'.');
        lock_bytes.extend_from_slice(file_name.as_bytes());
        lock_bytes.extend_from_slice(b".lock");
        let lock_guard = if let Ok(lock_c) = CString::new(lock_bytes) {
            // SAFETY: read-only non-creating openat without following symlinks.
            let lfd = unsafe {
                libc::openat(
                    dir_fd,
                    lock_c.as_ptr(),
                    libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                )
            };
            if lfd >= 0 {
                // SAFETY: owns opened lock descriptor.
                let lfile = unsafe { File::from_raw_fd(lfd) };
                // SAFETY: shared nonblocking advisory flock.
                if unsafe { libc::flock(lfile.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) } != 0 {
                    let err = io::Error::last_os_error();
                    if err.kind() == io::ErrorKind::WouldBlock {
                        return Err(io::Error::new(
                            io::ErrorKind::WouldBlock,
                            "History file is exclusively locked by an active writer.",
                        ));
                    }
                }
                Some(SiblingLockGuard(lfile))
            } else {
                None
            }
        } else {
            None
        };

        // Open target history file without following symlinks.
        // SAFETY: anchored read-only openat with O_NOFOLLOW | O_CLOEXEC.
        let fd = unsafe {
            libc::openat(
                dir_fd,
                file_c.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ELOOP) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Symbolic-link history file rejected.",
                ));
            }
            return Err(err);
        }
        // SAFETY: owns opened target file descriptor.
        let file = unsafe { File::from_raw_fd(fd) };

        let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `file` is an open FD and `st` is writable.
        if unsafe { libc::fstat(file.as_raw_fd(), st.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `fstat` succeeded.
        let st = unsafe { st.assume_init() };
        if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "History path is not a regular file.",
            ));
        }

        // If no sibling lock existed (e.g., rotated segment), place a best-effort shared lock on the file itself.
        if lock_guard.is_none() {
            // SAFETY: best-effort nonblocking shared flock on read-only history FD.
            if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) } != 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::WouldBlock {
                    return Err(io::Error::new(
                        io::ErrorKind::WouldBlock,
                        "History file is exclusively locked by an active writer.",
                    ));
                }
            }
        }

        let opening_len = u64::try_from(st.st_size).unwrap_or(0);
        Ok(ReportReader {
            reader: BufReader::with_capacity(REPORT_READ_BUF_BYTES, file.take(opening_len)),
            lock_guard,
            opening_len,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sysinfo::frame::{CollectorKind, MetricEntry, MetricSource, MetricValue};

    /// Creates a unique isolated scratch directory under `extensionalities/sandbox/`.
    ///
    /// Accepts `label: &str`. Returns [`PathBuf`]. Panics on I/O failure.
    fn scratch_dir(label: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../sandbox")
            .join(format!(
                "test-history-unit-{label}-{}-{id}",
                std::process::id()
            ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create unit scratch dir");
        std::fs::canonicalize(&dir).unwrap_or(dir)
    }

    /// Builds a minimal single-host [`Frame`] with a power metric and an L5 metric to verify stripping.
    ///
    /// Accepts `watts: f64` and `at: &str`. Returns [`Frame`]. Cannot fail.
    fn sample_frame(watts: f64, at: &str) -> Frame {
        let src = MetricSource {
            provider: "fixture".to_string(),
            class: "observed".to_string(),
            scope: Some("package".to_string()),
            at: at.to_string(),
            elapsed_ms: Some(1),
            sample_count: 1,
            estimated: false,
            partial: false,
        };
        Frame {
            schema: SCHEMA_NAME.to_string(),
            schema_version: SCHEMA_VERSION,
            kind: FrameKind::Snapshot,
            at: at.to_string(),
            ok: true,
            health: HealthStatus::Ok,
            warnings: Vec::new(),
            error: None,
            hosts: vec![HostFrame {
                id: "local".to_string(),
                collector: CollectorKind::Local,
                status: HostStatus::Ok,
                at: at.to_string(),
                boot_id: Some("boot-1".to_string()),
                elapsed_ms: 2,
                metrics: vec![
                    MetricEntry {
                        address: "hw:local:L2:power:local:rapl0:val".to_string(),
                        field: "watts".to_string(),
                        value: Some(MetricValue::Float(watts)),
                        unit: "watts".to_string(),
                        unavailable: None,
                        source: src.clone(),
                    },
                    MetricEntry {
                        address: "hw:local:L5:mem:local:agg:ring".to_string(),
                        field: "slots_used".to_string(),
                        value: Some(MetricValue::Uint(3)),
                        unit: "count".to_string(),
                        unavailable: None,
                        source: src,
                    },
                ],
                error: None,
            }],
            alerts: Vec::new(),
            run_id: None,
            sequence: None,
            interval_ms: None,
            report: None,
        }
    }

    /// Verifies `write_all_handling_short_writes` loops cleanly over partial chunks, retries EINTR, and errors on WriteZero.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn short_write_loop_and_write_zero_handling() {
        struct ShortWriter {
            buf: Vec<u8>,
            calls: usize,
            max_chunk: usize,
        }
        impl Write for ShortWriter {
            fn write(&mut self, data: &[u8]) -> io::Result<usize> {
                self.calls += 1;
                if self.calls == 2 {
                    return Err(io::Error::new(
                        io::ErrorKind::Interrupted,
                        "simulated EINTR",
                    ));
                }
                let take = data.len().min(self.max_chunk);
                self.buf.extend_from_slice(&data[..take]);
                Ok(take)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let payload = b"{\"schema\":\"glassbox.sysinfo/v1\"}\n";
        let mut sw = ShortWriter {
            buf: Vec::new(),
            calls: 0,
            max_chunk: 7,
        };
        let written =
            write_all_handling_short_writes(&mut sw, payload).expect("completes short writes");
        assert_eq!(written, payload.len());
        assert_eq!(sw.buf, payload);
        assert!(sw.calls >= 5);

        struct ZeroWriter;
        impl Write for ZeroWriter {
            fn write(&mut self, _data: &[u8]) -> io::Result<usize> {
                Ok(0)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let err = write_all_handling_short_writes(&mut ZeroWriter, b"abc").expect_err("zero fails");
        assert_eq!(err.kind(), io::ErrorKind::WriteZero);
    }

    /// Verifies `prepare_host_records` strips L5 internals, attaches metadata, and rejects `> 1 MiB` lines.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn prepare_records_strips_l5_and_enforces_1mib_cap() {
        let frame = sample_frame(100.0, "2026-12-24T12:00:00Z");
        let ctx = AppendContext {
            run_id: "run-test-1",
            sequence: 7,
            interval_ms: Some(5_000),
        };
        let lines = prepare_host_records(&frame, &ctx).expect("encodes cleanly");
        assert_eq!(lines.len(), 1);
        let parsed: Frame = serde_json::from_slice(&lines[0]).expect("valid json");
        assert_eq!(parsed.run_id.as_deref(), Some("run-test-1"));
        assert_eq!(parsed.sequence, Some(7));
        assert_eq!(parsed.interval_ms, Some(5_000));
        assert_eq!(parsed.hosts[0].metrics.len(), 1);
        assert!(parsed.hosts[0].metrics[0].address.contains(":L2:power:"));

        // Exceed 1 MiB with many metrics.
        let mut huge = sample_frame(100.0, "2026-12-24T12:00:00Z");
        let template = huge.hosts[0].metrics[0].clone();
        for i in 0..6_000 {
            let mut m = template.clone();
            m.field = format!("field_{i:05}");
            huge.hosts[0].metrics.push(m);
        }
        let err = prepare_host_records(&huge, &ctx).expect_err("oversize line must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    /// Verifies exact cap vs `cap + 1` rotation, torn-tail preservation, and symlink/mode/nlink rejection.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn unix_exact_cap_rotation_torn_tail_and_storage_guards() {
        use std::os::unix::fs::PermissionsExt;

        let dir = scratch_dir("rotation");
        let log_path = dir.join("sysinfo.jsonl");
        let frame = sample_frame(100.0, "2026-12-24T12:00:00Z");
        let ctx = AppendContext {
            run_id: "run-cap",
            sequence: 0,
            interval_ms: Some(1_000),
        };
        let encoded_len = prepare_host_records(&frame, &ctx).expect("encode")[0].len() as u64;

        // Exact cap = 2 * encoded_len -> two appends fit with zero rotation.
        let cap = encoded_len * 2;
        let r1 = append_with_context(&log_path, &frame, Some(cap), &ctx).expect("append 1");
        assert!(r1.rotated_to.is_none());
        let mode = std::fs::metadata(&log_path)
            .expect("meta")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);

        let r2 =
            append_with_context(&log_path, &frame, Some(cap), &ctx).expect("append 2 exact cap");
        assert!(r2.rotated_to.is_none(), "exact cap must NOT rotate");
        assert_eq!(std::fs::metadata(&log_path).expect("meta").len(), cap);

        // Next append crosses cap (cap + encoded_len > cap) -> rotates exclusively without losing bytes.
        let r3 = append_with_context(&log_path, &frame, Some(cap), &ctx).expect("append 3 rotates");
        let rotated_path = r3.rotated_to.expect("must rotate when exceeding cap");
        assert_eq!(
            std::fs::metadata(&rotated_path).expect("rot meta").len(),
            cap
        );
        assert_eq!(
            std::fs::metadata(&log_path).expect("active meta").len(),
            encoded_len
        );

        // Torn tail (no trailing LF) -> rotated with warning, old bytes preserved untouched.
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&log_path)
            .expect("open append");
        f.write_all(b"{\"partial_fragment\":true")
            .expect("write torn fragment");
        drop(f);

        let r4 =
            append_with_context(&log_path, &frame, None, &ctx).expect("append after torn tail");
        let torn_rot = r4.rotated_to.expect("torn tail must rotate");
        assert!(r4.warnings.iter().any(|w| w.code == "torn_tail_rotated"));
        let torn_bytes = std::fs::read(&torn_rot).expect("read torn segment");
        assert!(torn_bytes.ends_with(b"{\"partial_fragment\":true"));
        assert_eq!(
            std::fs::metadata(&log_path).expect("fresh active").len(),
            encoded_len
        );

        // Hardlink (`nlink > 1`) rejected.
        let hardlink = dir.join("hardlink.jsonl");
        std::fs::hard_link(&log_path, &hardlink).expect("create hardlink");
        let nlink_err = append(&log_path, &frame, None).expect_err("nlink > 1 must fail");
        assert_eq!(nlink_err.kind(), io::ErrorKind::InvalidInput);
        std::fs::remove_file(&hardlink).expect("remove hardlink");

        // Broad permissions (`0644`) rejected.
        std::fs::set_permissions(&log_path, std::fs::Permissions::from_mode(0o644)).expect("chmod");
        let mode_err = append(&log_path, &frame, None).expect_err("0644 must fail");
        assert_eq!(mode_err.kind(), io::ErrorKind::PermissionDenied);

        // Symlink target rejected.
        let sym = dir.join("sym.jsonl");
        std::os::unix::fs::symlink(&log_path, &sym).expect("symlink");
        let sym_err = append(&sym, &frame, None).expect_err("symlink must fail");
        assert_eq!(sym_err.kind(), io::ErrorKind::InvalidInput);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Regression test for `final-history-flock-survives-guard-drop`: dropping [`SiblingLockGuard`]
    /// explicitly invokes `flock(LOCK_UN)` BEFORE close so a duplicated open file description
    /// (as occurs across a concurrent `fork()`) does NOT keep the lock held.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn final_history_sibling_lock_guard_unlocks_before_close_across_dup() {
        use std::os::fd::AsRawFd;

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../sandbox")
            .join(format!("history-flock-unlock-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let lock_path = dir.join(".sample.jsonl.lock");

        let lock_file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .expect("open lock file");
        // SAFETY: acquire exclusive nonblocking BSD flock on owned file descriptor.
        assert_eq!(
            unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
            0
        );
        // Duplicate the open file description (same semantics as concurrent `fork()` inheriting the FD).
        let dup_held = lock_file.try_clone().expect("dup open file description");
        let guard = SiblingLockGuard(lock_file);

        // While guard is live, an independent open description cannot lock.
        let probe = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&lock_path)
            .expect("open probe");
        assert_ne!(
            unsafe { libc::flock(probe.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
            0,
            "lock must be contended while guard is held"
        );

        // Drop guard while `dup_held` remains open -> explicit `LOCK_UN` releases the BSD flock!
        drop(guard);
        assert_eq!(
            unsafe { libc::flock(probe.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
            0,
            "SiblingLockGuard::drop must explicitly call LOCK_UN so dup/fork cannot hold the flock"
        );
        let _ = unsafe { libc::flock(probe.as_raw_fd(), libc::LOCK_UN) };
        drop(dup_held);
        drop(probe);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
