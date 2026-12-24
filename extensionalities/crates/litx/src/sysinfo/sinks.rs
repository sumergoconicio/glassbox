//! Module: glassbox-cli `sysinfo` alert transition sinks (`--alert-dir`, `--on-alert`, `--webhook-url`) and bounded worker.
//! File: sysinfo/sinks.rs.
//! Responsibility: Publish immutable private (`0700`/`0600`) transition JSON files under `--alert-dir` with byte-identical crash replay, invoke opt-in absolute `--on-alert` executables without a shell in a clean minimal environment with hard 2s process-group kill/reap, POST JSON transitions to `--webhook-url` via `net_policy::Role::Webhook` with isolated `webhook_token_env` credentials, and provide a 1-worker 32-slot bounded `DeliveryWorker`.

use crate::calc::net_policy::{WEBHOOK_TIMEOUT, deliver_webhook_json};
use crate::sysinfo::frame::{
    ERR_DELIVERY_FAILED, ERR_MISSING_CREDENTIAL, ERR_POLICY_DENIED, ERR_PUBLICATION_FAILED, Frame,
    sanitize_message,
};
use crate::sysinfo::render::encode_json;
use crate::sysinfo::rules::Transition;
use crate::sysinfo::ssh::terminate_and_reap_child;
use std::collections::VecDeque;
use std::fmt;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Maximum permitted byte size for one immutable alert transition JSON file (`256 KiB`).
pub const MAX_ALERT_FILE_BYTES: usize = 256 * 1024;

/// Maximum input payload bytes passed to `--on-alert` stdin or `--webhook-url` POST (`64 KiB`).
pub const MAX_SINK_INPUT_BYTES: usize = 64 * 1024;

/// Maximum stdout/stderr bytes drained from an `--on-alert` child process (`8 KiB`).
pub const MAX_SINK_OUTPUT_BYTES: usize = 8 * 1024;

/// Hard per-delivery timeout for `--on-alert` and `--webhook-url` (`2s`).
pub const SINK_DELIVERY_TIMEOUT: Duration = Duration::from_secs(2);

/// Maximum number of queued transition events in the bounded [`DeliveryWorker`] (`32`).
pub const MAX_DELIVERY_QUEUE: usize = 32;

/// Non-serializable, redacted secret token wrapper (never prints raw secret values in `Debug`).
struct SecretBearerToken(String);

impl fmt::Debug for SecretBearerToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SecretBearerToken([REDACTED])")
    }
}

impl SecretBearerToken {
    fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

/// Active opt-in transition delivery sink configuration (`--alert-dir`, `--on-alert`, `--webhook-url`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AlertSinks {
    /// Optional private directory receiving one immutable `<event_id>.json` per transition.
    pub alert_dir: Option<PathBuf>,
    /// Optional validated absolute executable invoked directly (no shell) with JSON stdin.
    pub on_alert: Option<PathBuf>,
    /// Optional validated local/private webhook URL receiving JSON POST transition payloads.
    pub webhook_url: Option<String>,
    /// Optional environment variable name from active `--rules` `sysinfo.json` supplying bearer auth.
    pub webhook_token_env: Option<String>,
    /// True only when an encrypted local Tailscale egress path is verified.
    pub verified_tailnet: bool,
}

impl AlertSinks {
    /// Reports whether at least one explicit alert delivery sink is configured.
    ///
    /// Accepts `&self`. Returns `bool`. Performs no I/O and cannot fail.
    pub fn has_any(&self) -> bool {
        self.alert_dir.is_some() || self.on_alert.is_some() || self.webhook_url.is_some()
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
    /// Configured `webhook_token_env` environment variable was missing or empty.
    MissingCredential(String),
    /// Webhook destination or redirect was rejected by `net_policy::Role::Webhook`.
    PolicyDenied(String),
    /// Bounded delivery queue overflow, command/webhook timeout, or delivery failure.
    Delivery(String),
}

impl SinkError {
    /// Returns the stable `glassbox.sysinfo/v1` wire error code for this sink failure.
    ///
    /// Accepts `&self`. Returns a stable error code string. Cannot fail.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Collision(_) | Self::Publication(_) | Self::Unsupported(_) => {
                ERR_PUBLICATION_FAILED
            }
            Self::MissingCredential(_) => ERR_MISSING_CREDENTIAL,
            Self::PolicyDenied(_) => ERR_POLICY_DENIED,
            Self::Delivery(_) => ERR_DELIVERY_FAILED,
        }
    }

    /// Reports whether this error came from an external delivery sink (`--on-alert` / `--webhook-url`)
    /// where collected health status should be preserved on exit `1`.
    pub const fn is_external_delivery(&self) -> bool {
        matches!(
            self,
            Self::MissingCredential(_) | Self::PolicyDenied(_) | Self::Delivery(_)
        )
    }

    /// Returns the sanitized diagnostic message capped at 256 UTF-8 bytes.
    ///
    /// Accepts `&self`. Returns `&str`. Cannot fail.
    pub fn message(&self) -> &str {
        match self {
            Self::Collision(m)
            | Self::Publication(m)
            | Self::Unsupported(m)
            | Self::MissingCredential(m)
            | Self::PolicyDenied(m)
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
/// verification is exact and external deliveries reuse the same deterministic `id`.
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
/// `<event_id>.json` with exclusive `0600` no-overwrite semantics. Byte-identical replay succeeds
/// as [`PublishOutcome::ReplayedIdentical`]; conflicting bytes fail safely with [`SinkError::Collision`].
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

/// Invokes an explicit absolute `--on-alert` executable directly (no shell) with JSON stdin,
/// clean minimal environment, `<= 64 KiB` input, `<= 8 KiB` drained stdout/stderr, and a hard
/// `<= 2s` deadline with Unix process-group kill/reap on timeout.
///
/// Accepts `exec_path: &Path`, `payload: &[u8]`, and `timeout: Duration`.
/// Returns `Ok(())` when the child exits `0` within `timeout`, or [`SinkError::Delivery`].
pub fn deliver_on_alert_executable(
    exec_path: &Path,
    payload: &[u8],
    timeout: Duration,
) -> Result<(), SinkError> {
    if exec_path.as_os_str().is_empty() || !exec_path.is_absolute() {
        return Err(SinkError::Delivery(
            "Alert executable path must be absolute.".to_string(),
        ));
    }
    if payload.len() > MAX_SINK_INPUT_BYTES {
        return Err(SinkError::Delivery(
            "Alert transition payload exceeds 64 KiB sink input cap.".to_string(),
        ));
    }

    let effective_timeout = timeout
        .min(SINK_DELIVERY_TIMEOUT)
        .max(Duration::from_millis(50));
    let deadline = Instant::now() + effective_timeout;

    let mut cmd = Command::new(exec_path);
    cmd.env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("LC_ALL", "C")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: `setpgid(0, 0)` isolates the child process group so timeout kills grandchildren too.
        unsafe {
            cmd.pre_exec(|| {
                let _ = libc::setpgid(0, 0);
                Ok(())
            });
        }
    }

    let mut child = cmd.spawn().map_err(|_| {
        SinkError::Delivery("Failed to execute configured --on-alert binary.".to_string())
    })?;

    let stdin_pipe = child.stdin.take();
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let payload_owned = payload.to_vec();

    let stdin_thread = std::thread::spawn(move || {
        if let Some(mut stdin) = stdin_pipe {
            let _ = stdin.write_all(&payload_owned);
            let _ = stdin.flush();
            drop(stdin);
        }
    });
    let stdout_thread = std::thread::spawn(move || {
        if let Some(pipe) = stdout_pipe {
            drain_discard_bounded(pipe, MAX_SINK_OUTPUT_BYTES);
        }
    });
    let stderr_thread = std::thread::spawn(move || {
        if let Some(pipe) = stderr_pipe {
            drain_discard_bounded(pipe, MAX_SINK_OUTPUT_BYTES);
        }
    });

    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                let now = Instant::now();
                if now >= deadline {
                    terminate_and_reap_child(&mut child, now + Duration::from_millis(100));
                    break None;
                }
                std::thread::sleep((deadline - now).min(Duration::from_millis(10)));
            }
            Err(_) => {
                terminate_and_reap_child(&mut child, Instant::now() + Duration::from_millis(100));
                break None;
            }
        }
    };

    let _ = stdin_thread.join();
    let _ = stdout_thread.join();
    let _ = stderr_thread.join();

    match status {
        None => Err(SinkError::Delivery(
            "Alert executable timed out after 2s and was terminated.".to_string(),
        )),
        Some(st) if st.success() => Ok(()),
        Some(_) => Err(SinkError::Delivery(
            "Alert executable exited with a non-zero status.".to_string(),
        )),
    }
}

/// Delivers one JSON transition payload via `--webhook-url` using `net_policy::Role::Webhook`.
///
/// Resolves optional `webhook_token_env` ONLY at dispatch time into a redacted token handle.
/// Never echoes URLs, tokens, or response bodies in errors.
pub fn deliver_webhook_transition(
    raw_url: &str,
    payload: &[u8],
    webhook_token_env: Option<&str>,
    verified_tailnet: bool,
    timeout: Duration,
) -> Result<(), SinkError> {
    if payload.len() > MAX_SINK_INPUT_BYTES {
        return Err(SinkError::Delivery(
            "Alert transition payload exceeds 64 KiB webhook input cap.".to_string(),
        ));
    }

    let token: Option<SecretBearerToken> = match webhook_token_env {
        Some(env_name) => {
            let val = std::env::var(env_name)
                .ok()
                .filter(|v| !v.is_empty())
                .ok_or_else(|| {
                    SinkError::MissingCredential(
                        "Configured webhook_token_env environment variable is unset or empty."
                            .to_string(),
                    )
                })?;
            Some(SecretBearerToken(val))
        }
        None => None,
    };

    let effective_timeout = timeout.min(WEBHOOK_TIMEOUT);
    deliver_webhook_json(
        raw_url,
        payload,
        token.as_ref().map(SecretBearerToken::as_str),
        effective_timeout,
        verified_tailnet,
    )
    .map_err(|err| {
        if err.code == "policy_denied" {
            SinkError::PolicyDenied(err.message.to_string())
        } else {
            SinkError::Delivery(err.message.to_string())
        }
    })
}

/// Drains and discards a child output pipe up to `cap` bytes without retaining or logging output.
fn drain_discard_bounded<R: Read>(mut reader: R, cap: usize) {
    let mut total = 0usize;
    let mut buf = [0u8; 2048];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                total = total.saturating_add(n);
                if total > cap {
                    // Continue draining or drop pipe cleanly once cap exceeded.
                    break;
                }
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
}

/// Dispatches one transition through all configured explicit sinks (`--alert-dir`, `--on-alert`, `--webhook-url`).
///
/// Accepts `sinks: &AlertSinks` and `transition: &Transition`.
/// Returns `Ok(())` when every configured sink succeeded, or the first [`SinkError`].
pub fn deliver_transition(sinks: &AlertSinks, transition: &Transition) -> Result<(), SinkError> {
    let mut first_err: Option<SinkError> = None;

    if let Some(dir) = sinks.alert_dir.as_deref()
        && let Err(err) = publish_transition_to_dir(dir, transition)
        && first_err.is_none()
    {
        first_err = Some(err);
    }

    if sinks.on_alert.is_some() || sinks.webhook_url.is_some() {
        let payload = match encode_transition_payload(transition) {
            Ok(p) => p,
            Err(err) => {
                if first_err.is_none() {
                    first_err = Some(err);
                }
                return Err(first_err.unwrap());
            }
        };

        if let Some(exec_path) = sinks.on_alert.as_deref()
            && let Err(err) =
                deliver_on_alert_executable(exec_path, &payload, SINK_DELIVERY_TIMEOUT)
            && first_err.is_none()
        {
            first_err = Some(err);
        }

        if let Some(url) = sinks.webhook_url.as_deref()
            && let Err(err) = deliver_webhook_transition(
                url,
                &payload,
                sinks.webhook_token_env.as_deref(),
                sinks.verified_tailnet,
                SINK_DELIVERY_TIMEOUT,
            )
            && first_err.is_none()
        {
            first_err = Some(err);
        }
    }

    match first_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// Internal shared state for the bounded 1-worker, 32-event [`DeliveryWorker`].
struct DeliveryQueueState {
    queue: VecDeque<Transition>,
    closed: bool,
    had_failure: bool,
    overflow_drops: u64,
    last_error: Option<SinkError>,
}

/// Single-worker bounded alert delivery queue (`1` worker thread, `<= 32` queued events, `2s` timeout).
///
/// Surfaces queue overflow and delivery failures visibly without blocking watch collection ticks,
/// and joins its single worker cleanly on [`Self::shutdown`] or [`Drop`].
pub struct DeliveryWorker {
    state: Arc<(Mutex<DeliveryQueueState>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl DeliveryWorker {
    /// Starts the single background alert delivery worker for `sinks`.
    #[allow(dead_code)]
    pub fn start(sinks: AlertSinks) -> Self {
        Self::start_inner(sinks, None)
    }

    /// Starts the single background alert delivery worker for `sinks`, routing failure warnings
    /// through `stderr_slot` so signal-masked background threads never write directly to `stderr`.
    pub(crate) fn start_with_stderr_slot(
        sinks: AlertSinks,
        stderr_slot: Arc<crate::sysinfo::watch::BoundedRenderSlot>,
    ) -> Self {
        Self::start_inner(sinks, Some(stderr_slot))
    }

    /// Shared implementation starting the single background alert delivery worker.
    fn start_inner(
        sinks: AlertSinks,
        stderr_slot: Option<Arc<crate::sysinfo::watch::BoundedRenderSlot>>,
    ) -> Self {
        let state = Arc::new((
            Mutex::new(DeliveryQueueState {
                queue: VecDeque::with_capacity(MAX_DELIVERY_QUEUE),
                closed: false,
                had_failure: false,
                overflow_drops: 0,
                last_error: None,
            }),
            Condvar::new(),
        ));
        let worker_state = Arc::clone(&state);

        let handle = std::thread::spawn(move || {
            let (lock, cv) = &*worker_state;
            loop {
                let next_item = {
                    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        if let Some(item) = guard.queue.pop_front() {
                            break Some(item);
                        }
                        if guard.closed {
                            break None;
                        }
                        guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                    }
                };
                let Some(tr) = next_item else {
                    break;
                };
                if let Err(err) = deliver_transition(&sinks, &tr) {
                    let msg = format!("warning[{}]: {}", err.code(), err.message());
                    if let Some(slot) = stderr_slot.as_ref() {
                        slot.submit_stderr(msg, true);
                    } else {
                        eprintln!("{msg}");
                    }
                    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    guard.had_failure = true;
                    guard.last_error = Some(err);
                }
            }
        });

        Self {
            state,
            handle: Some(handle),
        }
    }

    /// Attempts to enqueue one transition event without blocking; fails visibly when queue has 32 items.
    pub fn try_enqueue(&self, transition: Transition) -> Result<(), SinkError> {
        let (lock, cv) = &*self.state;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if guard.closed {
            return Err(SinkError::Delivery(
                "Alert delivery worker is shutting down.".to_string(),
            ));
        }
        if guard.queue.len() >= MAX_DELIVERY_QUEUE {
            guard.overflow_drops = guard.overflow_drops.saturating_add(1);
            guard.had_failure = true;
            let err = SinkError::Delivery(format!(
                "Alert delivery queue reached capacity ({MAX_DELIVERY_QUEUE}); transition dropped."
            ));
            guard.last_error = Some(err.clone());
            return Err(err);
        }
        guard.queue.push_back(transition);
        cv.notify_one();
        Ok(())
    }

    /// Reports whether any queue overflow or sink delivery failure occurred.
    pub fn has_failures(&self) -> bool {
        let (lock, _) = &*self.state;
        lock.lock().unwrap_or_else(|e| e.into_inner()).had_failure
    }

    /// Returns the count of transitions dropped due to the 32-event queue cap.
    #[allow(dead_code)]
    pub fn overflow_drops(&self) -> u64 {
        let (lock, _) = &*self.state;
        lock.lock()
            .unwrap_or_else(|e| e.into_inner())
            .overflow_drops
    }

    /// Returns the most recent [`SinkError`], if any.
    #[allow(dead_code)]
    pub fn last_error(&self) -> Option<SinkError> {
        let (lock, _) = &*self.state;
        lock.lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_error
            .clone()
    }

    /// Closes admission, waits for the single worker thread to drain and exit, and returns `had_failure`.
    pub fn shutdown(mut self) -> bool {
        self.close_and_join();
        self.has_failures()
    }

    fn close_and_join(&mut self) {
        let (lock, cv) = &*self.state;
        {
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.closed = true;
            cv.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for DeliveryWorker {
    fn drop(&mut self) {
        self.close_and_join();
    }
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

        let out2 = publish_transition_to_dir(&alert_dir, &tr1).expect("byte-identical replay");
        assert!(matches!(out2, PublishOutcome::ReplayedIdentical(_)));
        assert_eq!(
            std::fs::read(&published_path).expect("read after replay"),
            original_bytes
        );

        let conflicting = sample_transition("evt-0123456789abcdef01234567", 99.9);
        let err = publish_transition_to_dir(&alert_dir, &conflicting)
            .expect_err("conflicting replay must fail");
        assert_eq!(err.code(), ERR_PUBLICATION_FAILED);
        assert_eq!(
            std::fs::read(&published_path).expect("read after conflict"),
            original_bytes,
            "existing file must remain completely untouched on collision"
        );

        let traversal = sample_transition("../escape", 91.5);
        assert!(publish_transition_to_dir(&alert_dir, &traversal).is_err());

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

    /// Verifies `SecretBearerToken` never leaks raw secret values through `Debug`.
    #[test]
    fn secret_token_redacted_in_debug() {
        let tok = SecretBearerToken("SENTINEL_TOP_SECRET_12345".to_string());
        let dbg = format!("{tok:?}");
        assert!(!dbg.contains("SENTINEL_TOP_SECRET_12345"));
        assert!(dbg.contains("REDACTED"));
    }

    /// Verifies bounded `DeliveryWorker` enforces the 32-event queue limit visibly and shuts down cleanly.
    #[cfg(unix)]
    #[test]
    fn delivery_worker_enforces_32_queue_limit_visibly() {
        use std::os::unix::fs::PermissionsExt;

        let root = scratch_dir("queue-cap");
        let sleeper = root.join("slow_hook.sh");
        std::fs::write(&sleeper, "#!/bin/sh\nsleep 0.25\n").expect("write hook");
        std::fs::set_permissions(&sleeper, std::fs::Permissions::from_mode(0o700)).expect("chmod");

        let sinks = AlertSinks {
            on_alert: Some(sleeper),
            ..AlertSinks::default()
        };
        let worker = DeliveryWorker::start(sinks);

        let mut overflowed = false;
        for i in 0..40 {
            let tr = sample_transition(&format!("evt-cap-{i:04}"), 90.0);
            if worker.try_enqueue(tr).is_err() {
                overflowed = true;
            }
        }
        assert!(
            overflowed,
            "queue must reject admissions beyond 32 pending items"
        );
        assert!(worker.overflow_drops() > 0);
        let had_fail = worker.shutdown();
        assert!(had_fail);
        let _ = std::fs::remove_dir_all(&root);
    }
}
