//! Module: glassbox-cli `sysinfo` bounded multi-host fleet scheduler, ControlMaster pool, and fleet export/watch.
//! File: sysinfo/fleet.rs.
//! Responsibility: Dispatch `async fn poll(host, plan, deadline)` over a closed transport enum (`Ssh` in Wave 5, `Http` stub ready for Wave 6), enforce 8-permit bounded concurrency and `<= 64` input-ordered slots, manage Unix foreground `ssh -MN` ControlMaster lifecycles with verified owned socket cleanup, rotate fairly and skip in-flight slow hosts in `--fleet --watch`, and export multi-host `HardwareProfileRegistry` v1 registries.

use crate::hardware::facts::{Facts, OomSlopeFact, Provenance};
use crate::sysinfo::args::{RecordConfig, ResolvedFormat, ValidatedArgs, WatchConfig};
use crate::sysinfo::config::{FleetConfig, HostTransport, MAX_FLEET_HOSTS};
use crate::sysinfo::frame::{
    CollectorKind, ERR_COLLECTION_FAILED, Frame, FrameError, FrameWarning, HostFrame, HostStatus,
    MetricEntry, MetricSource, MetricValue, format_utc_rfc3339, now_utc_unix_ms, sanitize_message,
};
use crate::sysinfo::history::HistoryRecorder;
use crate::sysinfo::plan::Plan;
use crate::sysinfo::render::{encode_json, render_text};
use crate::sysinfo::rules::{Rule, RuleState, evaluate_and_apply};
use crate::sysinfo::sinks::{AlertSinks, DeliveryWorker};
use crate::sysinfo::ssh::{
    SshInvokeOptions, SshPollOutcome, poll_ssh_host, terminate_and_reap_child,
};
use crate::sysinfo::watch::{
    BoundedRenderSlot, RenderSlotItem, RenderSubmitError, Ring, WritableWait, WriteOutcome,
    advance_absolute_deadline, is_cancelled, point_from_facts, write_cancellable,
    write_cancellable_stderr,
};
#[cfg(unix)]
use crate::sysinfo::watch::{SignalGuard, TerminalGuard, wait_stdout_writable};
use std::collections::VecDeque;
use std::future::Future;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

/// Maximum simultaneous remote host polls across SSH and HTTP transports (`ADR-004`).
pub const MAX_FLEET_CONCURRENCY: usize = 8;

/// Maximum teardown wait budget for owned ControlMaster sessions (`250ms`).
const CONTROL_MASTER_TEARDOWN_BUDGET: Duration = Duration::from_millis(250);

/// Closed transport specification for one fleet host (`Ssh` implemented in Wave 5; `Http` reserved for Wave 6).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostTransportSpec {
    /// Stock SSH transport using a validated `~/.ssh/config` host alias.
    Ssh {
        /// Literal host alias matching `[A-Za-z0-9][A-Za-z0-9._-]{0,62}`.
        alias: String,
    },
    /// Lazy HTTP/Unix endpoint transport (implemented in Wave 6).
    Http {
        /// Configured endpoint origin URL.
        url: String,
        /// Optional environment variable name supplying bearer auth.
        token_env: Option<String>,
    },
}

/// Ordered fleet host descriptor admitted to [`poll`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Host {
    /// Canonical fleet identifier (for example `"default"` or `"ad-hoc"`).
    pub fleet: String,
    /// Unique (case-insensitive) host identifier.
    pub id: String,
    /// Optional operator classification tags.
    pub tags: Vec<String>,
    /// Closed transport specification.
    pub transport: HostTransportSpec,
}

impl Host {
    /// Constructs a list of [`Host`] descriptors from a validated [`FleetConfig`].
    ///
    /// Accepts `cfg: &FleetConfig`. Returns ordered `Vec<Host>` preserving exact config order.
    pub fn list_from_config(cfg: &FleetConfig) -> Vec<Self> {
        cfg.hosts
            .iter()
            .map(|h| Self {
                fleet: cfg.fleet.clone(),
                id: h.id.clone(),
                tags: h.tags.clone(),
                transport: match h.transport {
                    HostTransport::Ssh => HostTransportSpec::Ssh {
                        alias: h.alias.clone().unwrap_or_else(|| h.id.clone()),
                    },
                    HostTransport::Http => HostTransportSpec::Http {
                        url: h.url.clone().unwrap_or_default(),
                        token_env: h.token_env.clone(),
                    },
                },
            })
            .collect()
    }

    /// Constructs a list of ad-hoc SSH [`Host`] descriptors from validated `--hosts <CSV>` aliases.
    ///
    /// Accepts `aliases: &[String]`. Returns ordered `Vec<Host>` in `"adhoc"` fleet.
    pub fn list_from_adhoc_aliases(aliases: &[String]) -> Vec<Self> {
        aliases
            .iter()
            .map(|alias| Self {
                fleet: "adhoc".to_string(),
                id: alias.clone(),
                tags: Vec::new(),
                transport: HostTransportSpec::Ssh {
                    alias: alias.clone(),
                },
            })
            .collect()
    }
}

/// Normalized result returned by [`poll`] for one fleet host slot.
#[derive(Debug, Clone)]
pub struct HostResult {
    /// Host identifier matching input [`Host::id`].
    pub host_id: String,
    /// Normalized `glassbox.sysinfo/v1` host frame carrying `--select`-visible display metrics.
    pub frame: HostFrame,
    /// Full normalized, rebased metrics (including hidden rule-required leaves) for rule evaluation.
    pub eval_metrics: Vec<MetricEntry>,
    /// Optional typed [`Facts`] for `--export-profile` and `--fleet --fit`.
    pub facts: Option<Facts>,
    /// Non-fatal host-scoped warnings.
    pub warnings: Vec<FrameWarning>,
}

/// Pure-Rust bounded async permit pool (`8` permits) requiring no `tokio/sync` feature flag.
///
/// Guarantees every acquired [`PermitGuard`] releases its permit on `Drop` (including cancellation
/// or panic) and wakes the next waiting task fairly in FIFO order.
struct PermitPoolState {
    available: usize,
    waiters: VecDeque<Waker>,
}

/// Shared bounded concurrency semaphore for fleet polling (`MAX_FLEET_CONCURRENCY = 8`).
#[derive(Clone)]
pub struct AsyncPermitPool {
    inner: Arc<Mutex<PermitPoolState>>,
}

impl AsyncPermitPool {
    /// Creates a new [`AsyncPermitPool`] with `permits` concurrent leases.
    pub fn new(permits: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(PermitPoolState {
                available: permits.max(1),
                waiters: VecDeque::new(),
            })),
        }
    }

    /// Acquires one permit asynchronously, returning an RAII [`PermitGuard`].
    pub fn acquire(&self) -> AcquirePermitFuture {
        AcquirePermitFuture { pool: self.clone() }
    }
}

/// Future resolving when one permit becomes available in [`AsyncPermitPool`].
pub struct AcquirePermitFuture {
    pool: AsyncPermitPool,
}

impl Future for AcquirePermitFuture {
    type Output = PermitGuard;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut guard = self.pool.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.available > 0 {
            guard.available -= 1;
            return Poll::Ready(PermitGuard {
                pool: self.pool.clone(),
            });
        }
        guard.waiters.push_back(cx.waker().clone());
        Poll::Pending
    }
}

/// RAII lease releasing a permit back to [`AsyncPermitPool`] when dropped (after child reap).
pub struct PermitGuard {
    pool: AsyncPermitPool,
}

impl Drop for PermitGuard {
    fn drop(&mut self) {
        let waker = {
            let mut guard = self.pool.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.available += 1;
            guard.waiters.pop_front()
        };
        if let Some(w) = waker {
            w.wake();
        }
    }
}

/// Polls one fleet [`Host`] under `plan` within hard `deadline`, matching the closed transport enum.
///
/// Accepts `host: &Host`, `plan: &Plan`, and `deadline: Instant`.
/// Returns [`HostResult`] (SSH executes stock `ssh` via `spawn_blocking`; HTTP returns a clean
/// Wave 6 placeholder error). Never panics.
#[allow(dead_code)]
pub async fn poll(host: &Host, plan: &Plan, deadline: Instant) -> HostResult {
    let total_timeout = deadline
        .saturating_duration_since(Instant::now())
        .max(Duration::from_millis(250));
    poll_with_options(
        host,
        plan,
        deadline,
        total_timeout,
        SshInvokeOptions::default(),
    )
    .await
}

/// Internal fleet host poller accepting explicit `total_timeout` and [`SshInvokeOptions`].
pub async fn poll_with_options(
    host: &Host,
    plan: &Plan,
    deadline: Instant,
    total_timeout: Duration,
    ssh_opts: SshInvokeOptions,
) -> HostResult {
    match &host.transport {
        HostTransportSpec::Ssh { alias } => {
            let fleet = host.fleet.clone();
            let host_id = host.id.clone();
            let alias = alias.clone();
            let plan_owned = plan.clone();

            let outcome: SshPollOutcome = tokio::task::spawn_blocking(move || {
                poll_ssh_host(
                    &fleet,
                    &host_id,
                    &alias,
                    &plan_owned,
                    deadline,
                    total_timeout,
                    &ssh_opts,
                )
            })
            .await
            .unwrap_or_else(|_| SshPollOutcome {
                host_frame: HostFrame {
                    id: host.id.clone(),
                    collector: CollectorKind::Glassbox,
                    status: HostStatus::Error,
                    at: format_utc_rfc3339(now_utc_unix_ms()),
                    boot_id: None,
                    elapsed_ms: 0,
                    metrics: Vec::new(),
                    error: Some(FrameError {
                        code: ERR_COLLECTION_FAILED.to_string(),
                        message: "SSH worker task failed unexpectedly.".to_string(),
                        hint: None,
                        span: None,
                        did_you_mean: None,
                    }),
                },
                eval_metrics: Vec::new(),
                facts: None,
                warnings: Vec::new(),
            });

            HostResult {
                host_id: host.id.clone(),
                frame: outcome.host_frame,
                eval_metrics: outcome.eval_metrics,
                facts: outcome.facts,
                warnings: outcome.warnings,
            }
        }
        HostTransportSpec::Http { url, token_env } => {
            crate::sysinfo::http::poll_http_host(
                &host.fleet,
                &host.id,
                url,
                token_env.as_deref(),
                plan,
                deadline,
                total_timeout,
            )
            .await
        }
    }
}

/// Polls up to `64` ordered fleet hosts concurrently (capped at `8` simultaneous transfers) and
/// returns results strictly in input order.
///
/// Hosts excluded by `plan.matches_host` are not admitted. Each admitted host receives a hard
/// per-host deadline (`Instant::now() + timeout`) from admission through teardown.
/// Accepts `hosts`, `plan`, `timeout`, and `ssh_opts`.
/// Returns `Vec<HostResult>` preserving input order for all admitted hosts.
pub fn poll_fleet_once(
    hosts: &[Host],
    plan: &Plan,
    timeout: Duration,
    ssh_opts: SshInvokeOptions,
) -> Vec<HostResult> {
    let admitted: Vec<Host> = hosts
        .iter()
        .take(MAX_FLEET_HOSTS)
        .filter(|h| plan.matches_host(&h.fleet, &h.id))
        .cloned()
        .collect();
    if admitted.is_empty() {
        return Vec::new();
    }

    let rt = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(_) => {
            return admitted
                .iter()
                .map(|h| HostResult {
                    host_id: h.id.clone(),
                    frame: HostFrame {
                        id: h.id.clone(),
                        collector: CollectorKind::Glassbox,
                        status: HostStatus::Error,
                        at: format_utc_rfc3339(now_utc_unix_ms()),
                        boot_id: None,
                        elapsed_ms: 0,
                        metrics: Vec::new(),
                        error: Some(FrameError {
                            code: ERR_COLLECTION_FAILED.to_string(),
                            message: "Failed to initialize fleet scheduler runtime.".to_string(),
                            hint: None,
                            span: None,
                            did_you_mean: None,
                        }),
                    },
                    eval_metrics: Vec::new(),
                    facts: None,
                    warnings: Vec::new(),
                })
                .collect();
        }
    };

    let results = rt.block_on(async move {
        let pool = AsyncPermitPool::new(MAX_FLEET_CONCURRENCY);
        let mut handles = Vec::with_capacity(admitted.len());

        for (idx, host) in admitted.into_iter().enumerate() {
            let permit_pool = pool.clone();
            let plan_clone = plan.clone();
            let opts_clone = ssh_opts.clone();
            handles.push(tokio::spawn(async move {
                // Acquire permit first, then start the single hard per-host deadline at admission!
                let _permit = permit_pool.acquire().await;
                let deadline = Instant::now() + timeout;
                let res =
                    poll_with_options(&host, &plan_clone, deadline, timeout, opts_clone).await;
                (idx, res)
            }));
        }

        let mut ordered: Vec<Option<HostResult>> = (0..handles.len()).map(|_| None).collect();
        for handle in handles {
            if let Ok((idx, res)) = handle.await
                && idx < ordered.len()
            {
                ordered[idx] = Some(res);
            }
        }
        ordered.into_iter().flatten().collect::<Vec<HostResult>>()
    });

    rt.shutdown_background();
    results
}

/// Owned foreground `ssh -MN` ControlMaster session record (Unix `--fleet --watch`).
#[cfg(unix)]
struct OwnedMaster {
    alias: String,
    socket_path: PathBuf,
    child: Child,
}

/// Manages private `0700` directory and owned foreground `ssh -MN` ControlMaster sessions for Unix `--fleet --watch`.
///
/// Guarantees on cancellation or [`Drop`]: sends `ssh -O exit` per active master, waits at most
/// `250ms`, kills and reaps any survivors, unlinks ONLY verified owned sockets (`uid == geteuid()`
/// and `S_IFSOCK`), and removes the private `0700` directory.
pub struct ControlMasterPool {
    ssh_bin: PathBuf,
    #[cfg(unix)]
    runtime_dir: Option<PathBuf>,
    #[cfg(unix)]
    masters: Vec<Option<OwnedMaster>>,
    #[cfg(unix)]
    cleaned_up: bool,
}

impl ControlMasterPool {
    /// Creates a fresh private `0700` ControlMaster runtime directory (Unix) sized for `host_count` slots.
    pub fn new(ssh_bin: PathBuf, host_count: usize) -> io::Result<Self> {
        #[cfg(unix)]
        {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            // Prefer short temp root so Unix socket paths stay well under the 104-byte sun_path cap.
            let base = PathBuf::from("/tmp");
            let base_dir = if base.is_dir() {
                base
            } else {
                std::env::temp_dir()
            };
            let dir_name = format!("gb-ssh-{}-{seq}", std::process::id());
            let dir_path = base_dir.join(dir_name);
            create_private_0700_dir(&dir_path)?;
            Ok(Self {
                ssh_bin,
                runtime_dir: Some(dir_path),
                masters: (0..host_count).map(|_| None).collect(),
                cleaned_up: false,
            })
        }
        #[cfg(not(unix))]
        {
            let _ = host_count;
            Ok(Self { ssh_bin })
        }
    }

    /// Returns the private runtime directory path when active on Unix (for tests/diagnostics).
    #[allow(dead_code)]
    pub fn runtime_dir(&self) -> Option<&Path> {
        #[cfg(unix)]
        {
            self.runtime_dir.as_deref()
        }
        #[cfg(not(unix))]
        {
            None
        }
    }

    /// Ensures a live foreground `ssh -MN` master exists for `slot_idx` within `deadline`, returning
    /// its owned private `ControlPath` socket when ready.
    ///
    /// Returns `None` on non-Unix platforms or if master setup did not become ready within `deadline`
    /// (caller cleanly falls back to independent bounded sessions or reports timeout).
    pub fn ensure_master(
        &mut self,
        slot_idx: usize,
        alias: &str,
        deadline: Instant,
    ) -> Option<PathBuf> {
        #[cfg(unix)]
        {
            let dir = self.runtime_dir.as_ref()?.clone();
            if slot_idx >= self.masters.len() {
                return None;
            }
            if let Some(existing) = self.masters[slot_idx].as_mut() {
                let alive = matches!(existing.child.try_wait(), Ok(None));
                if alive && is_verified_owned_socket(&existing.socket_path) {
                    return Some(existing.socket_path.clone());
                }
                // Dead master: clean up stale entry before re-spawning.
                terminate_and_reap_child(
                    &mut existing.child,
                    Instant::now() + Duration::from_millis(50),
                );
                if is_verified_owned_socket(&existing.socket_path) {
                    let _ = std::fs::remove_file(&existing.socket_path);
                }
                self.masters[slot_idx] = None;
            }

            let sock_path = dir.join(format!("h{slot_idx}.sock"));
            if is_verified_owned_socket(&sock_path) {
                let _ = std::fs::remove_file(&sock_path);
            }

            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining < Duration::from_millis(100) {
                return None;
            }
            let ct = remaining.as_secs().max(1);

            let mut cmd = Command::new(&self.ssh_bin);
            cmd.args([
                "-MN",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                "-o",
                "UpdateHostKeys=no",
                "-o",
                "ClearAllForwardings=yes",
                "-o",
                "ForwardAgent=no",
                "-o",
                "ForwardX11=no",
                "-o",
                "ControlMaster=yes",
                "-o",
                "ControlPersist=no",
                "-o",
                &format!("ControlPath={}", sock_path.display()),
                "-o",
                &format!("ConnectTimeout={ct}"),
                "-T",
                "--",
                alias,
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

            {
                use std::os::unix::process::CommandExt;
                // SAFETY: `setpgid(0, 0)` isolates master process group for deterministic teardown.
                unsafe {
                    cmd.pre_exec(|| {
                        let _ = libc::setpgid(0, 0);
                        Ok(())
                    });
                }
            }

            let mut child = cmd.spawn().ok()?;
            // Wait up to half remaining budget (max 400ms) for socket readiness.
            let ready_deadline = deadline.min(Instant::now() + Duration::from_millis(400));
            while Instant::now() < ready_deadline {
                if is_verified_owned_socket(&sock_path) {
                    self.masters[slot_idx] = Some(OwnedMaster {
                        alias: alias.to_string(),
                        socket_path: sock_path.clone(),
                        child,
                    });
                    return Some(sock_path);
                }
                match child.try_wait() {
                    Ok(Some(_)) | Err(_) => {
                        let _ = child.wait();
                        return None;
                    }
                    Ok(None) => std::thread::sleep(Duration::from_millis(10)),
                }
            }

            // Master did not create a socket in time (for example, fake ssh without real multiplexing):
            // terminate and reap cleanly so zero orphan masters survive!
            terminate_and_reap_child(&mut child, Instant::now() + Duration::from_millis(100));
            if is_verified_owned_socket(&sock_path) {
                let _ = std::fs::remove_file(&sock_path);
            }
            None
        }
        #[cfg(not(unix))]
        {
            let _ = (slot_idx, alias, deadline);
            None
        }
    }

    /// Gracefully closes all owned ControlMaster sessions (`-O exit`), waits `<= 250ms`, kills and
    /// reaps survivors, unlinks ONLY verified owned sockets, and removes the private `0700` dir.
    pub fn shutdown(&mut self) {
        #[cfg(unix)]
        {
            if self.cleaned_up {
                return;
            }
            self.cleaned_up = true;
            let teardown_deadline = Instant::now() + CONTROL_MASTER_TEARDOWN_BUDGET;

            // 1. Issue bounded `ssh -O exit` for every owned master.
            let mut exit_helpers = Vec::new();
            for slot in &self.masters {
                if let Some(master) = slot.as_ref()
                    && is_verified_owned_socket(&master.socket_path)
                    && let Ok(helper) = Command::new(&self.ssh_bin)
                        .args([
                            "-O",
                            "exit",
                            "-o",
                            "BatchMode=yes",
                            "-o",
                            &format!("ControlPath={}", master.socket_path.display()),
                            "--",
                            &master.alias,
                        ])
                        .stdin(Stdio::null())
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .spawn()
                {
                    exit_helpers.push(helper);
                }
            }

            // 2. Wait up to 250ms total for exit helpers and owned masters, then kill/reap survivors.
            for mut helper in exit_helpers {
                while Instant::now() < teardown_deadline {
                    if let Ok(Some(_)) = helper.try_wait() {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                if !matches!(helper.try_wait(), Ok(Some(_))) {
                    let _ = helper.kill();
                    let _ = helper.wait();
                }
            }

            for slot in &mut self.masters {
                if let Some(mut master) = slot.take() {
                    while Instant::now() < teardown_deadline {
                        if let Ok(Some(_)) = master.child.try_wait() {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    if !matches!(master.child.try_wait(), Ok(Some(_))) {
                        terminate_and_reap_child(
                            &mut master.child,
                            Instant::now() + Duration::from_millis(50),
                        );
                    }
                    if is_verified_owned_socket(&master.socket_path) {
                        let _ = std::fs::remove_file(&master.socket_path);
                    }
                }
            }

            if let Some(dir) = self.runtime_dir.take() {
                let _ = std::fs::remove_dir(&dir);
            }
        }
    }
}

impl Drop for ControlMasterPool {
    /// Guarantees owned ControlMaster processes and sockets are cleaned up even on early exit.
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Creates a private `0700` directory atomically on Unix (refusing existing paths).
#[cfg(unix)]
fn create_private_0700_dir(path: &Path) -> io::Result<()> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let cstr = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL byte in runtime dir"))?;
    // SAFETY: `mkdir` creates a fresh owner-only 0700 directory atomically.
    if unsafe { libc::mkdir(cstr.as_ptr(), 0o700) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // Enforce exact 0700 regardless of umask.
    // SAFETY: `chmod` on freshly created owned directory.
    let _ = unsafe { libc::chmod(cstr.as_ptr(), 0o700) };
    Ok(())
}

/// Verifies via `lstat` (no symlink follow) that `path` is a Unix domain socket owned by `geteuid()`.
#[cfg(unix)]
fn is_verified_owned_socket(path: &Path) -> bool {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let Ok(cstr) = CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: `lstat` never follows symlinks.
    if unsafe { libc::lstat(cstr.as_ptr(), st.as_mut_ptr()) } != 0 {
        return false;
    }
    // SAFETY: `lstat` succeeded.
    let st = unsafe { st.assume_init() };
    // SAFETY: `geteuid` has no preconditions.
    let euid = unsafe { libc::geteuid() };
    st.st_uid == euid && (st.st_mode & libc::S_IFMT) == libc::S_IFSOCK
}

/// Builds a `HardwareProfileRegistry` v1 JSON document from collected fleet host results.
///
/// Exports valid host profiles in deterministic input order using each host's unique `host.id`
/// as `profile_id`. Skips offline/error/invalid hosts with sanitized stderr diagnostics.
/// Returns `(json_bytes, skipped_count, exported_count)` or `Err(message)` when zero valid
/// profiles remain or v1 schema validation fails.
pub fn build_fleet_profile_registry_json(
    results: &[HostResult],
    pretty: bool,
) -> Result<(Vec<u8>, usize, usize), String> {
    let mut profiles = Vec::new();
    let mut skipped = 0usize;

    for res in results {
        if !matches!(res.frame.status, HostStatus::Ok | HostStatus::Degraded) {
            skipped += 1;
            eprintln!(
                "warning[host_skipped]: skipping host '{}' (status={:?}) from profile export.",
                sanitize_message(&res.host_id),
                res.frame.status
            );
            continue;
        }
        let Some(facts) = res.facts.as_ref() else {
            skipped += 1;
            eprintln!(
                "warning[host_skipped]: skipping host '{}' (missing structured hardware facts).",
                sanitize_message(&res.host_id)
            );
            continue;
        };
        match crate::calc::probe::profile(facts) {
            Ok(mut profile) => {
                profile.profile_id = res.host_id.clone();
                profiles.push(profile);
            }
            Err(err) => {
                skipped += 1;
                eprintln!(
                    "warning[host_skipped]: skipping host '{}' ({}).",
                    sanitize_message(&res.host_id),
                    sanitize_message(&err.message)
                );
            }
        }
    }

    if profiles.is_empty() {
        return Err(
            "No valid hardware profiles could be exported from any fleet host.".to_string(),
        );
    }

    let registry = glassbox_calc::HardwareProfileRegistry {
        schema_version: glassbox_calc::REGISTRY_SCHEMA_VERSION,
        profiles,
    };

    let serialized = if pretty {
        serde_json::to_string_pretty(&registry)
    } else {
        serde_json::to_string(&registry)
    };
    let mut json_str = serialized
        .map_err(|_| "Failed to serialize fleet hardware profile registry.".to_string())?;
    json_str.push('\n');

    glassbox_calc::parse_hardware_profiles_json(&json_str).map_err(|_| {
        "Exported fleet hardware profile registry failed schema v1 validation.".to_string()
    })?;

    let count = registry.profiles.len();
    Ok((json_str.into_bytes(), skipped, count))
}

/// Per-host watch slot protected by a single mutex so admission, completion, and drain are atomic.
#[derive(Debug, Default)]
struct WatchHostSlot {
    in_flight: bool,
    completed: Option<HostResult>,
    generation: u64,
}

/// Atomic per-host snapshot taken under a single lock when assembling a fleet watch round.
#[derive(Debug)]
struct DrainedWatchSlot {
    completed: Option<HostResult>,
    in_flight: bool,
}

/// Thread-safe fleet watch slot table guaranteeing worker completion and producer drain share one lock.
#[derive(Clone)]
struct WatchSlotTable {
    slots: Arc<Mutex<Vec<WatchHostSlot>>>,
}

impl WatchSlotTable {
    /// Initializes `host_count` idle slots.
    fn new(host_count: usize) -> Self {
        Self {
            slots: Arc::new(Mutex::new(
                (0..host_count).map(|_| WatchHostSlot::default()).collect(),
            )),
        }
    }

    /// Atomically admits slot `idx` if idle, returning its new generation token, or `None` if busy.
    fn try_admit(&self, idx: usize) -> Option<u64> {
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let slot = slots.get_mut(idx)?;
        if slot.in_flight {
            return None;
        }
        slot.in_flight = true;
        slot.generation = slot.generation.saturating_add(1);
        Some(slot.generation)
    }

    /// Atomically stores `res` and clears `in_flight` under the single slot-table lock.
    fn complete(&self, idx: usize, generation: u64, res: HostResult) {
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = slots.get_mut(idx)
            && slot.generation == generation
        {
            slot.completed = Some(res);
            slot.in_flight = false;
        }
    }

    /// Reports whether every host not already marked skipped has completed its in-flight poll.
    fn all_non_skipped_done(&self, skipped_mask: &[bool]) -> bool {
        let slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        slots
            .iter()
            .enumerate()
            .all(|(i, s)| skipped_mask.get(i).copied().unwrap_or(false) || !s.in_flight)
    }

    /// Atomically takes every slot's completed result and snapshots `in_flight` under one lock.
    fn drain_round(&self) -> Vec<DrainedWatchSlot> {
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        slots
            .iter_mut()
            .map(|s| DrainedWatchSlot {
                completed: s.completed.take(),
                in_flight: s.in_flight,
            })
            .collect()
    }
}

/// Builds `hw:<fleet>:L4:mem:<host_id>:agg:oom_slope` metric entries from a fleet watch [`Ring`]
/// [`OomSlopeFact`], matching local `watch.rs` / `frame.rs` schema byte-for-byte.
fn build_fleet_oom_slope_entries(
    fleet: &str,
    host_id: &str,
    slope: &OomSlopeFact,
    at_unix_ms: u64,
) -> Vec<MetricEntry> {
    let address = format!("hw:{fleet}:L4:mem:{host_id}:agg:oom_slope");
    let source_from_prov = |p: &Provenance| MetricSource {
        provider: p.provider.clone(),
        class: p.class.as_str().to_string(),
        scope: p.scope.clone(),
        at: format_utc_rfc3339(p.at_unix_ms),
        elapsed_ms: p.elapsed_ms,
        sample_count: p.sample_count,
        estimated: p.estimated,
        partial: p.partial,
    };

    let (slope_val, slope_unavail) = match slope.slope_gib_per_min.value() {
        Some(&v) if v.is_finite() => (Some(MetricValue::Float(v)), None),
        Some(_) => (None, Some("invalid_data".to_string())),
        None => (
            None,
            Some(
                slope
                    .slope_gib_per_min
                    .reason()
                    .map_or("not_present", |r| r.as_str())
                    .to_string(),
            ),
        ),
    };
    let mut meta_prov = Provenance::derived(&slope.provider, at_unix_ms);
    meta_prov.sample_count = slope.sample_count;
    let meta_src = source_from_prov(&meta_prov);

    vec![
        MetricEntry {
            address: address.clone(),
            field: "oom_slope".to_string(),
            value: slope_val,
            unit: "gib_per_min".to_string(),
            unavailable: slope_unavail,
            source: source_from_prov(slope.slope_gib_per_min.provenance()),
        },
        MetricEntry {
            address: address.clone(),
            field: "sample_count".to_string(),
            value: Some(MetricValue::Uint(u64::from(slope.sample_count))),
            unit: "count".to_string(),
            unavailable: None,
            source: meta_src.clone(),
        },
        MetricEntry {
            address,
            field: "span_secs".to_string(),
            value: Some(MetricValue::Float(slope.span_secs)),
            unit: "seconds".to_string(),
            unavailable: None,
            source: meta_src,
        },
    ]
}

/// Replaces any existing `oom_slope` entries for the target address and keeps `metrics` sorted.
fn inject_host_oom_slope(metrics: &mut Vec<MetricEntry>, slope_entries: &[MetricEntry]) {
    if let Some(target_addr) = slope_entries.first().map(|e| e.address.as_str()) {
        metrics.retain(|m| m.address != target_addr);
    }
    metrics.extend(slope_entries.iter().cloned());
    metrics.sort_by(|a, b| {
        a.address
            .cmp(&b.address)
            .then_with(|| a.field.cmp(&b.field))
    });
}

/// Builds a skipped [`HostFrame`] retaining the prior stale `at` timestamp and `boot_id` while
/// leaving `metrics` empty (used for rule evaluation and history recording so skipped rounds
/// never reuse carried-forward numeric observations).
fn make_empty_skipped_host_frame(admitted_host: &Host, prev: Option<&HostFrame>) -> HostFrame {
    match prev {
        Some(p) => HostFrame {
            id: p.id.clone(),
            collector: p.collector,
            status: HostStatus::Skipped,
            at: p.at.clone(),
            boot_id: p.boot_id.clone(),
            elapsed_ms: 0,
            metrics: Vec::new(),
            error: None,
        },
        None => HostFrame {
            id: admitted_host.id.clone(),
            collector: match admitted_host.transport {
                HostTransportSpec::Ssh { .. } => CollectorKind::Glassbox,
                HostTransportSpec::Http { .. } => CollectorKind::Http,
            },
            status: HostStatus::Skipped,
            at: format_utc_rfc3339(now_utc_unix_ms()),
            boot_id: None,
            elapsed_ms: 0,
            metrics: Vec::new(),
            error: None,
        },
    }
}

/// Injectable async host poller signature for deterministic fleet watch unit tests.
type FleetPollerFn = Arc<
    dyn Fn(
            Host,
            Plan,
            Instant,
            Duration,
            SshInvokeOptions,
        ) -> Pin<Box<dyn Future<Output = HostResult> + Send>>
        + Send
        + Sync,
>;

/// Runs bounded `--fleet --watch` (or `--hosts --watch`) with fair rotation, in-flight skip,
/// stale timestamp preservation, live `L4 oom_slope` ring derivation, dual eval/display rule
/// gating, owned Unix `ControlMasterPool`, optional `--record`, `--rules`, external alert sinks
/// (`DeliveryWorker`), interactive `q` / `SIGINT` / `SIGTERM` cancellation, cancellable chunked
/// output, and bounded active-task reaping on teardown.
#[allow(clippy::too_many_arguments)]
pub fn run_fleet_watch(
    hosts: Vec<Host>,
    validated: &ValidatedArgs,
    plan: &Plan,
    cfg: WatchConfig,
    timeout: Duration,
    record: Option<RecordConfig>,
    rules: Vec<Rule>,
    sinks: AlertSinks,
    out: &mut dyn Write,
) -> i32 {
    #[cfg(unix)]
    let _sig_guard = SignalGuard::install();
    #[cfg(unix)]
    let term_guard = TerminalGuard::acquire_if_tty();

    let cancel = Arc::new(AtomicBool::new(false));
    let poll_quit = || {
        #[cfg(unix)]
        {
            term_guard.poll_quit_key()
        }
        #[cfg(not(unix))]
        {
            false
        }
    };
    let wait_ready = |c: &AtomicBool| {
        #[cfg(unix)]
        {
            wait_stdout_writable(c)
        }
        #[cfg(not(unix))]
        {
            if is_cancelled(c, false) {
                WritableWait::Cancelled
            } else {
                WritableWait::Ready
            }
        }
    };

    run_fleet_watch_internal(
        hosts,
        validated.format,
        plan,
        cfg,
        timeout,
        record,
        rules,
        sinks,
        cancel,
        None,
        out,
        poll_quit,
        wait_ready,
        None,
    )
}

/// Core testable fleet watch driver used by both production `run_fleet_watch` and deterministic tests.
#[allow(clippy::too_many_arguments)]
fn run_fleet_watch_internal<Q, W>(
    hosts: Vec<Host>,
    format: ResolvedFormat,
    plan: &Plan,
    cfg: WatchConfig,
    timeout: Duration,
    record: Option<RecordConfig>,
    rules: Vec<Rule>,
    sinks: AlertSinks,
    cancel: Arc<AtomicBool>,
    max_rounds: Option<u64>,
    out: &mut dyn Write,
    poll_quit: Q,
    mut wait_ready: W,
    custom_poller: Option<FleetPollerFn>,
) -> i32
where
    Q: Fn() -> bool + Send + Sync,
    W: FnMut(&AtomicBool) -> WritableWait,
{
    let admitted: Vec<Host> = hosts
        .into_iter()
        .take(MAX_FLEET_HOSTS)
        .filter(|h| plan.matches_host(&h.fleet, &h.id))
        .collect();
    if admitted.is_empty() {
        let frame = Frame::from_fleet_hosts(
            Vec::new(),
            vec![FrameWarning {
                code: "empty_selection".to_string(),
                message: "No fleet hosts matched the active --select selector.".to_string(),
                host: None,
            }],
            None,
        );
        let encoded = if format == ResolvedFormat::Text {
            let mut buf = Vec::with_capacity(512);
            render_text(&frame, None, true, &mut buf).ok().map(|()| buf)
        } else {
            encode_json(&frame, false).ok()
        };
        if let Some(bytes) = encoded {
            return match write_cancellable(out, &bytes, &cancel, &mut wait_ready) {
                WriteOutcome::Completed | WriteOutcome::Cancelled => 0,
                WriteOutcome::FatalIo => 1,
            };
        }
        return 0;
    }

    let slot = Arc::new(BoundedRenderSlot::new());
    let slot_prod = Arc::clone(&slot);
    let cancel_prod = Arc::clone(&cancel);
    let subsecond_warn = cfg.interval < Duration::from_secs(1);

    let last_status = std::thread::scope(|scope| {
        let producer = scope.spawn(move || -> i32 {
            // Mask SIGINT/SIGTERM on the producer thread so POSIX routes process signals directly
            // to the main/writer thread, interrupting blocking stdout writes with EINTR.
            #[cfg(unix)]
            unsafe {
                let mut set: libc::sigset_t = std::mem::zeroed();
                libc::sigemptyset(&mut set);
                libc::sigaddset(&mut set, libc::SIGINT);
                libc::sigaddset(&mut set, libc::SIGTERM);
                libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut());
            }

            let host_count = admitted.len();
            let mut ring = Ring::new(cfg.max_ring_mb, cfg.window);
            let interval_ms = u64::try_from(cfg.interval.as_millis()).ok();
            let mut rule_state = RuleState::watch(interval_ms.unwrap_or(10_000));
            let mut recorder =
                record.map(|rc| HistoryRecorder::new(rc.path, rc.max_file_bytes, interval_ms));
            let delivery_worker = if sinks.has_any() {
                Some(DeliveryWorker::start_with_stderr_slot(
                    sinks.clone(),
                    Arc::clone(&slot_prod),
                ))
            } else {
                None
            };

            let mut master_pool = if custom_poller.is_none() {
                ControlMasterPool::new(PathBuf::from("ssh"), host_count).ok()
            } else {
                None
            };
            let mut last_host_frames: Vec<Option<HostFrame>> =
                (0..host_count).map(|_| None).collect();
            let slot_table = WatchSlotTable::new(host_count);

            let rt = match tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(_) => {
                    slot_prod.close();
                    return 1;
                }
            };
            let permit_pool = AsyncPermitPool::new(MAX_FLEET_CONCURRENCY);
            let probe_cancel = Arc::new(AtomicBool::new(false));
            let mut active_tasks: Vec<tokio::task::JoinHandle<()>> = Vec::new();

            let start = Instant::now();
            let mut next_tick = start;
            let mut round_idx: u64 = 0;
            let mut last_completed_exit: i32 = 0;
            let mut delivery_failed = false;

            let drain_and_teardown = |probe_cancel_flag: &AtomicBool,
                                      tasks: &mut Vec<tokio::task::JoinHandle<()>>,
                                      rt: tokio::runtime::Runtime,
                                      master_pool: Option<ControlMasterPool>,
                                      delivery_worker: Option<DeliveryWorker>,
                                      slot_ref: &BoundedRenderSlot|
             -> bool {
                // Cancel only in-flight SSH probes; preserve external `cancel` so queued
                // producer diagnostics/frames still drain cleanly on internal error/exit.
                probe_cancel_flag.store(true, Ordering::SeqCst);
                slot_ref.close();
                rt.block_on(async {
                    let _ = tokio::time::timeout(Duration::from_millis(500), async {
                        for handle in tasks.drain(..) {
                            let _ = handle.await;
                        }
                    })
                    .await;
                });
                if let Some(mut pool) = master_pool {
                    pool.shutdown();
                }
                let del_failed = if let Some(worker) = delivery_worker {
                    worker.shutdown()
                } else {
                    false
                };
                rt.shutdown_timeout(Duration::from_millis(100));
                del_failed
            };

            loop {
                if is_cancelled(&cancel_prod, poll_quit()) || slot_prod.has_fatal_io() {
                    break;
                }
                if let Some(limit) = max_rounds
                    && round_idx >= limit
                {
                    break;
                }
                let mut now = Instant::now();
                while now < next_tick {
                    if is_cancelled(&cancel_prod, poll_quit()) || slot_prod.has_fatal_io() {
                        break;
                    }
                    std::thread::sleep((next_tick - now).min(Duration::from_millis(20)));
                    now = Instant::now();
                }
                if is_cancelled(&cancel_prod, poll_quit()) || slot_prod.has_fatal_io() {
                    break;
                }

                // Prune completed worker handles so active_tasks remains strictly bounded.
                active_tasks.retain(|h| !h.is_finished());

                let tick_start = Instant::now();
                let rotate_offset = (round_idx as usize) % host_count;
                let mut round_warnings = Vec::new();
                #[cfg(not(unix))]
                {
                    if round_idx == 0 {
                        round_warnings.push(FrameWarning {
                            code: "ssh_multiplex_unsupported".to_string(),
                            message: "SSH ControlMaster reuse is unavailable on this platform; using bounded independent sessions.".to_string(),
                            host: None,
                        });
                    }
                }
                if subsecond_warn {
                    round_warnings.push(FrameWarning {
                        code: "subsecond_interval".to_string(),
                        message: "Watch interval is below 1s; high-frequency polling may increase CPU usage.".to_string(),
                        host: None,
                    });
                }

                // Admit idle hosts in fair round-robin order; skip still-in-flight slow hosts!
                let mut skipped_mask = vec![false; host_count];
                for offset in 0..host_count {
                    let idx = (rotate_offset + offset) % host_count;
                    let Some(generation) = slot_table.try_admit(idx) else {
                        skipped_mask[idx] = true;
                        continue;
                    };

                    let host = admitted[idx].clone();
                    let control_path = if let HostTransportSpec::Ssh { alias } = &host.transport
                        && let Some(pool_ref) = master_pool.as_mut()
                    {
                        pool_ref.ensure_master(idx, alias, Instant::now() + timeout)
                    } else {
                        None
                    };
                    let opts = SshInvokeOptions {
                        ssh_bin: PathBuf::from("ssh"),
                        control_path,
                        cancel: Some(Arc::clone(&probe_cancel)),
                    };
                    let plan_clone = plan.clone();
                    let permits = permit_pool.clone();
                    let slots_ref = slot_table.clone();
                    let poller_clone = custom_poller.clone();

                    let handle = rt.spawn(async move {
                        let _permit = permits.acquire().await;
                        let deadline = Instant::now() + timeout;
                        let res = match poller_clone {
                            Some(poller) => {
                                poller(host, plan_clone, deadline, timeout, opts).await
                            }
                            None => {
                                poll_with_options(&host, &plan_clone, deadline, timeout, opts).await
                            }
                        };
                        slots_ref.complete(idx, generation, res);
                    });
                    active_tasks.push(handle);
                }

                // Wait up to min(timeout, interval) for this tick's admitted hosts to complete without exceeding cadence.
                let drain_until = tick_start + timeout.min(cfg.interval);
                while Instant::now() < drain_until {
                    if is_cancelled(&cancel_prod, poll_quit()) {
                        probe_cancel.store(true, Ordering::SeqCst);
                        break;
                    }
                    if slot_table.all_non_skipped_done(&skipped_mask) {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(15));
                }

                if is_cancelled(&cancel_prod, poll_quit()) {
                    probe_cancel.store(true, Ordering::SeqCst);
                    break;
                }

                // Atomically drain completed results and snapshot `in_flight` under ONE lock so
                // no host slot can ever be dropped between worker completion and round assembly.
                let mono_ms = u64::try_from(tick_start.saturating_duration_since(start).as_millis())
                    .unwrap_or(u64::MAX);
                let mut display_host_frames = Vec::with_capacity(host_count);
                let mut eval_host_frames = Vec::with_capacity(host_count);
                let mut record_host_frames = Vec::with_capacity(host_count);
                let drained_slots = slot_table.drain_round();

                for (idx, drained) in drained_slots.into_iter().enumerate() {
                    if let Some(mut res) = drained.completed {
                        round_warnings.extend(res.warnings);
                        if let Some(facts) = &res.facts {
                            let point = point_from_facts(idx as u16, facts, mono_ms);
                            ring.push(point);
                            let slope = ring.oom_slope_for_host(
                                idx as u16,
                                mono_ms,
                                point.boot_hash,
                                cfg.interval,
                                facts.collected_at_unix_ms,
                                "ring:ols",
                            );
                            let slope_entries = build_fleet_oom_slope_entries(
                                &admitted[idx].fleet,
                                &admitted[idx].id,
                                &slope,
                                facts.collected_at_unix_ms,
                            );
                            inject_host_oom_slope(&mut res.eval_metrics, &slope_entries);
                            if plan.matches_metric(
                                &admitted[idx].fleet,
                                "L4",
                                "mem",
                                &admitted[idx].id,
                                "agg",
                                "oom_slope",
                            ) {
                                inject_host_oom_slope(&mut res.frame.metrics, &slope_entries);
                            }
                        }
                        let mut eval_hf = res.frame.clone();
                        eval_hf.metrics = res.eval_metrics;
                        last_host_frames[idx] = Some(res.frame.clone());
                        display_host_frames.push(res.frame.clone());
                        eval_host_frames.push(eval_hf);
                        record_host_frames.push(res.frame);
                    } else if skipped_mask[idx] || drained.in_flight {
                        // Display preserves prior stale timestamp and readings with HostStatus::Skipped,
                        // while rule evaluation and JSONL history receive empty metrics so skipped rounds
                        // NEVER advance sustained `for:` rules or double-count carried-forward samples!
                        let empty_skipped = make_empty_skipped_host_frame(
                            &admitted[idx],
                            last_host_frames[idx].as_ref(),
                        );
                        let display_skipped = match &last_host_frames[idx] {
                            Some(prev) => {
                                let mut stale = prev.clone();
                                stale.status = HostStatus::Skipped;
                                stale
                            }
                            None => empty_skipped.clone(),
                        };
                        display_host_frames.push(display_skipped);
                        eval_host_frames.push(empty_skipped.clone());
                        record_host_frames.push(empty_skipped);
                    }
                }

                let mut frame = Frame::from_fleet_hosts(display_host_frames, round_warnings, None);
                let eval_frame = Frame::from_fleet_hosts(eval_host_frames, Vec::new(), None);
                rule_state.set_monotonic_ms(mono_ms);
                let transitions =
                    evaluate_and_apply(&eval_frame, &mut frame, &rules, &mut rule_state);

                if let Some(worker) = delivery_worker.as_ref() {
                    for tr in transitions {
                        if tr.suppressed_by_cooldown {
                            continue;
                        }
                        if let Err(err) = worker.try_enqueue(tr) {
                            delivery_failed = true;
                            frame.warnings.push(FrameWarning {
                                code: err.code().to_string(),
                                message: sanitize_message(err.message()),
                                host: None,
                            });
                        }
                    }
                    if worker.has_failures() {
                        delivery_failed = true;
                    }
                }

                if let Some(rec) = recorder.as_mut() {
                    let mut record_frame = Frame::from_fleet_hosts(
                        record_host_frames,
                        frame.warnings.clone(),
                        None,
                    );
                    record_frame.health = frame.health;
                    record_frame.alerts = frame.alerts.clone();
                    match rec.record_frame(&record_frame) {
                        Ok(rep) => frame.warnings.extend(rep.warnings),
                        Err(err) => {
                            slot_prod.submit_stderr(
                                format!(
                                    "error[history_invalid]: {}",
                                    sanitize_message(&err.to_string())
                                ),
                                false,
                            );
                            let _ = drain_and_teardown(
                                &probe_cancel,
                                &mut active_tasks,
                                rt,
                                master_pool,
                                delivery_worker,
                                &slot_prod,
                            );
                            return 1;
                        }
                    }
                }

                let encoded = match format {
                    ResolvedFormat::Jsonl | ResolvedFormat::Json => encode_json(&frame, false).ok(),
                    ResolvedFormat::Text => {
                        let mut buf = Vec::with_capacity(2048);
                        if round_idx > 0 {
                            let _ = writeln!(buf, "\n---");
                        }
                        render_text(&frame, None, true, &mut buf).ok().map(|()| buf)
                    }
                };
                if let Some(bytes) = encoded {
                    match slot_prod.try_submit(bytes) {
                        Ok(()) => {
                            last_completed_exit = i32::from(frame.exit_code());
                        }
                        Err(RenderSubmitError::Backpressure) => {
                            slot_prod.submit_stderr(
                                "warning[render_backpressure]: output writer stalled; dropped fleet watch frame",
                                true,
                            );
                        }
                        Err(RenderSubmitError::FatalIo) => {
                            slot_prod.close();
                            break;
                        }
                    }
                }

                round_idx = round_idx.saturating_add(1);
                let (next_dl, _) =
                    advance_absolute_deadline(next_tick, Instant::now(), cfg.interval);
                next_tick = next_dl;
            }

            // Deterministic teardown: cancel in-flight SSH probes, join active tasks within 500ms,
            // close ControlMasters, drain/stop delivery worker, and shut down runtime cleanly.
            if drain_and_teardown(
                &probe_cancel,
                &mut active_tasks,
                rt,
                master_pool,
                delivery_worker,
                &slot_prod,
            ) {
                delivery_failed = true;
            }
            if delivery_failed {
                1
            } else {
                last_completed_exit
            }
        });

        // Unmasked main writer thread drains BOTH stdout frames and producer stderr diagnostics
        // so the signal-masked producer thread NEVER performs blocking pipe writes.
        while let Some(item) = slot.take_next_item_cancellable(&cancel) {
            match item {
                RenderSlotItem::Stderr(diag) => {
                    if write_cancellable_stderr(&diag.msg, &cancel, diag.best_effort)
                        == WriteOutcome::Cancelled
                        && is_cancelled(&cancel, false)
                    {
                        cancel.store(true, Ordering::SeqCst);
                        slot.close();
                        break;
                    }
                }
                RenderSlotItem::Stdout(bytes) => {
                    match write_cancellable(out, &bytes, &cancel, &mut wait_ready) {
                        WriteOutcome::Completed => {}
                        WriteOutcome::Cancelled => {
                            cancel.store(true, Ordering::SeqCst);
                            slot.close();
                            break;
                        }
                        WriteOutcome::FatalIo => {
                            slot.mark_fatal_io();
                            cancel.store(true, Ordering::SeqCst);
                            break;
                        }
                    }
                }
            }
        }

        producer.join().unwrap_or(1)
    });

    if slot.has_fatal_io() { 1 } else { last_status }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permit_pool_bounds_concurrency_at_eight_and_releases_on_drop() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("rt");
        rt.block_on(async {
            let pool = AsyncPermitPool::new(MAX_FLEET_CONCURRENCY);
            let mut guards = Vec::new();
            for _ in 0..MAX_FLEET_CONCURRENCY {
                guards.push(pool.acquire().await);
            }
            // 9th acquire must wait until a permit is dropped.
            let pool2 = pool.clone();
            let waiter = tokio::spawn(async move {
                let _g = pool2.acquire().await;
                true
            });
            tokio::time::sleep(Duration::from_millis(20)).await;
            assert!(!waiter.is_finished());
            guards.pop();
            assert!(waiter.await.expect("waiter finishes"));
        });
    }

    #[cfg(unix)]
    #[test]
    fn control_master_pool_creates_0700_dir_and_cleans_on_drop() {
        use std::os::unix::fs::PermissionsExt;

        let dir_path;
        {
            let pool = ControlMasterPool::new(PathBuf::from("ssh"), 2).expect("pool");
            dir_path = pool.runtime_dir().expect("runtime dir").to_path_buf();
            assert!(dir_path.is_dir());
            let mode = std::fs::metadata(&dir_path)
                .expect("meta")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o700);
        }
        assert!(
            !dir_path.exists(),
            "ControlMasterPool::drop must remove owned private directory"
        );
    }

    fn fake_host_result(id: &str) -> HostResult {
        HostResult {
            host_id: id.to_string(),
            frame: HostFrame {
                id: id.to_string(),
                collector: CollectorKind::Glassbox,
                status: HostStatus::Ok,
                at: "2026-12-24T13:20:00Z".to_string(),
                boot_id: Some("boot-1".to_string()),
                elapsed_ms: 5,
                metrics: Vec::new(),
                error: None,
            },
            eval_metrics: Vec::new(),
            facts: None,
            warnings: Vec::new(),
        }
    }

    /// Regression test for `w5-fleet-watch-slot-race-drops-host`: verifies unified single-lock
    /// `WatchSlotTable` never yields `(completed == None, in_flight == false)` across completed,
    /// still-in-flight, skipped, and concurrent racing completions.
    #[test]
    fn watch_slot_table_atomic_drain_never_drops_host_slot() {
        let table = WatchSlotTable::new(3);

        // Slot 0: admitted and completed before drain.
        let gen0 = table.try_admit(0).expect("admit 0");
        table.complete(0, gen0, fake_host_result("h0"));

        // Slot 1: admitted and still in flight during drain.
        let gen1 = table.try_admit(1).expect("admit 1");
        assert!(
            table.try_admit(1).is_none(),
            "still-in-flight host must be skipped on re-admission"
        );

        // Slot 2: admitted, skipped on next tick attempt, then completes concurrently before drain.
        let gen2 = table.try_admit(2).expect("admit 2");
        assert!(table.try_admit(2).is_none());
        table.complete(2, gen2, fake_host_result("h2"));

        let drained = table.drain_round();
        assert_eq!(drained.len(), 3);
        assert_eq!(drained[0].completed.as_ref().unwrap().host_id, "h0");
        assert!(!drained[0].in_flight);
        assert!(drained[1].completed.is_none());
        assert!(drained[1].in_flight);
        assert_eq!(drained[2].completed.as_ref().unwrap().host_id, "h2");
        assert!(!drained[2].in_flight);

        // Clean up slot 1 and verify stress loop with concurrent writer/reader never observes (None, false)
        // for an admitted host!
        table.complete(1, gen1, fake_host_result("h1"));
        let _ = table.drain_round();

        for iter in 0..200 {
            let generation = table.try_admit(0).expect("admit stress");
            let t_worker = table.clone();
            let handle = std::thread::spawn(move || {
                t_worker.complete(0, generation, fake_host_result(&format!("h0-{iter}")));
            });
            let snap = table.drain_round();
            let s0 = &snap[0];
            assert!(
                s0.completed.is_some() || s0.in_flight,
                "atomic drain must observe either completed result or in_flight=true (never drop slot)"
            );
            handle.join().expect("worker join");
            if s0.completed.is_none() {
                // Worker finished after first drain; next drain must capture the result.
                let snap2 = table.drain_round();
                assert!(snap2[0].completed.is_some());
                assert!(!snap2[0].in_flight);
            }
        }
    }

    /// Regression test for `final-fleet-watch-skips-reuse-observations`: skipped fleet watch
    /// rounds preserve stale timestamp for display, NEVER advance sustained `for:` rules, and
    /// NEVER duplicate carried-forward numeric observations into `--record` JSONL / `report`.
    #[test]
    fn final_fleet_watch_skips_do_not_advance_rules_or_duplicate_history() {
        use crate::sysinfo::args::RunMode;
        use crate::sysinfo::config::{RuleConfig, RuleKind, RuleOp};
        use crate::sysinfo::history::open_for_report;
        use crate::sysinfo::plan::compile;
        use crate::sysinfo::report::rollup;
        use crate::sysinfo::rules::compile_rules;
        use std::sync::atomic::AtomicUsize;

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../sandbox")
            .join(format!("fleet-watch-skip-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let hist_path = dir.join("fleet.jsonl");

        let args = ValidatedArgs {
            mode: RunMode::Watch,
            format: ResolvedFormat::Jsonl,
            pretty: false,
            select: None,
            output_dir: None,
            sample: None,
            top: None,
            ports: false,
            firewall: false,
            external_ip: false,
            watch: Some(WatchConfig {
                interval: Duration::from_millis(60),
                window: Duration::from_secs(30),
                max_ring_mb: 1,
            }),
        };
        let plan = compile(&args, &[]).expect("plan");
        let rules = compile_rules(&[RuleConfig {
            id: "hot-cpu".to_string(),
            name: "Sustained hot CPU".to_string(),
            select: "hw:prod:L2:temp:node1:*:val".to_string(),
            field: "temp_c".to_string(),
            kind: RuleKind::Threshold,
            op: RuleOp::Ge,
            value: serde_json::json!(80.0),
            unit: "celsius".to_string(),
            immediate: Some(false),
            for_duration: Some("80ms".to_string()),
            cooldown: None,
            max_gap: Some("5s".to_string()),
        }])
        .expect("rules");

        let host = Host {
            fleet: "prod".to_string(),
            id: "node1".to_string(),
            tags: Vec::new(),
            transport: HostTransportSpec::Ssh {
                alias: "node1".to_string(),
            },
        };

        let call_num = Arc::new(AtomicUsize::new(0));
        let poller: FleetPollerFn = Arc::new(move |h, _plan, _dl, _to, _opts| {
            let n = call_num.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move {
                if n == 1 {
                    // Second admission stalls long enough that rounds 2 and 3 observe Skipped!
                    tokio::time::sleep(Duration::from_millis(260)).await;
                }
                let at = format_utc_rfc3339(now_utc_unix_ms());
                let m = MetricEntry {
                    address: format!("hw:{}:L2:temp:{}:t0:val", h.fleet, h.id),
                    field: "temp_c".to_string(),
                    value: Some(MetricValue::Float(92.0)),
                    unit: "celsius".to_string(),
                    unavailable: None,
                    source: MetricSource {
                        provider: "test".to_string(),
                        class: "observed".to_string(),
                        scope: None,
                        at: at.clone(),
                        elapsed_ms: Some(1),
                        sample_count: 1,
                        estimated: false,
                        partial: false,
                    },
                };
                HostResult {
                    host_id: h.id.clone(),
                    frame: HostFrame {
                        id: h.id,
                        collector: CollectorKind::Glassbox,
                        status: HostStatus::Ok,
                        at,
                        boot_id: Some("boot-skip".to_string()),
                        elapsed_ms: 1,
                        metrics: vec![m.clone()],
                        error: None,
                    },
                    eval_metrics: vec![m],
                    facts: None,
                    warnings: Vec::new(),
                }
            })
        });

        let mut out = Vec::new();
        let exit = run_fleet_watch_internal(
            vec![host],
            ResolvedFormat::Jsonl,
            &plan,
            args.watch.unwrap(),
            Duration::from_millis(45),
            Some(RecordConfig {
                path: hist_path.clone(),
                max_file_bytes: None,
            }),
            rules,
            AlertSinks::default(),
            Arc::new(AtomicBool::new(false)),
            Some(3),
            &mut out,
            || false,
            |_| WritableWait::Ready,
            Some(poller),
        );
        assert!(
            matches!(exit, 0 | 2),
            "fleet watch with skipped rounds must finish cleanly (0 or 2), got {exit}"
        );

        let out_str = String::from_utf8(out).expect("utf8");
        let lines: Vec<serde_json::Value> = out_str
            .lines()
            .map(|l| serde_json::from_str(l).expect("json"))
            .collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0]["hosts"][0]["status"], "ok");
        assert_eq!(lines[1]["hosts"][0]["status"], "skipped");
        assert_eq!(lines[2]["hosts"][0]["status"], "skipped");
        for l in &lines {
            assert!(
                l["alerts"].as_array().expect("alerts").is_empty(),
                "skipped ticks must never advance sustained rules: {l}"
            );
        }

        // Report over recorded JSONL must count ONLY the 1 fresh numeric observation, NOT 3!
        let reader = open_for_report(&hist_path).expect("open history for report");
        let summary = rollup(reader, 0).expect("generate report");
        let report_frame = summary.into_frame();
        let report = report_frame.report.expect("report payload");
        let temp_series = report
            .series
            .iter()
            .find(|s| s.field == "temp_c")
            .expect("temp_c series present");
        assert_eq!(
            temp_series.count, 1,
            "skipped fleet watch rounds must not duplicate carried-forward numeric readings in report"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Regression tests for `final-fleet-watch-ring-unused` and `final-fleet-select-drops-rule-inputs`:
    /// verifies fleet watch emits `hw:<fleet>:L4:mem:<host>:agg:oom_slope` after 3 depleting host
    /// samples AND evaluates a rule whose input metric is hidden by `--select` without leaking it!
    #[test]
    fn final_fleet_watch_emits_oom_slope_and_evaluates_hidden_rule_inputs() {
        use crate::hardware::facts::{Reading, Reason};
        use crate::sysinfo::args::RunMode;
        use crate::sysinfo::config::{RuleConfig, RuleKind, RuleOp};
        use crate::sysinfo::plan::compile;
        use crate::sysinfo::rules::compile_rules;
        use std::sync::atomic::AtomicUsize;

        let rules = compile_rules(&[RuleConfig {
            id: "fleet-slope".to_string(),
            name: "Fleet OOM slope".to_string(),
            select: "hw:prod:L4:mem:node1:agg:oom_slope".to_string(),
            field: "oom_slope".to_string(),
            kind: RuleKind::Slope,
            op: RuleOp::Ge,
            value: serde_json::json!(0.5),
            unit: "GiB/min".to_string(),
            immediate: Some(true),
            for_duration: None,
            cooldown: None,
            max_gap: Some("5m".to_string()),
        }])
        .expect("slope rule");

        // Case 1: Unfiltered fleet watch emits `hw:prod:L4:mem:node1:agg:oom_slope` after 3 depleting samples.
        let args = ValidatedArgs {
            mode: RunMode::Watch,
            format: ResolvedFormat::Jsonl,
            pretty: false,
            select: None,
            output_dir: None,
            sample: None,
            top: None,
            ports: false,
            firewall: false,
            external_ip: false,
            watch: Some(WatchConfig {
                interval: Duration::from_millis(60),
                window: Duration::from_secs(30),
                max_ring_mb: 1,
            }),
        };
        let plan = compile(&args, &rules).expect("plan");
        let host = Host {
            fleet: "prod".to_string(),
            id: "node1".to_string(),
            tags: Vec::new(),
            transport: HostTransportSpec::Ssh {
                alias: "node1".to_string(),
            },
        };

        let seq = Arc::new(AtomicUsize::new(0));
        let gib = 1024u64 * 1024 * 1024;
        let poller: FleetPollerFn = Arc::new(move |h, _plan, _dl, _to, _opts| {
            let step = seq.fetch_add(1, Ordering::SeqCst) as u64;
            Box::pin(async move {
                let now_ms = now_utc_unix_ms();
                let at = format_utc_rfc3339(now_ms);
                let prov = Provenance::observed("test:fleet", now_ms);
                let mut facts = Facts::empty(now_ms, "linux", "x86_64", Reason::NotPresent, &prov);
                facts.host.boot_id = Reading::available("boot-slope".to_string(), prov.clone());
                // Drop 2 GiB per 60ms tick -> huge positive depletion slope (>> 0.5 GiB/min)!
                let avail = 10u64.saturating_sub(step.saturating_mul(2)) * gib;
                facts.memory.available_bytes = Reading::available(avail, prov);
                HostResult {
                    host_id: h.id.clone(),
                    frame: HostFrame {
                        id: h.id,
                        collector: CollectorKind::Glassbox,
                        status: HostStatus::Ok,
                        at,
                        boot_id: Some("boot-slope".to_string()),
                        elapsed_ms: 1,
                        metrics: Vec::new(),
                        error: None,
                    },
                    eval_metrics: Vec::new(),
                    facts: Some(facts),
                    warnings: Vec::new(),
                }
            })
        });

        let mut out = Vec::new();
        let exit = run_fleet_watch_internal(
            vec![host.clone()],
            ResolvedFormat::Jsonl,
            &plan,
            args.watch.unwrap(),
            Duration::from_millis(500),
            None,
            rules.clone(),
            AlertSinks::default(),
            Arc::new(AtomicBool::new(false)),
            Some(3),
            &mut out,
            || false,
            |_| WritableWait::Ready,
            Some(poller),
        );
        assert_eq!(
            exit, 2,
            "3 depleting samples must fire slope rule -> exit 2"
        );
        let lines: Vec<serde_json::Value> = String::from_utf8(out)
            .expect("utf8")
            .lines()
            .map(|l| serde_json::from_str(l).expect("json"))
            .collect();
        assert_eq!(lines.len(), 3);
        let third_metrics = lines[2]["hosts"][0]["metrics"]
            .as_array()
            .expect("third metrics");
        let slope_entry = third_metrics
            .iter()
            .find(|m| {
                m["address"] == "hw:prod:L4:mem:node1:agg:oom_slope" && m["field"] == "oom_slope"
            })
            .expect("fleet watch must emit L4 oom_slope metric");
        assert!(
            slope_entry["value"].as_f64().unwrap_or(0.0) > 0.5,
            "expected positive depletion slope: {slope_entry}"
        );
        assert!(
            lines[2]["alerts"]
                .as_array()
                .expect("alerts")
                .iter()
                .any(|a| a["rule_id"] == "fleet-slope" && a["state"] == "firing")
        );

        // Case 2: `--select` hides `L4:mem:*:oom_slope` (selects only `L1:host`), yet the slope rule STILL fires!
        let mut filtered_args = args;
        filtered_args.select = Some("hw:prod:L1:host:node1:*".to_string());
        let filtered_plan = compile(&filtered_args, &rules).expect("filtered plan");
        let seq2 = Arc::new(AtomicUsize::new(0));
        let poller2: FleetPollerFn = Arc::new(move |h, _plan, _dl, _to, _opts| {
            let step = seq2.fetch_add(1, Ordering::SeqCst) as u64;
            Box::pin(async move {
                let now_ms = now_utc_unix_ms();
                let at = format_utc_rfc3339(now_ms);
                let prov = Provenance::observed("test:fleet", now_ms);
                let mut facts = Facts::empty(now_ms, "linux", "x86_64", Reason::NotPresent, &prov);
                facts.host.boot_id = Reading::available("boot-slope".to_string(), prov.clone());
                let avail = 10u64.saturating_sub(step.saturating_mul(2)) * gib;
                facts.memory.available_bytes = Reading::available(avail, prov);
                HostResult {
                    host_id: h.id.clone(),
                    frame: HostFrame {
                        id: h.id,
                        collector: CollectorKind::Glassbox,
                        status: HostStatus::Ok,
                        at,
                        boot_id: Some("boot-slope".to_string()),
                        elapsed_ms: 1,
                        metrics: Vec::new(),
                        error: None,
                    },
                    eval_metrics: Vec::new(),
                    facts: Some(facts),
                    warnings: Vec::new(),
                }
            })
        });
        let mut out2 = Vec::new();
        let exit2 = run_fleet_watch_internal(
            vec![host],
            ResolvedFormat::Jsonl,
            &filtered_plan,
            filtered_args.watch.unwrap(),
            Duration::from_millis(500),
            None,
            rules,
            AlertSinks::default(),
            Arc::new(AtomicBool::new(false)),
            Some(3),
            &mut out2,
            || false,
            |_| WritableWait::Ready,
            Some(poller2),
        );
        assert_eq!(exit2, 2, "hidden slope rule must still fire under --select");
        let lines2: Vec<serde_json::Value> = String::from_utf8(out2)
            .expect("utf8")
            .lines()
            .map(|l| serde_json::from_str(l).expect("json"))
            .collect();
        let third_vis = lines2[2]["hosts"][0]["metrics"]
            .as_array()
            .expect("vis metrics");
        assert!(
            !third_vis
                .iter()
                .any(|m| m["address"] == "hw:prod:L4:mem:node1:agg:oom_slope"),
            "hidden oom_slope must NOT leak into stdout metrics when excluded by --select"
        );
        assert!(
            lines2[2]["alerts"]
                .as_array()
                .expect("alerts")
                .iter()
                .any(|a| a["rule_id"] == "fleet-slope" && a["state"] == "firing")
        );
    }

    /// Regression tests for `final-fleet-watch-leaves-ssh-probes-running` and
    /// `final-fleet-watch-output-blocks-cancellation`: verifies cooperative cancellation reaps
    /// active SSH child probes promptly and interactive `q` + cancellable output exits cleanly.
    #[cfg(unix)]
    #[test]
    fn final_fleet_watch_cancellation_reaps_ssh_child_and_honors_quit_key() {
        use crate::sysinfo::args::RunMode;
        use crate::sysinfo::plan::compile;
        use std::os::unix::fs::PermissionsExt;

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../sandbox")
            .join(format!("fleet-cancel-reap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let pid_file = dir.join("child.pid");
        let fake_ssh = dir.join("fake_ssh.sh");
        std::fs::write(
            &fake_ssh,
            format!(
                "#!/bin/sh\necho $$ > \"{}\"\nsleep 30\n",
                pid_file.display()
            ),
        )
        .expect("write fake ssh");
        std::fs::set_permissions(&fake_ssh, std::fs::Permissions::from_mode(0o700))
            .expect("chmod fake ssh");

        let args = ValidatedArgs {
            mode: RunMode::Snapshot,
            format: ResolvedFormat::Json,
            pretty: false,
            select: None,
            output_dir: None,
            sample: None,
            top: None,
            ports: false,
            firewall: false,
            external_ip: false,
            watch: None,
        };
        let plan = compile(&args, &[]).expect("plan");
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let pid_check = pid_file.clone();
        let trigger = std::thread::spawn(move || {
            let dl = Instant::now() + Duration::from_secs(2);
            while !pid_check.exists() && Instant::now() < dl {
                std::thread::sleep(Duration::from_millis(10));
            }
            cancel_bg.store(true, Ordering::SeqCst);
        });

        let started = Instant::now();
        let outcome = poll_ssh_host(
            "adhoc",
            "slow-box",
            "slow-box",
            &plan,
            Instant::now() + Duration::from_secs(10),
            Duration::from_secs(10),
            &SshInvokeOptions {
                ssh_bin: fake_ssh,
                control_path: None,
                cancel: Some(Arc::clone(&cancel)),
            },
        );
        trigger.join().expect("trigger join");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "cancelled poll_ssh_host must terminate immediately rather than waiting 10s"
        );
        assert_eq!(outcome.host_frame.status, HostStatus::Offline);
        if let Ok(pid_txt) = std::fs::read_to_string(&pid_file)
            && let Ok(pid) = pid_txt.trim().parse::<libc::pid_t>()
        {
            // SAFETY: signal 0 checks process liveness without disturbing anything.
            let alive = unsafe { libc::kill(pid, 0) } == 0;
            assert!(
                !alive,
                "cancelled SSH probe child pid {pid} must be terminated and reaped before return"
            );
        }

        // Also verify `run_fleet_watch_internal` exits cleanly on `poll_quit() == true` and
        // `WritableWait::Cancelled` without hanging!
        let quit_flag = Arc::new(AtomicBool::new(true));
        let quit_ref = Arc::clone(&quit_flag);
        let mut out = Vec::new();
        let exit = run_fleet_watch_internal(
            vec![Host {
                fleet: "prod".to_string(),
                id: "n1".to_string(),
                tags: Vec::new(),
                transport: HostTransportSpec::Ssh {
                    alias: "n1".to_string(),
                },
            }],
            ResolvedFormat::Jsonl,
            &plan,
            WatchConfig {
                interval: Duration::from_millis(50),
                window: Duration::from_secs(10),
                max_ring_mb: 1,
            },
            Duration::from_secs(1),
            None,
            Vec::new(),
            AlertSinks::default(),
            Arc::new(AtomicBool::new(false)),
            None,
            &mut out,
            move || quit_ref.load(Ordering::SeqCst),
            |_| WritableWait::Cancelled,
            None,
        );
        assert_eq!(exit, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Regression test for `r2-fleet-watch-replays-old-slope-on-missing-memory`: after 3 depleting
    /// samples warm the fleet watch ring and arm a sustained `for:` slope rule, a 4th partial
    /// snapshot with unavailable memory (and separately a reboot without fresh memory) MUST emit
    /// unavailable `oom_slope` (`insufficient_samples`) and MUST NOT advance or fire the pending rule.
    #[test]
    fn r2_fleet_watch_missing_memory_or_reboot_does_not_replay_slope_or_advance_rule() {
        use crate::hardware::facts::{Reading, Reason};
        use crate::sysinfo::args::RunMode;
        use crate::sysinfo::config::{RuleConfig, RuleKind, RuleOp};
        use crate::sysinfo::plan::compile;
        use crate::sysinfo::rules::compile_rules;
        use std::sync::atomic::AtomicUsize;

        let rules = compile_rules(&[RuleConfig {
            id: "sustained-slope".to_string(),
            name: "Sustained OOM slope".to_string(),
            select: "hw:prod:L4:mem:node1:agg:oom_slope".to_string(),
            field: "oom_slope".to_string(),
            kind: RuleKind::Slope,
            op: RuleOp::Ge,
            value: serde_json::json!(0.5),
            unit: "GiB/min".to_string(),
            immediate: Some(false),
            for_duration: Some("40ms".to_string()),
            cooldown: None,
            max_gap: Some("5m".to_string()),
        }])
        .expect("sustained slope rule");

        let args = ValidatedArgs {
            mode: RunMode::Watch,
            format: ResolvedFormat::Jsonl,
            pretty: false,
            select: None,
            output_dir: None,
            sample: None,
            top: None,
            ports: false,
            firewall: false,
            external_ip: false,
            watch: Some(WatchConfig {
                interval: Duration::from_millis(60),
                window: Duration::from_secs(30),
                max_ring_mb: 1,
            }),
        };
        let plan = compile(&args, &rules).expect("plan");
        let host = Host {
            fleet: "prod".to_string(),
            id: "node1".to_string(),
            tags: Vec::new(),
            transport: HostTransportSpec::Ssh {
                alias: "node1".to_string(),
            },
        };
        let gib = 1024u64 * 1024 * 1024;

        for (label, fourth_boot_id) in [
            ("same-boot-partial", "boot-A"),
            ("reboot-partial", "boot-B"),
        ] {
            let seq = Arc::new(AtomicUsize::new(0));
            let boot4 = fourth_boot_id.to_string();
            let poller: FleetPollerFn = Arc::new(move |h, _plan, _dl, _to, _opts| {
                let step = seq.fetch_add(1, Ordering::SeqCst) as u64;
                let boot4_cl = boot4.clone();
                Box::pin(async move {
                    let now_ms = now_utc_unix_ms();
                    let at = format_utc_rfc3339(now_ms);
                    let prov = Provenance::observed("test:fleet", now_ms);
                    let mut facts =
                        Facts::empty(now_ms, "linux", "x86_64", Reason::NotPresent, &prov);
                    let boot = if step < 3 {
                        "boot-A"
                    } else {
                        boot4_cl.as_str()
                    };
                    facts.host.boot_id = Reading::available(boot.to_string(), prov.clone());
                    if step < 3 {
                        let avail = 10u64.saturating_sub(step.saturating_mul(2)) * gib;
                        facts.memory.available_bytes = Reading::available(avail, prov);
                    } else {
                        // Tick 4: partial snapshot with unavailable memory!
                        facts.memory.available_bytes =
                            Reading::unavailable(Reason::PermissionDenied, prov);
                    }
                    HostResult {
                        host_id: h.id.clone(),
                        frame: HostFrame {
                            id: h.id,
                            collector: CollectorKind::Glassbox,
                            status: HostStatus::Ok,
                            at,
                            boot_id: Some(boot.to_string()),
                            elapsed_ms: 1,
                            metrics: Vec::new(),
                            error: None,
                        },
                        eval_metrics: Vec::new(),
                        facts: Some(facts),
                        warnings: Vec::new(),
                    }
                })
            });

            let mut out = Vec::new();
            let exit = run_fleet_watch_internal(
                vec![host.clone()],
                ResolvedFormat::Jsonl,
                &plan,
                args.watch.unwrap(),
                Duration::from_millis(500),
                None,
                rules.clone(),
                AlertSinks::default(),
                Arc::new(AtomicBool::new(false)),
                Some(4),
                &mut out,
                || false,
                |_| WritableWait::Ready,
                Some(poller),
            );
            assert!(
                matches!(exit, 0 | 2),
                "{label}: fleet watch must complete cleanly (subsecond warning may degrade health to 2); got {exit}"
            );
            let lines: Vec<serde_json::Value> = String::from_utf8(out)
                .expect("utf8")
                .lines()
                .map(|l| serde_json::from_str(l).expect("json"))
                .collect();
            assert_eq!(lines.len(), 4);
            for (round_i, l) in lines.iter().enumerate() {
                assert!(
                    l["alerts"].as_array().expect("alerts").is_empty(),
                    "{label}: round {round_i} must not fire sustained slope rule: {l}"
                );
            }

            // Tick 3 warmed the ring with a valid positive slope (rule pending, not yet fired).
            let tick3_slope = lines[2]["hosts"][0]["metrics"]
                .as_array()
                .expect("tick3 metrics")
                .iter()
                .find(|m| {
                    m["address"] == "hw:prod:L4:mem:node1:agg:oom_slope"
                        && m["field"] == "oom_slope"
                })
                .expect("tick 3 slope entry");
            assert!(
                tick3_slope["value"].as_f64().unwrap_or(0.0) > 0.5,
                "{label}: tick 3 should establish a warm positive slope"
            );

            // Tick 4 has unavailable memory -> slope MUST be null / insufficient_samples and rule MUST NOT fire!
            let tick4_slope = lines[3]["hosts"][0]["metrics"]
                .as_array()
                .expect("tick4 metrics")
                .iter()
                .find(|m| {
                    m["address"] == "hw:prod:L4:mem:node1:agg:oom_slope"
                        && m["field"] == "oom_slope"
                })
                .expect("tick 4 slope entry");
            assert!(
                tick4_slope["value"].is_null(),
                "{label}: tick 4 must not replay old slope value: {tick4_slope}"
            );
            assert_eq!(tick4_slope["unavailable"], "insufficient_samples");
            assert!(
                lines[3]["alerts"].as_array().expect("alerts").is_empty(),
                "{label}: missing memory must not advance/fire pending sustained slope rule: {}",
                lines[3]
            );
        }
    }
}
