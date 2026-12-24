//! Module: glassbox-cli `sysinfo` bounded multi-host fleet scheduler, ControlMaster pool, and fleet export/watch.
//! File: sysinfo/fleet.rs.
//! Responsibility: Dispatch `async fn poll(host, plan, deadline)` over a closed transport enum (`Ssh` in Wave 5, `Http` stub ready for Wave 6), enforce 8-permit bounded concurrency and `<= 64` input-ordered slots, manage Unix foreground `ssh -MN` ControlMaster lifecycles with verified owned socket cleanup, rotate fairly and skip in-flight slow hosts in `--fleet --watch`, and export multi-host `HardwareProfileRegistry` v1 registries.

use crate::hardware::facts::Facts;
use crate::sysinfo::args::{RecordConfig, ResolvedFormat, ValidatedArgs, WatchConfig};
use crate::sysinfo::config::{FleetConfig, HostTransport, MAX_FLEET_HOSTS};
use crate::sysinfo::frame::{
    CollectorKind, ERR_COLLECTION_FAILED, Frame, FrameError, FrameWarning, HostFrame, HostStatus,
    format_utc_rfc3339, now_utc_unix_ms, sanitize_message,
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
    BoundedRenderSlot, RenderSubmitError, Ring, advance_absolute_deadline, point_from_facts,
};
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
    /// Normalized `glassbox.sysinfo/v1` host frame.
    pub frame: HostFrame,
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
                facts: None,
                warnings: Vec::new(),
            });

            HostResult {
                host_id: host.id.clone(),
                frame: outcome.host_frame,
                facts: outcome.facts,
                warnings: outcome.warnings,
            }
        }
        HostTransportSpec::Http { .. } => HostResult {
            host_id: host.id.clone(),
            frame: HostFrame {
                id: host.id.clone(),
                collector: CollectorKind::Http,
                status: HostStatus::Error,
                at: format_utc_rfc3339(now_utc_unix_ms()),
                boot_id: None,
                elapsed_ms: 0,
                metrics: Vec::new(),
                error: Some(FrameError {
                    code: "unsupported_transport".to_string(),
                    message: "HTTP fleet transport is not yet enabled in this slice.".to_string(),
                    hint: None,
                    span: None,
                    did_you_mean: None,
                }),
            },
            facts: None,
            warnings: Vec::new(),
        },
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

/// Runs bounded `--fleet --watch` (or `--hosts --watch`) with fair rotation, in-flight skip,
/// stale timestamp preservation, owned Unix `ControlMasterPool`, optional `--record`, `--rules`,
/// and external alert sinks (`DeliveryWorker`).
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
        if validated.format == ResolvedFormat::Text {
            let _ = render_text(&frame, None, true, out);
        } else if let Ok(b) = encode_json(&frame, false) {
            let _ = out.write_all(&b);
        }
        let _ = out.flush();
        return 0;
    }

    let cancel = Arc::new(AtomicBool::new(false));
    #[cfg(unix)]
    let _sig = FleetSignalGuard::install(Arc::clone(&cancel));

    let slot = Arc::new(BoundedRenderSlot::new());
    let slot_prod = Arc::clone(&slot);
    let cancel_prod = Arc::clone(&cancel);
    let subsecond_warn = cfg.interval < Duration::from_secs(1);

    let last_status = std::thread::scope(|scope| {
        let producer = scope.spawn(move || -> i32 {
            let host_count = admitted.len();
            let mut ring = Ring::new(cfg.max_ring_mb, cfg.window);
            let interval_ms = u64::try_from(cfg.interval.as_millis()).ok();
            let mut rule_state = RuleState::watch(interval_ms.unwrap_or(10_000));
            let mut recorder =
                record.map(|rc| HistoryRecorder::new(rc.path, rc.max_file_bytes, interval_ms));
            let delivery_worker = if sinks.has_any() {
                Some(DeliveryWorker::start(sinks.clone()))
            } else {
                None
            };

            let mut master_pool = ControlMasterPool::new(PathBuf::from("ssh"), host_count).ok();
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

            let start = Instant::now();
            let mut next_tick = start;
            let mut round_idx: u64 = 0;
            let mut last_completed_exit: i32 = 0;
            let mut delivery_failed = false;

            loop {
                if cancel_prod.load(Ordering::SeqCst) || slot_prod.has_fatal_io() {
                    break;
                }
                let mut now = Instant::now();
                while now < next_tick {
                    if cancel_prod.load(Ordering::SeqCst) || slot_prod.has_fatal_io() {
                        break;
                    }
                    std::thread::sleep((next_tick - now).min(Duration::from_millis(20)));
                    now = Instant::now();
                }
                if cancel_prod.load(Ordering::SeqCst) || slot_prod.has_fatal_io() {
                    break;
                }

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
                    };
                    let plan_clone = plan.clone();
                    let permits = permit_pool.clone();
                    let slots_ref = slot_table.clone();

                    rt.spawn(async move {
                        let _permit = permits.acquire().await;
                        let deadline = Instant::now() + timeout;
                        let res =
                            poll_with_options(&host, &plan_clone, deadline, timeout, opts).await;
                        slots_ref.complete(idx, generation, res);
                    });
                }

                // Wait up to min(timeout, interval) for this tick's admitted hosts to complete without exceeding cadence.
                let drain_until = tick_start + timeout.min(cfg.interval);
                while Instant::now() < drain_until {
                    if cancel_prod.load(Ordering::SeqCst) {
                        break;
                    }
                    if slot_table.all_non_skipped_done(&skipped_mask) {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(15));
                }

                // Atomically drain completed results and snapshot `in_flight` under ONE lock so
                // no host slot can ever be dropped between worker completion and round assembly.
                let mono_ms = u64::try_from(tick_start.saturating_duration_since(start).as_millis())
                    .unwrap_or(u64::MAX);
                let mut host_frames = Vec::with_capacity(host_count);
                let drained_slots = slot_table.drain_round();

                for (idx, drained) in drained_slots.into_iter().enumerate() {
                    if let Some(res) = drained.completed {
                        round_warnings.extend(res.warnings);
                        if let Some(facts) = &res.facts {
                            ring.push(point_from_facts(idx as u16, facts, mono_ms));
                        }
                        last_host_frames[idx] = Some(res.frame.clone());
                        host_frames.push(res.frame);
                    } else if skipped_mask[idx] || drained.in_flight {
                        // Preserve prior collected timestamp and metrics as stale with HostStatus::Skipped!
                        let skipped_frame = match &last_host_frames[idx] {
                            Some(prev) => {
                                let mut stale = prev.clone();
                                stale.status = HostStatus::Skipped;
                                stale
                            }
                            None => HostFrame {
                                id: admitted[idx].id.clone(),
                                collector: match admitted[idx].transport {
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
                        };
                        host_frames.push(skipped_frame);
                    }
                }

                let mut frame = Frame::from_fleet_hosts(host_frames, round_warnings, None);
                rule_state.set_monotonic_ms(mono_ms);
                let eval_snap = frame.clone();
                let transitions = evaluate_and_apply(&eval_snap, &mut frame, &rules, &mut rule_state);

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
                    match rec.record_frame(&frame) {
                        Ok(rep) => frame.warnings.extend(rep.warnings),
                        Err(err) => {
                            eprintln!(
                                "error[history_invalid]: {}",
                                sanitize_message(&err.to_string())
                            );
                            slot_prod.close();
                            if let Some(mut pool) = master_pool {
                                pool.shutdown();
                            }
                            if let Some(worker) = delivery_worker {
                                let _ = worker.shutdown();
                            }
                            rt.shutdown_background();
                            return 1;
                        }
                    }
                }

                let encoded = match validated.format {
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
                            eprintln!(
                                "warning[render_backpressure]: output writer stalled; dropped fleet watch frame"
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

            // Deterministic teardown: stop admissions, close ControlMasters, drain/stop delivery worker, stop runtime.
            slot_prod.close();
            if let Some(mut pool) = master_pool {
                pool.shutdown();
            }
            if let Some(worker) = delivery_worker
                && worker.shutdown()
            {
                delivery_failed = true;
            }
            rt.shutdown_background();
            if delivery_failed {
                1
            } else {
                last_completed_exit
            }
        });

        while let Some(bytes) = slot.take_next_cancellable(&cancel) {
            if out.write_all(&bytes).is_err() || out.flush().is_err() {
                slot.mark_fatal_io();
                cancel.store(true, Ordering::SeqCst);
                break;
            }
        }

        producer.join().unwrap_or(1)
    });

    if slot.has_fatal_io() { 1 } else { last_status }
}

/// Signal guard for `--fleet --watch` setting an `AtomicBool` on `SIGINT`/`SIGTERM`.
#[cfg(unix)]
static FLEET_SIGNAL_FLAG: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn fleet_signal_handler(_sig: libc::c_int) {
    FLEET_SIGNAL_FLAG.store(true, Ordering::SeqCst);
}

#[cfg(unix)]
struct FleetSignalGuard {
    prev_int: libc::sigaction,
    prev_term: libc::sigaction,
    installed: bool,
    stop_poll: Arc<AtomicBool>,
    poller: Option<std::thread::JoinHandle<()>>,
}

#[cfg(unix)]
impl FleetSignalGuard {
    fn install(cancel: Arc<AtomicBool>) -> Self {
        FLEET_SIGNAL_FLAG.store(false, Ordering::SeqCst);
        let mut prev_int: libc::sigaction = unsafe { std::mem::zeroed() };
        let mut prev_term: libc::sigaction = unsafe { std::mem::zeroed() };
        let mut new_act: libc::sigaction = unsafe { std::mem::zeroed() };
        new_act.sa_sigaction = fleet_signal_handler as *const () as usize;
        new_act.sa_flags = 0;
        let installed = unsafe {
            libc::sigemptyset(&mut new_act.sa_mask);
            libc::sigaction(libc::SIGINT, &new_act, &mut prev_int) == 0
                && libc::sigaction(libc::SIGTERM, &new_act, &mut prev_term) == 0
        };
        let stop_poll = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_poll);
        let poller = std::thread::spawn(move || {
            while !stop_clone.load(Ordering::SeqCst) {
                if FLEET_SIGNAL_FLAG.load(Ordering::SeqCst) {
                    cancel.store(true, Ordering::SeqCst);
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
        });
        Self {
            prev_int,
            prev_term,
            installed,
            stop_poll,
            poller: Some(poller),
        }
    }
}

#[cfg(unix)]
impl Drop for FleetSignalGuard {
    fn drop(&mut self) {
        self.stop_poll.store(true, Ordering::SeqCst);
        if let Some(h) = self.poller.take() {
            let _ = h.join();
        }
        if self.installed {
            unsafe {
                libc::sigaction(libc::SIGINT, &self.prev_int, std::ptr::null_mut());
                libc::sigaction(libc::SIGTERM, &self.prev_term, std::ptr::null_mut());
            }
        }
    }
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
}
