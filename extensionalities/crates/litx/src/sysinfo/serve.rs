//! Module: glassbox-cli `sysinfo` lazy read-only HTTP/1 & Unix socket telemetry server (`--serve`).
//! File: sysinfo/serve.rs.
//! Responsibility: Enforce fail-closed bind safety gates (loopback / `0600` Unix socket default, tailnet-only non-loopback with constant-time Bearer auth and verified tunnel ingress), coalesce concurrent authorized `GET /v1/sysinfo` reads onto one in-flight collection with `1s` monotonic caching, drive optional idle-sleeping `--ring` polling that drops baselines/rule continuity on expiry, and clean up owned Unix socket inodes on `SIGINT`/`SIGTERM`.

use crate::calc::net_policy::{
    AddressScope, classify_address_scope, is_tailnet_range_ip, normalize_ip,
};
use crate::hardware::Facts;
use crate::sysinfo::args::{DEFAULT_SERVE_BIND, ServeRingConfig, ValidatedServeArgs};
use crate::sysinfo::config::{ServeConfig, load_sysinfo_config, resolve_sysinfo_config_path};
use crate::sysinfo::frame::{
    ERR_INVALID_CONFIG, ERR_INVALID_TOKEN_NAME, ERR_MISSING_CREDENTIAL, ERR_PUBLICATION_FAILED,
    ERR_UNSAFE_BIND, Frame, sanitize_message,
};
use crate::sysinfo::http::{
    HTTP_READ_TIMEOUT, MAX_HTTP_CONNECTIONS, MAX_HTTP_RESPONSE_BYTES, SecretToken,
    handle_http1_connection, write_429_saturated,
};
use crate::sysinfo::plan::Plan;
use crate::sysinfo::render::encode_json;
use crate::sysinfo::rules::{Rule, RuleState, evaluate_and_apply};
use crate::sysinfo::sample::derive_facts;
use crate::sysinfo::watch::{Ring, point_from_facts};
use std::collections::BTreeMap;
use std::future::Future;
use std::net::{IpAddr, SocketAddr};
use std::path::{Component, Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

/// Monotonic cache duration for successful `GET /v1/sysinfo` responses (`1s`).
pub const SERVE_CACHE_TTL: Duration = Duration::from_secs(1);

/// Soft wall-clock budget for local instant collection inside `--serve` (`40ms`).
const SERVE_INSTANT_BUDGET: Duration = Duration::from_millis(40);

/// Maximum Unix socket path length to stay safely inside `sockaddr_un.sun_path` across Unix targets.
#[cfg(unix)]
const MAX_UNIX_SOCKET_PATH_BYTES: usize = 103;

/// Structured startup error for `glassbox sysinfo --serve`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServeStartupError {
    /// Stable wire error code (`unsafe_bind`, `invalid_token_name`, `missing_credential`, `invalid_config`, `publication_failed`).
    pub code: &'static str,
    /// Sanitized diagnostic message capped at 256 UTF-8 bytes.
    pub message: String,
    /// CLI exit code (`64` for bind/usage/token-name errors, `1` for credential/config/publication errors).
    pub exit_code: i32,
}

impl ServeStartupError {
    fn new(code: &'static str, message: impl AsRef<str>, exit_code: i32) -> Self {
        Self {
            code,
            message: sanitize_message(message.as_ref()),
            exit_code,
        }
    }
}

/// Validated concrete bind target produced by [`validate_bind_target`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidatedBindTarget {
    /// Local loopback TCP bind (`127.0.0.1:<port>` or `[::1]:<port>`).
    TcpLoopback(SocketAddr),
    /// Verified Tailscale tunnel TCP bind with interface restriction and peer range filtering.
    TcpTailnet {
        /// Concrete local tailnet address (`100.64.0.0/10` or `fd7a:115c:a1e0::/48`).
        addr: SocketAddr,
        /// Verified local tunnel interface name (for example `"tailscale0"`).
        interface: String,
    },
    /// Private Unix domain socket under an anchored `0700` parent directory (`0600` socket).
    UnixSocket(PathBuf),
}

/// Local network interface snapshot used by the bind safety gate (injectable for deterministic tests).
pub trait LocalTunnelInspector {
    /// Returns local `(ipv4s, ipv6s)` mapped by interface name.
    fn interface_addrs(&self) -> BTreeMap<String, (Vec<String>, Vec<String>)>;

    /// Reports whether `interface` is corroborated as an active local Tailscale tunnel device.
    fn is_verified_tailscale_tunnel(
        &self,
        interface: &str,
        ipv4: &[String],
        ipv6: &[String],
    ) -> bool;
}

/// Production [`LocalTunnelInspector`] reading kernel interface tables and sysfs passively.
pub struct SystemTunnelInspector;

impl LocalTunnelInspector for SystemTunnelInspector {
    fn interface_addrs(&self) -> BTreeMap<String, (Vec<String>, Vec<String>)> {
        #[cfg(unix)]
        {
            crate::hardware::linux::net::query_local_interface_addrs()
        }
        #[cfg(not(unix))]
        {
            BTreeMap::new()
        }
    }

    fn is_verified_tailscale_tunnel(
        &self,
        interface: &str,
        ipv4: &[String],
        ipv6: &[String],
    ) -> bool {
        #[cfg(target_os = "linux")]
        {
            use crate::hardware::classify::classify_net_interface;
            use crate::hardware::facts::NetKind;

            let iface_dir = Path::new("/sys/class/net").join(interface);
            let is_tun = iface_dir.join("tun_flags").exists()
                || std::fs::read_to_string(iface_dir.join("type"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u32>().ok())
                    == Some(65534);
            if !is_tun {
                return false;
            }
            let oper = std::fs::read_to_string(iface_dir.join("operstate"))
                .ok()
                .map(|s| s.trim().to_ascii_lowercase());
            if oper.as_deref() == Some("down") {
                return false;
            }
            classify_net_interface(interface, false, false, false, None, ipv4, ipv6)
                == NetKind::Tailscale
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (interface, ipv4, ipv6);
            false
        }
    }
}

/// Validates a `--serve` bind string against ADR-005 bind safety gates.
///
/// Rejects wildcards (`0.0.0.0`, `::`), public IPs, RFC1918/ULA LAN binds, link-local, metadata,
/// multicast, and unverified tailnet binds with exit `64` (`unsafe_bind`).
/// Non-loopback tailnet binds require:
/// 1. Explicit `--token-env <VAR>` on the CLI,
/// 2. Explicit `serve.transport == "tailnet"` and `serve.interface` in `sysinfo.json`,
/// 3. Verified local Tailscale tunnel interface actually carrying the exact bind IP.
pub fn validate_bind_target(
    raw_bind: &str,
    cli_token_env: Option<&str>,
    serve_cfg: Option<&ServeConfig>,
    inspector: &dyn LocalTunnelInspector,
) -> Result<ValidatedBindTarget, ServeStartupError> {
    if let Some(unix_raw) = raw_bind.strip_prefix("unix:") {
        if unix_raw.is_empty() {
            return Err(ServeStartupError::new(
                ERR_UNSAFE_BIND,
                "unix: bind target must specify an absolute filesystem path.",
                64,
            ));
        }
        if unix_raw.contains('\0') {
            return Err(ServeStartupError::new(
                ERR_UNSAFE_BIND,
                "unix: bind path must not contain NUL bytes.",
                64,
            ));
        }
        let path = PathBuf::from(unix_raw);
        if !path.is_absolute() {
            return Err(ServeStartupError::new(
                ERR_UNSAFE_BIND,
                "unix: bind path must be an absolute path.",
                64,
            ));
        }
        if path.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(ServeStartupError::new(
                ERR_UNSAFE_BIND,
                "unix: bind path must not contain '..' traversal segments.",
                64,
            ));
        }
        if path.file_name().is_none() || path.parent().is_none() {
            return Err(ServeStartupError::new(
                ERR_UNSAFE_BIND,
                "unix: bind path must include a parent directory and socket filename.",
                64,
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            if path.as_os_str().as_bytes().len() > MAX_UNIX_SOCKET_PATH_BYTES {
                return Err(ServeStartupError::new(
                    ERR_UNSAFE_BIND,
                    "unix: socket path exceeds Unix sun_path byte limit.",
                    64,
                ));
            }
            return Ok(ValidatedBindTarget::UnixSocket(path));
        }
        #[cfg(not(unix))]
        {
            return Err(ServeStartupError::new(
                ERR_UNSAFE_BIND,
                "Unix domain socket serving is unsupported on this platform.",
                64,
            ));
        }
    }

    let addr: SocketAddr = raw_bind.parse().map_err(|_| {
        ServeStartupError::new(
            ERR_UNSAFE_BIND,
            "Invalid --bind address; expected concrete IP:port (for example 127.0.0.1:7420) or unix:<abs-path>.",
            64,
        )
    })?;

    let norm_ip = normalize_ip(addr.ip());
    if norm_ip.is_unspecified() {
        return Err(ServeStartupError::new(
            ERR_UNSAFE_BIND,
            "Wildcard bind addresses (0.0.0.0 / ::) are forbidden; bind loopback, unix:, or verified tailnet.",
            64,
        ));
    }

    match classify_address_scope(norm_ip) {
        AddressScope::Loopback => Ok(ValidatedBindTarget::TcpLoopback(SocketAddr::new(
            norm_ip,
            addr.port(),
        ))),
        AddressScope::Public => Err(ServeStartupError::new(
            ERR_UNSAFE_BIND,
            "Binding directly to a public IP address is forbidden; use loopback or unix: behind an operator HTTPS reverse proxy.",
            64,
        )),
        AddressScope::PrivateLan => Err(ServeStartupError::new(
            ERR_UNSAFE_BIND,
            "Direct LAN binding is forbidden; terminate HTTPS at an operator reverse proxy forwarding to authenticated loopback or unix:.",
            64,
        )),
        AddressScope::Forbidden => Err(ServeStartupError::new(
            ERR_UNSAFE_BIND,
            "Binding to unspecified, link-local, multicast, or reserved addresses is forbidden.",
            64,
        )),
        AddressScope::Tailnet => {
            if cli_token_env.is_none() {
                return Err(ServeStartupError::new(
                    ERR_UNSAFE_BIND,
                    "Non-loopback tailnet bind requires explicit --token-env <VAR>.",
                    64,
                ));
            }
            let Some(cfg) = serve_cfg else {
                return Err(ServeStartupError::new(
                    ERR_UNSAFE_BIND,
                    "Non-loopback tailnet bind requires explicit serve.transport=\"tailnet\" and serve.interface in sysinfo.json.",
                    64,
                ));
            };
            if cfg.transport.as_deref() != Some("tailnet") {
                return Err(ServeStartupError::new(
                    ERR_UNSAFE_BIND,
                    "Non-loopback bind requires serve.transport=\"tailnet\" in sysinfo.json.",
                    64,
                ));
            }
            let Some(iface) = cfg.interface.as_deref().filter(|s| !s.trim().is_empty()) else {
                return Err(ServeStartupError::new(
                    ERR_UNSAFE_BIND,
                    "Tailnet bind requires explicit serve.interface naming the local Tailscale tunnel.",
                    64,
                ));
            };
            if iface.len() > 15 || iface.bytes().any(|b| b == 0 || b.is_ascii_control()) {
                return Err(ServeStartupError::new(
                    ERR_UNSAFE_BIND,
                    "Configured serve.interface is not a valid local network interface name.",
                    64,
                ));
            }

            let ifaces = inspector.interface_addrs();
            let Some((v4s, v6s)) = ifaces.get(iface) else {
                return Err(ServeStartupError::new(
                    ERR_UNSAFE_BIND,
                    "Configured serve.interface does not exist on this host.",
                    64,
                ));
            };
            if !inspector.is_verified_tailscale_tunnel(iface, v4s, v6s) {
                return Err(ServeStartupError::new(
                    ERR_UNSAFE_BIND,
                    "Configured serve.interface could not be verified as an active local Tailscale tunnel.",
                    64,
                ));
            }

            let carries_bind_ip = v4s
                .iter()
                .chain(v6s.iter())
                .filter_map(|s| s.parse::<IpAddr>().ok())
                .any(|ip| normalize_ip(ip) == norm_ip);
            if !carries_bind_ip {
                return Err(ServeStartupError::new(
                    ERR_UNSAFE_BIND,
                    "Verified tailnet interface does not carry the requested --bind IP address.",
                    64,
                ));
            }

            Ok(ValidatedBindTarget::TcpTailnet {
                addr: SocketAddr::new(norm_ip, addr.port()),
                interface: iface.to_string(),
            })
        }
    }
}

/// Resolves an optional validated `--token-env` variable name from `env_lookup` into a [`SecretToken`].
///
/// Missing or empty values fail with exit `1` (`missing_credential`). Invalid variable names fail
/// with exit `64` (`invalid_token_name`). Never echoes secret contents.
pub fn resolve_serve_token_with<F>(
    token_env: Option<&str>,
    env_lookup: F,
) -> Result<Option<SecretToken>, ServeStartupError>
where
    F: Fn(&str) -> Option<String>,
{
    let Some(var_name) = token_env else {
        return Ok(None);
    };
    if crate::models::validate_env_var_name(var_name).is_err() {
        return Err(ServeStartupError::new(
            ERR_INVALID_TOKEN_NAME,
            "--token-env must name a valid environment variable matching ^[A-Za-z_][A-Za-z0-9_]*$.",
            64,
        ));
    }
    let Some(raw_val) = env_lookup(var_name) else {
        return Err(ServeStartupError::new(
            ERR_MISSING_CREDENTIAL,
            "Required bearer token environment variable is unset.",
            1,
        ));
    };
    if raw_val.trim().is_empty() {
        return Err(ServeStartupError::new(
            ERR_MISSING_CREDENTIAL,
            "Required bearer token environment variable is empty.",
            1,
        ));
    }
    Ok(SecretToken::new(raw_val.into_bytes()))
}

/// Restricts a listening TCP socket to `interface` via Linux `SO_BINDTODEVICE`, failing closed
/// with exit `64` (`unsafe_bind`) when interface restriction is unavailable.
#[cfg(target_os = "linux")]
fn bind_socket_to_tailnet_interface(
    listener: &tokio::net::TcpListener,
    interface: &str,
) -> Result<(), ServeStartupError> {
    use std::ffi::CString;
    use std::os::fd::AsRawFd;

    let c_iface = CString::new(interface).map_err(|_| {
        ServeStartupError::new(
            ERR_UNSAFE_BIND,
            "Invalid tailnet interface name for socket restriction.",
            64,
        )
    })?;
    let bytes = c_iface.as_bytes_with_nul();
    // SAFETY: `listener.as_raw_fd()` is a live socket FD and `bytes` is a valid NUL-terminated buffer.
    let rc = unsafe {
        libc::setsockopt(
            listener.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_BINDTODEVICE,
            bytes.as_ptr().cast::<libc::c_void>(),
            bytes.len() as libc::socklen_t,
        )
    };
    if rc != 0 {
        return Err(ServeStartupError::new(
            ERR_UNSAFE_BIND,
            "Failed to restrict tailnet listener to verified tunnel interface (SO_BINDTODEVICE unavailable); use loopback behind a reverse proxy.",
            64,
        ));
    }
    Ok(())
}

/// Non-Linux platforms fail closed for direct non-loopback tailnet interface restriction.
#[cfg(not(target_os = "linux"))]
fn bind_socket_to_tailnet_interface(
    _listener: &tokio::net::TcpListener,
    _interface: &str,
) -> Result<(), ServeStartupError> {
    Err(ServeStartupError::new(
        ERR_UNSAFE_BIND,
        "Interface-restricted non-loopback tailnet ingress is unavailable on this platform; use loopback behind a reverse proxy.",
        64,
    ))
}

/// Owned Unix domain socket guard recording `(st_dev, st_ino)` so `Drop` unlinks ONLY the exact
/// socket inode created by this process.
#[cfg(unix)]
pub struct OwnedUnixSocketGuard {
    path: PathBuf,
    dev: libc::dev_t,
    ino: libc::ino_t,
    cleaned: bool,
}

#[cfg(unix)]
impl OwnedUnixSocketGuard {
    /// Creates an exclusive `0600` Unix socket under an anchored `0700` parent directory, refusing
    /// any existing file/socket/symlink at `path`, and binds a [`tokio::net::UnixListener`].
    pub fn bind_private(
        path: &Path,
    ) -> Result<(tokio::net::UnixListener, Self), ServeStartupError> {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let parent = path.parent().ok_or_else(|| {
            ServeStartupError::new(
                ERR_UNSAFE_BIND,
                "Unix socket path has no parent directory.",
                64,
            )
        })?;
        let file_name = path.file_name().ok_or_else(|| {
            ServeStartupError::new(ERR_UNSAFE_BIND, "Unix socket path has no filename.", 64)
        })?;

        let validated_parent = crate::output::initialize_output_directory(parent).map_err(|err| {
            let msg = match err.kind() {
                std::io::ErrorKind::PermissionDenied => {
                    "Unix socket parent directory permission denied or mode is broader than 0700."
                }
                std::io::ErrorKind::InvalidInput => {
                    "Unix socket parent directory rejected (symbolic-link component or invalid path)."
                }
                _ => "Failed to verify 0700 Unix socket parent directory.",
            };
            ServeStartupError::new(ERR_UNSAFE_BIND, msg, 64)
        })?;

        let full_path = validated_parent.join(file_name);
        let c_path = CString::new(full_path.as_os_str().as_bytes()).map_err(|_| {
            ServeStartupError::new(ERR_UNSAFE_BIND, "NUL byte in Unix socket path.", 64)
        })?;

        // Refuse ANY pre-existing entry at the socket path (never follow symlinks or unlink foreign sockets).
        let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `lstat` does not follow symlinks.
        if unsafe { libc::lstat(c_path.as_ptr(), st.as_mut_ptr()) } == 0 {
            return Err(ServeStartupError::new(
                ERR_PUBLICATION_FAILED,
                "Unix socket path already exists; refusing to overwrite or unlink existing path.",
                1,
            ));
        }

        // Bind under restrictive umask `0o177` so the socket inode is created atomically as `0600`.
        // SAFETY: `umask` is called on startup before worker threads start; immediately restored below.
        let prev_umask = unsafe { libc::umask(0o177) };
        let bind_res = std::os::unix::net::UnixListener::bind(&full_path);
        // SAFETY: restores the original process umask immediately.
        unsafe {
            libc::umask(prev_umask);
        }

        let std_listener = bind_res.map_err(|err| {
            if err.kind() == std::io::ErrorKind::AddrInUse
                || err.kind() == std::io::ErrorKind::AlreadyExists
            {
                ServeStartupError::new(
                    ERR_PUBLICATION_FAILED,
                    "Unix socket path already exists; refusing to overwrite.",
                    1,
                )
            } else {
                ServeStartupError::new(
                    ERR_PUBLICATION_FAILED,
                    format!("Failed to bind Unix domain socket: {err}"),
                    1,
                )
            }
        })?;

        // Enforce explicit `0600` mode and verify owned inode via `lstat`.
        // SAFETY: sets owner-only rw mode on freshly created socket path.
        let _ = unsafe { libc::chmod(c_path.as_ptr(), 0o600) };

        let mut bound_st = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `lstat` inspects the bound socket without following symlinks.
        if unsafe { libc::lstat(c_path.as_ptr(), bound_st.as_mut_ptr()) } != 0 {
            return Err(ServeStartupError::new(
                ERR_PUBLICATION_FAILED,
                "Failed to verify freshly bound Unix domain socket metadata.",
                1,
            ));
        }
        // SAFETY: `lstat` succeeded.
        let bound_st = unsafe { bound_st.assume_init() };
        // SAFETY: `geteuid` has no preconditions.
        let euid = unsafe { libc::geteuid() };
        if bound_st.st_uid != euid
            || (bound_st.st_mode & libc::S_IFMT) != libc::S_IFSOCK
            || (bound_st.st_mode & 0o777) != 0o600
        {
            return Err(ServeStartupError::new(
                ERR_UNSAFE_BIND,
                "Bound Unix socket failed 0600 owner-only verification.",
                64,
            ));
        }

        std_listener.set_nonblocking(true).map_err(|err| {
            ServeStartupError::new(
                ERR_PUBLICATION_FAILED,
                format!("Failed to set Unix socket nonblocking: {err}"),
                1,
            )
        })?;
        let tokio_listener = tokio::net::UnixListener::from_std(std_listener).map_err(|err| {
            ServeStartupError::new(
                ERR_PUBLICATION_FAILED,
                format!("Failed to attach Unix socket to async runtime: {err}"),
                1,
            )
        })?;

        Ok((
            tokio_listener,
            Self {
                path: full_path,
                dev: bound_st.st_dev,
                ino: bound_st.st_ino,
                cleaned: false,
            },
        ))
    }

    /// Unlinks the socket path ONLY if `lstat` confirms it is still the exact owned socket inode.
    pub fn cleanup(&mut self) {
        if self.cleaned {
            return;
        }
        self.cleaned = true;
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let Ok(c_path) = CString::new(self.path.as_os_str().as_bytes()) else {
            return;
        };
        let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `lstat` does not follow symlinks.
        if unsafe { libc::lstat(c_path.as_ptr(), st.as_mut_ptr()) } != 0 {
            return;
        }
        // SAFETY: `lstat` succeeded.
        let st = unsafe { st.assume_init() };
        // SAFETY: `geteuid` has no preconditions.
        let euid = unsafe { libc::geteuid() };
        if st.st_uid == euid
            && (st.st_mode & libc::S_IFMT) == libc::S_IFSOCK
            && st.st_dev == self.dev
            && st.st_ino == self.ino
        {
            // SAFETY: unlinks strictly the verified owned socket inode.
            unsafe {
                libc::unlink(c_path.as_ptr());
            }
        }
    }
}

#[cfg(unix)]
impl Drop for OwnedUnixSocketGuard {
    fn drop(&mut self) {
        self.cleanup();
    }
}

/// Pure-Rust single-shot async broadcast cell for coalescing concurrent readers onto ONE in-flight
/// collection (requires no `tokio/sync` feature flag).
struct CoalesceSlotState {
    result: Option<Result<Arc<Vec<u8>>, String>>,
    waiters: Vec<Waker>,
}

#[derive(Clone)]
struct CoalesceSlot {
    inner: Arc<Mutex<CoalesceSlotState>>,
}

impl CoalesceSlot {
    fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(CoalesceSlotState {
                result: None,
                waiters: Vec::new(),
            })),
        }
    }

    fn complete(&self, res: Result<Arc<Vec<u8>>, String>) {
        let waiters = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.result = Some(res);
            std::mem::take(&mut guard.waiters)
        };
        for w in waiters {
            w.wake();
        }
    }

    fn wait(&self) -> CoalesceWaitFuture {
        CoalesceWaitFuture { slot: self.clone() }
    }
}

struct CoalesceWaitFuture {
    slot: CoalesceSlot,
}

impl Future for CoalesceWaitFuture {
    type Output = Result<Arc<Vec<u8>>, String>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut guard = self.slot.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(res) = guard.result.clone() {
            return Poll::Ready(res);
        }
        guard.waiters.push(cx.waker().clone());
        Poll::Pending
    }
}

/// Injectable local hardware snapshot collector used by [`ServeEngine`].
///
/// Accepts `plan: &Plan` and returns `Ok(Facts)` or `Err(message)`.
pub type FactsCollectorFn = Arc<dyn Fn(&Plan) -> Result<Facts, String> + Send + Sync>;

/// Production local passive hardware collector bounded by [`SERVE_INSTANT_BUDGET`] (`40ms`).
pub fn default_serve_collector() -> FactsCollectorFn {
    Arc::new(|plan: &Plan| {
        let deadline = Instant::now() + SERVE_INSTANT_BUDGET;
        let request = plan.hardware_request();
        Ok(crate::hardware::collect(&request, deadline))
    })
}

/// Cached successful JSON response paired with its monotonic expiry timestamp.
struct CachedSnapshot {
    bytes: Arc<Vec<u8>>,
    expires_at: Instant,
}

/// Mutable state for the optional idle-sleeping `--ring` sampler.
struct ActiveRingState {
    epoch: u64,
    started_at: Instant,
    ring: Ring,
    prev_facts: Option<(Facts, Instant)>,
    rule_state: RuleState,
}

/// Shared state protected by one lightweight mutex inside [`ServeEngine`].
struct EngineState {
    cached: Option<CachedSnapshot>,
    in_flight: Option<CoalesceSlot>,
    last_authorized_read: Option<Instant>,
    ring_active: Option<ActiveRingState>,
    next_epoch: u64,
}

/// Core lazy serving engine implementing coalescing `1s` caching and optional idle-sleeping `--ring`.
#[derive(Clone)]
pub struct ServeEngine {
    plan: Arc<Plan>,
    rules: Arc<Vec<Rule>>,
    ring_cfg: Option<ServeRingConfig>,
    cache_ttl: Duration,
    collector: FactsCollectorFn,
    state: Arc<Mutex<EngineState>>,
    cancel: Arc<AtomicBool>,
    /// Total hardware collections executed (exposed for telemetry/unit tests).
    collect_count: Arc<AtomicU64>,
    /// Total idle-sleep resets executed (exposed for unit tests).
    sleep_count: Arc<AtomicU64>,
}

impl ServeEngine {
    /// Creates a new idle [`ServeEngine`] that performs ZERO background polling until an authorized
    /// `GET /v1/sysinfo` arrives.
    pub fn new(
        plan: Plan,
        rules: Vec<Rule>,
        ring_cfg: Option<ServeRingConfig>,
        cache_ttl: Duration,
        collector: FactsCollectorFn,
        cancel: Arc<AtomicBool>,
    ) -> Self {
        Self {
            plan: Arc::new(plan),
            rules: Arc::new(rules),
            ring_cfg,
            cache_ttl,
            collector,
            state: Arc::new(Mutex::new(EngineState {
                cached: None,
                in_flight: None,
                last_authorized_read: None,
                ring_active: None,
                next_epoch: 0,
            })),
            cancel,
            collect_count: Arc::new(AtomicU64::new(0)),
            sleep_count: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Returns total hardware snapshot collections executed so far.
    #[allow(dead_code)]
    pub fn collect_count(&self) -> u64 {
        self.collect_count.load(Ordering::SeqCst)
    }

    /// Returns total idle-sleep expirations observed so far.
    #[allow(dead_code)]
    pub fn sleep_count(&self) -> u64 {
        self.sleep_count.load(Ordering::SeqCst)
    }

    /// Reports whether the optional `--ring` background sampler is currently awake.
    #[allow(dead_code)]
    pub fn is_ring_awake(&self) -> bool {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.ring_active.is_some()
    }

    /// Serves one authorized `GET /v1/sysinfo` read:
    /// - Touches `last_authorized_read` (never called on unauthenticated requests!).
    /// - Starts the optional `--ring` sampler fresh if sleeping.
    /// - Returns cached bytes if monotonic `now < expires_at`.
    /// - Coalesces concurrent requests onto ONE in-flight hardware collection.
    pub async fn fetch_authorized_snapshot(&self) -> Result<Arc<Vec<u8>>, String> {
        let now = Instant::now();
        let mut spawn_ring_epoch: Option<(u64, ServeRingConfig)> = None;

        let action = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.last_authorized_read = Some(now);

            // If `--ring` is configured and currently asleep, wake fresh (cleared baselines & rule continuity)!
            if let Some(rcfg) = self.ring_cfg
                && guard.ring_active.is_none()
            {
                guard.next_epoch = guard.next_epoch.saturating_add(1);
                let epoch = guard.next_epoch;
                let interval_ms = u64::try_from(rcfg.interval.as_millis()).unwrap_or(5_000);
                guard.ring_active = Some(ActiveRingState {
                    epoch,
                    started_at: now,
                    ring: Ring::new(rcfg.max_ring_mb, rcfg.ring_duration),
                    prev_facts: None,
                    rule_state: RuleState::watch(interval_ms),
                });
                // Clear any stale cached frame from before sleep so the first wake client triggers fresh collection!
                guard.cached = None;
                spawn_ring_epoch = Some((epoch, rcfg));
            }

            if let Some(cached) = guard.cached.as_ref()
                && now < cached.expires_at
            {
                FetchAction::Hit(Arc::clone(&cached.bytes))
            } else if let Some(slot) = guard.in_flight.as_ref() {
                FetchAction::Wait(slot.clone())
            } else {
                let slot = CoalesceSlot::new();
                guard.in_flight = Some(slot.clone());
                FetchAction::Lead(slot)
            }
        };

        if let Some((epoch, rcfg)) = spawn_ring_epoch {
            self.spawn_idle_sleeping_sampler(epoch, rcfg);
        }

        match action {
            FetchAction::Hit(bytes) => Ok(bytes),
            FetchAction::Wait(slot) => slot.wait().await,
            FetchAction::Lead(slot) => {
                let res = self.collect_once_and_encode().await;
                {
                    let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    if let Ok(ref bytes) = res {
                        guard.cached = Some(CachedSnapshot {
                            bytes: Arc::clone(bytes),
                            expires_at: Instant::now() + self.cache_ttl,
                        });
                    }
                    guard.in_flight = None;
                }
                slot.complete(res.clone());
                res
            }
        }
    }

    /// Executes one hardware collection on the blocking pool, integrates optional ring/rules state,
    /// and encodes the bounded `glassbox.sysinfo/v1` snapshot JSON (`<= 1 MiB`).
    async fn collect_once_and_encode(&self) -> Result<Arc<Vec<u8>>, String> {
        let engine = self.clone();
        tokio::task::spawn_blocking(move || engine.collect_once_blocking())
            .await
            .map_err(|_| "Telemetry collection worker failed unexpectedly.".to_string())?
    }

    /// Synchronous body of a single hardware snapshot collection.
    fn collect_once_blocking(&self) -> Result<Arc<Vec<u8>>, String> {
        self.collect_count.fetch_add(1, Ordering::SeqCst);
        let raw_facts = (self.collector)(&self.plan)?;
        let sample_time = Instant::now();

        let frame = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let (Some(rcfg), Some(active)) = (self.ring_cfg, guard.ring_active.as_mut()) {
                let mono_ms = u64::try_from(
                    sample_time
                        .saturating_duration_since(active.started_at)
                        .as_millis(),
                )
                .unwrap_or(u64::MAX);

                let mut derived = match active.prev_facts.as_ref() {
                    Some((prev, prev_at)) => {
                        let elapsed = sample_time.saturating_duration_since(*prev_at);
                        derive_facts(Some(prev), &raw_facts, elapsed)
                    }
                    None => raw_facts.clone(),
                };
                active.prev_facts = Some((raw_facts, sample_time));

                let pt = point_from_facts(0, &derived, mono_ms);
                active.ring.push(pt);
                derived.oom_slope = Some(active.ring.oom_slope_for_host(
                    0,
                    mono_ms,
                    pt.boot_hash,
                    rcfg.interval,
                    derived.collected_at_unix_ms,
                    "serve:ring",
                ));
                derived.ring_summary = Some(active.ring.summary());

                let mut out_frame = Frame::from_local_facts(&derived, &self.plan);
                active.rule_state.set_monotonic_ms(mono_ms);
                if self.plan.is_filtered() && !self.rules.is_empty() {
                    let eval_plan = self.plan.for_rule_evaluation();
                    let eval_frame = Frame::from_local_facts(&derived, &eval_plan);
                    let _ = evaluate_and_apply(
                        &eval_frame,
                        &mut out_frame,
                        &self.rules,
                        &mut active.rule_state,
                    );
                } else {
                    let eval_snap = out_frame.clone();
                    let _ = evaluate_and_apply(
                        &eval_snap,
                        &mut out_frame,
                        &self.rules,
                        &mut active.rule_state,
                    );
                }
                out_frame
            } else {
                let mut out_frame = Frame::from_local_facts(&raw_facts, &self.plan);
                let mut stateless = RuleState::stateless();
                if self.plan.is_filtered() && !self.rules.is_empty() {
                    let eval_plan = self.plan.for_rule_evaluation();
                    let eval_frame = Frame::from_local_facts(&raw_facts, &eval_plan);
                    let _ = evaluate_and_apply(
                        &eval_frame,
                        &mut out_frame,
                        &self.rules,
                        &mut stateless,
                    );
                } else {
                    let eval_snap = out_frame.clone();
                    let _ =
                        evaluate_and_apply(&eval_snap, &mut out_frame, &self.rules, &mut stateless);
                }
                out_frame
            }
        };

        if !frame.ok {
            return Err("Hardware telemetry collection failed.".to_string());
        }
        let encoded = encode_json(&frame, false)
            .map_err(|_| "Failed to serialize telemetry snapshot JSON.".to_string())?;
        if encoded.len() > MAX_HTTP_RESPONSE_BYTES {
            return Err("Telemetry snapshot exceeded 1 MiB HTTP response limit.".to_string());
        }
        Ok(Arc::new(encoded))
    }

    /// Spawns the periodic background `--ring` sampler for wake `epoch`, stopping immediately
    /// and clearing baselines/rule continuity once `idle_sleep` elapses with no authorized read.
    fn spawn_idle_sleeping_sampler(&self, epoch: u64, rcfg: ServeRingConfig) {
        let engine = self.clone();
        tokio::spawn(async move {
            let mut next_tick = Instant::now() + rcfg.interval;

            loop {
                if engine.cancel.load(Ordering::SeqCst) {
                    engine.sleep_ring_if_epoch(epoch);
                    break;
                }

                // Sleep in short slices until `next_tick`, checking cancellation and idle expiry.
                loop {
                    if engine.cancel.load(Ordering::SeqCst) {
                        engine.sleep_ring_if_epoch(epoch);
                        return;
                    }
                    let now = Instant::now();
                    if let Some(remaining_idle) =
                        engine.remaining_idle_budget(epoch, rcfg.idle_sleep, now)
                    {
                        if remaining_idle.is_zero() {
                            engine.sleep_ring_if_epoch(epoch);
                            return;
                        }
                        if now >= next_tick {
                            break;
                        }
                        let wait = (next_tick - now)
                            .min(remaining_idle)
                            .min(Duration::from_millis(50));
                        tokio::time::sleep(wait).await;
                    } else {
                        // Epoch superseded or already asleep.
                        return;
                    }
                }

                // Re-check idle expiry right before polling!
                let now = Instant::now();
                match engine.remaining_idle_budget(epoch, rcfg.idle_sleep, now) {
                    Some(rem) if !rem.is_zero() => {}
                    _ => {
                        engine.sleep_ring_if_epoch(epoch);
                        return;
                    }
                }

                // Coalesce with any concurrent request-triggered collection.
                let lead_slot = {
                    let mut guard = engine.state.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.ring_active.as_ref().map(|r| r.epoch) != Some(epoch) {
                        return;
                    }
                    if guard.in_flight.is_some() {
                        None
                    } else {
                        let slot = CoalesceSlot::new();
                        guard.in_flight = Some(slot.clone());
                        Some(slot)
                    }
                };

                if let Some(slot) = lead_slot {
                    let res = engine.collect_once_and_encode().await;
                    {
                        let mut guard = engine.state.lock().unwrap_or_else(|e| e.into_inner());
                        if guard.ring_active.as_ref().map(|r| r.epoch) == Some(epoch)
                            && let Ok(ref bytes) = res
                        {
                            guard.cached = Some(CachedSnapshot {
                                bytes: Arc::clone(bytes),
                                expires_at: Instant::now() + engine.cache_ttl,
                            });
                        }
                        guard.in_flight = None;
                    }
                    slot.complete(res);
                }

                // Advance absolute tick strictly past now without accumulating missed periods.
                let now_after = Instant::now();
                while next_tick <= now_after {
                    next_tick += rcfg.interval;
                }
            }
        });
    }

    /// Returns remaining idle budget for active `epoch`, or `None` if `epoch` is no longer active.
    fn remaining_idle_budget(
        &self,
        epoch: u64,
        idle_sleep: Duration,
        now: Instant,
    ) -> Option<Duration> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.ring_active.as_ref().map(|r| r.epoch) != Some(epoch) {
            return None;
        }
        let last = guard.last_authorized_read?;
        let elapsed = now.saturating_duration_since(last);
        Some(idle_sleep.saturating_sub(elapsed))
    }

    /// Stops ring polling for `epoch`, dropping `Ring`, `prev_facts`, `RuleState`, and cache.
    fn sleep_ring_if_epoch(&self, epoch: u64) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.ring_active.as_ref().map(|r| r.epoch) == Some(epoch) {
            guard.ring_active = None;
            guard.cached = None;
            self.sleep_count.fetch_add(1, Ordering::SeqCst);
        }
    }
}

enum FetchAction {
    Hit(Arc<Vec<u8>>),
    Wait(CoalesceSlot),
    Lead(CoalesceSlot),
}

/// RAII active-connection counter guard enforcing `<= MAX_HTTP_CONNECTIONS` (`16`).
struct ConnPermit {
    counter: Arc<AtomicUsize>,
}

impl ConnPermit {
    fn try_acquire(counter: &Arc<AtomicUsize>) -> Option<Self> {
        let mut cur = counter.load(Ordering::SeqCst);
        loop {
            if cur >= MAX_HTTP_CONNECTIONS {
                return None;
            }
            match counter.compare_exchange(cur, cur + 1, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => {
                    return Some(Self {
                        counter: Arc::clone(counter),
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }
}

impl Drop for ConnPermit {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Runs the bounded HTTP/1 accept loop on a bound TCP listener until `cancel` is set.
pub async fn serve_tcp_listener(
    listener: tokio::net::TcpListener,
    require_tailnet_peer: bool,
    expected_token: Option<Arc<SecretToken>>,
    engine: ServeEngine,
    cancel: Arc<AtomicBool>,
) {
    let active_conns = Arc::new(AtomicUsize::new(0));
    while !cancel.load(Ordering::SeqCst) {
        let accept_res = tokio::time::timeout(Duration::from_millis(50), listener.accept()).await;
        let Ok(Ok((mut stream, peer_addr))) = accept_res else {
            continue;
        };

        // Tailnet peer ingress check: reject non-tailnet peers immediately before any I/O!
        if require_tailnet_peer && !is_tailnet_range_ip(normalize_ip(peer_addr.ip())) {
            drop(stream);
            continue;
        }

        let Some(permit) = ConnPermit::try_acquire(&active_conns) else {
            tokio::spawn(async move {
                write_429_saturated(&mut stream).await;
            });
            continue;
        };

        let token_clone = expected_token.clone();
        let engine_clone = engine.clone();
        tokio::spawn(async move {
            let _permit = permit;
            let _ = handle_http1_connection(
                stream,
                token_clone.as_deref(),
                HTTP_READ_TIMEOUT,
                || async move { engine_clone.fetch_authorized_snapshot().await },
            )
            .await;
        });
    }
}

/// Runs the bounded HTTP/1 accept loop on a bound private Unix listener until `cancel` is set.
#[cfg(unix)]
pub async fn serve_unix_listener(
    listener: tokio::net::UnixListener,
    expected_token: Option<Arc<SecretToken>>,
    engine: ServeEngine,
    cancel: Arc<AtomicBool>,
) {
    let active_conns = Arc::new(AtomicUsize::new(0));
    while !cancel.load(Ordering::SeqCst) {
        let accept_res = tokio::time::timeout(Duration::from_millis(50), listener.accept()).await;
        let Ok(Ok((mut stream, _addr))) = accept_res else {
            continue;
        };

        let Some(permit) = ConnPermit::try_acquire(&active_conns) else {
            tokio::spawn(async move {
                write_429_saturated(&mut stream).await;
            });
            continue;
        };

        let token_clone = expected_token.clone();
        let engine_clone = engine.clone();
        tokio::spawn(async move {
            let _permit = permit;
            let _ = handle_http1_connection(
                stream,
                token_clone.as_deref(),
                HTTP_READ_TIMEOUT,
                || async move { engine_clone.fetch_authorized_snapshot().await },
            )
            .await;
        });
    }
}

/// Resolves `ServeConfig` from `sysinfo.json` whenever needed:
/// - Always checks default `sysinfo.json` when CLI `--token-env` is omitted so an explicit
///   loopback or `unix:` `--bind` NEVER silently disables operator-configured `serve.token_env`.
/// - Also loads `sysinfo.json` when CLI `--bind` is omitted or non-loopback TCP (for tailnet
///   transport/interface verification).
fn load_optional_serve_config(
    preloaded_serve_cfg: Option<ServeConfig>,
    cli_bind: Option<&str>,
    cli_token_env: Option<&str>,
) -> Result<Option<ServeConfig>, ServeStartupError> {
    if preloaded_serve_cfg.is_some() {
        return Ok(preloaded_serve_cfg);
    }

    // Load `sysinfo.json` whenever CLI `--token-env` is omitted (to preserve configured auth)
    // OR when `--bind` is omitted / non-loopback TCP.
    let bind_needs_config = match cli_bind {
        None => true,
        Some(raw) => {
            if raw.starts_with("unix:") {
                false
            } else if let Ok(addr) = raw.parse::<SocketAddr>() {
                !normalize_ip(addr.ip()).is_loopback()
            } else {
                false
            }
        }
    };
    let needs_config = cli_token_env.is_none() || bind_needs_config;
    if !needs_config {
        return Ok(None);
    }

    let Ok(cfg_path) = resolve_sysinfo_config_path() else {
        return Ok(None);
    };
    if !cfg_path.exists() {
        return Ok(None);
    }
    let cfg = load_sysinfo_config(&cfg_path).map_err(|err| {
        ServeStartupError::new(
            if err.exit_code() == 64 {
                ERR_INVALID_TOKEN_NAME
            } else {
                ERR_INVALID_CONFIG
            },
            err.message(),
            err.exit_code(),
        )
    })?;
    Ok(cfg.serve)
}

/// Entrypoint for `glassbox sysinfo --serve`: validates bind safety gates, resolves optional
/// bearer token, binds TCP or private `0600` Unix socket, runs until `SIGINT`/`SIGTERM`, and
/// performs deterministic cleanup.
pub fn run_serve(
    serve_args: &ValidatedServeArgs,
    plan: Plan,
    rules: Vec<Rule>,
    preloaded_serve_cfg: Option<ServeConfig>,
) -> Result<(), ServeStartupError> {
    let serve_cfg = load_optional_serve_config(
        preloaded_serve_cfg,
        serve_args.bind.as_deref(),
        serve_args.token_env.as_deref(),
    )?;

    let raw_bind = serve_args
        .bind
        .as_deref()
        .or_else(|| serve_cfg.as_ref().and_then(|s| s.bind.as_deref()))
        .unwrap_or(DEFAULT_SERVE_BIND);

    let effective_token_env = serve_args
        .token_env
        .as_deref()
        .or_else(|| serve_cfg.as_ref().and_then(|s| s.token_env.as_deref()));

    let inspector = SystemTunnelInspector;
    let bind_target = validate_bind_target(
        raw_bind,
        serve_args.token_env.as_deref(),
        serve_cfg.as_ref(),
        &inspector,
    )?;

    // Resolve credential strictly AFTER bind safety checks (invalid token name -> 64, absent value -> 1).
    let expected_token =
        resolve_serve_token_with(effective_token_env, |k| std::env::var(k).ok())?.map(Arc::new);

    if let Some(rcfg) = serve_args.ring
        && rcfg.interval < Duration::from_secs(1)
    {
        eprintln!(
            "warning[subsecond_interval]: --interval is below 1s; active --ring sampling may increase CPU usage."
        );
    }

    let cancel = Arc::new(AtomicBool::new(false));
    #[cfg(unix)]
    let _sig_guard = ServeSignalGuard::install(Arc::clone(&cancel));

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|_| {
            ServeStartupError::new(
                ERR_PUBLICATION_FAILED,
                "Failed to initialize async runtime for --serve.",
                1,
            )
        })?;

    let engine = ServeEngine::new(
        plan,
        rules,
        serve_args.ring,
        SERVE_CACHE_TTL,
        default_serve_collector(),
        Arc::clone(&cancel),
    );

    let run_res = rt.block_on(async move {
        match bind_target {
            ValidatedBindTarget::TcpLoopback(addr) => {
                let listener = tokio::net::TcpListener::bind(addr).await.map_err(|err| {
                    ServeStartupError::new(
                        ERR_PUBLICATION_FAILED,
                        format!("Failed to bind loopback TCP listener: {err}"),
                        1,
                    )
                })?;
                if let Ok(local) = listener.local_addr() {
                    eprintln!("glassbox sysinfo serving GET /v1/sysinfo on http://{local}");
                }
                serve_tcp_listener(listener, false, expected_token, engine, cancel).await;
                Ok(())
            }
            ValidatedBindTarget::TcpTailnet { addr, interface } => {
                let listener = tokio::net::TcpListener::bind(addr).await.map_err(|err| {
                    ServeStartupError::new(
                        ERR_PUBLICATION_FAILED,
                        format!("Failed to bind tailnet TCP listener: {err}"),
                        1,
                    )
                })?;
                bind_socket_to_tailnet_interface(&listener, &interface)?;
                if let Ok(local) = listener.local_addr() {
                    eprintln!(
                        "glassbox sysinfo serving GET /v1/sysinfo on tailnet http://{local} (iface={interface})"
                    );
                }
                serve_tcp_listener(listener, true, expected_token, engine, cancel).await;
                Ok(())
            }
            ValidatedBindTarget::UnixSocket(path) => {
                #[cfg(unix)]
                {
                    let (listener, mut sock_guard) = OwnedUnixSocketGuard::bind_private(&path)?;
                    eprintln!(
                        "glassbox sysinfo serving GET /v1/sysinfo on unix:{}",
                        sock_guard.path.display()
                    );
                    serve_unix_listener(listener, expected_token, engine, cancel).await;
                    sock_guard.cleanup();
                    Ok(())
                }
                #[cfg(not(unix))]
                {
                    let _ = path;
                    Err(ServeStartupError::new(
                        ERR_UNSAFE_BIND,
                        "Unix domain socket serving is unsupported on this platform.",
                        64,
                    ))
                }
            }
        }
    });

    rt.shutdown_timeout(Duration::from_millis(250));
    run_res
}

/// Signal guard for `--serve` setting an `AtomicBool` on `SIGINT`/`SIGTERM`.
#[cfg(unix)]
static SERVE_SIGNAL_FLAG: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn serve_signal_handler(_sig: libc::c_int) {
    SERVE_SIGNAL_FLAG.store(true, Ordering::SeqCst);
}

#[cfg(unix)]
struct ServeSignalGuard {
    prev_int: libc::sigaction,
    prev_term: libc::sigaction,
    installed: bool,
    stop_poll: Arc<AtomicBool>,
    poller: Option<std::thread::JoinHandle<()>>,
}

#[cfg(unix)]
impl ServeSignalGuard {
    fn install(cancel: Arc<AtomicBool>) -> Self {
        SERVE_SIGNAL_FLAG.store(false, Ordering::SeqCst);
        let mut prev_int: libc::sigaction = unsafe { std::mem::zeroed() };
        let mut prev_term: libc::sigaction = unsafe { std::mem::zeroed() };
        let mut new_act: libc::sigaction = unsafe { std::mem::zeroed() };
        new_act.sa_sigaction = serve_signal_handler as *const () as usize;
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
                if SERVE_SIGNAL_FLAG.load(Ordering::SeqCst) {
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
impl Drop for ServeSignalGuard {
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
    use crate::hardware::facts::{Provenance, Reason};
    use crate::sysinfo::args::{ResolvedFormat, RunMode, ValidatedArgs};
    use crate::sysinfo::plan;

    struct FakeTunnelInspector {
        addrs: BTreeMap<String, (Vec<String>, Vec<String>)>,
        verified: bool,
    }

    impl LocalTunnelInspector for FakeTunnelInspector {
        fn interface_addrs(&self) -> BTreeMap<String, (Vec<String>, Vec<String>)> {
            self.addrs.clone()
        }

        fn is_verified_tailscale_tunnel(
            &self,
            iface: &str,
            _v4: &[String],
            _v6: &[String],
        ) -> bool {
            self.verified && iface == "tailscale0"
        }
    }

    fn default_plan() -> Plan {
        let validated = ValidatedArgs {
            mode: RunMode::Serve,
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
        plan::compile(&validated, &[]).expect("plan")
    }

    fn fake_facts() -> Facts {
        let prov = Provenance::observed("test", 1_766_582_400_000);
        Facts::empty(
            1_766_582_400_000,
            "linux",
            "aarch64",
            Reason::NotPresent,
            &prov,
        )
    }

    #[test]
    fn bind_safety_gate_rejects_wildcards_public_lan_and_unverified_tailnet() {
        let empty = FakeTunnelInspector {
            addrs: BTreeMap::new(),
            verified: false,
        };

        // Loopback allowed without token.
        assert!(matches!(
            validate_bind_target("127.0.0.1:7420", None, None, &empty),
            Ok(ValidatedBindTarget::TcpLoopback(_))
        ));
        assert!(matches!(
            validate_bind_target("[::1]:7420", None, None, &empty),
            Ok(ValidatedBindTarget::TcpLoopback(_))
        ));

        // Wildcard, public, RFC1918 LAN, link-local rejected with exit 64 `unsafe_bind`.
        for bad in [
            "0.0.0.0:7420",
            "[::]:7420",
            "8.8.8.8:7420",
            "192.168.1.50:7420",
            "10.0.0.5:7420",
            "169.254.169.254:7420",
        ] {
            let err = validate_bind_target(bad, Some("TOK"), None, &empty).unwrap_err();
            assert_eq!(err.code, ERR_UNSAFE_BIND, "expected unsafe_bind for {bad}");
            assert_eq!(err.exit_code, 64);
        }

        // Tailnet without token-env, without serve.transport, or without verified tunnel rejected.
        let ts_cfg = ServeConfig {
            bind: None,
            transport: Some("tailnet".to_string()),
            interface: Some("tailscale0".to_string()),
            token_env: None,
        };
        assert_eq!(
            validate_bind_target("100.64.1.2:7420", None, Some(&ts_cfg), &empty)
                .unwrap_err()
                .exit_code,
            64
        );
        assert_eq!(
            validate_bind_target("100.64.1.2:7420", Some("TOK"), None, &empty)
                .unwrap_err()
                .exit_code,
            64
        );
        assert_eq!(
            validate_bind_target("100.64.1.2:7420", Some("TOK"), Some(&ts_cfg), &empty)
                .unwrap_err()
                .exit_code,
            64
        );

        // Verified local tailscale0 carrying exact bind IP succeeds validation.
        let mut addrs = BTreeMap::new();
        addrs.insert(
            "tailscale0".to_string(),
            (vec!["100.64.1.2".to_string()], Vec::new()),
        );
        let good_inspector = FakeTunnelInspector {
            addrs,
            verified: true,
        };
        assert!(matches!(
            validate_bind_target(
                "100.64.1.2:7420",
                Some("TOK"),
                Some(&ts_cfg),
                &good_inspector
            ),
            Ok(ValidatedBindTarget::TcpTailnet { .. })
        ));
    }

    #[test]
    fn serve_engine_coalesces_concurrent_reads_and_caches_for_ttl() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("rt");

        rt.block_on(async {
            let calls = Arc::new(AtomicU64::new(0));
            let calls_clone = Arc::clone(&calls);
            let collector: FactsCollectorFn = Arc::new(move |_| {
                calls_clone.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(80));
                Ok(fake_facts())
            });

            let cancel = Arc::new(AtomicBool::new(false));
            let engine = ServeEngine::new(
                default_plan(),
                Vec::new(),
                None,
                Duration::from_millis(200),
                collector,
                cancel,
            );

            // Idle before any read -> zero polls!
            tokio::time::sleep(Duration::from_millis(40)).await;
            assert_eq!(calls.load(Ordering::SeqCst), 0);

            // Launch 8 concurrent authorized requests -> MUST coalesce into exactly 1 collection!
            let mut handles = Vec::new();
            for _ in 0..8 {
                let e = engine.clone();
                handles.push(tokio::spawn(
                    async move { e.fetch_authorized_snapshot().await },
                ));
            }
            for h in handles {
                let body = h.await.expect("join").expect("snapshot");
                assert!(body.starts_with(b"{"));
            }
            assert_eq!(calls.load(Ordering::SeqCst), 1);

            // Immediate follow-up within cache TTL -> still 1 collection!
            let _ = engine
                .fetch_authorized_snapshot()
                .await
                .expect("cached hit");
            assert_eq!(calls.load(Ordering::SeqCst), 1);

            // After TTL expires -> triggers 2nd collection!
            tokio::time::sleep(Duration::from_millis(230)).await;
            let _ = engine.fetch_authorized_snapshot().await.expect("post-ttl");
            assert_eq!(calls.load(Ordering::SeqCst), 2);
        });
    }

    #[test]
    fn serve_engine_idle_sleeping_ring_stops_polling_and_restarts_fresh() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("rt");

        rt.block_on(async {
            let calls = Arc::new(AtomicU64::new(0));
            let calls_clone = Arc::clone(&calls);
            let collector: FactsCollectorFn = Arc::new(move |_| {
                calls_clone.fetch_add(1, Ordering::SeqCst);
                Ok(fake_facts())
            });

            let cancel = Arc::new(AtomicBool::new(false));
            let ring_cfg = ServeRingConfig {
                ring_duration: Duration::from_secs(10),
                interval: Duration::from_millis(60),
                max_ring_mb: 1,
                idle_sleep: Duration::from_millis(180),
            };
            let engine = ServeEngine::new(
                default_plan(),
                Vec::new(),
                Some(ring_cfg),
                Duration::from_millis(30),
                collector,
                Arc::clone(&cancel),
            );

            // Before first authorized read: asleep with ZERO polls!
            tokio::time::sleep(Duration::from_millis(120)).await;
            assert!(!engine.is_ring_awake());
            assert_eq!(calls.load(Ordering::SeqCst), 0);

            // First authorized read wakes ring and starts periodic ticks.
            let _ = engine.fetch_authorized_snapshot().await.expect("wake 1");
            assert!(engine.is_ring_awake());
            tokio::time::sleep(Duration::from_millis(110)).await;
            let active_calls = calls.load(Ordering::SeqCst);
            assert!(
                active_calls >= 2,
                "expected periodic ring polls while awake, got {active_calls}"
            );

            // Wait past idle_sleep -> ring MUST stop polling completely!
            tokio::time::sleep(Duration::from_millis(250)).await;
            assert!(
                !engine.is_ring_awake(),
                "ring must sleep after idle_sleep expires"
            );
            assert_eq!(engine.sleep_count(), 1);
            let frozen_calls = calls.load(Ordering::SeqCst);

            // Wait another 200ms while asleep -> ZERO additional polls!
            tokio::time::sleep(Duration::from_millis(200)).await;
            assert_eq!(
                calls.load(Ordering::SeqCst),
                frozen_calls,
                "sleeping ring must perform zero background polls"
            );

            // Next authorized read wakes ring fresh!
            let _ = engine.fetch_authorized_snapshot().await.expect("wake 2");
            assert!(engine.is_ring_awake());
            assert!(calls.load(Ordering::SeqCst) > frozen_calls);

            cancel.store(true, Ordering::SeqCst);
        });
    }

    #[test]
    fn unauthorized_401_and_404_405_perform_zero_polls_and_503_is_not_cached() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("rt");

        rt.block_on(async {
            let calls = Arc::new(AtomicU64::new(0));
            let fail_flag = Arc::new(AtomicBool::new(false));
            let calls_clone = Arc::clone(&calls);
            let fail_clone = Arc::clone(&fail_flag);
            let collector: FactsCollectorFn = Arc::new(move |_| {
                calls_clone.fetch_add(1, Ordering::SeqCst);
                if fail_clone.load(Ordering::SeqCst) {
                    return Err("simulated sensor failure".to_string());
                }
                Ok(fake_facts())
            });

            let cancel = Arc::new(AtomicBool::new(false));
            let engine = ServeEngine::new(
                default_plan(),
                Vec::new(),
                None,
                Duration::from_secs(1),
                collector,
                Arc::clone(&cancel),
            );
            let token = Arc::new(SecretToken::new(b"exact-secret".to_vec()).expect("tok"));

            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind");
            let addr = listener.local_addr().expect("addr");
            let srv = tokio::spawn(serve_tcp_listener(
                listener,
                false,
                Some(Arc::clone(&token)),
                engine.clone(),
                Arc::clone(&cancel),
            ));

            async fn send_raw(addr: SocketAddr, req: &[u8]) -> u16 {
                use tokio::io::{AsyncReadExt, AsyncWriteExt};
                let mut s = tokio::net::TcpStream::connect(addr).await.expect("conn");
                s.write_all(req).await.expect("w");
                let mut buf = Vec::new();
                let _ = s.read_to_end(&mut buf).await;
                let head = std::str::from_utf8(&buf).unwrap_or("");
                head.lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|c| c.parse().ok())
                    .unwrap_or(0)
            }

            // Denied auth (missing, wrong, query token) -> 401 with ZERO hardware polls!
            assert_eq!(
                send_raw(addr, b"GET /v1/sysinfo HTTP/1.1\r\nHost: x\r\n\r\n").await,
                401
            );
            assert_eq!(
                send_raw(
                    addr,
                    b"GET /v1/sysinfo HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer nope\r\n\r\n"
                )
                .await,
                401
            );
            assert_eq!(
                send_raw(
                    addr,
                    b"GET /v1/sysinfo?token=exact-secret HTTP/1.1\r\nHost: x\r\n\r\n"
                )
                .await,
                401
            );
            // Valid auth on 404 / 405 -> ZERO hardware polls!
            assert_eq!(
                send_raw(
                    addr,
                    b"GET /other HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer exact-secret\r\n\r\n"
                )
                .await,
                404
            );
            assert_eq!(
                send_raw(
                    addr,
                    b"POST /v1/sysinfo HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer exact-secret\r\n\r\n"
                )
                .await,
                405
            );
            assert_eq!(
                calls.load(Ordering::SeqCst),
                0,
                "401, 404, and 405 must trigger zero hardware polls"
            );

            // Collection failure -> 503 and NOT cached!
            fail_flag.store(true, Ordering::SeqCst);
            assert_eq!(
                send_raw(
                    addr,
                    b"GET /v1/sysinfo HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer exact-secret\r\n\r\n"
                )
                .await,
                503
            );
            assert_eq!(calls.load(Ordering::SeqCst), 1);

            // Recovery right away succeeds with 200 (proving 503 was not cached).
            fail_flag.store(false, Ordering::SeqCst);
            assert_eq!(
                send_raw(
                    addr,
                    b"GET /v1/sysinfo HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer exact-secret\r\n\r\n"
                )
                .await,
                200
            );
            assert_eq!(calls.load(Ordering::SeqCst), 2);

            cancel.store(true, Ordering::SeqCst);
            let _ = srv.await;
        });
    }
}
