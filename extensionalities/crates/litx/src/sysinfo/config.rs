//! Module: glassbox-cli `sysinfo` strict versioned JSON configuration loader (`sysinfo.json` and `fleet.json`).
//! File: sysinfo/config.rs.
//! Responsibility: Resolve opt-in config paths via `models::resolve_config_dir_with`, enforce non-symlink owner-only regular file safety (`<= 256 KiB`), reject duplicate JSON keys, unknown fields, interpolation, and literal credentials, and validate `SysinfoConfig` and `FleetConfig` schemas without ever reading `models.json`.

use crate::models::{resolve_config_dir, resolve_config_dir_with, validate_env_var_name};
use crate::sysinfo::frame::{ERR_INVALID_CONFIG, ERR_INVALID_TOKEN_NAME, sanitize_message};
use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use url::Url;

/// Supported schema version for `sysinfo.json` and `fleet.json`.
pub const CONFIG_SCHEMA_VERSION: u32 = 1;

/// Maximum permitted byte size for any `sysinfo.json` or `fleet.json` file (`256 KiB`).
pub const MAX_CONFIG_BYTES: usize = 256 * 1024;

/// Maximum number of hosts permitted in `fleet.json`.
pub const MAX_FLEET_HOSTS: usize = 64;

/// Maximum number of explicit rules permitted in `sysinfo.json`.
pub const MAX_RULES: usize = 128;

/// Structured configuration loading or validation error for `sysinfo.json` and `fleet.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    /// Invalid environment variable token name (`exit 64`, `invalid_token_name`).
    InvalidTokenName(String),
    /// Malformed, unsafe, oversize, duplicate-key, or invalid config file (`exit 1`, `invalid_config`).
    InvalidConfig(String),
}

impl ConfigError {
    /// Returns the stable `glassbox.sysinfo/v1` wire error code for this error.
    ///
    /// Accepts `&self`. Returns `"invalid_token_name"` or `"invalid_config"`. Cannot fail.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::InvalidTokenName(_) => ERR_INVALID_TOKEN_NAME,
            Self::InvalidConfig(_) => ERR_INVALID_CONFIG,
        }
    }

    /// Returns the CLI exit code mapped to this error (`64` for invalid token name, `1` for invalid config).
    ///
    /// Accepts `&self`. Returns `64` or `1`. Cannot fail.
    pub const fn exit_code(&self) -> i32 {
        match self {
            Self::InvalidTokenName(_) => 64,
            Self::InvalidConfig(_) => 1,
        }
    }

    /// Returns the sanitized diagnostic message capped at 256 UTF-8 bytes.
    ///
    /// Accepts `&self`. Returns `&str`. Cannot fail.
    pub fn message(&self) -> &str {
        match self {
            Self::InvalidTokenName(msg) | Self::InvalidConfig(msg) => msg.as_str(),
        }
    }

    /// Constructs a sanitized [`ConfigError::InvalidConfig`].
    ///
    /// Accepts `msg: impl AsRef<str>`. Returns [`ConfigError::InvalidConfig`]. Cannot fail.
    pub fn invalid_config(msg: impl AsRef<str>) -> Self {
        Self::InvalidConfig(sanitize_message(msg.as_ref()))
    }

    /// Constructs a sanitized [`ConfigError::InvalidTokenName`].
    ///
    /// Accepts `msg: impl AsRef<str>`. Returns [`ConfigError::InvalidTokenName`]. Cannot fail.
    pub fn invalid_token_name(msg: impl AsRef<str>) -> Self {
        Self::InvalidTokenName(sanitize_message(msg.as_ref()))
    }
}

impl fmt::Display for ConfigError {
    /// Formats this configuration error without exposing any secret values.
    ///
    /// Accepts `&self` and a formatter. Returns `fmt::Result`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code(), self.message())
    }
}

impl std::error::Error for ConfigError {}

/// Declarative rule evaluation kind (`threshold`, `status`, or `slope`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuleKind {
    /// Numeric comparison against a finite measurement in a registry unit.
    Threshold,
    /// Discrete enum/boolean status match (`eq` or `ne` only).
    Status,
    /// Memory depletion slope comparison in `GiB/min` requiring three valid points.
    Slope,
}

impl RuleKind {
    /// Returns the canonical wire string for this rule kind.
    ///
    /// Accepts `self`. Returns `"threshold"`, `"status"`, or `"slope"`. Cannot fail.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Threshold => "threshold",
            Self::Status => "status",
            Self::Slope => "slope",
        }
    }
}

/// Comparison operator permitted in declarative rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuleOp {
    /// Strictly less than (`<`).
    Lt,
    /// Less than or equal (`<=`).
    Le,
    /// Equal (`==`).
    Eq,
    /// Not equal (`!=`).
    Ne,
    /// Greater than or equal (`>=`).
    Ge,
    /// Strictly greater than (`>`).
    Gt,
}

impl RuleOp {
    /// Returns the canonical wire string for this comparison operator.
    ///
    /// Accepts `self`. Returns `"lt"`, `"le"`, `"eq"`, `"ne"`, `"ge"`, or `"gt"`. Cannot fail.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Ge => "ge",
            Self::Gt => "gt",
        }
    }
}

/// Raw JSON representation of one declarative rule inside `sysinfo.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuleConfig {
    /// Unique rule identifier.
    pub id: String,
    /// Human-readable display name.
    pub name: String,
    /// Single validated HwRAM `hw:` glob selecting the metric group.
    pub select: String,
    /// Metric field name evaluated within matched addresses.
    pub field: String,
    /// Evaluation kind (`threshold`, `status`, or `slope`).
    pub kind: RuleKind,
    /// Comparison operator (`lt`, `le`, `eq`, `ne`, `ge`, `gt`; `status` allows `eq`/`ne` only).
    pub op: RuleOp,
    /// Typed threshold number or status literal value.
    pub value: serde_json::Value,
    /// Canonical or alias registry unit string.
    pub unit: String,
    /// Fire immediately on first matching sample (mutually exclusive with `for`).
    #[serde(default)]
    pub immediate: Option<bool>,
    /// Sustained duration required before firing (mutually exclusive with `immediate: true`).
    #[serde(rename = "for", default)]
    pub for_duration: Option<String>,
    /// Optional repeat notification cooldown duration (default `15m`).
    #[serde(default)]
    pub cooldown: Option<String>,
    /// Optional scheduled continuity maximum gap duration (default `30m`).
    #[serde(default)]
    pub max_gap: Option<String>,
}

/// Optional lazy-serving parameters stored inside `sysinfo.json` (used in Wave 6).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServeConfig {
    /// Optional bind target (`127.0.0.1:7420`, concrete tailnet IP:port, or `unix:<abs-path>`).
    #[serde(default)]
    pub bind: Option<String>,
    /// Optional explicit serving transport qualifier (for example `"tailnet"`).
    #[serde(default)]
    pub transport: Option<String>,
    /// Optional verified local tunnel interface name (for example `"tailscale0"`).
    #[serde(default)]
    pub interface: Option<String>,
    /// Optional environment variable name supplying the bearer token (never raw token).
    #[serde(default)]
    pub token_env: Option<String>,
}

/// Strict version-1 `sysinfo.json` configuration document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SysinfoConfig {
    /// Schema major version (must be `1`).
    pub schema_version: u32,
    /// Optional declarative alert rules (`<= 128`).
    #[serde(default)]
    pub rules: Vec<RuleConfig>,
    /// Optional lazy HTTP/Unix serving parameters (Wave 6).
    #[serde(default)]
    pub serve: Option<ServeConfig>,
    /// Optional environment variable name supplying bearer auth for explicit `--webhook-url` (Wave 5).
    #[serde(default)]
    pub webhook_token_env: Option<String>,
}

/// Closed fleet host transport enum stored in `fleet.json` (Wave 5 & Wave 6).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostTransport {
    /// Stock SSH polling using a pre-configured `~/.ssh/config` host alias.
    Ssh,
    /// Lazy HTTP/Unix endpoint polling (`GET /v1/sysinfo`).
    Http,
}

/// Single ordered fleet host entry inside `fleet.json`.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FleetHostConfig {
    /// Unique (case-insensitive) host identifier.
    pub id: String,
    /// Transport mechanism (`ssh` or `http`).
    pub transport: HostTransport,
    /// Optional operator classification tags.
    #[serde(default)]
    pub tags: Vec<String>,
    /// SSH host alias (required for `ssh`, forbidden for `http`).
    #[serde(default)]
    pub alias: Option<String>,
    /// HTTP/HTTPS endpoint base URL (required for `http`, forbidden for `ssh`).
    #[serde(default)]
    pub url: Option<String>,
    /// Optional environment variable name supplying bearer auth for `http` (forbidden for `ssh`).
    #[serde(default)]
    pub token_env: Option<String>,
}

/// Strict version-1 `fleet.json` configuration document (1..=64 ordered hosts).
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FleetConfig {
    /// Schema major version (must be `1`).
    pub schema_version: u32,
    /// Canonical fleet identifier.
    pub fleet: String,
    /// Ordered host entries (`1..=64`, unique case-insensitive `id`).
    pub hosts: Vec<FleetHostConfig>,
}

/// Resolves the default `sysinfo.json` path from the live process environment.
///
/// Follows `$GLASSBOX_CONFIG_DIR/sysinfo.json` -> `$XDG_CONFIG_HOME/glassbox/sysinfo.json`
/// -> `$HOME/.config/glassbox/sysinfo.json`. Never references `models.json`.
/// Accepts no arguments. Returns [`PathBuf`] or [`ConfigError::InvalidConfig`].
pub fn resolve_sysinfo_config_path() -> Result<PathBuf, ConfigError> {
    resolve_config_dir()
        .map(|dir| dir.join("sysinfo.json"))
        .map_err(|_| {
            ConfigError::invalid_config(
                "Cannot determine sysinfo.json path: set GLASSBOX_CONFIG_DIR, XDG_CONFIG_HOME, or HOME.",
            )
        })
}

/// Resolves `sysinfo.json` using an injected environment lookup closure.
///
/// Accepts `env: F`. Returns [`PathBuf`] or [`ConfigError::InvalidConfig`].
#[allow(dead_code)]
pub fn resolve_sysinfo_config_path_with<F>(env: F) -> Result<PathBuf, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    resolve_config_dir_with(env)
        .map(|dir| dir.join("sysinfo.json"))
        .map_err(|_| {
            ConfigError::invalid_config(
                "Cannot determine sysinfo.json path: set GLASSBOX_CONFIG_DIR, XDG_CONFIG_HOME, or HOME.",
            )
        })
}

/// Resolves the default `fleet.json` path from the live process environment.
///
/// Follows `$GLASSBOX_CONFIG_DIR/fleet.json` -> `$XDG_CONFIG_HOME/glassbox/fleet.json`
/// -> `$HOME/.config/glassbox/fleet.json`. Never references `models.json`.
/// Accepts no arguments. Returns [`PathBuf`] or [`ConfigError::InvalidConfig`].
#[allow(dead_code)]
pub fn resolve_fleet_config_path() -> Result<PathBuf, ConfigError> {
    resolve_fleet_config_path_with(|key| std::env::var(key).ok())
}

/// Resolves `fleet.json` using an injected environment lookup closure.
///
/// Accepts `env: F`. Returns [`PathBuf`] or [`ConfigError::InvalidConfig`].
#[allow(dead_code)]
pub fn resolve_fleet_config_path_with<F>(env: F) -> Result<PathBuf, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    resolve_config_dir_with(env)
        .map(|dir| dir.join("fleet.json"))
        .map_err(|_| {
            ConfigError::invalid_config(
                "Cannot determine fleet.json path: set GLASSBOX_CONFIG_DIR, XDG_CONFIG_HOME, or HOME.",
            )
        })
}

/// Loads and strictly validates a `sysinfo.json` configuration file from `path`.
///
/// Enforces safe non-symlink owner-only regular file permissions, `<= 256 KiB` size cap,
/// unique JSON keys across all nested objects, `schema_version == 1`, no unknown fields,
/// no template/env interpolation, valid env-var names via `models::validate_env_var_name`,
/// and `<= 128` rules.
/// Accepts `path: &Path`. Returns [`SysinfoConfig`] or [`ConfigError`].
pub fn load_sysinfo_config(path: &Path) -> Result<SysinfoConfig, ConfigError> {
    let raw = read_safe_config_text(path, "sysinfo configuration")?;
    parse_sysinfo_config_str(&raw)
}

/// Parses and validates a `sysinfo.json` document from an in-memory UTF-8 JSON string.
///
/// Accepts `raw: &str`. Returns [`SysinfoConfig`] or [`ConfigError`]. Performs no I/O.
pub fn parse_sysinfo_config_str(raw: &str) -> Result<SysinfoConfig, ConfigError> {
    if raw.len() > MAX_CONFIG_BYTES {
        return Err(ConfigError::invalid_config(
            "sysinfo configuration exceeds maximum size of 256 KiB.",
        ));
    }
    validate_unique_json_keys(raw)?;
    let cfg: SysinfoConfig = serde_json::from_str(raw).map_err(|err| {
        ConfigError::invalid_config(format!("Invalid sysinfo configuration: {err}"))
    })?;
    validate_sysinfo_config(&cfg)?;
    Ok(cfg)
}

/// Loads and strictly validates a `fleet.json` configuration file from `path`.
///
/// Enforces safe non-symlink owner-only regular file permissions, `<= 256 KiB` size cap,
/// unique JSON keys, `schema_version == 1`, 1..=64 ordered hosts with unique case-insensitive IDs,
/// strict transport field isolation, and validated `token_env` names.
/// Accepts `path: &Path`. Returns [`FleetConfig`] or [`ConfigError`].
#[allow(dead_code)]
pub fn load_fleet_config(path: &Path) -> Result<FleetConfig, ConfigError> {
    let raw = read_safe_config_text(path, "fleet configuration")?;
    parse_fleet_config_str(&raw)
}

/// Parses and validates a `fleet.json` document from an in-memory UTF-8 JSON string.
///
/// Accepts `raw: &str`. Returns [`FleetConfig`] or [`ConfigError`]. Performs no I/O.
#[allow(dead_code)]
pub fn parse_fleet_config_str(raw: &str) -> Result<FleetConfig, ConfigError> {
    if raw.len() > MAX_CONFIG_BYTES {
        return Err(ConfigError::invalid_config(
            "fleet configuration exceeds maximum size of 256 KiB.",
        ));
    }
    validate_unique_json_keys(raw)?;
    let cfg: FleetConfig = serde_json::from_str(raw).map_err(|err| {
        ConfigError::invalid_config(format!("Invalid fleet configuration: {err}"))
    })?;
    validate_fleet_config(&cfg)?;
    Ok(cfg)
}

/// Saves a validated [`FleetConfig`] privately (`0700` dir, `0600` file) to `path`.
///
/// Refuses overwriting an existing file unless `force` is `true`, in which case it writes a
/// private `0600` sibling temporary file, syncs it, atomically renames over `path`, and syncs the
/// parent directory. Returns [`ConfigError::InvalidConfig`] on validation, symlink, or I/O failure.
pub fn save_fleet_config_private(
    path: &Path,
    cfg: &FleetConfig,
    force: bool,
) -> Result<PathBuf, ConfigError> {
    validate_fleet_config(cfg)?;
    let mut encoded = serde_json::to_string_pretty(cfg).map_err(|err| {
        ConfigError::invalid_config(format!("Failed to encode fleet.json: {err}"))
    })?;
    encoded.push('\n');
    if encoded.len() > MAX_CONFIG_BYTES {
        return Err(ConfigError::invalid_config(
            "Encoded fleet configuration exceeds maximum size of 256 KiB.",
        ));
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| {
            ConfigError::invalid_config("fleet.json destination path has no parent directory.")
        })?;
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty())
        .ok_or_else(|| {
            ConfigError::invalid_config("fleet.json destination filename is invalid.")
        })?;

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        let validated_dir = crate::output::initialize_output_directory(parent).map_err(|err| {
            ConfigError::invalid_config(format!("Failed to initialize config directory: {err}"))
        })?;
        let target = validated_dir.join(file_name);
        if !force {
            return crate::output::publish_single_file(&target, encoded.as_bytes()).map_err(
                |err| {
                    if err.kind() == std::io::ErrorKind::AlreadyExists {
                        ConfigError::invalid_config(
                            "fleet.json already exists; pass --force to replace it.",
                        )
                    } else {
                        ConfigError::invalid_config(format!("Failed to save fleet.json: {err}"))
                    }
                },
            );
        }
        // Atomic private replacement when `--force` is explicitly set.
        use std::ffi::CString;
        use std::io::Write;
        use std::os::fd::{AsRawFd, FromRawFd};
        use std::os::unix::ffi::OsStrExt;

        let dir_c = CString::new(validated_dir.as_os_str().as_bytes())
            .map_err(|_| ConfigError::invalid_config("NUL byte in config directory path."))?;
        // SAFETY: opens already-validated private 0700 directory with O_NOFOLLOW.
        let dir_fd = unsafe {
            libc::open(
                dir_c.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if dir_fd < 0 {
            return Err(ConfigError::invalid_config(format!(
                "Cannot open config directory: {}",
                std::io::Error::last_os_error()
            )));
        }
        // SAFETY: owns freshly opened directory FD.
        let dir_file = unsafe { std::fs::File::from_raw_fd(dir_fd) };

        let tmp_name = format!(
            ".{file_name}.tmp.{}.{}",
            std::process::id(),
            crate::sysinfo::frame::now_utc_unix_ms()
        );
        let tmp_c = CString::new(tmp_name.as_bytes())
            .map_err(|_| ConfigError::invalid_config("NUL byte in temp filename."))?;
        let final_c = CString::new(file_name.as_bytes())
            .map_err(|_| ConfigError::invalid_config("NUL byte in fleet.json filename."))?;

        // Reject symlink at target before replacing.
        let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: anchored fstatat with AT_SYMLINK_NOFOLLOW.
        if unsafe {
            libc::fstatat(
                dir_file.as_raw_fd(),
                final_c.as_ptr(),
                st.as_mut_ptr(),
                libc::AT_SYMLINK_NOFOLLOW,
            )
        } == 0
        {
            // SAFETY: fstatat succeeded.
            let st = unsafe { st.assume_init() };
            if (st.st_mode & libc::S_IFMT) == libc::S_IFLNK {
                return Err(ConfigError::invalid_config(
                    "Symbolic-link fleet.json target rejected.",
                ));
            }
        }

        // SAFETY: create exclusive 0600 temp file inside validated directory.
        let tmp_fd = unsafe {
            libc::openat(
                dir_file.as_raw_fd(),
                tmp_c.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600 as libc::c_uint,
            )
        };
        if tmp_fd < 0 {
            return Err(ConfigError::invalid_config(format!(
                "Failed to create temporary fleet.json: {}",
                std::io::Error::last_os_error()
            )));
        }
        // SAFETY: owns freshly created temp FD.
        let mut tmp_file = unsafe { std::fs::File::from_raw_fd(tmp_fd) };
        if let Err(err) = tmp_file
            .write_all(encoded.as_bytes())
            .and_then(|()| tmp_file.sync_all())
        {
            drop(tmp_file);
            // SAFETY: best-effort cleanup of owned temp file.
            unsafe {
                libc::unlinkat(dir_file.as_raw_fd(), tmp_c.as_ptr(), 0);
            }
            return Err(ConfigError::invalid_config(format!(
                "Failed to write fleet.json: {err}"
            )));
        }
        drop(tmp_file);

        // SAFETY: atomic rename inside validated directory.
        if unsafe {
            libc::renameat(
                dir_file.as_raw_fd(),
                tmp_c.as_ptr(),
                dir_file.as_raw_fd(),
                final_c.as_ptr(),
            )
        } != 0
        {
            let err = std::io::Error::last_os_error();
            // SAFETY: best-effort cleanup of temp file.
            unsafe {
                libc::unlinkat(dir_file.as_raw_fd(), tmp_c.as_ptr(), 0);
            }
            return Err(ConfigError::invalid_config(format!(
                "Failed to replace fleet.json: {err}"
            )));
        }
        let _ = dir_file.sync_all();
        Ok(target)
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = (force, parent, file_name);
        crate::output::publish_single_file(path, encoded.as_bytes())
            .map_err(|err| ConfigError::invalid_config(format!("Failed to save fleet.json: {err}")))
    }
}

/// Validates a parsed [`SysinfoConfig`] struct against ADR-003 invariants.
///
/// Accepts `cfg: &SysinfoConfig`. Returns `Ok(())` or [`ConfigError`]. Performs no I/O.
fn validate_sysinfo_config(cfg: &SysinfoConfig) -> Result<(), ConfigError> {
    if cfg.schema_version != CONFIG_SCHEMA_VERSION {
        return Err(ConfigError::invalid_config(format!(
            "Unsupported sysinfo configuration schema_version {} (expected {CONFIG_SCHEMA_VERSION}).",
            cfg.schema_version
        )));
    }
    if cfg.rules.len() > MAX_RULES {
        return Err(ConfigError::invalid_config(format!(
            "sysinfo configuration contains {} rules, exceeding the maximum of {MAX_RULES}.",
            cfg.rules.len()
        )));
    }
    if let Some(env_name) = cfg.webhook_token_env.as_deref() {
        validate_config_env_var("webhook_token_env", env_name)?;
    }
    if let Some(serve) = cfg.serve.as_ref() {
        if let Some(bind) = serve.bind.as_deref()
            && (bind.trim().is_empty() || contains_interpolation(bind))
        {
            return Err(ConfigError::invalid_config(
                "serve.bind must be a non-empty literal address without interpolation.",
            ));
        }
        if let Some(transport) = serve.transport.as_deref()
            && (transport.trim().is_empty() || contains_interpolation(transport))
        {
            return Err(ConfigError::invalid_config(
                "serve.transport must be a non-empty literal value without interpolation.",
            ));
        }
        if let Some(iface) = serve.interface.as_deref()
            && (iface.trim().is_empty() || contains_interpolation(iface))
        {
            return Err(ConfigError::invalid_config(
                "serve.interface must be a non-empty literal interface name without interpolation.",
            ));
        }
        if let Some(env_name) = serve.token_env.as_deref() {
            validate_config_env_var("serve.token_env", env_name)?;
        }
    }
    for rule in &cfg.rules {
        for (label, text) in [
            ("rule.id", rule.id.as_str()),
            ("rule.name", rule.name.as_str()),
            ("rule.select", rule.select.as_str()),
            ("rule.field", rule.field.as_str()),
            ("rule.unit", rule.unit.as_str()),
        ] {
            if contains_interpolation(text) {
                return Err(ConfigError::invalid_config(format!(
                    "{label} must not contain template or environment variable interpolation."
                )));
            }
        }
        if let Some(text) = rule.value.as_str()
            && contains_interpolation(text)
        {
            return Err(ConfigError::invalid_config(
                "rule.value must not contain template or environment variable interpolation.",
            ));
        }
    }
    Ok(())
}

/// Validates a parsed [`FleetConfig`] struct against ADR-003 and ADR-004/005 invariants.
///
/// Accepts `cfg: &FleetConfig`. Returns `Ok(())` or [`ConfigError`]. Performs no I/O.
#[allow(dead_code)]
fn validate_fleet_config(cfg: &FleetConfig) -> Result<(), ConfigError> {
    if cfg.schema_version != CONFIG_SCHEMA_VERSION {
        return Err(ConfigError::invalid_config(format!(
            "Unsupported fleet configuration schema_version {} (expected {CONFIG_SCHEMA_VERSION}).",
            cfg.schema_version
        )));
    }
    if !is_valid_host_identifier(&cfg.fleet) || contains_interpolation(&cfg.fleet) {
        return Err(ConfigError::invalid_config(
            "fleet name must match [A-Za-z0-9][A-Za-z0-9._-]{0,62} without interpolation.",
        ));
    }
    if cfg.hosts.is_empty() || cfg.hosts.len() > MAX_FLEET_HOSTS {
        return Err(ConfigError::invalid_config(format!(
            "fleet configuration must define between 1 and {MAX_FLEET_HOSTS} hosts."
        )));
    }

    let mut seen_ids = HashSet::with_capacity(cfg.hosts.len());
    for host in &cfg.hosts {
        if !is_valid_host_identifier(&host.id) || contains_interpolation(&host.id) {
            return Err(ConfigError::invalid_config(
                "fleet host id must match [A-Za-z0-9][A-Za-z0-9._-]{0,62} without interpolation.",
            ));
        }
        let lower_id = host.id.to_ascii_lowercase();
        if !seen_ids.insert(lower_id) {
            return Err(ConfigError::invalid_config(format!(
                "Duplicate fleet host id '{}' (ids must be unique case-insensitively).",
                host.id
            )));
        }

        for tag in &host.tags {
            if tag.is_empty()
                || tag.len() > 64
                || tag.chars().any(char::is_control)
                || contains_interpolation(tag)
            {
                return Err(ConfigError::invalid_config(
                    "fleet host tags must be non-empty literal strings (<= 64 bytes, no control characters or interpolation).",
                ));
            }
        }

        match host.transport {
            HostTransport::Ssh => {
                if host.url.is_some() || host.token_env.is_some() {
                    return Err(ConfigError::invalid_config(format!(
                        "SSH host '{}' must not specify HTTP fields (url or token_env).",
                        host.id
                    )));
                }
                let Some(alias) = host.alias.as_deref() else {
                    return Err(ConfigError::invalid_config(format!(
                        "SSH host '{}' requires a literal alias.",
                        host.id
                    )));
                };
                if !is_valid_host_identifier(alias) || contains_interpolation(alias) {
                    return Err(ConfigError::invalid_config(format!(
                        "SSH host '{}' has invalid alias; expected [A-Za-z0-9][A-Za-z0-9._-]{{0,62}}.",
                        host.id
                    )));
                }
            }
            HostTransport::Http => {
                if host.alias.is_some() {
                    return Err(ConfigError::invalid_config(format!(
                        "HTTP host '{}' must not specify SSH alias.",
                        host.id
                    )));
                }
                let Some(raw_url) = host.url.as_deref() else {
                    return Err(ConfigError::invalid_config(format!(
                        "HTTP host '{}' requires an endpoint url.",
                        host.id
                    )));
                };
                if contains_interpolation(raw_url) {
                    return Err(ConfigError::invalid_config(format!(
                        "HTTP host '{}' url must not contain interpolation.",
                        host.id
                    )));
                }
                validate_http_host_url(&host.id, raw_url)?;
                if let Some(env_name) = host.token_env.as_deref() {
                    validate_config_env_var("host.token_env", env_name)?;
                }
            }
        }
    }

    Ok(())
}

/// Validates an environment variable reference inside config via `models::validate_env_var_name`.
///
/// Rejects interpolation and raw credential values with [`ConfigError::InvalidTokenName`] (exit `64`).
/// Accepts `field_name: &str` and `env_name: &str`. Returns `Ok(())` or [`ConfigError`].
pub fn validate_config_env_var(field_name: &str, env_name: &str) -> Result<(), ConfigError> {
    if contains_interpolation(env_name) {
        return Err(ConfigError::invalid_token_name(format!(
            "{field_name} must name an environment variable without interpolation."
        )));
    }
    validate_env_var_name(env_name).map_err(|_| {
        ConfigError::invalid_token_name(format!(
            "{field_name} must be a valid environment variable name matching ^[A-Za-z_][A-Za-z0-9_]*$ (never a raw credential)."
        ))
    })
}

/// Validates an HTTP fleet host URL (http/https scheme, host required, no userinfo/query/fragment).
///
/// Accepts `host_id: &str` and `raw_url: &str`. Returns `Ok(())` or [`ConfigError::InvalidConfig`].
#[allow(dead_code)]
fn validate_http_host_url(host_id: &str, raw_url: &str) -> Result<(), ConfigError> {
    let parsed = Url::parse(raw_url).map_err(|_| {
        ConfigError::invalid_config(format!(
            "HTTP host '{host_id}' has an invalid endpoint URL."
        ))
    })?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(ConfigError::invalid_config(format!(
            "HTTP host '{host_id}' URL scheme must be http or https."
        )));
    }
    if parsed.host_str().is_none_or(str::is_empty) {
        return Err(ConfigError::invalid_config(format!(
            "HTTP host '{host_id}' URL must include a host."
        )));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(ConfigError::invalid_config(format!(
            "HTTP host '{host_id}' URL must not embed credentials; use token_env."
        )));
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(ConfigError::invalid_config(format!(
            "HTTP host '{host_id}' URL must not contain query parameters or fragments."
        )));
    }
    Ok(())
}

/// Checks whether a host, fleet, or SSH alias identifier matches `[A-Za-z0-9][A-Za-z0-9._-]{0,62}`.
///
/// Accepts `raw: &str`. Returns `bool`. Performs no I/O and cannot fail.
#[allow(dead_code)]
pub fn is_valid_host_identifier(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    if bytes.is_empty() || bytes.len() > 63 {
        return false;
    }
    bytes[0].is_ascii_alphanumeric()
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Detects template or shell/environment interpolation markers (`${`, `$(`, `{{`, `}}`, `$VAR`).
///
/// Accepts `text: &str`. Returns `true` if disallowed interpolation syntax is detected.
/// Performs no I/O and cannot fail.
pub fn contains_interpolation(text: &str) -> bool {
    if text.contains("${") || text.contains("$(") || text.contains("{{") || text.contains("}}") {
        return true;
    }
    let bytes = text.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'$'
            && let Some(&next) = bytes.get(i + 1)
            && (next.is_ascii_alphabetic() || next == b'_')
        {
            return true;
        }
    }
    false
}

/// Validates that a JSON document has no duplicate object keys at any nesting depth and no trailing tokens.
///
/// Uses `serde_json::Deserializer` with a custom `DeserializeSeed` visitor so escaped JSON keys
/// are decoded identically to `serde_json` before duplicate comparison.
/// Accepts `raw: &str`. Returns `Ok(())` when all object keys are unique, or [`ConfigError::InvalidConfig`].
pub fn validate_unique_json_keys(raw: &str) -> Result<(), ConfigError> {
    struct UniqueJsonSeed;

    impl<'de> DeserializeSeed<'de> for UniqueJsonSeed {
        type Value = ();

        fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            deserializer.deserialize_any(UniqueJsonVisitor)
        }
    }

    struct UniqueJsonVisitor;

    impl<'de> Visitor<'de> for UniqueJsonVisitor {
        type Value = ();

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a valid JSON value without duplicate object keys")
        }

        fn visit_bool<E>(self, _v: bool) -> Result<Self::Value, E> {
            Ok(())
        }

        fn visit_i64<E>(self, _v: i64) -> Result<Self::Value, E> {
            Ok(())
        }

        fn visit_u64<E>(self, _v: u64) -> Result<Self::Value, E> {
            Ok(())
        }

        fn visit_f64<E>(self, _v: f64) -> Result<Self::Value, E> {
            Ok(())
        }

        fn visit_str<E>(self, _v: &str) -> Result<Self::Value, E> {
            Ok(())
        }

        fn visit_string<E>(self, _v: String) -> Result<Self::Value, E> {
            Ok(())
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E> {
            Ok(())
        }

        fn visit_none<E>(self) -> Result<Self::Value, E> {
            Ok(())
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            while seq.next_element_seed(UniqueJsonSeed)?.is_some() {}
            Ok(())
        }

        fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
        where
            A: MapAccess<'de>,
        {
            let mut seen = HashSet::new();
            while let Some(key) = map.next_key::<String>()? {
                if !seen.insert(key.clone()) {
                    return Err(de::Error::custom(format!("duplicate JSON key '{key}'")));
                }
                map.next_value_seed(UniqueJsonSeed)?;
            }
            Ok(())
        }
    }

    let mut de = serde_json::Deserializer::from_str(raw);
    UniqueJsonSeed
        .deserialize(&mut de)
        .map_err(|err| ConfigError::invalid_config(format!("Invalid JSON syntax: {err}")))?;
    de.end().map_err(|err| {
        ConfigError::invalid_config(format!("Trailing characters in JSON document: {err}"))
    })?;
    Ok(())
}

/// Reads a configuration file safely as UTF-8, enforcing non-symlink, regular-file, owner-only
/// (`0600`) mode on Unix, and the `256 KiB` size cap before decoding.
///
/// Accepts `path: &Path` and `label: &str`. Returns UTF-8 `String` or [`ConfigError::InvalidConfig`].
fn read_safe_config_text(path: &Path, label: &str) -> Result<String, ConfigError> {
    let bytes = read_safe_config_bytes(path, label)?;
    String::from_utf8(bytes)
        .map_err(|_| ConfigError::invalid_config(format!("{label} must be valid UTF-8.")))
}

/// Reads bounded raw bytes from a validated private regular configuration file.
///
/// Accepts `path: &Path` and `label: &str`. Returns `Vec<u8>` (`<= 256 KiB`) or [`ConfigError::InvalidConfig`].
fn read_safe_config_bytes(path: &Path, label: &str) -> Result<Vec<u8>, ConfigError> {
    if path.as_os_str().is_empty() {
        return Err(ConfigError::invalid_config(format!(
            "{label} path must not be empty."
        )));
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        unix_safe_read::read_private_regular_file(path, label, MAX_CONFIG_BYTES)
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let meta = std::fs::symlink_metadata(path)
            .map_err(|err| ConfigError::invalid_config(format!("Cannot inspect {label}: {err}")))?;
        if meta.file_type().is_symlink() {
            return Err(ConfigError::invalid_config(format!(
                "Symbolic-link {label} file rejected."
            )));
        }
        if !meta.is_file() {
            return Err(ConfigError::invalid_config(format!(
                "{label} must be a regular file."
            )));
        }
        if meta.len() > MAX_CONFIG_BYTES as u64 {
            return Err(ConfigError::invalid_config(format!(
                "{label} exceeds maximum size of 256 KiB."
            )));
        }
        let file = std::fs::File::open(path)
            .map_err(|err| ConfigError::invalid_config(format!("Cannot open {label}: {err}")))?;
        let mut buf = Vec::with_capacity((meta.len() as usize).min(MAX_CONFIG_BYTES));
        file.take((MAX_CONFIG_BYTES as u64) + 1)
            .read_to_end(&mut buf)
            .map_err(|err| ConfigError::invalid_config(format!("Cannot read {label}: {err}")))?;
        if buf.len() > MAX_CONFIG_BYTES {
            return Err(ConfigError::invalid_config(format!(
                "{label} exceeds maximum size of 256 KiB."
            )));
        }
        Ok(buf)
    }
}

/// Anchored Unix `openat(..., O_NOFOLLOW)` reader enforcing owner-only regular files without symlinks.
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod unix_safe_read {
    use super::*;
    use std::ffi::{CStr, CString};
    use std::fs::File;
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::ffi::OsStrExt;

    /// Normalizes `path` lexically to `(parent_dir, file_name)` without following symlinks.
    fn split_lexical(
        path: &Path,
        label: &str,
    ) -> Result<(PathBuf, std::ffi::OsString), ConfigError> {
        let supplied = if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()
                .map_err(|err| {
                    ConfigError::invalid_config(format!(
                        "Cannot resolve current directory for {label}: {err}"
                    ))
                })?
                .join(path)
        };

        let mut normalized = PathBuf::new();
        for component in supplied.components() {
            match component {
                Component::RootDir | Component::Prefix(_) => normalized.push(component.as_os_str()),
                Component::CurDir => {}
                Component::ParentDir => {
                    if !normalized.pop() {
                        return Err(ConfigError::invalid_config(format!(
                            "{label} path escapes filesystem root."
                        )));
                    }
                }
                Component::Normal(part) => normalized.push(part),
            }
        }

        let file_name = normalized
            .file_name()
            .map(std::ffi::OsStr::to_os_string)
            .ok_or_else(|| {
                ConfigError::invalid_config(format!("{label} path must name a regular file."))
            })?;
        let parent = normalized.parent().map(Path::to_path_buf).ok_or_else(|| {
            ConfigError::invalid_config(format!("{label} path has no parent directory."))
        })?;
        Ok((parent, file_name))
    }

    /// Opens one child directory relative to `parent_fd` with `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`.
    fn open_dir_at(parent_fd: i32, name: &CStr) -> std::io::Result<File> {
        // SAFETY: `parent_fd` is an open directory descriptor and `name` is NUL-terminated.
        let fd = unsafe {
            libc::openat(
                parent_fd,
                name.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            Err(std::io::Error::last_os_error())
        } else {
            // SAFETY: owns freshly opened descriptor.
            Ok(unsafe { File::from_raw_fd(fd) })
        }
    }

    /// Resolves macOS Sealed System Volume root symlinks (`/var -> private/var`, `/tmp -> private/tmp`).
    #[cfg(target_os = "macos")]
    fn try_open_macos_root_symlink(
        root_fd: i32,
        part: &[u8],
        name: &CStr,
    ) -> std::io::Result<Option<File>> {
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

    /// Walks an absolute directory path from `/` via `O_NOFOLLOW`, rejecting symlink components.
    fn open_anchored_parent(path: &Path, label: &str) -> Result<File, ConfigError> {
        let root_c = CString::new("/").expect("static root");
        // SAFETY: opens `/` with `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`.
        let root_fd = unsafe {
            libc::open(
                root_c.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if root_fd < 0 {
            return Err(ConfigError::invalid_config(format!(
                "Cannot open root directory for {label}: {}",
                std::io::Error::last_os_error()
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
                    return Err(ConfigError::invalid_config(format!(
                        "Unnormalized parent path rejected for {label}."
                    )));
                }
                Component::Normal(part) => {
                    let name = CString::new(part.as_bytes()).map_err(|_| {
                        ConfigError::invalid_config(format!("NUL byte in {label} path."))
                    })?;
                    let next = match open_dir_at(current.as_raw_fd(), &name) {
                        Ok(handle) => handle,
                        #[cfg(target_os = "macos")]
                        Err(err) if at_root && err.raw_os_error() == Some(libc::ELOOP) => {
                            match try_open_macos_root_symlink(
                                current.as_raw_fd(),
                                part.as_bytes(),
                                &name,
                            )
                            .map_err(|e| {
                                ConfigError::invalid_config(format!(
                                    "Cannot open {label} directory: {e}"
                                ))
                            })? {
                                Some(handle) => handle,
                                None => {
                                    return Err(ConfigError::invalid_config(format!(
                                        "Symbolic-link component rejected in {label} path."
                                    )));
                                }
                            }
                        }
                        Err(err) if err.raw_os_error() == Some(libc::ELOOP) => {
                            return Err(ConfigError::invalid_config(format!(
                                "Symbolic-link component rejected in {label} path."
                            )));
                        }
                        Err(err) => {
                            return Err(ConfigError::invalid_config(format!(
                                "Cannot open {label} parent directory: {err}"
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

    /// Reads `path` through anchored `O_NOFOLLOW` descriptors, verifying regular file, owner match,
    /// owner-only mode (`0600` or stricter), and `<= max_bytes`.
    pub(super) fn read_private_regular_file(
        path: &Path,
        label: &str,
        max_bytes: usize,
    ) -> Result<Vec<u8>, ConfigError> {
        let (parent, file_name) = split_lexical(path, label)?;
        let file_c = CString::new(file_name.as_bytes())
            .map_err(|_| ConfigError::invalid_config(format!("NUL byte in {label} filename.")))?;
        let dir_file = open_anchored_parent(&parent, label)?;

        // SAFETY: anchored openat with O_RDONLY | O_NOFOLLOW | O_CLOEXEC rejects symlink leaves.
        let fd = unsafe {
            libc::openat(
                dir_file.as_raw_fd(),
                file_c.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ELOOP) {
                return Err(ConfigError::invalid_config(format!(
                    "Symbolic-link {label} file rejected."
                )));
            }
            return Err(ConfigError::invalid_config(format!(
                "Cannot open {label}: {err}"
            )));
        }
        // SAFETY: owns freshly opened descriptor.
        let file = unsafe { File::from_raw_fd(fd) };

        let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `file` is open and `st` is writable.
        if unsafe { libc::fstat(file.as_raw_fd(), st.as_mut_ptr()) } != 0 {
            return Err(ConfigError::invalid_config(format!(
                "Cannot stat {label}: {}",
                std::io::Error::last_os_error()
            )));
        }
        // SAFETY: `fstat` succeeded.
        let st = unsafe { st.assume_init() };
        if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
            return Err(ConfigError::invalid_config(format!(
                "{label} must be a regular file."
            )));
        }
        // SAFETY: `geteuid` has no preconditions.
        let euid = unsafe { libc::geteuid() };
        if st.st_uid != euid {
            return Err(ConfigError::invalid_config(format!(
                "{label} must be owned by the current user."
            )));
        }
        if (st.st_mode & 0o077) != 0 {
            return Err(ConfigError::invalid_config(format!(
                "{label} must have owner-only permissions (mode 0600 or stricter)."
            )));
        }
        let size = u64::try_from(st.st_size).unwrap_or(u64::MAX);
        if size > max_bytes as u64 {
            return Err(ConfigError::invalid_config(format!(
                "{label} exceeds maximum size of 256 KiB."
            )));
        }

        let mut buf = Vec::with_capacity((size as usize).min(max_bytes));
        file.take((max_bytes as u64) + 1)
            .read_to_end(&mut buf)
            .map_err(|err| ConfigError::invalid_config(format!("Cannot read {label}: {err}")))?;
        if buf.len() > max_bytes {
            return Err(ConfigError::invalid_config(format!(
                "{label} exceeds maximum size of 256 KiB."
            )));
        }
        Ok(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Creates an isolated scratch directory under `extensionalities/sandbox/`.
    fn scratch_dir(label: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../sandbox")
            .join(format!(
                "test-config-unit-{label}-{}-{id}",
                std::process::id()
            ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create config scratch dir");
        std::fs::canonicalize(&dir).unwrap_or(dir)
    }

    /// Verifies config path precedence: `GLASSBOX_CONFIG_DIR` > `XDG_CONFIG_HOME/glassbox` > `HOME/.config/glassbox`.
    #[test]
    fn config_path_precedence_matches_models() {
        let env_from = |pairs: &[(&str, &str)]| {
            let map: HashMap<String, String> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            move |key: &str| map.get(key).cloned()
        };

        assert_eq!(
            resolve_sysinfo_config_path_with(env_from(&[
                ("GLASSBOX_CONFIG_DIR", "/override"),
                ("XDG_CONFIG_HOME", "/xdg"),
                ("HOME", "/home/frank"),
            ]))
            .expect("override"),
            PathBuf::from("/override/sysinfo.json")
        );

        assert_eq!(
            resolve_sysinfo_config_path_with(env_from(&[
                ("GLASSBOX_CONFIG_DIR", "  "),
                ("XDG_CONFIG_HOME", "/xdg"),
                ("HOME", "/home/frank"),
            ]))
            .expect("xdg"),
            PathBuf::from("/xdg/glassbox/sysinfo.json")
        );

        assert_eq!(
            resolve_fleet_config_path_with(env_from(&[("HOME", "/home/frank")])).expect("home"),
            PathBuf::from("/home/frank/.config/glassbox/fleet.json")
        );

        assert!(resolve_sysinfo_config_path_with(env_from(&[])).is_err());
    }

    /// Verifies duplicate JSON key rejection, unknown fields, schema version, interpolation, and invalid env names.
    #[test]
    fn strict_json_duplicate_keys_unknown_fields_and_token_names() {
        // Duplicate top-level key rejected.
        let dup_top = r#"{"schema_version":1,"schema_version":1,"rules":[]}"#;
        let err = parse_sysinfo_config_str(dup_top).expect_err("duplicate top key must fail");
        assert_eq!(err.code(), ERR_INVALID_CONFIG);
        assert_eq!(err.exit_code(), 1);

        // Duplicate nested key rejected (even via JSON unicode escape).
        let dup_nested = r#"{"schema_version":1,"rules":[{"id":"a","id":"b","name":"n","select":"hw:*:L2:temp:*:*:val","field":"temp_c","kind":"threshold","op":"gt","value":85,"unit":"C","immediate":true}]}"#;
        let err = parse_sysinfo_config_str(dup_nested).expect_err("duplicate nested key must fail");
        assert_eq!(err.code(), ERR_INVALID_CONFIG);

        // Unknown / literal credential field rejected.
        let literal_cred = r#"{"schema_version":1,"webhook_token":"sk-raw-secret","rules":[]}"#;
        let err = parse_sysinfo_config_str(literal_cred).expect_err("literal cred must fail");
        assert_eq!(err.code(), ERR_INVALID_CONFIG);

        // Invalid token env var name exits 64 with `invalid_token_name`.
        let bad_env = r#"{"schema_version":1,"webhook_token_env":"sk-not-an-env","rules":[]}"#;
        let err = parse_sysinfo_config_str(bad_env).expect_err("invalid env var must fail");
        assert_eq!(err.code(), ERR_INVALID_TOKEN_NAME);
        assert_eq!(err.exit_code(), 64);

        // Interpolation rejected.
        let interp = r#"{"schema_version":1,"rules":[{"id":"r1","name":"${HOME}","select":"hw:*:L2:temp:*:*:val","field":"temp_c","kind":"threshold","op":"gt","value":85,"unit":"C","immediate":true}]}"#;
        assert!(parse_sysinfo_config_str(interp).is_err());

        // Unsupported schema_version rejected.
        let bad_ver = r#"{"schema_version":2,"rules":[]}"#;
        assert!(parse_sysinfo_config_str(bad_ver).is_err());

        // Valid fleet.json with mixed SSH + HTTP hosts preserves order and validates cross-transport rules.
        let valid_fleet = r#"{
            "schema_version": 1,
            "fleet": "home-lab",
            "hosts": [
                {"id": "Box-A", "transport": "ssh", "alias": "box-a", "tags": ["gpu"]},
                {"id": "box-b", "transport": "http", "url": "http://127.0.0.1:7420", "token_env": "BOX_B_TOKEN"}
            ]
        }"#;
        let fleet = parse_fleet_config_str(valid_fleet).expect("valid fleet");
        assert_eq!(fleet.hosts.len(), 2);
        assert_eq!(fleet.hosts[0].id, "Box-A");
        assert_eq!(fleet.hosts[1].id, "box-b");

        // Case-insensitive duplicate host ID rejected.
        let dup_host = r#"{
            "schema_version": 1,
            "fleet": "home-lab",
            "hosts": [
                {"id": "Box-A", "transport": "ssh", "alias": "a"},
                {"id": "box-a", "transport": "ssh", "alias": "b"}
            ]
        }"#;
        assert!(parse_fleet_config_str(dup_host).is_err());

        // Cross-transport field forbidden (SSH with url).
        let cross_transport = r#"{
            "schema_version": 1,
            "fleet": "home-lab",
            "hosts": [
                {"id": "a", "transport": "ssh", "alias": "a", "url": "http://127.0.0.1:7420"}
            ]
        }"#;
        assert!(parse_fleet_config_str(cross_transport).is_err());
    }

    /// Verifies file safety: `0600` accepted, `0644` rejected, symlink rejected, `> 256 KiB` rejected.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn file_safety_mode_symlink_and_size_cap() {
        use std::os::unix::fs::PermissionsExt;

        let dir = scratch_dir("safety");
        let cfg_path = dir.join("sysinfo.json");
        std::fs::write(&cfg_path, r#"{"schema_version":1,"rules":[]}"#).expect("write");

        // Broad mode 0644 rejected.
        std::fs::set_permissions(&cfg_path, std::fs::Permissions::from_mode(0o644)).expect("chmod");
        let err = load_sysinfo_config(&cfg_path).expect_err("0644 must fail");
        assert_eq!(err.code(), ERR_INVALID_CONFIG);

        // Private mode 0600 accepted.
        std::fs::set_permissions(&cfg_path, std::fs::Permissions::from_mode(0o600)).expect("chmod");
        let loaded = load_sysinfo_config(&cfg_path).expect("0600 loads");
        assert_eq!(loaded.schema_version, 1);

        // Symlink rejected.
        let sym_path = dir.join("sym.json");
        std::os::unix::fs::symlink(&cfg_path, &sym_path).expect("symlink");
        assert!(load_sysinfo_config(&sym_path).is_err());

        // Oversize (> 256 KiB) rejected.
        let big_path = dir.join("big.json");
        let mut big = String::from(r#"{"schema_version":1,"rules":[],"#);
        big.push_str(&" ".repeat(MAX_CONFIG_BYTES + 32));
        std::fs::write(&big_path, big).expect("write big");
        std::fs::set_permissions(&big_path, std::fs::Permissions::from_mode(0o600)).expect("chmod");
        assert!(load_sysinfo_config(&big_path).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
