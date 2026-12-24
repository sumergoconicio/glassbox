//! Module: glassbox-cli `sysinfo` zero-install stock SSH transport, POSIX fallback, and `fleet init`.
//! File: sysinfo/ssh.rs.
//! Responsibility: Import literal SSH aliases from `<= 256 KiB` of `~/.ssh/config` without reading private keys, execute stock `ssh` with strict non-interactive security flags and a constant `<= 16 KiB` stdin script preferring installed `glassbox` with read-only Linux/macOS POSIX fallback, enforce concurrent `1 MiB`/`8 KiB` stream caps and hard deadlines with process-group reaping, and normalize/rebase remote telemetry into `HostFrame` and `Facts`.

use crate::hardware::facts::{
    DiskMountFact, Facts, GpuClass, GpuDeviceFact, MemoryPoolFact, NetInterfaceFact, NetKind,
    PcieLinkFact, PoolId, PoolKindFact, Provenance, RdmaPortFact, Reading, Reason, TempSensorFact,
};
use crate::sysinfo::config::{
    CONFIG_SCHEMA_VERSION, ConfigError, FleetConfig, FleetHostConfig, HostTransport,
    MAX_FLEET_HOSTS, is_valid_host_identifier, resolve_fleet_config_path,
    save_fleet_config_private,
};
use crate::sysinfo::frame::{
    CollectorKind, Frame, FrameError, FrameKind, FrameWarning, HealthStatus, HostFrame, HostStatus,
    InitFrameEnvelope, InitPayload, MetricEntry, MetricValue, SCHEMA_NAME, SCHEMA_VERSION,
    format_utc_rfc3339, now_utc_unix_ms, parse_utc_rfc3339_ms, rebase_hw_address, sanitize_message,
};
use crate::sysinfo::plan::Plan;
use std::collections::{BTreeMap, HashSet};
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Maximum bytes read from `~/.ssh/config` during `fleet init` (`256 KiB`).
pub const MAX_SSH_CONFIG_BYTES: usize = 256 * 1024;

/// Maximum bytes permitted in the remote `sh -s` script sent over stdin (`16 KiB`).
pub const MAX_REMOTE_SCRIPT_BYTES: usize = 16 * 1024;

/// Maximum stdout bytes accepted per remote host (`1 MiB`).
pub const MAX_REMOTE_STDOUT_BYTES: usize = 1024 * 1024;

/// Maximum stderr bytes drained per remote host (`8 KiB`).
pub const MAX_REMOTE_STDERR_BYTES: usize = 8 * 1024;

/// Maximum metric fields accepted per remote host payload (`4096`).
pub const MAX_REMOTE_FIELDS: usize = 4096;

/// Maximum string byte length accepted for decoded remote string values (`256 B`).
pub const MAX_REMOTE_STRING_BYTES: usize = 256;

/// Maximum POSIX fallback lines accepted per host.
const MAX_POSIX_LINES: usize = 512;

/// Magic opening marker for the tagged read-only POSIX fallback v1 stream.
const POSIX_MAGIC_START: &str = "GB_POSIX_V1";

/// Magic closing marker for the tagged read-only POSIX fallback v1 stream.
const POSIX_MAGIC_END: &str = "GB_POSIX_END";

/// Constant read-only POSIX script (`<= 16 KiB`) fed to remote `sh -s` via stdin.
///
/// Never interpolated with user strings. Only an optional validated decimal-only `GB_IDS` line
/// precedes this constant body, mapping numeric registry IDs to constant `hw:local:...` strings.
const REMOTE_PROBE_SCRIPT_BODY: &str = r#"LC_ALL=C
export LC_ALL
if command -v glassbox >/dev/null 2>&1; then
  GB_SELECT=""
  if [ -n "${GB_IDS:-}" ]; then
    for id in $GB_IDS; do
      sel=""
      case "$id" in
        0) sel="hw:local:L0:cpu:local:*:counter" ;;
        1) sel="hw:local:L0:gpu:local:*:counter" ;;
        2) sel="hw:local:L0:mem:local:*:counter" ;;
        3) sel="hw:local:L0:disk:local:*:counter" ;;
        4) sel="hw:local:L0:net:local:*:counter" ;;
        5) sel="hw:local:L0:power:local:*:counter" ;;
        6) sel="hw:local:L1:host:local:*:meta" ;;
        7) sel="hw:local:L1:cpu:local:*:meta" ;;
        8) sel="hw:local:L1:gpu:local:*:meta" ;;
        9) sel="hw:local:L1:mem:local:*:meta" ;;
        10) sel="hw:local:L1:disk:local:*:meta" ;;
        11) sel="hw:local:L1:net:local:*:meta" ;;
        12) sel="hw:local:L1:temp:local:*:meta" ;;
        13) sel="hw:local:L1:fan:local:*:meta" ;;
        14) sel="hw:local:L1:power:local:*:meta" ;;
        15) sel="hw:local:L1:battery:local:*:meta" ;;
        16) sel="hw:local:L2:host:local:*:val" ;;
        17) sel="hw:local:L2:cpu:local:*:val" ;;
        18) sel="hw:local:L2:gpu:local:*:val" ;;
        19) sel="hw:local:L2:mem:local:*:val" ;;
        20) sel="hw:local:L2:disk:local:*:val" ;;
        21) sel="hw:local:L2:net:local:*:val" ;;
        25) sel="hw:local:L2:temp:local:*:val" ;;
        26) sel="hw:local:L2:fan:local:*:val" ;;
        27) sel="hw:local:L2:power:local:*:val" ;;
        28) sel="hw:local:L2:battery:local:*:val" ;;
        30) sel="hw:local:L4:health:local:*:status" ;;
        31) sel="hw:local:L4:alert:local:*:status" ;;
        32) sel="hw:local:L4:mem:local:*:oom_slope" ;;
        33) sel="hw:local:L5:mem:local:*:ring" ;;
        34) sel="hw:local:L5:poll:local:*:lease" ;;
      esac
      if [ -n "$sel" ]; then
        if [ -n "$GB_SELECT" ]; then
          GB_SELECT="${GB_SELECT},${sel}"
        else
          GB_SELECT="$sel"
        fi
      fi
    done
  fi
  if [ -n "$GB_SELECT" ]; then
    exec glassbox sysinfo --format json --select "$GB_SELECT"
  else
    exec glassbox sysinfo --format json
  fi
fi
printf '%s\n' 'GB_POSIX_V1'
OS=$(uname -s 2>/dev/null || echo unknown)
ARCH=$(uname -m 2>/dev/null || echo unknown)
HOST=$(uname -n 2>/dev/null || echo unknown)
KERNEL=$(uname -r 2>/dev/null || echo unknown)
printf 'K host.os %s\n' "$OS"
printf 'K host.arch %s\n' "$ARCH"
printf 'K host.hostname %s\n' "$HOST"
printf 'K host.kernel %s\n' "$KERNEL"
if [ "$OS" = "Linux" ]; then
  if [ -r /proc/sys/kernel/random/boot_id ]; then
    read -r BID < /proc/sys/kernel/random/boot_id 2>/dev/null || true
    [ -n "$BID" ] && printf 'K host.boot_id %s\n' "$BID"
  fi
  if [ -r /proc/uptime ]; then
    read -r UP _ < /proc/uptime 2>/dev/null || true
    [ -n "$UP" ] && printf 'K host.uptime_secs %s\n' "$UP"
  fi
  if [ -r /proc/loadavg ]; then
    read -r L1 _ < /proc/loadavg 2>/dev/null || true
    [ -n "$L1" ] && printf 'K cpu.load_avg_1m %s\n' "$L1"
  fi
  if [ -r /proc/stat ]; then
    read -r TAG U N S I IO IRQ SIRQ ST _ < /proc/stat 2>/dev/null || true
    if [ "$TAG" = "cpu" ]; then
      printf 'K cpu.ticks %s %s %s %s %s %s %s %s\n' "${U:-0}" "${N:-0}" "${S:-0}" "${I:-0}" "${IO:-0}" "${IRQ:-0}" "${SIRQ:-0}" "${ST:-0}"
    fi
  fi
  if [ -r /proc/cpuinfo ]; then
    NCPU=$(grep -c '^processor[[:space:]]*:' /proc/cpuinfo 2>/dev/null || echo 0)
    [ "${NCPU:-0}" -gt 0 ] 2>/dev/null && printf 'K cpu.logical_threads %s\n' "$NCPU"
    CMODEL=$(grep -m1 '^model name[[:space:]]*:' /proc/cpuinfo 2>/dev/null | sed 's/^[^:]*:[[:space:]]*//')
    [ -n "$CMODEL" ] && printf 'K cpu.model %s\n' "$CMODEL"
  fi
  if [ -r /proc/meminfo ]; then
    while IFS=': ' read -r MK MV MU; do
      case "$MK" in
        MemTotal) printf 'K mem.total_kib %s\n' "$MV" ;;
        MemAvailable) printf 'K mem.avail_kib %s\n' "$MV" ;;
        MemFree) printf 'K mem.free_kib %s\n' "$MV" ;;
        SwapTotal) printf 'K mem.swap_total_kib %s\n' "$MV" ;;
        SwapFree) printf 'K mem.swap_free_kib %s\n' "$MV" ;;
      esac
    done < /proc/meminfo
  fi
  if [ -r /sys/fs/cgroup/memory.max ]; then
    read -r CMAX < /sys/fs/cgroup/memory.max 2>/dev/null || true
    [ -n "$CMAX" ] && [ "$CMAX" != "max" ] && printf 'K mem.cgroup_limit_bytes %s\n' "$CMAX"
  fi
  if [ -r /sys/fs/cgroup/memory.current ]; then
    read -r CCUR < /sys/fs/cgroup/memory.current 2>/dev/null || true
    [ -n "$CCUR" ] && printf 'K mem.cgroup_usage_bytes %s\n' "$CCUR"
  fi
  df -P -k / 2>/dev/null | awk 'NR==2 {print "K disk.root " $1 " " $2 " " $3 " " $4}'
  if [ -r /proc/net/dev ]; then
    awk 'NR>2 && NR<=34 {gsub(/:/," ",$0); print "K net.dev " $1 " " $2 " " $10}' /proc/net/dev 2>/dev/null
  fi
  TCOUNT=0
  for tz in /sys/class/thermal/thermal_zone*; do
    [ "$TCOUNT" -ge 16 ] && break
    if [ -r "$tz/temp" ]; then
      read -r TV < "$tz/temp" 2>/dev/null || continue
      TN=$(basename "$tz")
      printf 'K temp.mc %s %s\n' "$TN" "$TV"
      TCOUNT=$((TCOUNT + 1))
    fi
  done
elif [ "$OS" = "Darwin" ]; then
  MTOT=$(sysctl -n hw.memsize 2>/dev/null || true)
  [ -n "$MTOT" ] && printf 'K mem.total_bytes %s\n' "$MTOT"
  NCPU=$(sysctl -n hw.ncpu 2>/dev/null || true)
  [ -n "$NCPU" ] && printf 'K cpu.logical_threads %s\n' "$NCPU"
  PCPU=$(sysctl -n hw.physicalcpu 2>/dev/null || true)
  [ -n "$PCPU" ] && printf 'K cpu.physical_cores %s\n' "$PCPU"
  BRAND=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)
  [ -n "$BRAND" ] && printf 'K cpu.model %s\n' "$BRAND"
  LAVG=$(sysctl -n vm.loadavg 2>/dev/null | awk '{gsub(/[{}]/,""); print $1}')
  [ -n "$LAVG" ] && printf 'K cpu.load_avg_1m %s\n' "$LAVG"
  vm_stat 2>/dev/null | awk '
    /page size of/ {for(i=1;i<=NF;i++) if($i~/^[0-9]+$/) print "K vm.page_size " $i}
    /Pages free:/ {gsub(/\./,"",$NF); print "K vm.free " $NF}
    /Pages inactive:/ {gsub(/\./,"",$NF); print "K vm.inactive " $NF}
    /Pages speculative:/ {gsub(/\./,"",$NF); print "K vm.speculative " $NF}
    /Pages active:/ {gsub(/\./,"",$NF); print "K vm.active " $NF}
    /Pages wired down:/ {gsub(/\./,"",$NF); print "K vm.wired " $NF}
  '
  df -P -k / 2>/dev/null | awk 'NR==2 {print "K disk.root " $1 " " $2 " " $3 " " $4}'
fi
printf '%s\n' 'GB_POSIX_END'
"#;

/// Configuration options for invoking the stock `ssh` binary.
#[derive(Debug, Clone)]
pub struct SshInvokeOptions {
    /// Executable name or path (`"ssh"` in production).
    pub ssh_bin: PathBuf,
    /// Optional verified private `ControlPath` owned by the watch session's `ControlMasterPool`.
    pub control_path: Option<PathBuf>,
    /// Optional cooperative cancellation flag checked during wait loops so shutdown kills and reaps SSH children promptly.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl Default for SshInvokeOptions {
    /// Returns default production SSH invocation options (`ssh`, no ambient multiplexing).
    ///
    /// Accepts no arguments. Returns [`SshInvokeOptions`]. Cannot fail.
    fn default() -> Self {
        Self {
            ssh_bin: PathBuf::from("ssh"),
            control_path: None,
            cancel: None,
        }
    }
}

/// Result of polling a single remote host over SSH.
#[derive(Debug, Clone)]
pub struct SshPollOutcome {
    /// Normalized, rebased [`HostFrame`] carrying only `--select`-visible metrics for stdout.
    pub host_frame: HostFrame,
    /// Full normalized, rebased metrics (including hidden rule-required leaves) for rule evaluation.
    pub eval_metrics: Vec<MetricEntry>,
    /// Reconstructed or POSIX-derived [`Facts`] for `--export-profile` and `--fleet --fit`.
    pub facts: Option<Facts>,
    /// Non-fatal host-scoped warnings.
    pub warnings: Vec<FrameWarning>,
}

/// Parses literal `Host` aliases from OpenSSH client config text (`<= 256 KiB`).
///
/// Strictly skips wildcards (`*`, `?`), negated patterns (`!`), `Match` bodies (until the next
/// `Host` directive), and `Include` directives. Never resolves or reads private keys or included
/// files. Validates every literal alias against `[A-Za-z0-9][A-Za-z0-9._-]{0,62}`, deduplicates
/// case-insensitively in first-seen order, and caps results at [`MAX_FLEET_HOSTS`] (`64`).
/// Accepts `raw: &str`. Returns `(aliases, truncated)`. Performs no I/O and cannot panic.
pub fn parse_ssh_config_aliases(raw: &str) -> (Vec<String>, bool) {
    let mut aliases = Vec::new();
    let mut seen_lower = HashSet::new();
    let mut in_match = false;
    let mut truncated = false;

    for line in raw.lines() {
        let stripped = match line.find('#') {
            Some(pos) => &line[..pos],
            None => line,
        };
        let trimmed = stripped.trim();
        if trimmed.is_empty() {
            continue;
        }

        let (directive, rest) = split_ssh_directive(trimmed);
        if directive.eq_ignore_ascii_case("match") {
            in_match = true;
            continue;
        }
        if directive.eq_ignore_ascii_case("include") {
            continue;
        }
        if directive.eq_ignore_ascii_case("host") {
            in_match = false;
            for token in rest.split_whitespace() {
                let unquoted = token.trim_matches('"');
                if unquoted.is_empty()
                    || unquoted.contains('*')
                    || unquoted.contains('?')
                    || unquoted.starts_with('!')
                {
                    continue;
                }
                if !is_valid_host_identifier(unquoted) {
                    continue;
                }
                let lower = unquoted.to_ascii_lowercase();
                if !seen_lower.insert(lower) {
                    continue;
                }
                if aliases.len() >= MAX_FLEET_HOSTS {
                    truncated = true;
                    break;
                }
                aliases.push(unquoted.to_string());
            }
            continue;
        }
        let _ = in_match;
    }

    (aliases, truncated)
}

/// Splits one OpenSSH config line into `(directive, value_rest)` handling whitespace or `=`.
fn split_ssh_directive(trimmed: &str) -> (&str, &str) {
    for (idx, ch) in trimmed.char_indices() {
        if ch.is_ascii_whitespace() || ch == '=' {
            let key = &trimmed[..idx];
            let rest = trimmed[idx + 1..].trim_start_matches([' ', '\t', '=']);
            return (key, rest);
        }
    }
    (trimmed, "")
}

/// Reads at most [`MAX_SSH_CONFIG_BYTES`] (`256 KiB`) of text from `~/.ssh/config` without inspecting keys.
///
/// Accepts `path: &Path`. Returns `Ok(Some((aliases, truncated)))` when the file exists,
/// `Ok(None)` when absent, or `Err(ConfigError)` on symlink/oversize/invalid-UTF-8/read errors.
pub fn read_ssh_config_aliases(path: &Path) -> Result<Option<(Vec<String>, bool)>, ConfigError> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(ConfigError::invalid_config(format!(
                "Cannot inspect SSH config: {err}"
            )));
        }
    };
    if meta.file_type().is_symlink() {
        return Err(ConfigError::invalid_config(
            "Symbolic-link SSH config file rejected.",
        ));
    }
    if !meta.is_file() {
        return Err(ConfigError::invalid_config(
            "SSH config path must be a regular file.",
        ));
    }
    if meta.len() > MAX_SSH_CONFIG_BYTES as u64 {
        return Err(ConfigError::invalid_config(
            "SSH config exceeds maximum 256 KiB import limit.",
        ));
    }

    let file = std::fs::File::open(path)
        .map_err(|err| ConfigError::invalid_config(format!("Cannot read SSH config: {err}")))?;
    let mut buf = Vec::with_capacity((meta.len() as usize).min(MAX_SSH_CONFIG_BYTES));
    file.take((MAX_SSH_CONFIG_BYTES as u64) + 1)
        .read_to_end(&mut buf)
        .map_err(|err| ConfigError::invalid_config(format!("Cannot read SSH config: {err}")))?;
    if buf.len() > MAX_SSH_CONFIG_BYTES {
        return Err(ConfigError::invalid_config(
            "SSH config exceeds maximum 256 KiB import limit.",
        ));
    }
    let text = String::from_utf8(buf)
        .map_err(|_| ConfigError::invalid_config("SSH config must be valid UTF-8 text."))?;
    Ok(Some(parse_ssh_config_aliases(&text)))
}

/// Resolves the user's default `~/.ssh/config` path from `$HOME`.
pub fn resolve_ssh_config_path() -> Result<PathBuf, ConfigError> {
    let home = std::env::var("HOME")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .ok_or_else(|| {
            ConfigError::invalid_config("Cannot locate ~/.ssh/config: HOME is unset or empty.")
        })?;
    Ok(PathBuf::from(home).join(".ssh").join("config"))
}

/// Runs `glassbox sysinfo fleet init` using injectable TTY flag and stdin reader for deterministic testing.
///
/// Previews literal SSH aliases without writing `fleet.json` when `!is_tty || dry_run`.
/// When `is_tty && !dry_run`, prompts for alias selection and saves selected aliases exclusively
/// to `fleet_json_path` with private `0600` permissions (refusing overwrite unless `force`).
/// Accepts `ssh_config_path`, `fleet_json_path`, `is_tty`, `dry_run`, `force`, and `stdin_reader`.
/// Returns `Ok(InitFrameEnvelope)` or `Err(ConfigError)`.
pub fn run_fleet_init_with_io<R: BufRead>(
    ssh_config_path: &Path,
    fleet_json_path: &Path,
    is_tty: bool,
    dry_run: bool,
    force: bool,
    mut stdin_reader: R,
) -> Result<InitFrameEnvelope, ConfigError> {
    let mut warnings = Vec::new();
    let candidates = match read_ssh_config_aliases(ssh_config_path)? {
        Some((list, truncated)) => {
            if truncated {
                warnings.push(FrameWarning {
                    code: "ssh_candidates_truncated".to_string(),
                    message: format!(
                        "SSH config contained more than {MAX_FLEET_HOSTS} literal Host aliases; truncated to first {MAX_FLEET_HOSTS}."
                    ),
                    host: None,
                });
            }
            list
        }
        None => {
            warnings.push(FrameWarning {
                code: "ssh_config_missing".to_string(),
                message: "No ~/.ssh/config file was found; zero candidates discovered.".to_string(),
                host: None,
            });
            Vec::new()
        }
    };

    if dry_run || !is_tty || candidates.is_empty() {
        return Ok(Frame::from_init(
            InitPayload {
                candidates,
                saved: false,
                selected: Vec::new(),
                path: None,
            },
            warnings,
        ));
    }

    eprintln!("Discovered literal SSH aliases:");
    for (idx, alias) in candidates.iter().enumerate() {
        eprintln!("  {}. {alias}", idx + 1);
    }
    eprint!("Select aliases (comma-separated numbers, 'all', or empty to cancel): ");
    let _ = io::stderr().flush();

    let mut line = String::new();
    let _ = stdin_reader.read_line(&mut line);
    let selected = parse_init_selection(&line, &candidates)?;
    if selected.is_empty() {
        return Ok(Frame::from_init(
            InitPayload {
                candidates,
                saved: false,
                selected: Vec::new(),
                path: None,
            },
            warnings,
        ));
    }

    let fleet_cfg = FleetConfig {
        schema_version: CONFIG_SCHEMA_VERSION,
        fleet: "default".to_string(),
        hosts: selected
            .iter()
            .map(|alias| FleetHostConfig {
                id: alias.clone(),
                transport: HostTransport::Ssh,
                tags: Vec::new(),
                alias: Some(alias.clone()),
                url: None,
                token_env: None,
            })
            .collect(),
    };

    let saved_path = save_fleet_config_private(fleet_json_path, &fleet_cfg, force)?;
    Ok(Frame::from_init(
        InitPayload {
            candidates,
            saved: true,
            selected,
            path: Some(saved_path.display().to_string()),
        },
        warnings,
    ))
}

/// Runs `glassbox sysinfo fleet init` against the live environment's `~/.ssh/config` and `fleet.json`.
pub fn run_fleet_init(dry_run: bool, force: bool) -> Result<InitFrameEnvelope, ConfigError> {
    let ssh_path = resolve_ssh_config_path()?;
    let fleet_path = resolve_fleet_config_path()?;
    let is_tty = is_stdin_tty();
    let stdin = io::stdin();
    let locked = stdin.lock();
    run_fleet_init_with_io(&ssh_path, &fleet_path, is_tty, dry_run, force, locked)
}

/// Checks whether standard input is an interactive TTY.
fn is_stdin_tty() -> bool {
    #[cfg(unix)]
    {
        // SAFETY: `isatty` has no preconditions for STDIN_FILENO.
        unsafe { libc::isatty(libc::STDIN_FILENO) == 1 }
    }
    #[cfg(not(unix))]
    {
        false
    }
}

/// Parses interactive `fleet init` selection input (`all`, comma-separated 1-based indices, or empty).
fn parse_init_selection(input: &str, candidates: &[String]) -> Result<Vec<String>, ConfigError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed.eq_ignore_ascii_case("all") {
        return Ok(candidates.to_vec());
    }
    let mut selected = Vec::new();
    let mut seen = HashSet::new();
    for part in trimmed.split(',') {
        let tok = part.trim();
        if tok.is_empty() {
            continue;
        }
        let idx = tok.parse::<usize>().map_err(|_| {
            ConfigError::invalid_config("Invalid selection index in fleet init prompt.")
        })?;
        if idx == 0 || idx > candidates.len() {
            return Err(ConfigError::invalid_config(
                "Selection index out of range in fleet init prompt.",
            ));
        }
        if seen.insert(idx) {
            selected.push(candidates[idx - 1].clone());
        }
    }
    Ok(selected)
}

/// Builds the exact stock `ssh` argv per ADR-004 with strict non-interactive security flags.
///
/// Accepts `alias`, optional `control_path` (when reusing a watch-owned ControlMaster socket),
/// and `connect_timeout_secs` (`>= 1`). Returns `Vec<String>`. Performs no I/O.
pub fn build_ssh_argv(
    alias: &str,
    control_path: Option<&Path>,
    connect_timeout_secs: u64,
) -> Vec<String> {
    let ct = connect_timeout_secs.max(1);
    let mut argv = vec![
        "-o".to_string(),
        "BatchMode=yes".to_string(),
        "-o".to_string(),
        "StrictHostKeyChecking=yes".to_string(),
        "-o".to_string(),
        "UpdateHostKeys=no".to_string(),
        "-o".to_string(),
        "ClearAllForwardings=yes".to_string(),
        "-o".to_string(),
        "ForwardAgent=no".to_string(),
        "-o".to_string(),
        "ForwardX11=no".to_string(),
        "-o".to_string(),
        "ControlMaster=no".to_string(),
    ];
    match control_path {
        Some(sock) => {
            argv.push("-o".to_string());
            argv.push(format!("ControlPath={}", sock.display()));
        }
        None => {
            argv.push("-o".to_string());
            argv.push("ControlPath=none".to_string());
        }
    }
    argv.extend([
        "-o".to_string(),
        format!("ConnectTimeout={ct}"),
        "-T".to_string(),
        "--".to_string(),
        alias.to_string(),
        "sh -s".to_string(),
    ]);
    argv
}

/// Builds the stdin payload (`<= 16 KiB`) for remote `sh -s` containing only validated decimal IDs
/// and the constant read-only probe script body.
///
/// Accepts optional `registry_ids: Option<&[usize]>`. Returns `Vec<u8>`. Panics never; ignores
/// out-of-range IDs defensively.
pub fn build_remote_script(registry_ids: Option<&[usize]>) -> Vec<u8> {
    let mut script = String::with_capacity(REMOTE_PROBE_SCRIPT_BODY.len() + 128);
    if let Some(ids) = registry_ids {
        script.push_str("GB_IDS=\"");
        let mut first = true;
        for &id in ids {
            if id < Plan::registry_len() {
                if !first {
                    script.push(' ');
                }
                first = false;
                script.push_str(&id.to_string());
            }
        }
        script.push_str("\"\n");
    } else {
        script.push_str("GB_IDS=\"\"\n");
    }
    script.push_str(REMOTE_PROBE_SCRIPT_BODY);
    debug_assert!(script.len() <= MAX_REMOTE_SCRIPT_BYTES);
    script.into_bytes()
}

/// Polls one remote SSH host synchronously within `deadline`, draining stdout/stderr concurrently,
/// reaping any timed-out process group before returning, and normalizing/rebasing the payload.
///
/// Accepts `fleet`, `host_id`, `alias`, `plan`, `deadline`, `total_timeout`, and `opts`.
/// Returns [`SshPollOutcome`] (never panics; transport/timeout/payload errors become structured
/// [`HostFrame`] errors with distinct codes: `ssh_failed`, `timeout`, `invalid_payload`, `remote_failed`).
pub fn poll_ssh_host(
    fleet: &str,
    host_id: &str,
    alias: &str,
    plan: &Plan,
    deadline: Instant,
    total_timeout: Duration,
    opts: &SshInvokeOptions,
) -> SshPollOutcome {
    let started = Instant::now();
    let now_rfc = format_utc_rfc3339(now_utc_unix_ms());

    if !is_valid_host_identifier(alias) {
        return make_host_error(
            host_id,
            HostStatus::Error,
            &now_rfc,
            0,
            "invalid_usage",
            "Invalid SSH host alias.",
        );
    }

    if opts
        .cancel
        .as_deref()
        .is_some_and(|c| c.load(Ordering::SeqCst))
    {
        return make_host_error(
            host_id,
            HostStatus::Offline,
            &now_rfc,
            0,
            "timeout",
            "SSH host poll cancelled before spawn.",
        );
    }

    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return make_host_error(
            host_id,
            HostStatus::Offline,
            &now_rfc,
            0,
            "timeout",
            "SSH host poll deadline expired before spawn.",
        );
    }

    let cancel_reserve = Duration::from_millis(250).min(total_timeout / 4);
    let soft_deadline = deadline
        .checked_sub(cancel_reserve)
        .unwrap_or(deadline)
        .max(started);
    let connect_timeout_secs = remaining.as_secs().max(1);

    let argv = build_ssh_argv(alias, opts.control_path.as_deref(), connect_timeout_secs);
    let registry_ids = plan.compiled_remote_registry_ids(fleet, host_id);
    let script_bytes = build_remote_script(registry_ids.as_deref());

    let mut cmd = Command::new(&opts.ssh_bin);
    cmd.args(&argv)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: `setpgid(0, 0)` is async-signal-safe and isolates the SSH child in its own
        // process group so timeout teardown kills and reaps any descendant cleanly.
        unsafe {
            cmd.pre_exec(|| {
                let _ = libc::setpgid(0, 0);
                Ok(())
            });
        }
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            return make_host_error(
                host_id,
                HostStatus::Offline,
                &now_rfc,
                elapsed_ms,
                "ssh_failed",
                &format!("Failed to launch stock ssh client: {err}"),
            );
        }
    };

    let stdin_pipe = child.stdin.take();
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    // Feed script on stdin and drain stdout & stderr concurrently so pipes never deadlock.
    let stdin_thread = std::thread::spawn(move || {
        if let Some(mut stdin) = stdin_pipe {
            let _ = stdin.write_all(&script_bytes);
            let _ = stdin.flush();
            drop(stdin);
        }
    });

    let stdout_thread = std::thread::spawn(move || -> (Vec<u8>, bool) {
        match stdout_pipe {
            Some(pipe) => drain_bounded(pipe, MAX_REMOTE_STDOUT_BYTES),
            None => (Vec::new(), false),
        }
    });

    let stderr_thread = std::thread::spawn(move || -> (Vec<u8>, bool) {
        match stderr_pipe {
            Some(pipe) => drain_bounded(pipe, MAX_REMOTE_STDERR_BYTES),
            None => (Vec::new(), false),
        }
    });

    // Wait until child exits, cancellation is signaled, or `soft_deadline` is reached; reap strictly before returning.
    let exit_status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if opts
                    .cancel
                    .as_deref()
                    .is_some_and(|c| c.load(Ordering::SeqCst))
                {
                    let kill_dl = Instant::now() + Duration::from_millis(200);
                    terminate_and_reap_child(&mut child, kill_dl);
                    break None;
                }
                let now = Instant::now();
                if now >= soft_deadline {
                    terminate_and_reap_child(&mut child, deadline);
                    break None;
                }
                let sleep_for = (soft_deadline - now).min(Duration::from_millis(15));
                std::thread::sleep(sleep_for);
            }
            Err(_) => {
                terminate_and_reap_child(&mut child, deadline);
                break None;
            }
        }
    };

    let _ = stdin_thread.join();
    let (stdout_bytes, stdout_overflow) =
        stdout_thread.join().unwrap_or_else(|_| (Vec::new(), true));
    let (_stderr_bytes, stderr_overflow) =
        stderr_thread.join().unwrap_or_else(|_| (Vec::new(), true));

    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let completed_at = format_utc_rfc3339(now_utc_unix_ms());

    let Some(status) = exit_status else {
        return make_host_error(
            host_id,
            HostStatus::Offline,
            &completed_at,
            elapsed_ms,
            "timeout",
            "SSH collection exceeded hard per-host deadline and was terminated.",
        );
    };

    let exit_code = status.code().unwrap_or(-1);
    if exit_code == 255 {
        return make_host_error(
            host_id,
            HostStatus::Offline,
            &completed_at,
            elapsed_ms,
            "ssh_failed",
            "SSH transport connection or authentication failed (exit 255).",
        );
    }

    if stdout_overflow {
        return make_host_error(
            host_id,
            HostStatus::Error,
            &completed_at,
            elapsed_ms,
            "invalid_payload",
            "Remote stdout exceeded 1 MiB cap.",
        );
    }
    if stderr_overflow {
        return make_host_error(
            host_id,
            HostStatus::Error,
            &completed_at,
            elapsed_ms,
            "invalid_payload",
            "Remote stderr exceeded 8 KiB cap.",
        );
    }

    let stdout_str = match String::from_utf8(stdout_bytes) {
        Ok(s) => s,
        Err(_) => {
            return make_host_error(
                host_id,
                HostStatus::Error,
                &completed_at,
                elapsed_ms,
                "invalid_payload",
                "Remote output was not valid UTF-8.",
            );
        }
    };

    if exit_code == 0 && stdout_str.starts_with("GB_POSIX_V1\n") {
        return match parse_posix_v1_stream(fleet, host_id, &stdout_str, elapsed_ms, plan) {
            Ok(outcome) => outcome,
            Err(msg) => make_host_error(
                host_id,
                HostStatus::Error,
                &completed_at,
                elapsed_ms,
                "invalid_payload",
                &msg,
            ),
        };
    }

    if exit_code == 0 || exit_code == 2 {
        return match parse_remote_glassbox_json(
            fleet,
            host_id,
            &stdout_str,
            exit_code,
            elapsed_ms,
            plan,
        ) {
            Ok(outcome) => outcome,
            Err((code, msg)) => make_host_error(
                host_id,
                HostStatus::Error,
                &completed_at,
                elapsed_ms,
                code,
                msg,
            ),
        };
    }

    make_host_error(
        host_id,
        HostStatus::Error,
        &completed_at,
        elapsed_ms,
        "remote_failed",
        &format!("Remote collector exited with status {exit_code}."),
    )
}

/// Drains a reader up to `cap` bytes, signaling overflow if a `(cap + 1)`-th byte is observed.
fn drain_bounded<R: Read>(mut reader: R, cap: usize) -> (Vec<u8>, bool) {
    let mut buf = Vec::with_capacity(cap.min(8192));
    let mut chunk = [0u8; 4096];
    let mut overflow = false;
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if !overflow {
                    if buf.len().saturating_add(n) > cap {
                        overflow = true;
                        buf.clear();
                    } else {
                        buf.extend_from_slice(&chunk[..n]);
                    }
                }
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    (buf, overflow)
}

/// Terminates an owned child process group (`SIGTERM` then `SIGKILL`) and reaps it completely.
pub(crate) fn terminate_and_reap_child(child: &mut Child, deadline: Instant) {
    #[cfg(unix)]
    {
        let pid = child.id() as libc::pid_t;
        if pid > 0 {
            // SAFETY: sends SIGTERM to the child's dedicated process group created by setpgid(0, 0).
            unsafe {
                libc::kill(-pid, libc::SIGTERM);
            }
        }
        let grace_until = Instant::now() + Duration::from_millis(100);
        let wait_until = grace_until.min(deadline);
        while Instant::now() < wait_until {
            if let Ok(Some(_)) = child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        if pid > 0 {
            // SAFETY: escalates to SIGKILL on the owned process group.
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = deadline;
        let _ = child.kill();
    }
    let _ = child.wait();
}

/// Helper building an error [`SshPollOutcome`].
fn make_host_error(
    host_id: &str,
    status: HostStatus,
    at: &str,
    elapsed_ms: u64,
    code: &str,
    message: &str,
) -> SshPollOutcome {
    SshPollOutcome {
        host_frame: HostFrame {
            id: host_id.to_string(),
            collector: CollectorKind::Glassbox,
            status,
            at: at.to_string(),
            boot_id: None,
            elapsed_ms,
            metrics: Vec::new(),
            error: Some(FrameError {
                code: sanitize_message(code),
                message: sanitize_message(message),
                hint: None,
                span: None,
                did_you_mean: None,
            }),
        },
        eval_metrics: Vec::new(),
        facts: None,
        warnings: Vec::new(),
    }
}

/// Parses and validates a single `glassbox.sysinfo/v1` snapshot JSON document returned by remote `glassbox`.
///
/// Rejects leading banners, trailing/multiple JSON documents, recursive `fleet` payloads,
/// non-matching schemas, `> 4096` fields, oversize strings, `L3` addresses, and remote exit `2`
/// without valid degraded output. Rebases HwRAM addresses to `(fleet, host_id)`, stamps
/// `collector: Glassbox`, and reconstructs [`Facts`] for downstream export/fit.
pub fn parse_remote_glassbox_json(
    fleet: &str,
    host_id: &str,
    raw_stdout: &str,
    exit_code: i32,
    elapsed_ms: u64,
    plan: &Plan,
) -> Result<SshPollOutcome, (&'static str, &'static str)> {
    // Reject unsolicited leading banners: first byte MUST be `{`.
    let trimmed_end = raw_stdout.trim_end_matches(['\n', '\r']);
    if !trimmed_end.starts_with('{') {
        return Err((
            "invalid_payload",
            "Remote stdout contained an unsolicited banner or non-JSON prefix.",
        ));
    }

    let mut de = serde_json::Deserializer::from_str(trimmed_end);
    let parsed: Frame = serde::Deserialize::deserialize(&mut de).map_err(|_| {
        (
            "invalid_payload",
            "Remote stdout was not a valid glassbox.sysinfo/v1 JSON object.",
        )
    })?;
    de.end().map_err(|_| {
        (
            "invalid_payload",
            "Remote stdout contained multiple JSON documents or trailing data.",
        )
    })?;

    if parsed.schema != SCHEMA_NAME || parsed.schema_version != SCHEMA_VERSION {
        return Err((
            "invalid_payload",
            "Remote payload schema or schema_version mismatch.",
        ));
    }
    if parsed.kind != FrameKind::Snapshot {
        return Err((
            "invalid_payload",
            "Remote payload kind must be 'snapshot' (recursive fleet payloads rejected).",
        ));
    }
    if parsed.hosts.len() != 1 {
        return Err((
            "invalid_payload",
            "Remote snapshot payload must contain exactly one local host entry.",
        ));
    }

    let remote_host = &parsed.hosts[0];
    if remote_host.metrics.len() > MAX_REMOTE_FIELDS {
        return Err((
            "invalid_payload",
            "Remote snapshot exceeded maximum of 4096 metric fields.",
        ));
    }

    // Remote exit `2` is valid ONLY with a matching degraded snapshot (`ok == true`).
    if exit_code == 2 {
        let is_degraded = parsed.ok
            && (parsed.health == HealthStatus::Degraded
                || remote_host.status == HostStatus::Degraded
                || !parsed.alerts.is_empty());
        if !is_degraded {
            return Err((
                "remote_failed",
                "Remote exit status 2 did not carry a valid degraded snapshot payload.",
            ));
        }
    } else if !parsed.ok {
        return Err((
            "remote_failed",
            "Remote glassbox snapshot reported ok=false.",
        ));
    }

    let host_at_ms = parse_utc_rfc3339_ms(&remote_host.at)
        .or_else(|| parse_utc_rfc3339_ms(&parsed.at))
        .unwrap_or_else(now_utc_unix_ms);
    let host_at = format_utc_rfc3339(host_at_ms);

    let mut all_rebased: Vec<MetricEntry> = Vec::with_capacity(remote_host.metrics.len());
    let mut visible_metrics: Vec<MetricEntry> = Vec::with_capacity(remote_host.metrics.len());

    for m in &remote_host.metrics {
        let Some((rebased_addr, layer, noun, entity, sub_plane)) =
            rebase_hw_address(&m.address, fleet, host_id)
        else {
            return Err((
                "invalid_payload",
                "Remote metric carried an invalid or disallowed HwRAM address.",
            ));
        };
        if m.field.is_empty()
            || m.field.len() > MAX_REMOTE_STRING_BYTES
            || m.unit.len() > MAX_REMOTE_STRING_BYTES
        {
            return Err((
                "invalid_payload",
                "Remote metric field name or unit exceeded length bounds.",
            ));
        }
        // Validate mutual exclusivity of `value` vs `unavailable` and finite floats.
        match (&m.value, &m.unavailable) {
            (Some(val), None) => {
                validate_remote_metric_value(val)?;
            }
            (None, Some(reason)) => {
                if reason.is_empty() || reason.len() > MAX_REMOTE_STRING_BYTES {
                    return Err((
                        "invalid_payload",
                        "Remote metric unavailable reason was empty or oversize.",
                    ));
                }
            }
            _ => {
                return Err((
                    "invalid_payload",
                    "Remote metric must carry exactly one of value or unavailable.",
                ));
            }
        }

        let mut clean_entry = m.clone();
        clean_entry.address = rebased_addr;
        clean_entry.source.provider = sanitize_message(&clean_entry.source.provider);
        clean_entry.source.class = sanitize_message(&clean_entry.source.class);
        clean_entry.source.scope = clean_entry
            .source
            .scope
            .as_deref()
            .map(sanitize_message)
            .filter(|s| !s.is_empty());

        if plan.matches_metric(fleet, layer, noun, host_id, entity, sub_plane) {
            visible_metrics.push(clean_entry.clone());
        }
        all_rebased.push(clean_entry);
    }

    visible_metrics.sort_by(|a, b| {
        a.address
            .cmp(&b.address)
            .then_with(|| a.field.cmp(&b.field))
    });
    all_rebased.sort_by(|a, b| {
        a.address
            .cmp(&b.address)
            .then_with(|| a.field.cmp(&b.field))
    });

    let status = if exit_code == 2
        || parsed.health == HealthStatus::Degraded
        || remote_host.status == HostStatus::Degraded
    {
        HostStatus::Degraded
    } else {
        HostStatus::Ok
    };

    let boot_id = remote_host
        .boot_id
        .as_deref()
        .map(sanitize_message)
        .filter(|s| !s.is_empty());

    let reconstructed_facts = reconstruct_facts_from_metrics(
        host_id,
        host_at_ms,
        elapsed_ms,
        boot_id.as_deref(),
        &all_rebased,
    );

    Ok(SshPollOutcome {
        host_frame: HostFrame {
            id: host_id.to_string(),
            collector: CollectorKind::Glassbox,
            status,
            at: host_at,
            boot_id,
            elapsed_ms,
            metrics: visible_metrics,
            error: None,
        },
        eval_metrics: all_rebased,
        facts: Some(reconstructed_facts),
        warnings: Vec::new(),
    })
}

/// Validates a decoded remote [`MetricValue`] for finite floats and `<= 256` byte strings.
fn validate_remote_metric_value(val: &MetricValue) -> Result<(), (&'static str, &'static str)> {
    match val {
        MetricValue::Float(f) => {
            if !f.is_finite() {
                return Err((
                    "invalid_payload",
                    "Remote metric contained a non-finite float value.",
                ));
            }
        }
        MetricValue::Text(s) => {
            if s.len() > MAX_REMOTE_STRING_BYTES {
                return Err((
                    "invalid_payload",
                    "Remote string metric exceeded 256-byte limit.",
                ));
            }
        }
        MetricValue::Bool(_) | MetricValue::Uint(_) | MetricValue::Int(_) => {}
    }
    Ok(())
}

/// Parses and validates a tagged read-only POSIX fallback v1 stream (`GB_POSIX_V1` .. `GB_POSIX_END`).
///
/// Validates line count, duplicate scalar keys, numeric bounds, and required envelope markers,
/// builds typed [`Facts`] with explicit gaps and `collector: Posix`, and projects through `plan`.
pub fn parse_posix_v1_stream(
    fleet: &str,
    host_id: &str,
    raw_stdout: &str,
    elapsed_ms: u64,
    plan: &Plan,
) -> Result<SshPollOutcome, String> {
    let lines: Vec<&str> = raw_stdout.lines().collect();
    if lines.len() < 2 || lines.first() != Some(&POSIX_MAGIC_START) {
        return Err("POSIX fallback stream missing opening GB_POSIX_V1 header.".to_string());
    }
    if lines.last() != Some(&POSIX_MAGIC_END) {
        return Err("POSIX fallback stream missing closing GB_POSIX_END trailer.".to_string());
    }
    if lines.len() > MAX_POSIX_LINES {
        return Err("POSIX fallback stream exceeded maximum line count.".to_string());
    }

    let now_ms = now_utc_unix_ms();
    let prov = Provenance::observed("ssh:posix", now_ms)
        .with_elapsed_ms(elapsed_ms)
        .with_partial(true);

    let mut seen_scalars = HashSet::new();
    let mut os_name = "unknown".to_string();
    let mut arch_name = "unknown".to_string();
    let mut hostname: Option<String> = None;
    let mut kernel: Option<String> = None;
    let mut boot_id: Option<String> = None;
    let mut uptime_secs: Option<f64> = None;
    let mut load_1m: Option<f64> = None;
    let mut cpu_ticks: Option<(u64, u64)> = None;
    let mut logical_threads: Option<u32> = None;
    let mut physical_cores: Option<u32> = None;
    let mut cpu_model: Option<String> = None;
    let mut mem_total_bytes: Option<u64> = None;
    let mut mem_avail_bytes: Option<u64> = None;
    let mut mem_free_bytes: Option<u64> = None;
    let mut swap_total_bytes: Option<u64> = None;
    let mut swap_free_bytes: Option<u64> = None;
    let mut cgroup_limit_bytes: Option<u64> = None;
    let mut cgroup_usage_bytes: Option<u64> = None;
    let mut vm_page_size: Option<u64> = None;
    let mut vm_free_pages: Option<u64> = None;
    let mut vm_inactive_pages: Option<u64> = None;
    let mut vm_speculative_pages: Option<u64> = None;
    let mut vm_active_pages: Option<u64> = None;
    let mut vm_wired_pages: Option<u64> = None;
    let mut disks: Vec<DiskMountFact> = Vec::new();
    let mut interfaces: Vec<NetInterfaceFact> = Vec::new();
    let mut temps: Vec<TempSensorFact> = Vec::new();

    for &line in &lines[1..lines.len() - 1] {
        let Some(rest) = line.strip_prefix("K ") else {
            return Err(
                "POSIX fallback stream contained malformed line without 'K ' tag.".to_string(),
            );
        };
        let Some((key, val)) = rest.split_once(' ') else {
            continue;
        };
        let val = val.trim();
        if val.is_empty() || val.len() > MAX_REMOTE_STRING_BYTES {
            return Err("POSIX fallback field exceeded 256-byte limit or was empty.".to_string());
        }

        // Enforce uniqueness on scalar keys.
        let is_multi = matches!(key, "net.dev" | "temp.mc");
        if !is_multi && !seen_scalars.insert(key) {
            return Err(format!(
                "Duplicate scalar key '{key}' in POSIX fallback stream."
            ));
        }

        match key {
            "host.os" => {
                os_name = match val {
                    "Linux" => "linux".to_string(),
                    "Darwin" => "macos".to_string(),
                    other => sanitize_message(other).to_ascii_lowercase(),
                };
            }
            "host.arch" => {
                arch_name = match val {
                    "arm64" => "aarch64".to_string(),
                    "amd64" => "x86_64".to_string(),
                    other => sanitize_message(other),
                };
            }
            "host.hostname" => hostname = Some(sanitize_message(val)),
            "host.kernel" => kernel = Some(sanitize_message(val)),
            "host.boot_id" => boot_id = Some(sanitize_message(val)),
            "host.uptime_secs" => {
                let v: f64 = val
                    .parse()
                    .map_err(|_| "Invalid host.uptime_secs in POSIX fallback.".to_string())?;
                if !v.is_finite() || !(0.0..=1e10).contains(&v) {
                    return Err("Out-of-range host.uptime_secs in POSIX fallback.".to_string());
                }
                uptime_secs = Some(v);
            }
            "cpu.load_avg_1m" => {
                let v: f64 = val
                    .parse()
                    .map_err(|_| "Invalid cpu.load_avg_1m in POSIX fallback.".to_string())?;
                if !v.is_finite() || !(0.0..=1_000_000.0).contains(&v) {
                    return Err("Out-of-range cpu.load_avg_1m in POSIX fallback.".to_string());
                }
                load_1m = Some(v);
            }
            "cpu.ticks" => {
                let nums: Result<Vec<u64>, _> =
                    val.split_whitespace().map(str::parse::<u64>).collect();
                let nums = nums.map_err(|_| "Invalid cpu.ticks in POSIX fallback.".to_string())?;
                if nums.len() < 4 {
                    return Err("Incomplete cpu.ticks in POSIX fallback.".to_string());
                }
                let total: u64 = nums
                    .iter()
                    .try_fold(0u64, |a, &b| a.checked_add(b))
                    .ok_or_else(|| "Overflow in cpu.ticks.".to_string())?;
                let idle = nums[3].saturating_add(nums.get(4).copied().unwrap_or(0));
                let busy = total.saturating_sub(idle);
                cpu_ticks = Some((total, busy));
            }
            "cpu.logical_threads" => {
                let n: u32 = val
                    .parse()
                    .map_err(|_| "Invalid cpu.logical_threads.".to_string())?;
                if n == 0 || n > 65_536 {
                    return Err("Out-of-range cpu.logical_threads.".to_string());
                }
                logical_threads = Some(n);
            }
            "cpu.physical_cores" => {
                let n: u32 = val
                    .parse()
                    .map_err(|_| "Invalid cpu.physical_cores.".to_string())?;
                if n == 0 || n > 65_536 {
                    return Err("Out-of-range cpu.physical_cores.".to_string());
                }
                physical_cores = Some(n);
            }
            "cpu.model" => cpu_model = Some(sanitize_message(val)),
            "mem.total_kib" => {
                let kib: u64 = val
                    .parse()
                    .map_err(|_| "Invalid mem.total_kib.".to_string())?;
                mem_total_bytes = Some(
                    kib.checked_mul(1024)
                        .ok_or_else(|| "Overflow in mem.total_kib.".to_string())?,
                );
            }
            "mem.avail_kib" => {
                let kib: u64 = val
                    .parse()
                    .map_err(|_| "Invalid mem.avail_kib.".to_string())?;
                mem_avail_bytes = Some(
                    kib.checked_mul(1024)
                        .ok_or_else(|| "Overflow in mem.avail_kib.".to_string())?,
                );
            }
            "mem.free_kib" => {
                let kib: u64 = val
                    .parse()
                    .map_err(|_| "Invalid mem.free_kib.".to_string())?;
                mem_free_bytes = Some(
                    kib.checked_mul(1024)
                        .ok_or_else(|| "Overflow in mem.free_kib.".to_string())?,
                );
            }
            "mem.total_bytes" => {
                let b: u64 = val
                    .parse()
                    .map_err(|_| "Invalid mem.total_bytes.".to_string())?;
                mem_total_bytes = Some(b);
            }
            "mem.swap_total_kib" => {
                let kib: u64 = val
                    .parse()
                    .map_err(|_| "Invalid mem.swap_total_kib.".to_string())?;
                swap_total_bytes = Some(
                    kib.checked_mul(1024)
                        .ok_or_else(|| "Overflow in mem.swap_total_kib.".to_string())?,
                );
            }
            "mem.swap_free_kib" => {
                let kib: u64 = val
                    .parse()
                    .map_err(|_| "Invalid mem.swap_free_kib.".to_string())?;
                swap_free_bytes = Some(
                    kib.checked_mul(1024)
                        .ok_or_else(|| "Overflow in mem.swap_free_kib.".to_string())?,
                );
            }
            "mem.cgroup_limit_bytes" => {
                let b: u64 = val
                    .parse()
                    .map_err(|_| "Invalid mem.cgroup_limit_bytes.".to_string())?;
                if b > 0 {
                    cgroup_limit_bytes = Some(b);
                }
            }
            "mem.cgroup_usage_bytes" => {
                let b: u64 = val
                    .parse()
                    .map_err(|_| "Invalid mem.cgroup_usage_bytes.".to_string())?;
                cgroup_usage_bytes = Some(b);
            }
            "vm.page_size" => {
                let p: u64 = val
                    .parse()
                    .map_err(|_| "Invalid vm.page_size.".to_string())?;
                if p == 0 || p > 1024 * 1024 {
                    return Err("Out-of-range vm.page_size.".to_string());
                }
                vm_page_size = Some(p);
            }
            "vm.free" => {
                vm_free_pages = Some(val.parse().map_err(|_| "Invalid vm.free.".to_string())?)
            }
            "vm.inactive" => {
                vm_inactive_pages = Some(
                    val.parse()
                        .map_err(|_| "Invalid vm.inactive.".to_string())?,
                );
            }
            "vm.speculative" => {
                vm_speculative_pages = Some(
                    val.parse()
                        .map_err(|_| "Invalid vm.speculative.".to_string())?,
                );
            }
            "vm.active" => {
                vm_active_pages = Some(val.parse().map_err(|_| "Invalid vm.active.".to_string())?);
            }
            "vm.wired" => {
                vm_wired_pages = Some(val.parse().map_err(|_| "Invalid vm.wired.".to_string())?);
            }
            "disk.root" => {
                let parts: Vec<&str> = val.split_whitespace().collect();
                if parts.len() != 4 {
                    return Err("Malformed disk.root row in POSIX fallback.".to_string());
                }
                let dev = sanitize_message(parts[0]);
                let total_kib: u64 = parts[1]
                    .parse()
                    .map_err(|_| "Invalid disk total.".to_string())?;
                let used_kib: u64 = parts[2]
                    .parse()
                    .map_err(|_| "Invalid disk used.".to_string())?;
                let avail_kib: u64 = parts[3]
                    .parse()
                    .map_err(|_| "Invalid disk avail.".to_string())?;
                disks.push(DiskMountFact {
                    entity_id: "disk:0".to_string(),
                    mount_point: "/".to_string(),
                    device: dev,
                    fs_type: "local".to_string(),
                    total_bytes: Reading::available(total_kib.saturating_mul(1024), prov.clone()),
                    available_bytes: Reading::available(
                        avail_kib.saturating_mul(1024),
                        prov.clone(),
                    ),
                    used_bytes: Reading::available(used_kib.saturating_mul(1024), prov.clone()),
                    read_bytes_total: Reading::unavailable(Reason::NotPresent, prov.clone()),
                    write_bytes_total: Reading::unavailable(Reason::NotPresent, prov.clone()),
                    read_bytes_per_sec: Reading::unavailable(
                        Reason::InsufficientSamples,
                        prov.clone(),
                    ),
                    write_bytes_per_sec: Reading::unavailable(
                        Reason::InsufficientSamples,
                        prov.clone(),
                    ),
                });
            }
            "net.dev" => {
                if interfaces.len() >= 32 {
                    continue;
                }
                let parts: Vec<&str> = val.split_whitespace().collect();
                if parts.len() != 3 {
                    return Err("Malformed net.dev row in POSIX fallback.".to_string());
                }
                let name = sanitize_message(parts[0]);
                let rx: u64 = parts[1]
                    .parse()
                    .map_err(|_| "Invalid net rx bytes.".to_string())?;
                let tx: u64 = parts[2]
                    .parse()
                    .map_err(|_| "Invalid net tx bytes.".to_string())?;
                let kind = if name == "lo" || name == "lo0" {
                    NetKind::Loopback
                } else {
                    NetKind::Other
                };
                interfaces.push(NetInterfaceFact {
                    entity_id: format!("net:{name}"),
                    name,
                    kind,
                    operstate: Reading::unavailable(Reason::NotPresent, prov.clone()),
                    carrier: Reading::unavailable(Reason::NotPresent, prov.clone()),
                    ipv4: Vec::new(),
                    ipv6: Vec::new(),
                    gateway_v4: Reading::unavailable(Reason::NotPresent, prov.clone()),
                    gateway_v6: Reading::unavailable(Reason::NotPresent, prov.clone()),
                    link_speed_mbps: Reading::unavailable(Reason::NotPresent, prov.clone()),
                    duplex: Reading::unavailable(Reason::NotPresent, prov.clone()),
                    wifi_security: Reading::unavailable(Reason::NotPresent, prov.clone()),
                    network_trust: Reading::unavailable(Reason::NotPresent, prov.clone()),
                    rx_bytes_total: Reading::available(rx, prov.clone()),
                    tx_bytes_total: Reading::available(tx, prov.clone()),
                    rx_bytes_per_sec: Reading::unavailable(
                        Reason::InsufficientSamples,
                        prov.clone(),
                    ),
                    tx_bytes_per_sec: Reading::unavailable(
                        Reason::InsufficientSamples,
                        prov.clone(),
                    ),
                });
            }
            "temp.mc" => {
                if temps.len() >= 16 {
                    continue;
                }
                let parts: Vec<&str> = val.split_whitespace().collect();
                if parts.len() != 2 {
                    return Err("Malformed temp.mc row in POSIX fallback.".to_string());
                }
                let zone = sanitize_message(parts[0]);
                let mc: i64 = parts[1]
                    .parse()
                    .map_err(|_| "Invalid temp millidegrees.".to_string())?;
                let temp_c = (mc as f64) / 1000.0;
                if !(-100.0..=200.0).contains(&temp_c) {
                    return Err("Out-of-range temperature in POSIX fallback.".to_string());
                }
                temps.push(TempSensorFact {
                    entity_id: format!("temp:{zone}"),
                    label: zone,
                    chip: "thermal_zone".to_string(),
                    temp_c: Reading::available(temp_c, prov.clone()),
                });
            }
            _ => {
                return Err(format!("Unknown key '{key}' in POSIX fallback stream."));
            }
        }
    }

    // Derive macOS available memory from vm_stat when Linux MemAvailable is absent.
    if mem_avail_bytes.is_none()
        && let Some(ps) = vm_page_size
        && (vm_free_pages.is_some() || vm_inactive_pages.is_some())
    {
        let avail_pages = vm_free_pages
            .unwrap_or(0)
            .saturating_add(vm_inactive_pages.unwrap_or(0))
            .saturating_add(vm_speculative_pages.unwrap_or(0));
        mem_avail_bytes = Some(avail_pages.saturating_mul(ps));
    }

    let mut facts = Facts::empty(now_ms, &os_name, &arch_name, Reason::NotPresent, &prov);
    facts.monotonic_elapsed_ms = elapsed_ms;
    if let Some(h) = hostname {
        facts.host.hostname = Reading::available(h, prov.clone());
    }
    if let Some(k) = kernel {
        facts.host.kernel_release = Reading::available(k, prov.clone());
    }
    if let Some(b) = boot_id {
        facts.host.boot_id = Reading::available(b, prov.clone());
    }
    if let Some(up) = uptime_secs {
        facts.host.uptime_secs = Reading::available(up, prov.clone());
    }
    if let Some(m) = cpu_model {
        if os_name == "macos" && m.to_ascii_lowercase().contains("apple") {
            facts.host.apple_chip_brand = Reading::available(m.clone(), prov.clone());
        }
        facts.cpu.model = Reading::available(m, prov.clone());
    }
    if let Some(t) = logical_threads {
        facts.cpu.logical_threads = Reading::available(t, prov.clone());
    }
    if let Some(p) = physical_cores {
        facts.cpu.physical_cores = Reading::available(p, prov.clone());
    }
    if let Some(l1) = load_1m {
        facts.cpu.load_avg_1m = Reading::available(l1, prov.clone());
    }
    if let Some((tot, busy)) = cpu_ticks {
        facts.cpu.total_ticks = Reading::available(tot, prov.clone());
        facts.cpu.busy_ticks = Reading::available(busy, prov.clone());
    }

    if let Some(os_tot) = mem_total_bytes {
        facts.memory.os_visible_total_bytes = Reading::available(os_tot, prov.clone());
        let effective = match cgroup_limit_bytes {
            Some(cap) => {
                facts.memory.cgroup_limit_bytes = Reading::available(cap, prov.clone());
                os_tot.min(cap)
            }
            None => os_tot,
        };
        facts.memory.effective_total_bytes = Reading::available(effective, prov.clone());

        let mut avail = mem_avail_bytes.or(mem_free_bytes);
        if let Some(cap) = cgroup_limit_bytes {
            if let Some(usage) = cgroup_usage_bytes {
                facts.memory.cgroup_usage_bytes = Reading::available(usage, prov.clone());
                let rem = cap.saturating_sub(usage);
                avail = Some(avail.map_or(rem, |a| a.min(rem)));
            } else {
                // Unknown constrained cgroup usage invalidates live availability.
                avail = None;
            }
        }
        if let Some(a) = avail {
            let bounded = a.min(effective);
            facts.memory.available_bytes = Reading::available(bounded, prov.clone());
            facts.memory.used_bytes =
                Reading::available(effective.saturating_sub(bounded), prov.clone());
        } else if let (Some(ps), Some(act), Some(wired)) =
            (vm_page_size, vm_active_pages, vm_wired_pages)
        {
            let used = act.saturating_add(wired).saturating_mul(ps).min(effective);
            facts.memory.used_bytes = Reading::available(used, prov.clone());
        }

        let is_apple_uma = os_name == "macos"
            && (arch_name == "aarch64"
                || facts
                    .host
                    .apple_chip_brand
                    .value()
                    .is_some_and(|b| b.to_ascii_lowercase().contains("apple")));
        let pool_kind = if is_apple_uma {
            PoolKindFact::Unified
        } else {
            PoolKindFact::HostRam
        };
        let pool_id = if is_apple_uma {
            PoolId("unified".to_string())
        } else {
            PoolId("host_ram".to_string())
        };
        facts.pools.push(MemoryPoolFact {
            pool_id,
            kind: pool_kind,
            installed_bytes: Reading::unavailable(Reason::NotPresent, prov.clone()),
            os_visible_total_bytes: facts.memory.os_visible_total_bytes.clone(),
            effective_limit_bytes: facts.memory.effective_total_bytes.clone(),
            available_bytes: facts.memory.available_bytes.clone(),
            used_bytes: facts.memory.used_bytes.clone(),
            metal_recommended_max_bytes: Reading::unavailable(Reason::NotPresent, prov.clone()),
            gtt_total_bytes: Reading::unavailable(Reason::NotPresent, prov.clone()),
            carveout_bytes: Reading::unavailable(Reason::NotPresent, prov.clone()),
            modeled_working_set_bytes: Reading::unavailable(Reason::NotPresent, prov.clone()),
        });
    }

    if let Some(st) = swap_total_bytes {
        facts.memory.swap_total_bytes = Reading::available(st, prov.clone());
        if let Some(sf) = swap_free_bytes {
            facts.memory.swap_free_bytes = Reading::available(sf, prov.clone());
            facts.memory.swap_used_bytes = Reading::available(st.saturating_sub(sf), prov.clone());
        }
    }

    facts.disks = disks;
    facts.interfaces = interfaces;
    facts.temps = temps;

    let (host_frame, warnings) =
        Frame::host_from_facts(fleet, host_id, CollectorKind::Posix, &facts, plan);
    let eval_metrics = if plan.is_filtered() {
        let eval_plan = plan.for_rule_evaluation();
        let (eval_host, _) =
            Frame::host_from_facts(fleet, host_id, CollectorKind::Posix, &facts, &eval_plan);
        eval_host.metrics
    } else {
        host_frame.metrics.clone()
    };
    Ok(SshPollOutcome {
        host_frame,
        eval_metrics,
        facts: Some(facts),
        warnings,
    })
}

/// Reconstructs typed [`Facts`] from a validated remote `glassbox` host's metrics so
/// `--export-profile` and `--fleet --fit` share the exact same profile and placement logic.
pub fn reconstruct_facts_from_metrics(
    host_id: &str,
    at_unix_ms: u64,
    elapsed_ms: u64,
    boot_id: Option<&str>,
    metrics: &[MetricEntry],
) -> Facts {
    let default_prov = Provenance::observed("ssh:glassbox", at_unix_ms).with_elapsed_ms(elapsed_ms);

    let find_metric = |layer: &str, noun: &str, entity: &str, sub_plane: &str, field: &str| {
        metrics.iter().find(|m| {
            let mut p = m.address.split(':');
            matches!(
                (p.next(), p.next(), p.next(), p.next(), p.next(), p.next(), p.next()),
                (Some("hw"), Some(_), Some(l), Some(n), Some(_), Some(e), Some(sp))
                if l == layer && n == noun && e == entity && sp == sub_plane
            ) && m.field == field
        })
    };

    let os = find_metric("L1", "host", "agg", "meta", "os")
        .and_then(|m| match &m.value {
            Some(MetricValue::Text(s)) => Some(s.clone()),
            _ => None,
        })
        .unwrap_or_else(|| "linux".to_string());
    let arch = find_metric("L1", "host", "agg", "meta", "arch")
        .and_then(|m| match &m.value {
            Some(MetricValue::Text(s)) => Some(s.clone()),
            _ => None,
        })
        .unwrap_or_else(|| "x86_64".to_string());

    let mut facts = Facts::empty(at_unix_ms, &os, &arch, Reason::NotPresent, &default_prov);
    facts.monotonic_elapsed_ms = elapsed_ms;
    facts.host.hostname = Reading::available(host_id.to_string(), default_prov.clone());
    if let Some(b) = boot_id {
        facts.host.boot_id = Reading::available(b.to_string(), default_prov.clone());
    }

    let mut pools_map: BTreeMap<String, MemoryPoolFact> = BTreeMap::new();
    let mut gpus_map: BTreeMap<String, GpuDeviceFact> = BTreeMap::new();
    let mut disks_map: BTreeMap<String, DiskMountFact> = BTreeMap::new();
    let mut rdma_map: BTreeMap<String, RdmaPortFact> = BTreeMap::new();

    for m in metrics {
        let parts: Vec<&str> = m.address.split(':').collect();
        if parts.len() != 7 || parts[0] != "hw" {
            continue;
        }
        let (_layer, noun, entity, _sp) = (parts[2], parts[3], parts[5], parts[6]);
        let prov = provenance_from_metric(m, at_unix_ms);

        match (noun, entity, m.field.as_str()) {
            ("host", "agg", "hostname") => {
                if let Some(s) = as_text(&m.value) {
                    facts.host.hostname = Reading::available(s, prov);
                }
            }
            ("host", "agg", "dmi_product_name") => {
                if let Some(s) = as_text(&m.value) {
                    facts.host.dmi_product_name = Reading::available(s, prov);
                }
            }
            ("host", "agg", "apple_chip_brand") => {
                if let Some(s) = as_text(&m.value) {
                    facts.host.apple_chip_brand = Reading::available(s, prov);
                }
            }
            ("cpu", "agg", "model") => {
                if let Some(s) = as_text(&m.value) {
                    facts.cpu.model = Reading::available(s, prov);
                }
            }
            ("mem", "agg", "installed_bytes") => {
                facts.memory.installed_bytes = reading_u64_from_metric(m, prov);
            }
            ("mem", "agg", "os_visible_total_bytes") => {
                facts.memory.os_visible_total_bytes = reading_u64_from_metric(m, prov);
            }
            ("mem", "agg", "cgroup_limit_bytes") => {
                facts.memory.cgroup_limit_bytes = reading_u64_from_metric(m, prov);
            }
            ("mem", "agg", "cgroup_usage_bytes") => {
                facts.memory.cgroup_usage_bytes = reading_u64_from_metric(m, prov);
            }
            ("mem", "agg", "effective_total_bytes") => {
                facts.memory.effective_total_bytes = reading_u64_from_metric(m, prov);
            }
            ("mem", "agg", "available_bytes") => {
                facts.memory.available_bytes = reading_u64_from_metric(m, prov);
            }
            ("mem", "agg", "used_bytes") => {
                facts.memory.used_bytes = reading_u64_from_metric(m, prov);
            }
            ("mem", "agg", "amd_apu_carveout_bytes") => {
                facts.memory.amd_apu_carveout_bytes = reading_u64_from_metric(m, prov);
            }
            ("mem", "agg", "amd_apu_recovered_ram_bytes") => {
                facts.memory.amd_apu_recovered_ram_bytes = reading_u64_from_metric(m, prov);
            }
            ("mem", ent, field) if ent != "agg" => {
                let pool = pools_map
                    .entry(ent.to_string())
                    .or_insert_with(|| MemoryPoolFact {
                        pool_id: PoolId(ent.replace('.', ":")),
                        kind: PoolKindFact::HostRam,
                        installed_bytes: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                        os_visible_total_bytes: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                        effective_limit_bytes: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                        available_bytes: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                        used_bytes: Reading::unavailable(Reason::NotPresent, default_prov.clone()),
                        metal_recommended_max_bytes: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                        gtt_total_bytes: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                        carveout_bytes: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                        modeled_working_set_bytes: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                    });
                match field {
                    "pool_kind" => {
                        if let Some(s) = as_text(&m.value) {
                            pool.kind = match s.as_str() {
                                "unified" => PoolKindFact::Unified,
                                "discrete_vram" => PoolKindFact::DiscreteVram,
                                "apu_carveout" => PoolKindFact::ApuCarveout,
                                _ => PoolKindFact::HostRam,
                            };
                        }
                    }
                    "installed_bytes" => pool.installed_bytes = reading_u64_from_metric(m, prov),
                    "os_visible_total_bytes" => {
                        pool.os_visible_total_bytes = reading_u64_from_metric(m, prov)
                    }
                    "effective_limit_bytes" => {
                        pool.effective_limit_bytes = reading_u64_from_metric(m, prov)
                    }
                    "available_bytes" => pool.available_bytes = reading_u64_from_metric(m, prov),
                    "used_bytes" => pool.used_bytes = reading_u64_from_metric(m, prov),
                    "metal_recommended_max_bytes" => {
                        pool.metal_recommended_max_bytes = reading_u64_from_metric(m, prov)
                    }
                    "gtt_total_bytes" => pool.gtt_total_bytes = reading_u64_from_metric(m, prov),
                    "carveout_bytes" => pool.carveout_bytes = reading_u64_from_metric(m, prov),
                    "modeled_working_set_bytes" => {
                        pool.modeled_working_set_bytes = reading_u64_from_metric(m, prov)
                    }
                    _ => {}
                }
            }
            ("gpu", ent, field) if ent != "agg" => {
                let gpu = gpus_map
                    .entry(ent.to_string())
                    .or_insert_with(|| GpuDeviceFact {
                        entity_id: ent.replace('.', ":"),
                        dedup_key: ent.to_string(),
                        pci_slot: None,
                        vendor_id: None,
                        device_id: None,
                        vendor_name: "Unknown".to_string(),
                        name: Reading::unavailable(Reason::NotPresent, default_prov.clone()),
                        class: GpuClass::Unknown,
                        pool_id: PoolId(ent.replace('.', ":")),
                        driver: Reading::unavailable(Reason::NotPresent, default_prov.clone()),
                        runtime_status: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                        sleeping: false,
                        pci_sleeping: false,
                        vram_total_bytes: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                        vram_used_bytes: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                        vram_free_bytes: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                        gtt_total_bytes: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                        metal_recommended_max_bytes: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                        compute_capability: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                        utilization_pct: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                        clock_mhz: Reading::unavailable(Reason::NotPresent, default_prov.clone()),
                        mem_clock_mhz: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                        temp_c: Reading::unavailable(Reason::NotPresent, default_prov.clone()),
                        fan_rpm: Reading::unavailable(Reason::NotPresent, default_prov.clone()),
                        power_w: Reading::unavailable(Reason::NotPresent, default_prov.clone()),
                        pcie_link: Reading::unavailable(Reason::NotPresent, default_prov.clone()),
                        is_mobile: false,
                    });
                match field {
                    "vendor" => {
                        if let Some(s) = as_text(&m.value) {
                            gpu.vendor_name = s;
                        }
                    }
                    "name" => {
                        if let Some(s) = as_text(&m.value) {
                            gpu.name = Reading::available(s, prov);
                        }
                    }
                    "class" => {
                        if let Some(s) = as_text(&m.value) {
                            gpu.class = match s.as_str() {
                                "unified" => GpuClass::Unified,
                                "discrete" => GpuClass::Discrete,
                                "integrated_apu" => GpuClass::IntegratedApu,
                                "integrated" => GpuClass::Integrated,
                                _ => GpuClass::Unknown,
                            };
                        }
                    }
                    "pool_id" => {
                        if let Some(s) = as_text(&m.value) {
                            gpu.pool_id = PoolId(s);
                        }
                    }
                    "compute_capability" => {
                        if let Some(s) = as_text(&m.value) {
                            gpu.compute_capability = Reading::available(s, prov);
                        }
                    }
                    "vram_total_bytes" => gpu.vram_total_bytes = reading_u64_from_metric(m, prov),
                    "vram_used_bytes" => gpu.vram_used_bytes = reading_u64_from_metric(m, prov),
                    "vram_free_bytes" => gpu.vram_free_bytes = reading_u64_from_metric(m, prov),
                    "gtt_total_bytes" => gpu.gtt_total_bytes = reading_u64_from_metric(m, prov),
                    "metal_recommended_max_bytes" => {
                        gpu.metal_recommended_max_bytes = reading_u64_from_metric(m, prov)
                    }
                    "is_mobile" => {
                        if let Some(MetricValue::Bool(b)) = &m.value {
                            gpu.is_mobile = *b;
                        }
                    }
                    "sleeping" => {
                        if let Some(MetricValue::Bool(b)) = &m.value {
                            gpu.sleeping = *b;
                        }
                    }
                    "pcie_bandwidth_gb_s" => {
                        if let Some(bw) = as_f64(&m.value)
                            && bw.is_finite()
                            && bw > 0.0
                        {
                            gpu.pcie_link = Reading::available(
                                PcieLinkFact {
                                    current_gen: None,
                                    max_gen: None,
                                    current_width: None,
                                    max_width: None,
                                    current_speed_gt_s: None,
                                    max_speed_gt_s: None,
                                    narrowed: false,
                                    bandwidth_gb_s: Some(bw),
                                    estimated: m.source.estimated,
                                    is_complete: true,
                                },
                                prov,
                            );
                        }
                    }
                    _ => {}
                }
            }
            ("disk", ent, field) if ent != "agg" => {
                let disk = disks_map
                    .entry(ent.to_string())
                    .or_insert_with(|| DiskMountFact {
                        entity_id: ent.replace('.', ":"),
                        mount_point: "/".to_string(),
                        device: String::new(),
                        fs_type: "local".to_string(),
                        total_bytes: Reading::unavailable(Reason::NotPresent, default_prov.clone()),
                        available_bytes: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                        used_bytes: Reading::unavailable(Reason::NotPresent, default_prov.clone()),
                        read_bytes_total: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                        write_bytes_total: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                        read_bytes_per_sec: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                        write_bytes_per_sec: Reading::unavailable(
                            Reason::NotPresent,
                            default_prov.clone(),
                        ),
                    });
                match field {
                    "mount_point" => {
                        if let Some(s) = as_text(&m.value) {
                            disk.mount_point = s;
                        }
                    }
                    "device" => {
                        if let Some(s) = as_text(&m.value) {
                            disk.device = s;
                        }
                    }
                    "fs_type" => {
                        if let Some(s) = as_text(&m.value) {
                            disk.fs_type = s;
                        }
                    }
                    "total_bytes" => disk.total_bytes = reading_u64_from_metric(m, prov),
                    "available_bytes" => disk.available_bytes = reading_u64_from_metric(m, prov),
                    "used_bytes" => disk.used_bytes = reading_u64_from_metric(m, prov),
                    _ => {}
                }
            }
            ("net", ent, field) if ent.starts_with("rdma.") => {
                let rdma = rdma_map
                    .entry(ent.to_string())
                    .or_insert_with(|| RdmaPortFact {
                        entity_id: ent.replace('.', ":"),
                        device: ent.to_string(),
                        port: 1,
                        state: "DOWN".to_string(),
                        active: false,
                        link_layer: "Ethernet".to_string(),
                        rate_gbps: Reading::unavailable(Reason::NotPresent, default_prov.clone()),
                    });
                match field {
                    "active" => {
                        if let Some(MetricValue::Bool(b)) = &m.value {
                            rdma.active = *b;
                        }
                    }
                    "state" => {
                        if let Some(s) = as_text(&m.value) {
                            rdma.state = s;
                        }
                    }
                    "link_layer" => {
                        if let Some(s) = as_text(&m.value) {
                            rdma.link_layer = s;
                        }
                    }
                    "rate_gbps" => {
                        if let Some(v) = as_f64(&m.value) {
                            rdma.rate_gbps = Reading::available(v, prov);
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    facts.pools = pools_map.into_values().collect();
    facts.gpus = gpus_map.into_values().collect();
    facts.disks = disks_map.into_values().collect();
    facts.rdma_ports = rdma_map.into_values().collect();
    facts
}

/// Converts a metric's `source` back into a [`Provenance`].
fn provenance_from_metric(m: &MetricEntry, fallback_ms: u64) -> Provenance {
    let at_ms = parse_utc_rfc3339_ms(&m.source.at).unwrap_or(fallback_ms);
    let mut p = match m.source.class.as_str() {
        "derived" => Provenance::derived(&m.source.provider, at_ms),
        "modeled" => Provenance::modeled(&m.source.provider, at_ms),
        _ => Provenance::observed(&m.source.provider, at_ms),
    };
    p.scope = m.source.scope.clone();
    p.elapsed_ms = m.source.elapsed_ms;
    p.sample_count = m.source.sample_count;
    p.estimated = m.source.estimated;
    p.partial = m.source.partial;
    p
}

/// Parses a `Reading<u64>` from a wire [`MetricEntry`].
fn reading_u64_from_metric(m: &MetricEntry, prov: Provenance) -> Reading<u64> {
    match &m.value {
        Some(MetricValue::Uint(v)) => Reading::available(*v, prov),
        Some(MetricValue::Int(v)) if *v >= 0 => Reading::available(*v as u64, prov),
        _ => Reading::unavailable(
            m.unavailable
                .as_deref()
                .map(parse_reason_str)
                .unwrap_or(Reason::NotPresent),
            prov,
        ),
    }
}

/// Maps a wire reason string back to [`Reason`].
fn parse_reason_str(s: &str) -> Reason {
    match s {
        "permission_denied" => Reason::PermissionDenied,
        "unsupported_os" => Reason::UnsupportedOs,
        "tool_missing" => Reason::ToolMissing,
        "sensor_timeout" => Reason::SensorTimeout,
        "gpu_sleeping" => Reason::GpuSleeping,
        "instant_budget_skipped" => Reason::InstantBudgetSkipped,
        "excluded_by_select" => Reason::ExcludedBySelect,
        "insufficient_samples" => Reason::InsufficientSamples,
        "counter_reset" => Reason::CounterReset,
        "invalid_data" => Reason::InvalidData,
        _ => Reason::NotPresent,
    }
}

fn as_text(v: &Option<MetricValue>) -> Option<String> {
    match v {
        Some(MetricValue::Text(s)) => Some(s.clone()),
        _ => None,
    }
}

fn as_f64(v: &Option<MetricValue>) -> Option<f64> {
    match v {
        Some(MetricValue::Float(f)) => Some(*f),
        Some(MetricValue::Uint(u)) => Some(*u as f64),
        Some(MetricValue::Int(i)) => Some(*i as f64),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sysinfo::args::{Args, ValidatedArgs};
    use crate::sysinfo::plan::compile;

    fn unfiltered_plan() -> Plan {
        let vargs: ValidatedArgs = Args::default().validate().expect("valid");
        compile(&vargs, &[]).expect("plan")
    }

    #[test]
    fn parse_ssh_config_imports_literals_only_and_skips_wildcards_match_include() {
        let cfg = r#"
# Comment line
Include ~/.ssh/config.d/*
Host *
    IdentityFile ~/.ssh/id_ed25519_secret
    ServerAliveInterval 60

Host alpha beta.local !excluded wild*card ?single user@bad -flag
    User frank
    IdentityFile ~/.ssh/private_key_must_never_be_read

Match host gamma exec "echo no"
    User nope
Host delta alpha
    ProxyJump bastion
"#;
        let (aliases, truncated) = parse_ssh_config_aliases(cfg);
        assert!(!truncated);
        assert_eq!(aliases, vec!["alpha", "beta.local", "delta"]);
    }

    #[test]
    fn ssh_argv_enforces_adr004_non_interactive_security_flags() {
        let argv = build_ssh_argv("gpu-node-1", None, 4);
        assert!(argv.contains(&"BatchMode=yes".to_string()));
        assert!(argv.contains(&"StrictHostKeyChecking=yes".to_string()));
        assert!(argv.contains(&"UpdateHostKeys=no".to_string()));
        assert!(argv.contains(&"ClearAllForwardings=yes".to_string()));
        assert!(argv.contains(&"ForwardAgent=no".to_string()));
        assert!(argv.contains(&"ForwardX11=no".to_string()));
        assert!(argv.contains(&"ControlMaster=no".to_string()));
        assert!(argv.contains(&"ControlPath=none".to_string()));
        assert!(argv.contains(&"ConnectTimeout=4".to_string()));
        assert_eq!(argv[argv.len() - 3..], ["--", "gpu-node-1", "sh -s"]);
    }

    #[test]
    fn remote_script_fits_within_16kib_and_uses_decimal_ids_only() {
        let script = build_remote_script(Some(&[6, 17, 19]));
        assert!(script.len() <= MAX_REMOTE_SCRIPT_BYTES);
        let text = String::from_utf8(script).expect("utf8");
        assert!(text.starts_with("GB_IDS=\"6 17 19\"\n"));
    }

    #[test]
    fn posix_fallback_parses_linux_and_darwin_streams_and_rejects_banners() {
        let plan = unfiltered_plan();
        let linux_stream = "\
GB_POSIX_V1
K host.os Linux
K host.arch x86_64
K host.hostname box1
K host.kernel 6.8.0
K host.boot_id boot-111
K host.uptime_secs 1234.5
K cpu.logical_threads 16
K cpu.load_avg_1m 0.42
K mem.total_kib 33554432
K mem.avail_kib 16777216
K disk.root /dev/nvme0n1p2 500000000 100000000 400000000
K temp.mc thermal_zone0 48500
GB_POSIX_END
";
        let out = parse_posix_v1_stream("lab", "box1", linux_stream, 22, &plan).expect("linux ok");
        assert_eq!(out.host_frame.collector, CollectorKind::Posix);
        assert_eq!(out.host_frame.id, "box1");
        assert!(
            out.host_frame
                .metrics
                .iter()
                .all(|m| m.address.starts_with("hw:lab:"))
        );
        let facts = out.facts.expect("facts");
        assert_eq!(
            facts.memory.effective_total_bytes.value().copied(),
            Some(33_554_432 * 1024)
        );
        assert_eq!(
            facts.memory.available_bytes.value().copied(),
            Some(16_777_216 * 1024)
        );

        let darwin_stream = "\
GB_POSIX_V1
K host.os Darwin
K host.arch arm64
K host.hostname mac1
K cpu.logical_threads 14
K cpu.physical_cores 14
K cpu.model Apple M4 Pro
K mem.total_bytes 51539607552
K vm.page_size 16384
K vm.free 1000000
K vm.inactive 500000
K disk.root /dev/disk3s1 1000000000 300000000 700000000
GB_POSIX_END
";
        let mac = parse_posix_v1_stream("lab", "mac1", darwin_stream, 30, &plan).expect("mac ok");
        assert_eq!(mac.host_frame.collector, CollectorKind::Posix);
        let mac_facts = mac.facts.expect("mac facts");
        assert_eq!(mac_facts.host.os, "macos");
        assert_eq!(mac_facts.pools[0].kind, PoolKindFact::Unified);

        // Banner before header rejected.
        let banner = format!("Welcome to host!\n{linux_stream}");
        assert!(parse_posix_v1_stream("lab", "box1", &banner, 10, &plan).is_err());
    }
}
