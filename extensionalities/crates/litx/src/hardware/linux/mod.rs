//! Module: glassbox-cli Linux passive hardware acquisition and pure parsers.
//! File: hardware/linux/mod.rs.
//! Responsibility: Parse Linux procfs, sysfs, cgroups, SMBIOS type 17, mountinfo, and diskstats with strict bounds and collect live Linux Facts without waking sleeping GPUs or stating remote mounts.

#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

pub mod gpu;
pub mod net;
pub mod sensors;

use crate::hardware::facts::{MemoryFacts, ProcessSampleFact, Provenance, Reading, Reason};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Component, Path};

/// Maximum bytes read from any single Linux procfs/sysfs/DMI text or binary source (`64 KiB`).
pub const MAX_TEXT_READ_BYTES: usize = 64 * 1024;
/// Maximum device or mount entries processed per hardware family.
pub const MAX_DEVICES_PER_FAMILY: usize = 256;
/// Hard cap on walked `/proc/<pid>` entries per host for opt-in `--top` (`SI-V-06`).
pub const MAX_PROCESS_WALK: usize = 4096;
/// Maximum directory depth permitted when traversing a Linux cgroup relative path.
pub(crate) const MAX_CGROUP_PATH_DEPTH: usize = 64;
/// Maximum cgroup mount entries collected from `/proc/self/mountinfo`.
const MAX_CGROUP_MOUNTS: usize = 256;
/// One mebibyte in bytes (`1,048,576`).
const MIB: u64 = 1024 * 1024;
/// Standard Linux block-device sector size in bytes (`512`).
const SECTOR_BYTES: u64 = 512;

/// Reads up to `max_bytes` raw bytes from `path` without allocating unbounded memory.
///
/// Accepts `path: &Path` and `max_bytes: usize`. Returns `Ok(Vec<u8>)` or `Err(std::io::Error)`
/// on open/read failure.
pub fn read_bounded_bytes(path: &Path, max_bytes: usize) -> std::io::Result<Vec<u8>> {
    let file = std::fs::File::open(path)?;
    let mut limited = file.take(u64::try_from(max_bytes).unwrap_or(u64::MAX));
    let mut buf = Vec::new();
    limited.read_to_end(&mut buf)?;
    Ok(buf)
}

/// Reads up to `max_bytes` UTF-8 text from `path`.
///
/// Accepts `path: &Path` and `max_bytes: usize`. Returns `Ok(String)` on success or
/// `Err(std::io::Error)` when the file cannot be opened, read, or decoded as UTF-8.
pub fn read_bounded_text(path: &Path, max_bytes: usize) -> std::io::Result<String> {
    let buf = read_bounded_bytes(path, max_bytes)?;
    String::from_utf8(buf).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

/// Parses the first ASCII whitespace-separated `u64` token from `text`.
///
/// Accepts `text: &str`. Returns `Some(u64)` when the leading token parses cleanly, else `None`.
/// Performs no I/O and cannot fail.
fn parse_leading_u64(text: &str) -> Option<u64> {
    text.split_whitespace().next()?.parse::<u64>().ok()
}

/// Parses Linux `/proc/meminfo` text to extract `(MemTotal, MemAvailable)` in bytes.
///
/// Accepts raw `/proc/meminfo` contents. Converts KiB values into bytes with saturating arithmetic.
/// Returns `(total_bytes, available_bytes)` where missing fields yield `0` / `None`.
/// Performs no I/O and cannot fail.
pub fn parse_proc_meminfo(content: &str) -> (u64, Option<u64>) {
    let parsed = parse_meminfo_full(content);
    (parsed.mem_total.unwrap_or(0), parsed.mem_available)
}

/// Full parsed subset of Linux `/proc/meminfo` counters in bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MeminfoParsed {
    /// `MemTotal` in bytes.
    pub mem_total: Option<u64>,
    /// `MemAvailable` in bytes.
    pub mem_available: Option<u64>,
    /// `MemFree` in bytes.
    #[allow(dead_code)]
    pub mem_free: Option<u64>,
    /// `Buffers` in bytes.
    #[allow(dead_code)]
    pub buffers: Option<u64>,
    /// `Cached` in bytes.
    #[allow(dead_code)]
    pub cached: Option<u64>,
    /// `SwapTotal` in bytes.
    pub swap_total: Option<u64>,
    /// `SwapFree` in bytes.
    pub swap_free: Option<u64>,
}

/// Parses Linux `/proc/meminfo` counters into structured byte quantities.
///
/// Accepts raw `/proc/meminfo` text. Preserves genuine zero values (such as `SwapTotal: 0 kB`)
/// as `Some(0)` rather than `None`. Returns [`MeminfoParsed`]. Performs no I/O and cannot fail.
pub fn parse_meminfo_full(content: &str) -> MeminfoParsed {
    let mut out = MeminfoParsed::default();
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            out.mem_total = parse_leading_u64(rest).map(|k| k.saturating_mul(1024));
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            out.mem_available = parse_leading_u64(rest).map(|k| k.saturating_mul(1024));
        } else if let Some(rest) = line.strip_prefix("MemFree:") {
            out.mem_free = parse_leading_u64(rest).map(|k| k.saturating_mul(1024));
        } else if let Some(rest) = line.strip_prefix("Buffers:") {
            out.buffers = parse_leading_u64(rest).map(|k| k.saturating_mul(1024));
        } else if let Some(rest) = line.strip_prefix("Cached:") {
            out.cached = parse_leading_u64(rest).map(|k| k.saturating_mul(1024));
        } else if let Some(rest) = line.strip_prefix("SwapTotal:") {
            out.swap_total = parse_leading_u64(rest).map(|k| k.saturating_mul(1024));
        } else if let Some(rest) = line.strip_prefix("SwapFree:") {
            out.swap_free = parse_leading_u64(rest).map(|k| k.saturating_mul(1024));
        }
    }
    out
}

/// Parses a Linux cgroup v1 or v2 memory limit file (`memory.max` or `memory.limit_in_bytes`).
///
/// Accepts raw file text. Ignores `"max"` and sentinel values (`>= 1 << 60`) indicating unlimited
/// memory. Returns `Some(limit_bytes)` when a positive finite cap is present, otherwise `None`.
/// Performs no I/O and cannot fail.
pub fn parse_cgroup_limit(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("max") {
        return None;
    }
    let val = trimmed.parse::<u64>().ok()?;
    if val == 0 || val >= (1_u64 << 60) {
        return None;
    }
    Some(val)
}

/// Parses a Linux cgroup v1 or v2 memory usage file (`memory.current` or `memory.usage_in_bytes`).
///
/// Accepts raw file text. Preserves genuine `0` bytes as `Some(0)`. Returns `Some(usage_bytes)`
/// or `None` when malformed. Performs no I/O and cannot fail.
pub fn parse_cgroup_usage(raw: &str) -> Option<u64> {
    raw.trim().parse::<u64>().ok()
}

/// Parses `nvidia-smi --query-gpu=name,pci.bus_id,memory.total --format=csv,noheader,nounits` output.
///
/// Accepts raw CSV stdout text. Converts `memory.total` from MiB to bytes via checked arithmetic
/// and ignores malformed or empty rows (including `[N/A]` UMA rows). Returns
/// `Vec<(name, pci_bus_id, vram_bytes)>`. Performs no I/O and cannot fail.
pub fn parse_nvidia_smi_csv(output: &str) -> Vec<(String, String, u64)> {
    let mut rows = Vec::new();
    for line in output.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.splitn(3, ',');
        let Some(name) = parts.next().map(str::trim) else {
            continue;
        };
        let Some(pci_bus_id) = parts.next().map(str::trim) else {
            continue;
        };
        let Some(mem_mib_str) = parts.next().map(str::trim) else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        if let Ok(mem_mib) = mem_mib_str.parse::<u64>()
            && let Some(bytes) = mem_mib.checked_mul(MIB)
            && bytes > 0
        {
            rows.push((name.to_string(), pci_bus_id.to_string(), bytes));
        }
    }
    rows
}

/// Linux cgroup mount filesystem kind discovered from `/proc/self/mountinfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CgroupMountKind {
    /// Unified cgroup v2 (`cgroup2`) hierarchy reading `memory.max` and `memory.current`.
    V2,
    /// Legacy cgroup v1 (`cgroup`) hierarchy with the `memory` controller reading
    /// `memory.limit_in_bytes` and `memory.usage_in_bytes`.
    V1Memory,
}

/// Parsed Linux cgroup mount entry extracted from `/proc/self/mountinfo`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CgroupMount {
    /// Cgroup filesystem version and controller kind.
    pub kind: CgroupMountKind,
    /// Root path within the cgroup hierarchy mounted at `mount_point` (field 4, unescaped).
    pub mount_root: String,
    /// Filesystem path where the cgroup hierarchy root is mounted (field 5, unescaped).
    pub mount_point: String,
}

/// Validates and splits a Linux cgroup relative path extracted from `/proc/self/cgroup`.
///
/// Accepts `raw_path` (must start with `'/'`, contain no NUL bytes, backslashes, empty interior
/// segments, `.` or `..` components, and at most [`MAX_CGROUP_PATH_DEPTH`] components).
/// Returns `Some(components)` (empty for `"/"`) when safe, or `None` when malformed or unsafe.
/// Performs no I/O and cannot panic.
pub(crate) fn parse_cgroup_rel_components(raw_path: &str) -> Option<Vec<&str>> {
    if !raw_path.starts_with('/') || raw_path.contains('\0') {
        return None;
    }
    let trimmed = raw_path.trim_end_matches('/');
    if trimmed.is_empty() {
        return Some(Vec::new());
    }
    let mut parts = Vec::new();
    for segment in trimmed[1..].split('/') {
        if segment.is_empty() || segment == "." || segment == ".." || segment.contains('\\') {
            return None;
        }
        if parts.len() >= MAX_CGROUP_PATH_DEPTH {
            return None;
        }
        parts.push(segment);
    }
    Some(parts)
}

/// Unescapes Linux `/proc/self/mountinfo` 3-digit octal escape sequences into a UTF-8 string.
///
/// Accepts `raw`. Decodes valid `\ooo` octal byte sequences (`0o001..=0o377`). Returns `Some(String)`
/// on valid UTF-8 free of NUL bytes, or `None` otherwise. Performs no I/O and cannot panic.
pub(crate) fn unescape_mountinfo_field(raw: &str) -> Option<String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'\\'
            && i + 3 < bytes.len()
            && (b'0'..=b'7').contains(&bytes[i + 1])
            && (b'0'..=b'7').contains(&bytes[i + 2])
            && (b'0'..=b'7').contains(&bytes[i + 3])
        {
            let val = u16::from(bytes[i + 1] - b'0') * 64
                + u16::from(bytes[i + 2] - b'0') * 8
                + u16::from(bytes[i + 3] - b'0');
            if let Ok(byte) = u8::try_from(val) {
                if byte == 0 {
                    return None;
                }
                out.push(byte);
                i += 4;
                continue;
            }
        }
        if bytes[i] == 0 {
            return None;
        }
        out.push(bytes[i]);
        i += 1;
    }

    String::from_utf8(out).ok()
}

/// Parses Linux cgroup v2 (`cgroup2`) and cgroup v1 `memory` controller mounts from `/proc/self/mountinfo`.
///
/// Accepts raw `/proc/self/mountinfo` text. Extracts unescaped `mount_root` and `mount_point`,
/// rejects malformed or parent-traversing paths, and caps entries at [`MAX_CGROUP_MOUNTS`].
/// Returns `Vec<CgroupMount>`. Performs no I/O and cannot panic.
pub fn parse_cgroup_mounts_from_mountinfo(mountinfo: &str) -> Vec<CgroupMount> {
    let mut mounts = Vec::new();
    for line in mountinfo.lines() {
        if mounts.len() >= MAX_CGROUP_MOUNTS {
            break;
        }
        let Some((left, right)) = line.split_once(" - ") else {
            continue;
        };

        let mut left_fields = left.split_ascii_whitespace();
        let Some(raw_mount_root) = left_fields.nth(3) else {
            continue;
        };
        let Some(raw_mount_point) = left_fields.next() else {
            continue;
        };

        let mut right_fields = right.split_ascii_whitespace();
        let Some(fs_type) = right_fields.next() else {
            continue;
        };
        let _mount_source = right_fields.next();
        let super_options = right_fields.next();

        let kind = if fs_type == "cgroup2" {
            CgroupMountKind::V2
        } else if fs_type == "cgroup"
            && super_options.is_some_and(|opts| opts.split(',').any(|opt| opt == "memory"))
        {
            CgroupMountKind::V1Memory
        } else {
            continue;
        };

        let Some(mount_root) = unescape_mountinfo_field(raw_mount_root) else {
            continue;
        };
        if parse_cgroup_rel_components(&mount_root).is_none() {
            continue;
        }

        let Some(mount_point) = unescape_mountinfo_field(raw_mount_point) else {
            continue;
        };
        let mount_path = Path::new(&mount_point);
        if mount_point.is_empty()
            || (!mount_point.starts_with('/') && !mount_path.is_absolute())
            || mount_path
                .components()
                .any(|c| matches!(c, Component::ParentDir))
        {
            continue;
        }

        mounts.push(CgroupMount {
            kind,
            mount_root,
            mount_point,
        });
    }

    mounts
}

/// Resolved Linux cgroup memory constraint state including tightest limit and matching remainder.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CgroupMemoryState {
    /// Tightest finite positive cgroup v1/v2 ancestor limit in bytes.
    pub limit_bytes: Option<u64>,
    /// Current usage matching the tightest constrained ancestor, when readable.
    pub usage_bytes: Option<u64>,
    /// Minimum `(limit - matching_usage)` across all finite constrained ancestors (saturated at `0`).
    pub min_remaining_bytes: Option<u64>,
    /// True when at least one finite ancestor limit exists whose matching usage could not be read.
    pub usage_missing_for_finite_limit: bool,
    /// True when unreadable usage failed specifically due to `PermissionDenied`.
    pub usage_permission_denied: bool,
}

/// Walks a Linux cgroup directory chain from leaf to `base_dir`, folding limits and matching usage.
///
/// Accepts `base_dir`, validated `components`, `limit_file`, `usage_file`, and mutable `state`.
/// For every ancestor directory with a finite positive limit, updates `state.limit_bytes`, reads
/// the matching `usage_file` in the same ancestor, and updates `state.min_remaining_bytes` or flags
/// `state.usage_missing_for_finite_limit`. Never propagates I/O errors.
fn accumulate_cgroup_chain_state(
    base_dir: &Path,
    components: &[&str],
    limit_file: &str,
    usage_file: &str,
    state: &mut CgroupMemoryState,
) {
    for depth in (0..=components.len()).rev() {
        let mut dir = base_dir.to_path_buf();
        for &part in &components[..depth] {
            dir.push(part);
        }
        let Ok(raw_limit) = read_bounded_text(&dir.join(limit_file), 128) else {
            continue;
        };
        let Some(limit) = parse_cgroup_limit(&raw_limit) else {
            continue;
        };

        let is_tighter_limit = state.limit_bytes.is_none_or(|cur| limit < cur);
        if is_tighter_limit {
            state.limit_bytes = Some(limit);
        }

        match read_bounded_text(&dir.join(usage_file), 128) {
            Ok(raw_usage) => {
                if let Some(usage) = parse_cgroup_usage(&raw_usage) {
                    if is_tighter_limit || state.usage_bytes.is_none() {
                        state.usage_bytes = Some(usage);
                    }
                    let rem = limit.saturating_sub(usage);
                    state.min_remaining_bytes =
                        Some(state.min_remaining_bytes.map_or(rem, |cur| cur.min(rem)));
                } else {
                    state.usage_missing_for_finite_limit = true;
                }
            }
            Err(err) => {
                state.usage_missing_for_finite_limit = true;
                if err.kind() == std::io::ErrorKind::PermissionDenied {
                    state.usage_permission_denied = true;
                }
            }
        }
    }
}

/// Extracts validated cgroup v2 and cgroup v1 `memory` controller relative paths from `/proc/self/cgroup`.
///
/// Accepts optional `proc_self_cgroup` text. Returns `(v2_components, v1_memory_components)`.
/// Performs no I/O and cannot panic.
fn extract_proc_cgroup_paths(proc_self_cgroup: Option<&str>) -> (Vec<&str>, Vec<&str>) {
    let mut v2_components: Option<Vec<&str>> = None;
    let mut v1_mem_components: Option<Vec<&str>> = None;

    if let Some(text) = proc_self_cgroup {
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut fields = trimmed.splitn(3, ':');
            let Some(hierarchy_id) = fields.next() else {
                continue;
            };
            let Some(controllers) = fields.next() else {
                continue;
            };
            let Some(raw_path) = fields.next() else {
                continue;
            };

            if hierarchy_id == "0" && controllers.is_empty() {
                if v2_components.is_none()
                    && let Some(parts) = parse_cgroup_rel_components(raw_path)
                {
                    v2_components = Some(parts);
                }
            } else if controllers.split(',').any(|c| c == "memory")
                && v1_mem_components.is_none()
                && let Some(parts) = parse_cgroup_rel_components(raw_path)
            {
                v1_mem_components = Some(parts);
            }
        }
    }

    (
        v2_components.unwrap_or_default(),
        v1_mem_components.unwrap_or_default(),
    )
}

/// Resolves tightest active Linux cgroup v1/v2 memory cap AND matching remaining headroom.
///
/// Accepts `fallback_cgroup_root`, optional `proc_self_cgroup`, and optional `proc_self_mountinfo`.
/// Walks matching mounts (or fallback roots when mountinfo yields no cgroup mounts) from leaf to
/// root, tracking the tightest finite limit, matching usage, and minimum `limit - usage` remainder.
/// Sets `usage_missing_for_finite_limit = true` whenever a finite cap lacks readable matching usage
/// so callers invalidate available headroom instead of overstating free RAM. Returns [`CgroupMemoryState`].
pub fn resolve_linux_cgroup_memory_state(
    fallback_cgroup_root: &Path,
    proc_self_cgroup: Option<&str>,
    proc_self_mountinfo: Option<&str>,
) -> CgroupMemoryState {
    let (v2_parts, v1_parts) = extract_proc_cgroup_paths(proc_self_cgroup);
    let mut state = CgroupMemoryState::default();

    if let Some(mountinfo) = proc_self_mountinfo {
        let mounts = parse_cgroup_mounts_from_mountinfo(mountinfo);
        if !mounts.is_empty() {
            for mount in &mounts {
                let Some(root_parts) = parse_cgroup_rel_components(&mount.mount_root) else {
                    continue;
                };
                let (proc_parts, limit_file, usage_file) = match mount.kind {
                    CgroupMountKind::V2 => (v2_parts.as_slice(), "memory.max", "memory.current"),
                    CgroupMountKind::V1Memory => (
                        v1_parts.as_slice(),
                        "memory.limit_in_bytes",
                        "memory.usage_in_bytes",
                    ),
                };
                let Some(rel_parts) = proc_parts.strip_prefix(root_parts.as_slice()) else {
                    continue;
                };
                accumulate_cgroup_chain_state(
                    Path::new(&mount.mount_point),
                    rel_parts,
                    limit_file,
                    usage_file,
                    &mut state,
                );
            }
            return state;
        }
    }

    accumulate_cgroup_chain_state(
        fallback_cgroup_root,
        &v2_parts,
        "memory.max",
        "memory.current",
        &mut state,
    );
    accumulate_cgroup_chain_state(
        &fallback_cgroup_root.join("memory"),
        &v1_parts,
        "memory.limit_in_bytes",
        "memory.usage_in_bytes",
        &mut state,
    );
    state
}

/// Resolves the tightest active Linux cgroup v2 or v1 memory limit using `/proc/self/mountinfo`
/// mount discovery with fallback to `fallback_cgroup_root`.
///
/// Accepts `fallback_cgroup_root`, optional `proc_self_cgroup`, and optional `proc_self_mountinfo`.
/// Returns `Some(limit_bytes)` for the tightest finite positive cap, or `None` when unlimited.
/// Never propagates I/O errors.
pub fn resolve_linux_cgroup_memory_limit_with_mountinfo(
    fallback_cgroup_root: &Path,
    proc_self_cgroup: Option<&str>,
    proc_self_mountinfo: Option<&str>,
) -> Option<u64> {
    resolve_linux_cgroup_memory_state(fallback_cgroup_root, proc_self_cgroup, proc_self_mountinfo)
        .limit_bytes
}

/// Cumulative CPU tick counters parsed from `/proc/stat`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcStatCpu {
    /// Total non-duplicated CPU ticks (`user + nice + system + idle + iowait + irq + softirq + steal`).
    pub total_ticks: u64,
    /// Busy CPU ticks (`total_ticks - (idle + iowait)`).
    pub busy_ticks: u64,
    /// Per-core `(core_id, total_ticks, busy_ticks)` rows.
    #[allow(dead_code)]
    pub per_core: Vec<(u32, u64, u64)>,
}

/// Parses one `/proc/stat` `cpu` / `cpuN` counter line without double-counting guest ticks.
///
/// Accepts column slice after the CPU label. Sums ONLY the first 8 columns (`user`, `nice`,
/// `system`, `idle`, `iowait`, `irq`, `softirq`, `steal`) because Linux `user`/`nice` already
/// include `guest`/`guest_nice` (columns 9–10), and subtracts `idle + iowait` once.
/// Returns `Some((total_ticks, busy_ticks))` or `None` if fewer than 4 columns parse.
/// Performs no I/O and cannot fail.
fn parse_proc_stat_cpu_line(cols: &[&str]) -> Option<(u64, u64)> {
    if cols.len() < 4 {
        return None;
    }
    let mut vals = [0u64; 8];
    let take_n = cols.len().min(8);
    for (idx, token) in cols.iter().take(take_n).enumerate() {
        vals[idx] = token.parse::<u64>().ok()?;
    }
    let total = vals.iter().copied().fold(0u64, u64::saturating_add);
    let idle_total = vals[3].saturating_add(vals[4]);
    let busy = total.saturating_sub(idle_total);
    Some((total, busy))
}

/// Parsed subset of Linux `/proc/<pid>/stat` fields without reading `cmdline` or `environ`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcPidStat {
    /// Numeric process identifier.
    pub pid: u32,
    /// Short kernel process name (`comm` inside parentheses; never command-line arguments).
    pub comm: String,
    /// Cumulative user + kernel CPU ticks (`utime + stime`).
    pub cpu_ticks: u64,
    /// Process start time in kernel clock ticks since boot (prevents PID reuse aliasing).
    pub start_time: u64,
    /// Resident set size in OS memory pages.
    pub rss_pages: u64,
}

/// Parses one Linux `/proc/<pid>/stat` line safely even when `comm` contains spaces or parentheses.
///
/// Accepts raw `/proc/<pid>/stat` text. Extracts only PID, short `comm`, `utime + stime`,
/// `starttime`, and `rss` pages; never accesses `cmdline` or `environ`. Returns `Some(ProcPidStat)`
/// on valid input or `None` when malformed. Performs no I/O and cannot panic.
pub fn parse_proc_pid_stat(content: &str) -> Option<ProcPidStat> {
    let trimmed = content.trim();
    let open = trimmed.find('(')?;
    let close = trimmed.rfind(')')?;
    if close <= open {
        return None;
    }
    let pid = trimmed[..open].trim().parse::<u32>().ok()?;
    let raw_comm = &trimmed[open + 1..close];
    let comm: String = raw_comm
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(64)
        .collect::<String>()
        .trim()
        .to_string();
    if comm.is_empty() {
        return None;
    }

    let rest = trimmed[close + 1..].trim();
    let fields: Vec<&str> = rest.split_whitespace().collect();
    // Fields after ')': 0=state(3), 11=utime(14), 12=stime(15), 19=starttime(22), 21=rss(24).
    if fields.len() <= 21 {
        return None;
    }
    let utime = fields[11].parse::<u64>().ok()?;
    let stime = fields[12].parse::<u64>().ok()?;
    let start_time = fields[19].parse::<u64>().ok()?;
    let rss_pages = fields[21].parse::<i64>().ok()?.max(0) as u64;

    Some(ProcPidStat {
        pid,
        comm,
        cpu_ticks: utime.saturating_add(stime),
        start_time,
        rss_pages,
    })
}

/// Ranks bounded process observations and retains at most `top_n` entries.
///
/// Accepts `mut entries: Vec<ProcessSampleFact>`, `top_n: usize`, and `rank_by_cpu: bool`.
/// When `rank_by_cpu` is `true` (paired samples), sorts by descending `cpu_pct` first, then
/// descending resident+GPU memory bytes, then ascending PID. On instant snapshots (`rank_by_cpu == false`),
/// sorts strictly by descending resident+GPU memory bytes, then ascending PID.
/// Returns at most `top_n` entries. Performs no I/O.
pub fn rank_top_processes(
    mut entries: Vec<ProcessSampleFact>,
    top_n: usize,
    rank_by_cpu: bool,
) -> Vec<ProcessSampleFact> {
    let mem_score = |p: &ProcessSampleFact| -> u64 {
        let rss = p.rss_bytes.value().copied().unwrap_or(0);
        let gpu = p.gpu_mem_bytes.value().copied().unwrap_or(0);
        rss.saturating_add(gpu)
    };

    entries.sort_by(|a, b| {
        if rank_by_cpu {
            let ca = a.cpu_pct.value().copied().filter(|v| v.is_finite());
            let cb = b.cpu_pct.value().copied().filter(|v| v.is_finite());
            match (cb, ca) {
                (Some(vb), Some(va)) => {
                    let ord = vb.total_cmp(&va);
                    if ord != std::cmp::Ordering::Equal {
                        return ord;
                    }
                }
                (Some(_), None) => return std::cmp::Ordering::Greater,
                (None, Some(_)) => return std::cmp::Ordering::Less,
                (None, None) => {}
            }
        }
        mem_score(b)
            .cmp(&mem_score(a))
            .then_with(|| a.pid.cmp(&b.pid))
    });
    entries.truncate(top_n);
    entries
}

/// Parses aggregate and per-core cumulative CPU ticks from Linux `/proc/stat`.
///
/// Accepts raw `/proc/stat` text. Subtracts `idle + iowait` once and avoids duplicating `guest`
/// and `guest_nice` ticks. Returns `Some(ProcStatCpu)` when the aggregate `cpu` line parses, else
/// `None`. Performs no I/O and cannot fail.
pub fn parse_proc_stat(content: &str) -> Option<ProcStatCpu> {
    let mut agg: Option<(u64, u64)> = None;
    let mut per_core = Vec::new();

    for line in content.lines() {
        let mut parts = line.split_whitespace();
        let Some(label) = parts.next() else {
            continue;
        };
        let cols: Vec<&str> = parts.collect();
        if label == "cpu" {
            agg = parse_proc_stat_cpu_line(&cols);
        } else if let Some(idx_str) = label.strip_prefix("cpu")
            && let Ok(core_id) = idx_str.parse::<u32>()
            && let Some((total, busy)) = parse_proc_stat_cpu_line(&cols)
        {
            per_core.push((core_id, total, busy));
        }
    }

    let (total_ticks, busy_ticks) = agg?;
    Some(ProcStatCpu {
        total_ticks,
        busy_ticks,
        per_core,
    })
}

/// Parses monotonic uptime in seconds from Linux `/proc/uptime`.
///
/// Accepts raw `/proc/uptime` text. Returns `Some(secs)` when the first field is finite and
/// non-negative, else `None`. Performs no I/O and cannot fail.
pub fn parse_proc_uptime(content: &str) -> Option<f64> {
    let val = content.split_whitespace().next()?.parse::<f64>().ok()?;
    if val.is_finite() && val >= 0.0 {
        Some(val)
    } else {
        None
    }
}

/// Parses the 1-minute load average from Linux `/proc/loadavg`.
///
/// Accepts raw `/proc/loadavg` text. Returns `Some(load_1m)` when finite and non-negative, else
/// `None`. Performs no I/O and cannot fail.
pub fn parse_proc_loadavg(content: &str) -> Option<f64> {
    let val = content.split_whitespace().next()?.parse::<f64>().ok()?;
    if val.is_finite() && val >= 0.0 {
        Some(val)
    } else {
        None
    }
}

/// Parses a human-readable OS release name from `/etc/os-release`.
///
/// Accepts raw `/etc/os-release` text. Prefers `PRETTY_NAME`, falling back to `NAME` + `VERSION`.
/// Strips surrounding quotes cleanly. Returns `Some(String)` or `None`. Performs no I/O and cannot fail.
pub fn parse_os_release(content: &str) -> Option<String> {
    let mut pretty = None;
    let mut name = None;
    let mut version = None;

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some((k, v)) = trimmed.split_once('=') else {
            continue;
        };
        let unquoted = v.trim().trim_matches('"').trim_matches('\'').trim();
        if unquoted.is_empty() {
            continue;
        }
        match k.trim() {
            "PRETTY_NAME" => pretty = Some(unquoted.to_string()),
            "NAME" => name = Some(unquoted.to_string()),
            "VERSION" => version = Some(unquoted.to_string()),
            _ => {}
        }
    }

    pretty.or_else(|| match (name, version) {
        (Some(n), Some(v)) => Some(format!("{n} {v}")),
        (Some(n), None) => Some(n),
        _ => None,
    })
}

/// Parsed CPU identity and topology fallback data from `/proc/cpuinfo`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CpuInfoParsed {
    /// Processor model name (`model name`, `Model`, or `Hardware`).
    pub model_name: Option<String>,
    /// Physical core count derived from unique `(physical id, core id)` pairs or `cpu cores`.
    pub physical_cores: Option<u32>,
    /// Logical processor count from `processor` entries.
    pub logical_threads: Option<u32>,
    /// Average `cpu MHz` across entries when cpufreq sysfs is absent.
    pub fallback_mhz: Option<f64>,
}

/// Parses processor model, logical threads, physical cores, and fallback MHz from `/proc/cpuinfo`.
///
/// Accepts raw `/proc/cpuinfo` text. Supports both x86 (`model name`, `physical id`, `core id`,
/// `cpu MHz`) and ARM64 (`Model`, `Hardware`, `processor`) formats. Returns [`CpuInfoParsed`].
/// Performs no I/O and cannot fail.
pub fn parse_proc_cpuinfo(content: &str) -> CpuInfoParsed {
    let mut model_name: Option<String> = None;
    let mut logical_count = 0u32;
    let mut cur_phys: Option<u32> = None;
    let mut cur_core: Option<u32> = None;
    let mut phys_core_pairs: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut reported_cpu_cores: Option<u32> = None;
    let mut mhz_sum = 0.0_f64;
    let mut mhz_count = 0u32;

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if let (Some(p), Some(c)) = (cur_phys, cur_core) {
                phys_core_pairs.insert((p, c));
            }
            cur_phys = None;
            cur_core = None;
            continue;
        }
        let Some((key, val)) = trimmed.split_once(':') else {
            continue;
        };
        let key = key.trim();
        let val = val.trim();
        match key {
            "processor" => {
                logical_count = logical_count.saturating_add(1);
            }
            "model name" | "Model" | "Hardware" if model_name.is_none() && !val.is_empty() => {
                model_name = Some(val.to_string());
            }
            "physical id" => {
                cur_phys = val.parse::<u32>().ok();
            }
            "core id" => {
                cur_core = val.parse::<u32>().ok();
            }
            "cpu cores" if reported_cpu_cores.is_none() => {
                reported_cpu_cores = val.parse::<u32>().ok().filter(|&n| n > 0);
            }
            "cpu MHz" => {
                if let Ok(mhz) = val.parse::<f64>()
                    && mhz.is_finite()
                    && mhz > 0.0
                {
                    mhz_sum += mhz;
                    mhz_count = mhz_count.saturating_add(1);
                }
            }
            _ => {}
        }
    }
    if let (Some(p), Some(c)) = (cur_phys, cur_core) {
        phys_core_pairs.insert((p, c));
    }

    let physical_cores = if !phys_core_pairs.is_empty() {
        u32::try_from(phys_core_pairs.len()).ok()
    } else {
        reported_cpu_cores
    };

    CpuInfoParsed {
        model_name,
        physical_cores,
        logical_threads: (logical_count > 0).then_some(logical_count),
        fallback_mhz: (mhz_count > 0).then(|| mhz_sum / f64::from(mhz_count)),
    }
}

/// Parsed Linux Pressure Stall Information (`avg10`) percentages from `/proc/pressure/*`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PsiAverages {
    /// `some avg10` percentage.
    pub some_avg10: Option<f64>,
    /// `full avg10` percentage.
    pub full_avg10: Option<f64>,
}

/// Parses Linux PSI text (for example `/proc/pressure/memory`) for `some` and `full` `avg10`.
///
/// Accepts raw PSI file text. Preserves genuine `0.0` pressure as `Some(0.0)`.
/// Returns [`PsiAverages`]. Performs no I/O and cannot fail.
pub fn parse_psi_file(content: &str) -> PsiAverages {
    let mut out = PsiAverages::default();
    for line in content.lines() {
        let mut parts = line.split_whitespace();
        let Some(kind) = parts.next() else {
            continue;
        };
        for kv in parts {
            if let Some(raw) = kv.strip_prefix("avg10=")
                && let Ok(val) = raw.parse::<f64>()
                && val.is_finite()
                && val >= 0.0
            {
                match kind {
                    "some" => out.some_avg10 = Some(val),
                    "full" => out.full_avg10 = Some(val),
                    _ => {}
                }
            }
        }
    }
    out
}

/// Parses current ZFS ARC resident size in bytes from `/proc/spl/kstat/zfs/arcstats`.
///
/// Accepts raw `arcstats` text. Extracts the `size` row (kept distinct from available memory).
/// Returns `Some(arc_bytes)` (preserving genuine `0`) or `None` if absent.
/// Performs no I/O and cannot fail.
pub fn parse_zfs_arcstats(content: &str) -> Option<u64> {
    for line in content.lines() {
        let mut parts = line.split_whitespace();
        if parts.next() == Some("size") {
            let _kstat_type = parts.next();
            return parts.next()?.parse::<u64>().ok();
        }
    }
    None
}

/// Verified physical RAM capacity and DIMM transfer speed parsed from SMBIOS Type 17 tables.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SmbiosMemoryInfo {
    /// Sum of installed physical DIMM capacities in bytes across populated Type 17 slots.
    pub installed_bytes: Option<u64>,
    /// Configured memory transfer speed in MT/s across populated slots.
    pub dimm_transfer_mts: Option<u32>,
}

/// Parses SMBIOS Type 17 (Memory Device) records from a raw DMI table buffer.
///
/// Accepts raw SMBIOS table bytes (`dmi_table`, typically bounded to 64 KiB). Sums populated
/// Type 17 memory device capacities (handling standard MiB/KiB and extended 32-bit MiB fields)
/// and extracts configured transfer speed in MT/s. Stops cleanly on Type 127 end-of-table or
/// truncated headers without panicking. Returns [`SmbiosMemoryInfo`]. Performs no I/O and cannot fail.
pub fn parse_smbios_type17(dmi_table: &[u8]) -> SmbiosMemoryInfo {
    let mut total_bytes = 0u64;
    let mut found_dimm = false;
    let mut min_mts: Option<u32> = None;

    let mut off = 0usize;
    let mut iterations = 0usize;
    while off + 4 <= dmi_table.len() && iterations < 4096 {
        iterations += 1;
        let struct_type = dmi_table[off];
        let struct_len = usize::from(dmi_table[off + 1]);
        if struct_len < 4 || off + struct_len > dmi_table.len() {
            break;
        }
        if struct_type == 127 {
            break;
        }

        if struct_type == 17 && struct_len >= 0x10 {
            let size_word = u16::from_le_bytes([dmi_table[off + 0x0C], dmi_table[off + 0x0D]]);
            let slot_bytes = if size_word == 0 || size_word == 0xFFFF {
                0
            } else if size_word == 0x7FFF && struct_len >= 0x20 {
                let ext = u32::from_le_bytes([
                    dmi_table[off + 0x1C],
                    dmi_table[off + 0x1D],
                    dmi_table[off + 0x1E],
                    dmi_table[off + 0x1F],
                ]) & 0x7FFF_FFFF;
                u64::from(ext).saturating_mul(MIB)
            } else if (size_word & 0x8000) != 0 {
                u64::from(size_word & 0x7FFF).saturating_mul(1024)
            } else {
                u64::from(size_word).saturating_mul(MIB)
            };

            if slot_bytes > 0 {
                total_bytes = total_bytes.saturating_add(slot_bytes);
                found_dimm = true;

                // Prefer Configured Memory Speed (offset 0x20, or extended at 0x54), else Speed (0x15).
                let configured_mts = if struct_len >= 0x22 {
                    let raw = u16::from_le_bytes([dmi_table[off + 0x20], dmi_table[off + 0x21]]);
                    if raw == 0xFFFF && struct_len >= 0x58 {
                        let ext = u32::from_le_bytes([
                            dmi_table[off + 0x54],
                            dmi_table[off + 0x55],
                            dmi_table[off + 0x56],
                            dmi_table[off + 0x57],
                        ]);
                        (ext > 0 && ext != u32::MAX).then_some(ext)
                    } else if raw > 0 && raw != 0xFFFF {
                        Some(u32::from(raw))
                    } else {
                        None
                    }
                } else {
                    None
                };

                let fallback_mts = if configured_mts.is_none() && struct_len >= 0x17 {
                    let raw = u16::from_le_bytes([dmi_table[off + 0x15], dmi_table[off + 0x16]]);
                    (raw > 0 && raw != 0xFFFF).then_some(u32::from(raw))
                } else {
                    None
                };

                if let Some(mts) = configured_mts.or(fallback_mts) {
                    min_mts = Some(min_mts.map_or(mts, |cur| cur.min(mts)));
                }
            }
        }

        // Advance past the double-NUL terminated string table following the fixed header.
        let mut next = off + struct_len;
        while next + 1 < dmi_table.len() {
            if dmi_table[next] == 0 && dmi_table[next + 1] == 0 {
                next += 2;
                break;
            }
            next += 1;
        }
        if next <= off + struct_len {
            break;
        }
        off = next;
    }

    SmbiosMemoryInfo {
        installed_bytes: found_dimm.then_some(total_bytes),
        dimm_transfer_mts: min_mts,
    }
}

/// Detects WSL1 vs WSL2 from kernel release text, `WSL_DISTRO_NAME` presence, and `/dev/dxg`.
///
/// Accepts `kernel_release`, `env_wsl_distro`, and `has_dxg`.
/// Confirms WSL2 (`Some(2)`) when the kernel release contains `"wsl2"` or `"microsoft-standard"`
/// or `/dev/dxg` is present alongside Microsoft kernel / WSL environment evidence; returns `Some(1)`
/// for WSL1; returns `None` on native Linux. Performs no I/O and cannot fail.
pub fn detect_wsl_from_inputs(
    kernel_release: &str,
    env_wsl_distro: bool,
    has_dxg: bool,
) -> Option<u8> {
    let lower = kernel_release.to_ascii_lowercase();
    let has_ms_kernel = lower.contains("microsoft") || lower.contains("wsl");
    if !has_ms_kernel && !env_wsl_distro {
        return None;
    }
    if lower.contains("wsl2") || lower.contains("microsoft-standard") || has_dxg {
        Some(2)
    } else {
        Some(1)
    }
}

/// Checks whether a Linux mount filesystem type or source must be excluded before calling `statvfs`.
///
/// Accepts `fs_type` and `mount_source`. Excludes network filesystems, `autofs`, all `fuse*`
/// filesystems, ambiguous overlays, virtual pseudo-filesystems, and remote-backed mount sources
/// (`server:/export` or `//server/share`). Returns `true` when excluded, `false` when local.
/// Performs no I/O and cannot fail.
pub fn is_excluded_mount_fs(fs_type: &str, mount_source: &str) -> bool {
    let fs = fs_type.trim().to_ascii_lowercase();
    if fs.is_empty() || fs == "fuse" || fs.starts_with("fuse.") || fs.starts_with("fuse") {
        return true;
    }

    const EXCLUDED_FS: &[&str] = &[
        // Network / distributed / shared filesystems
        "nfs",
        "nfs4",
        "cifs",
        "smb",
        "smb3",
        "smbfs",
        "sshfs",
        "glusterfs",
        "ceph",
        "lustre",
        "davfs",
        "davfs2",
        "9p",
        "afs",
        "ncpfs",
        "ocfs2",
        "gfs2",
        "vboxsf",
        "virtiofs",
        // Automounters & ambiguous overlays
        "autofs",
        "overlay",
        "overlayfs",
        // Virtual / pseudo filesystems
        "proc",
        "sysfs",
        "tmpfs",
        "devtmpfs",
        "cgroup",
        "cgroup2",
        "squashfs",
        "tracefs",
        "debugfs",
        "securityfs",
        "pstore",
        "efivarfs",
        "hugetlbfs",
        "mqueue",
        "devpts",
        "rpc_pipefs",
        "configfs",
        "bpf",
        "binfmt_misc",
        "nsfs",
        "ramfs",
        "selinuxfs",
        "pipefs",
        "sockfs",
        "anon_inodefs",
        "dmabuf",
        "zsmalloc",
        "binder",
    ];
    if EXCLUDED_FS.contains(&fs.as_str()) {
        return true;
    }

    let src = mount_source.trim();
    if src.is_empty() || src.starts_with("//") || src.contains(':') {
        return true;
    }
    if is_remote_block_source(src) {
        return true;
    }
    // Require local device-like backing (e.g. /dev/... or ZFS local pool without remote host).
    if fs != "zfs" && !src.starts_with('/') {
        return true;
    }

    false
}

/// Checks whether a mount backing device path matches a known remote or network block device prefix.
///
/// Accepts `mount_source`. Rejects `/dev/nbd*`, `/dev/rbd*`, `/dev/drbd*`, `/dev/aoe*`,
/// `/dev/etherd*`, `/dev/iscsi*`, and `/dev/disk/*` symlinks carrying `-iscsi-`, `-fcoe-`,
/// `-nbd-`, or `-rbd-` transport tags BEFORE any mount `open`/`fstatvfs`.
/// Returns `true` when the source is remotely backed. Performs no I/O and cannot fail.
pub fn is_remote_block_source(mount_source: &str) -> bool {
    let lower = mount_source.trim().to_ascii_lowercase();
    const REMOTE_DEV_PREFIXES: &[&str] = &[
        "/dev/nbd",
        "/dev/rbd",
        "/dev/drbd",
        "/dev/aoe",
        "/dev/etherd",
        "/dev/iscsi",
    ];
    if REMOTE_DEV_PREFIXES
        .iter()
        .any(|prefix| lower.starts_with(prefix))
    {
        return true;
    }
    if lower.starts_with("/dev/disk/")
        && (lower.contains("-iscsi-")
            || lower.contains("-fcoe-")
            || lower.contains("-nbd-")
            || lower.contains("-rbd-"))
    {
        return true;
    }
    false
}

/// Reports whether `lower` starts with `prefix` immediately followed by one or more ASCII digits
/// (optionally followed by `:digits`, e.g. `connection2:0`).
fn is_numbered_sysfs_token(lower: &str, prefix: &str, allow_colon_suffix: bool) -> bool {
    let Some(rest) = lower.strip_prefix(prefix) else {
        return false;
    };
    if rest.is_empty() {
        return false;
    }
    if allow_colon_suffix && let Some((a, b)) = rest.split_once(':') {
        return !a.is_empty()
            && !b.is_empty()
            && a.bytes().all(|c| c.is_ascii_digit())
            && b.bytes().all(|c| c.is_ascii_digit());
    }
    rest.bytes().all(|c| c.is_ascii_digit())
}

/// Checks whether a sysfs path component or driver/subsystem token indicates a remote block transport.
fn token_indicates_remote_block_transport(token: &str) -> bool {
    let lower = token.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    const REMOTE_TOKENS: &[&str] = &["iscsi", "nbd", "rbd", "ceph", "drbd", "aoe", "fcoe"];
    if REMOTE_TOKENS.iter().any(|t| {
        lower == *t
            || lower.starts_with(&format!("{t}_"))
            || lower.starts_with(&format!("{t}-"))
            || lower.ends_with(&format!("_{t}"))
            || lower.ends_with(&format!("-{t}"))
            || lower.contains(&format!("_{t}_"))
            || lower.contains(&format!("-{t}-"))
    }) {
        return true;
    }
    // Match Open-iSCSI sysfs session/connection components (`session<digits>`, `connection<digits>[:<digits>]`).
    if is_numbered_sysfs_token(&lower, "session", false)
        || is_numbered_sysfs_token(&lower, "connection", true)
    {
        return true;
    }
    // Match numbered virtual/network block device names such as `nbd0`, `rbd1p1`, `drbd0`.
    for prefix in ["nbd", "rbd", "drbd", "aoe", "iscsi", "fcoe"] {
        if let Some(rest) = lower.strip_prefix(prefix)
            && rest.as_bytes().first().is_some_and(u8::is_ascii_digit)
        {
            return true;
        }
    }
    false
}

/// Inspects a single sysfs block node directory (and up to `depth` slave layers) for remote block transports.
fn sysfs_block_node_is_remote(sys_root: &Path, node_dir: &Path, depth: u8) -> bool {
    // 1. Inspect canonical path components and ancestor directories (catches Open-iSCSI
    //    `/devices/platform/host4/session2/target4:0:0/.../block/sda/sda1`, `/class/iscsi_host/hostN`,
    //    `/devices/virtual/block/nbd0`, `.../iscsi_session/...`, `.../bus/rbd/...`).
    let resolved = std::fs::canonicalize(node_dir).unwrap_or_else(|_| node_dir.to_path_buf());
    for comp in resolved.iter().filter_map(|c| c.to_str()) {
        if token_indicates_remote_block_transport(comp) {
            return true;
        }
        let lower = comp.to_ascii_lowercase();
        if is_numbered_sysfs_token(&lower, "host", false) {
            let iscsi_host_class = sys_root.join("class").join("iscsi_host").join(comp);
            if std::fs::symlink_metadata(&iscsi_host_class).is_ok() {
                return true;
            }
        }
    }

    // Walk ancestor directories up to `sys_root` checking for `iscsi_session` or `iscsi_host` markers.
    let canonical_root = std::fs::canonicalize(sys_root).unwrap_or_else(|_| sys_root.to_path_buf());
    let mut cursor = resolved.parent();
    while let Some(anc) = cursor {
        for marker in ["iscsi_session", "iscsi_host", "iscsi_connection"] {
            if std::fs::symlink_metadata(anc.join(marker)).is_ok() {
                return true;
            }
        }
        if anc == canonical_root || anc == sys_root {
            break;
        }
        cursor = anc.parent();
    }

    // 2. Inspect `device/driver`, `device/subsystem`, `subsystem`, and `uevent` on this node and its partition parent.
    let mut inspect_dirs = vec![resolved.clone()];
    if resolved.join("partition").exists()
        && let Some(parent) = resolved.parent()
    {
        inspect_dirs.push(parent.to_path_buf());
    }

    for dir in &inspect_dirs {
        for link_rel in ["device/driver", "device/subsystem", "subsystem", "device"] {
            if let Ok(target) = std::fs::read_link(dir.join(link_rel)) {
                for comp in target.iter().filter_map(|c| c.to_str()) {
                    if token_indicates_remote_block_transport(comp) {
                        return true;
                    }
                }
            }
        }
        for uevent_rel in ["uevent", "device/uevent"] {
            if let Ok(text) = read_bounded_text(&dir.join(uevent_rel), 4096) {
                for line in text.lines() {
                    if let Some((k, v)) = line.split_once('=')
                        && matches!(
                            k.trim(),
                            "DRIVER" | "SUBSYSTEM" | "DEVNAME" | "MODALIAS" | "TRANSPORT"
                        )
                        && v.split(['/', ':', ',', ' ', '-'])
                            .any(token_indicates_remote_block_transport)
                    {
                        return true;
                    }
                }
            }
        }
    }

    // 3. Recurse into bounded `slaves/` (for dm-crypt / LVM / MD stacked on remote block devices).
    if depth > 0 {
        for dir in &inspect_dirs {
            if let Ok(entries) = std::fs::read_dir(dir.join("slaves")) {
                for entry in entries.flatten().take(16) {
                    if let Some(name) = entry.file_name().to_str()
                        && token_indicates_remote_block_transport(name)
                    {
                        return true;
                    }
                    if sysfs_block_node_is_remote(sys_root, &entry.path(), depth - 1) {
                        return true;
                    }
                }
            }
        }
    }

    false
}

/// Verifies via `sys_root` (`/sys`) whether a mount's backing block device uses a remote transport
/// (`iscsi`, `nbd`, `rbd`, `ceph`, `drbd`, `aoe`, `fcoe`) BEFORE opening or stat-ing the mountpoint.
///
/// Accepts `sys_root`, `mount_source`, and `major_minor` from `/proc/self/mountinfo`.
/// Returns `true` when the backing device is confirmed remote/network-backed, else `false`.
pub fn is_remote_sysfs_block_device_at(
    sys_root: &Path,
    mount_source: &str,
    major_minor: &str,
) -> bool {
    if is_remote_block_source(mount_source) {
        return true;
    }

    let trimmed_mm = major_minor.trim();
    if !trimmed_mm.is_empty() && !trimmed_mm.starts_with("0:") {
        let dev_block_node = sys_root.join("dev").join("block").join(trimmed_mm);
        if std::fs::symlink_metadata(&dev_block_node).is_ok()
            && sysfs_block_node_is_remote(sys_root, &dev_block_node, 2)
        {
            return true;
        }
    }

    if let Some(dev_rel) = mount_source.trim().strip_prefix("/dev/")
        && !dev_rel.is_empty()
        && !dev_rel.contains('/')
    {
        let class_block_node = sys_root.join("class").join("block").join(dev_rel);
        if std::fs::symlink_metadata(&class_block_node).is_ok()
            && sysfs_block_node_is_remote(sys_root, &class_block_node, 2)
        {
            return true;
        }
    }

    false
}

/// Filtered local Linux mount entry extracted from `/proc/self/mountinfo`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalMountEntry {
    /// Kernel mount ID (column 0).
    #[allow(dead_code)]
    pub mount_id: u64,
    /// Backing device `major:minor` string (column 2).
    pub major_minor: String,
    /// Unescaped mount point path (column 4).
    pub mount_point: String,
    /// Filesystem type (first field after `" - "`).
    pub fs_type: String,
    /// Backing device / source path (second field after `" - "`).
    pub mount_source: String,
}

/// Parses verified local mounts from `/proc/self/mountinfo`, excluding network, autofs, FUSE, and pseudo-fs.
///
/// Accepts raw `/proc/self/mountinfo` text. Deduplicates identical mount points and caps results at
/// [`MAX_DEVICES_PER_FAMILY`]. Returns `(Vec<LocalMountEntry>, truncated)`.
/// Performs no I/O and cannot panic.
pub fn parse_mountinfo_local_mounts(mountinfo: &str) -> (Vec<LocalMountEntry>, bool) {
    let mut mounts = Vec::new();
    let mut seen_points = BTreeSet::new();
    let mut truncated = false;

    for line in mountinfo.lines() {
        let Some((left, right)) = line.split_once(" - ") else {
            continue;
        };
        let mut left_fields = left.split_ascii_whitespace();
        let Some(mount_id_str) = left_fields.next() else {
            continue;
        };
        let _parent_id = left_fields.next();
        let Some(major_minor) = left_fields.next() else {
            continue;
        };
        let _mount_root = left_fields.next();
        let Some(raw_mount_point) = left_fields.next() else {
            continue;
        };

        let mut right_fields = right.split_ascii_whitespace();
        let Some(fs_type) = right_fields.next() else {
            continue;
        };
        let Some(raw_source) = right_fields.next() else {
            continue;
        };

        let Some(mount_point) = unescape_mountinfo_field(raw_mount_point) else {
            continue;
        };
        let Some(mount_source) = unescape_mountinfo_field(raw_source) else {
            continue;
        };
        if is_excluded_mount_fs(fs_type, &mount_source) {
            continue;
        }
        let mount_path = Path::new(&mount_point);
        if !mount_point.starts_with('/')
            || mount_path
                .components()
                .any(|c| matches!(c, Component::ParentDir))
        {
            continue;
        }
        let Ok(mount_id) = mount_id_str.parse::<u64>() else {
            continue;
        };
        if !seen_points.insert(mount_point.clone()) {
            continue;
        }
        if mounts.len() >= MAX_DEVICES_PER_FAMILY {
            truncated = true;
            break;
        }

        mounts.push(LocalMountEntry {
            mount_id,
            major_minor: major_minor.to_string(),
            mount_point,
            fs_type: fs_type.to_string(),
            mount_source,
        });
    }

    (mounts, truncated)
}

/// Parses Linux `/proc/diskstats` cumulative `(read_bytes, write_bytes)` per block device name.
///
/// Accepts raw `/proc/diskstats` text. Converts 512-byte sector counts (columns 5 and 9) to bytes
/// via saturating multiplication. Preserves genuine zero counters.
/// Returns `BTreeMap<device_name, (read_bytes, write_bytes)>`. Performs no I/O and cannot fail.
pub fn parse_proc_diskstats(content: &str) -> BTreeMap<String, (u64, u64)> {
    let mut out = BTreeMap::new();
    for line in content.lines() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 10 {
            continue;
        }
        let dev_name = cols[2];
        if let (Ok(sectors_read), Ok(sectors_written)) =
            (cols[5].parse::<u64>(), cols[9].parse::<u64>())
        {
            out.insert(
                dev_name.to_string(),
                (
                    sectors_read.saturating_mul(SECTOR_BYTES),
                    sectors_written.saturating_mul(SECTOR_BYTES),
                ),
            );
        }
    }
    out
}

/// Builds a [`MemoryFacts`] record from parsed Linux meminfo, cgroup state, SMBIOS, ARC, and PSI.
///
/// Accepts `meminfo`, `cgroup`, optional `smbios`, optional `zfs_arc_bytes`, optional `mem_psi`,
/// optional `cpu_psi_some`, optional `io_psi_some`, and `at_unix_ms`.
/// Enforces: (1) installed SMBIOS bytes stay separate from OS-visible `MemTotal`; (2) ZFS ARC stays
/// distinct from `available_bytes`; (3) finite cgroup caps bound `effective_total_bytes` and
/// `available_bytes`; and (4) unknown constrained cgroup usage invalidates `available_bytes`
/// instead of returning unbounded host `MemAvailable`. Returns [`MemoryFacts`]. Performs no I/O.
#[allow(clippy::too_many_arguments)]
pub fn build_linux_memory_facts(
    meminfo: &MeminfoParsed,
    cgroup: &CgroupMemoryState,
    smbios: Option<&SmbiosMemoryInfo>,
    zfs_arc_bytes: Option<u64>,
    mem_psi: Option<&PsiAverages>,
    cpu_psi_some: Option<f64>,
    io_psi_some: Option<f64>,
    at_unix_ms: u64,
) -> MemoryFacts {
    let mem_prov = Provenance::observed("procfs:/proc/meminfo", at_unix_ms);
    let cg_prov = Provenance::observed("sysfs:cgroup", at_unix_ms);
    let smbios_prov = Provenance::observed("sysfs:smbios_type17", at_unix_ms);
    let arc_prov = Provenance::observed("procfs:zfs_arcstats", at_unix_ms);
    let psi_prov = Provenance::observed("procfs:/proc/pressure", at_unix_ms);

    let installed_bytes = match smbios.and_then(|s| s.installed_bytes) {
        Some(bytes) => Reading::available(bytes, smbios_prov.clone()),
        None => Reading::unavailable(Reason::PermissionDenied, smbios_prov.clone()),
    };
    let dimm_transfer_mts = match smbios.and_then(|s| s.dimm_transfer_mts) {
        Some(mts) => Reading::available(mts, smbios_prov),
        None => Reading::unavailable(
            Reason::NotPresent,
            Provenance::observed("sysfs:smbios_type17", at_unix_ms),
        ),
    };

    let os_visible_total_bytes = match meminfo.mem_total {
        Some(total) => Reading::available(total, mem_prov.clone()),
        None => Reading::unavailable(Reason::NotPresent, mem_prov.clone()),
    };

    let cgroup_limit_bytes = match cgroup.limit_bytes {
        Some(lim) => Reading::available(lim, cg_prov.clone()),
        None => Reading::unavailable(Reason::NotPresent, cg_prov.clone()),
    };
    let cgroup_usage_bytes = match cgroup.usage_bytes {
        Some(usage) => Reading::available(usage, cg_prov.clone()),
        None if cgroup.usage_permission_denied => {
            Reading::unavailable(Reason::PermissionDenied, cg_prov.clone())
        }
        None if cgroup.usage_missing_for_finite_limit => {
            Reading::unavailable(Reason::InvalidData, cg_prov.clone())
        }
        None => Reading::unavailable(Reason::NotPresent, cg_prov.clone()),
    };

    let effective_total_val = match (meminfo.mem_total, cgroup.limit_bytes) {
        (Some(os_tot), Some(lim)) => Some(os_tot.min(lim)),
        (Some(os_tot), None) => Some(os_tot),
        (None, Some(lim)) => Some(lim),
        (None, None) => None,
    };
    let effective_total_bytes = match (effective_total_val, cgroup.limit_bytes) {
        (Some(eff), Some(_)) => Reading::available(
            eff,
            Provenance::derived("procfs:meminfo+cgroup", at_unix_ms),
        ),
        (Some(eff), None) => Reading::available(eff, mem_prov.clone()),
        (None, _) => Reading::unavailable(Reason::NotPresent, mem_prov.clone()),
    };

    // Unknown constrained cgroup usage MUST invalidate available headroom!
    let available_bytes = if cgroup.usage_missing_for_finite_limit {
        let reason = if cgroup.usage_permission_denied {
            Reason::PermissionDenied
        } else {
            Reason::InvalidData
        };
        Reading::unavailable(reason, cg_prov.clone())
    } else if let Some(rem) = cgroup.min_remaining_bytes {
        let capped = match meminfo.mem_available {
            Some(os_avail) => os_avail.min(rem),
            None => rem,
        };
        Reading::available(
            capped,
            Provenance::derived("procfs:meminfo+cgroup", at_unix_ms),
        )
    } else {
        match meminfo.mem_available {
            Some(os_avail) => Reading::available(os_avail, mem_prov.clone()),
            None => Reading::unavailable(Reason::NotPresent, mem_prov.clone()),
        }
    };

    let used_bytes = match (effective_total_val, available_bytes.value().copied()) {
        (Some(eff), Some(avail)) => Reading::available(
            eff.saturating_sub(avail),
            Provenance::derived("procfs:meminfo", at_unix_ms),
        ),
        _ => Reading::unavailable(
            available_bytes.reason().unwrap_or(Reason::NotPresent),
            mem_prov.clone(),
        ),
    };

    let swap_total_bytes = match meminfo.swap_total {
        Some(tot) => Reading::available(tot, mem_prov.clone()),
        None => Reading::unavailable(Reason::NotPresent, mem_prov.clone()),
    };
    let swap_free_bytes = match meminfo.swap_free {
        Some(free) => Reading::available(free, mem_prov.clone()),
        None => Reading::unavailable(Reason::NotPresent, mem_prov.clone()),
    };
    let swap_used_bytes = match (meminfo.swap_total, meminfo.swap_free) {
        (Some(tot), Some(free)) => Reading::available(
            tot.saturating_sub(free),
            Provenance::derived("procfs:/proc/meminfo", at_unix_ms),
        ),
        _ => Reading::unavailable(Reason::NotPresent, mem_prov.clone()),
    };

    let zfs_arc = match zfs_arc_bytes {
        Some(arc) => Reading::available(arc, arc_prov),
        None => Reading::unavailable(Reason::NotPresent, arc_prov),
    };

    let psi_some_avg10 = match mem_psi.and_then(|p| p.some_avg10) {
        Some(v) => Reading::available(v, psi_prov.clone()),
        None => Reading::unavailable(Reason::NotPresent, psi_prov.clone()),
    };
    let psi_full_avg10 = match mem_psi.and_then(|p| p.full_avg10) {
        Some(v) => Reading::available(v, psi_prov.clone()),
        None => Reading::unavailable(Reason::NotPresent, psi_prov.clone()),
    };
    let cpu_psi_some_avg10 = match cpu_psi_some {
        Some(v) => Reading::available(v, psi_prov.clone()),
        None => Reading::unavailable(Reason::NotPresent, psi_prov.clone()),
    };
    let io_psi_some_avg10 = match io_psi_some {
        Some(v) => Reading::available(v, psi_prov.clone()),
        None => Reading::unavailable(Reason::NotPresent, psi_prov.clone()),
    };

    let pressure_level = match (
        mem_psi.and_then(|p| p.some_avg10),
        mem_psi.and_then(|p| p.full_avg10),
    ) {
        (_, Some(full)) if full >= 10.0 => Reading::available(
            "critical".to_string(),
            Provenance::derived("procfs:/proc/pressure", at_unix_ms),
        ),
        (Some(some), _) if some >= 10.0 => Reading::available(
            "warn".to_string(),
            Provenance::derived("procfs:/proc/pressure", at_unix_ms),
        ),
        (Some(_), _) | (_, Some(_)) => Reading::available(
            "normal".to_string(),
            Provenance::derived("procfs:/proc/pressure", at_unix_ms),
        ),
        _ => Reading::unavailable(Reason::NotPresent, psi_prov),
    };

    let na_apu_prov = Provenance::observed("classify:amd_apu_carveout", at_unix_ms);
    MemoryFacts {
        installed_bytes,
        os_visible_total_bytes,
        cgroup_limit_bytes,
        cgroup_usage_bytes,
        effective_total_bytes,
        available_bytes,
        used_bytes,
        swap_total_bytes,
        swap_free_bytes,
        swap_used_bytes,
        zfs_arc_bytes: zfs_arc,
        psi_some_avg10,
        psi_full_avg10,
        cpu_psi_some_avg10,
        io_psi_some_avg10,
        pressure_level,
        dimm_transfer_mts,
        amd_apu_carveout_bytes: Reading::unavailable(Reason::NotPresent, na_apu_prov.clone()),
        amd_apu_recovered_ram_bytes: Reading::unavailable(Reason::NotPresent, na_apu_prov),
    }
}

#[cfg(target_os = "linux")]
mod live {
    use super::*;
    use crate::hardware::Request;
    use crate::hardware::classify::classify_pools;
    use crate::hardware::facts::{
        CpuFacts, DiskMountFact, Facts, HostIdentityFacts, Provenance, Reading, Reason,
    };
    use crate::hardware::linux::gpu::{
        DynamicNvmlLoader, RealSysfsReader, SysfsReader, collect_linux_gpus_with_reader,
    };
    use crate::hardware::linux::net::{
        collect_linux_net_with_reader, collect_linux_rdma_with_reader, query_local_interface_addrs,
    };
    use crate::hardware::linux::sensors::collect_linux_sensors_with_reader;
    use std::ffi::{CStr, CString};
    use std::os::unix::ffi::OsStrExt;
    use std::time::Instant;

    /// Decodes Linux `dev_t` into `(major, minor)` matching kernel `new_decode_dev`.
    ///
    /// Accepts `dev: u64`. Returns `(major, minor)` as `(u32, u32)`. Performs no I/O and cannot fail.
    fn decode_linux_dev(dev: u64) -> (u32, u32) {
        let major = (((dev >> 8) & 0xfff) | ((dev >> 32) & !0xfff)) as u32;
        let minor = ((dev & 0xff) | ((dev >> 12) & !0xff)) as u32;
        (major, minor)
    }

    /// Reads hostname and kernel release from `libc::uname` without spawning tools.
    ///
    /// Accepts no arguments. Returns `(Option<hostname>, Option<kernel_release>)`.
    fn query_uname() -> (Option<String>, Option<String>) {
        // SAFETY: `utsname` is a plain C struct safe to zero-initialize.
        let mut uts: libc::utsname = unsafe { std::mem::zeroed() };
        // SAFETY: `uname` populates `uts` with NUL-terminated ASCII strings.
        if unsafe { libc::uname(&mut uts) } != 0 {
            return (None, None);
        }
        // SAFETY: kernel guarantees NUL termination in `nodename` and `release`.
        let hostname = unsafe { CStr::from_ptr(uts.nodename.as_ptr()) }
            .to_string_lossy()
            .trim()
            .to_string();
        let release = unsafe { CStr::from_ptr(uts.release.as_ptr()) }
            .to_string_lossy()
            .trim()
            .to_string();
        (
            (!hostname.is_empty()).then_some(hostname),
            (!release.is_empty()).then_some(release),
        )
    }

    /// Collects host identity facts on Linux within `deadline`.
    ///
    /// Accepts `at_unix_ms`. Returns `(HostIdentityFacts, is_wsl2_with_dxg)`.
    fn collect_host_identity(at_unix_ms: u64) -> (HostIdentityFacts, bool) {
        let prov = Provenance::observed("linux:host", at_unix_ms);
        let (hostname_opt, kernel_opt) = query_uname();

        let hostname = match hostname_opt {
            Some(h) => Reading::available(h, Provenance::observed("posix:uname", at_unix_ms)),
            None => Reading::unavailable(Reason::NotPresent, prov.clone()),
        };
        let kernel_release = match &kernel_opt {
            Some(k) => {
                Reading::available(k.clone(), Provenance::observed("posix:uname", at_unix_ms))
            }
            None => Reading::unavailable(Reason::NotPresent, prov.clone()),
        };
        let os_pretty = read_bounded_text(Path::new("/etc/os-release"), MAX_TEXT_READ_BYTES)
            .ok()
            .and_then(|s| parse_os_release(&s))
            .map_or_else(
                || Reading::unavailable(Reason::NotPresent, prov.clone()),
                |p| Reading::available(p, Provenance::observed("etc:/etc/os-release", at_unix_ms)),
            );
        let boot_id = read_bounded_text(Path::new("/proc/sys/kernel/random/boot_id"), 128)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map_or_else(
                || Reading::unavailable(Reason::NotPresent, prov.clone()),
                |b| Reading::available(b, Provenance::observed("procfs:boot_id", at_unix_ms)),
            );
        let uptime_secs = read_bounded_text(Path::new("/proc/uptime"), 256)
            .ok()
            .and_then(|s| parse_proc_uptime(&s))
            .map_or_else(
                || Reading::unavailable(Reason::NotPresent, prov.clone()),
                |u| Reading::available(u, Provenance::observed("procfs:/proc/uptime", at_unix_ms)),
            );
        let dmi_product_name = read_bounded_text(Path::new("/sys/class/dmi/id/product_name"), 256)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map_or_else(
                || Reading::unavailable(Reason::NotPresent, prov.clone()),
                |d| Reading::available(d, Provenance::observed("sysfs:dmi", at_unix_ms)),
            );

        let env_wsl = std::env::var_os("WSL_DISTRO_NAME").is_some();
        let has_dxg = std::fs::symlink_metadata("/dev/dxg").is_ok();
        let wsl_ver = detect_wsl_from_inputs(kernel_opt.as_deref().unwrap_or(""), env_wsl, has_dxg);
        let is_wsl2_with_dxg = wsl_ver == Some(2) && has_dxg;
        let wsl_version = match wsl_ver {
            Some(v) => Reading::available(v, Provenance::observed("linux:wsl", at_unix_ms)),
            None => Reading::unavailable(Reason::NotPresent, prov.clone()),
        };

        (
            HostIdentityFacts {
                hostname,
                os: std::env::consts::OS.to_string(),
                os_pretty,
                kernel_release,
                arch: std::env::consts::ARCH.to_string(),
                boot_id,
                uptime_secs,
                dmi_product_name,
                wsl_version,
                apple_chip_brand: Reading::unavailable(Reason::UnsupportedOs, prov),
            },
            is_wsl2_with_dxg,
        )
    }

    /// Collects Linux CPU model, topology, cpufreq, `/proc/stat` ticks, and 1-minute load average.
    ///
    /// Accepts `reader`, `at_unix_ms`, and `deadline`. Returns [`CpuFacts`].
    fn collect_cpu(reader: &dyn SysfsReader, at_unix_ms: u64, deadline: Instant) -> CpuFacts {
        let cpuinfo_prov = Provenance::observed("procfs:/proc/cpuinfo", at_unix_ms);
        let stat_prov = Provenance::observed("procfs:/proc/stat", at_unix_ms);
        let freq_prov = Provenance::observed("sysfs:cpufreq", at_unix_ms);
        let load_prov = Provenance::observed("procfs:/proc/loadavg", at_unix_ms);

        let cpuinfo = reader
            .read_text(Path::new("/proc/cpuinfo"))
            .map(|s| parse_proc_cpuinfo(&s))
            .unwrap_or_default();

        let stat = reader
            .read_text(Path::new("/proc/stat"))
            .and_then(|s| parse_proc_stat(&s));

        let load_avg_1m = match reader
            .read_text(Path::new("/proc/loadavg"))
            .and_then(|s| parse_proc_loadavg(&s))
        {
            Some(l) => Reading::available(l, load_prov),
            None => Reading::unavailable(Reason::NotPresent, load_prov),
        };

        // Read per-core cpufreq and physical topology from /sys/devices/system/cpu/cpuN.
        let mut per_core_freq_mhz = Vec::new();
        let mut freq_sum = 0.0_f64;
        let mut freq_cnt = 0u32;
        let mut phys_pairs: BTreeSet<(String, String)> = BTreeSet::new();
        let (cpu_entries, _) = reader.read_dir_names(Path::new("/sys/devices/system/cpu"));
        let mut logical_sysfs = 0u32;

        for entry in cpu_entries {
            if Instant::now() >= deadline {
                break;
            }
            let Some(idx_str) = entry.strip_prefix("cpu") else {
                continue;
            };
            let Ok(core_id) = idx_str.parse::<u32>() else {
                continue;
            };
            logical_sysfs = logical_sysfs.saturating_add(1);
            let cpu_dir = Path::new("/sys/devices/system/cpu").join(&entry);

            if let (Some(pkg), Some(cid)) = (
                reader.read_text(&cpu_dir.join("topology/physical_package_id")),
                reader.read_text(&cpu_dir.join("topology/core_id")),
            ) {
                phys_pairs.insert((pkg.trim().to_string(), cid.trim().to_string()));
            }

            let khz = reader
                .read_text(&cpu_dir.join("cpufreq/scaling_cur_freq"))
                .or_else(|| reader.read_text(&cpu_dir.join("cpufreq/cpuinfo_cur_freq")))
                .and_then(|s| s.trim().parse::<u64>().ok());
            if let Some(khz_val) = khz {
                let mhz = (khz_val as f64) / 1000.0;
                if mhz.is_finite() && mhz > 0.0 {
                    freq_sum += mhz;
                    freq_cnt = freq_cnt.saturating_add(1);
                    per_core_freq_mhz.push((core_id, Reading::available(mhz, freq_prov.clone())));
                }
            }
        }
        per_core_freq_mhz.sort_by_key(|(id, _)| *id);

        let logical_threads = cpuinfo
            .logical_threads
            .or((logical_sysfs > 0).then_some(logical_sysfs))
            .map_or_else(
                || Reading::unavailable(Reason::NotPresent, cpuinfo_prov.clone()),
                |n| Reading::available(n, cpuinfo_prov.clone()),
            );

        let physical_cores = if !phys_pairs.is_empty() {
            u32::try_from(phys_pairs.len()).map_or_else(
                |_| Reading::unavailable(Reason::InvalidData, cpuinfo_prov.clone()),
                |n| Reading::available(n, Provenance::observed("sysfs:cpu_topology", at_unix_ms)),
            )
        } else if let Some(n) = cpuinfo.physical_cores {
            Reading::available(n, cpuinfo_prov.clone())
        } else if let Some(n) = cpuinfo.logical_threads {
            Reading::available(n, Provenance::derived("procfs:/proc/cpuinfo", at_unix_ms))
        } else {
            Reading::unavailable(Reason::NotPresent, cpuinfo_prov.clone())
        };

        let frequency_mhz = if freq_cnt > 0 {
            Reading::available(
                freq_sum / f64::from(freq_cnt),
                Provenance::derived("sysfs:cpufreq", at_unix_ms),
            )
        } else if let Some(mhz) = cpuinfo.fallback_mhz {
            Reading::available(mhz, cpuinfo_prov.clone())
        } else {
            Reading::unavailable(Reason::NotPresent, freq_prov)
        };

        let (total_ticks, busy_ticks, per_core_ticks) = match stat {
            Some(s) => (
                Reading::available(s.total_ticks, stat_prov.clone()),
                Reading::available(s.busy_ticks, stat_prov.clone()),
                s.per_core,
            ),
            None => (
                Reading::unavailable(Reason::NotPresent, stat_prov.clone()),
                Reading::unavailable(Reason::NotPresent, stat_prov.clone()),
                Vec::new(),
            ),
        };

        CpuFacts {
            model: match cpuinfo.model_name {
                Some(m) => Reading::available(m, cpuinfo_prov),
                None => Reading::unavailable(Reason::NotPresent, cpuinfo_prov),
            },
            arch: std::env::consts::ARCH.to_string(),
            physical_cores,
            logical_threads,
            frequency_mhz,
            per_core_freq_mhz,
            busy_pct: Reading::unavailable(Reason::InsufficientSamples, stat_prov),
            per_core_busy_pct: Vec::new(),
            total_ticks,
            busy_ticks,
            per_core_ticks,
            load_avg_1m,
        }
    }

    /// Collects pinned local filesystem capacities and paired `/proc/diskstats` counters.
    ///
    /// Accepts `at_unix_ms` and `deadline`. Filters `/proc/self/mountinfo` BEFORE opening any mount
    /// directory with `O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK`, rechecks `fstat`
    /// `major:minor` identity, and runs `fstatvfs` on the pinned FD. Never touches remote, autofs,
    /// or FUSE mounts. Returns `(Vec<DiskMountFact>, truncated)`.
    fn collect_disks(at_unix_ms: u64, deadline: Instant) -> (Vec<DiskMountFact>, bool) {
        let Ok(mountinfo) =
            read_bounded_text(Path::new("/proc/self/mountinfo"), MAX_TEXT_READ_BYTES)
        else {
            return (Vec::new(), false);
        };
        let (entries, truncated) = parse_mountinfo_local_mounts(&mountinfo);
        let diskstats = read_bounded_text(Path::new("/proc/diskstats"), MAX_TEXT_READ_BYTES)
            .map(|s| parse_proc_diskstats(&s))
            .unwrap_or_default();

        let stat_prov = Provenance::observed("posix:fstatvfs", at_unix_ms);
        let io_prov = Provenance::observed("procfs:/proc/diskstats", at_unix_ms);
        let mut disks = Vec::new();

        for (idx, entry) in entries.into_iter().enumerate() {
            if Instant::now() >= deadline {
                break;
            }
            // Verify local block backing via sysfs BEFORE opening or calling fstatvfs on the mountpoint.
            if is_remote_sysfs_block_device_at(
                Path::new("/sys"),
                &entry.mount_source,
                &entry.major_minor,
            ) {
                continue;
            }
            let Ok(c_path) = CString::new(Path::new(&entry.mount_point).as_os_str().as_bytes())
            else {
                continue;
            };
            // SAFETY: open pinned local directory without following symlinks or blocking.
            let fd = unsafe {
                libc::open(
                    c_path.as_ptr(),
                    libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_NONBLOCK,
                )
            };
            if fd < 0 {
                continue;
            }

            struct FdGuard(libc::c_int);
            impl Drop for FdGuard {
                /// Closes the pinned mount file descriptor.
                ///
                /// Accepts `&mut self`. Returns `()`. Never panics.
                fn drop(&mut self) {
                    // SAFETY: `self.0` is an owned open file descriptor.
                    unsafe { libc::close(self.0) };
                }
            }
            let _fd_guard = FdGuard(fd);

            // Recheck device identity (`major:minor`) on the pinned FD before calling fstatvfs.
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            if unsafe { libc::fstat(fd, &mut st) } != 0 {
                continue;
            }
            let (maj, min) = decode_linux_dev(st.st_dev);
            if entry.fs_type != "btrfs"
                && entry.fs_type != "zfs"
                && format!("{maj}:{min}") != entry.major_minor
            {
                continue;
            }

            let mut vfs: libc::statvfs = unsafe { std::mem::zeroed() };
            let (total_bytes, available_bytes, used_bytes) = if unsafe {
                libc::fstatvfs(fd, &mut vfs)
            } == 0
            {
                let bsize = if vfs.f_frsize > 0 {
                    u128::from(vfs.f_frsize)
                } else {
                    u128::from(vfs.f_bsize)
                };
                let tot = u64::try_from(u128::from(vfs.f_blocks).saturating_mul(bsize)).ok();
                let avail = u64::try_from(u128::from(vfs.f_bavail).saturating_mul(bsize)).ok();
                let free = u64::try_from(u128::from(vfs.f_bfree).saturating_mul(bsize)).ok();
                let used = match (tot, free) {
                    (Some(t), Some(f)) => Some(t.saturating_sub(f)),
                    _ => None,
                };
                (
                    tot.map_or_else(
                        || Reading::unavailable(Reason::InvalidData, stat_prov.clone()),
                        |v| Reading::available(v, stat_prov.clone()),
                    ),
                    avail.map_or_else(
                        || Reading::unavailable(Reason::InvalidData, stat_prov.clone()),
                        |v| Reading::available(v, stat_prov.clone()),
                    ),
                    used.map_or_else(
                        || Reading::unavailable(Reason::InvalidData, stat_prov.clone()),
                        |v| {
                            Reading::available(v, Provenance::derived("posix:fstatvfs", at_unix_ms))
                        },
                    ),
                )
            } else {
                (
                    Reading::unavailable(Reason::PermissionDenied, stat_prov.clone()),
                    Reading::unavailable(Reason::PermissionDenied, stat_prov.clone()),
                    Reading::unavailable(Reason::PermissionDenied, stat_prov.clone()),
                )
            };

            let dev_short = Path::new(&entry.mount_source)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&entry.mount_source);
            let (read_bytes_total, write_bytes_total) = match diskstats.get(dev_short) {
                Some(&(r, w)) => (
                    Reading::available(r, io_prov.clone()),
                    Reading::available(w, io_prov.clone()),
                ),
                None => (
                    Reading::unavailable(Reason::NotPresent, io_prov.clone()),
                    Reading::unavailable(Reason::NotPresent, io_prov.clone()),
                ),
            };

            disks.push(DiskMountFact {
                entity_id: format!("disk:{idx}"),
                mount_point: entry.mount_point,
                device: entry.mount_source,
                fs_type: entry.fs_type,
                total_bytes,
                available_bytes,
                used_bytes,
                read_bytes_total,
                write_bytes_total,
                read_bytes_per_sec: Reading::unavailable(
                    Reason::InsufficientSamples,
                    io_prov.clone(),
                ),
                write_bytes_per_sec: Reading::unavailable(
                    Reason::InsufficientSamples,
                    io_prov.clone(),
                ),
            });
        }

        (disks, truncated)
    }

    /// Walks `/proc/<pid>/stat` up to [`MAX_PROCESS_WALK`] (4096) entries without touching `cmdline` or `environ`.
    ///
    /// Accepts `top_n`, `retain_all_for_delta`, `at_unix_ms`, and `deadline`. Returns
    /// `(Vec<ProcessSampleFact>, truncated)`. Never reads command-line arguments or environment variables.
    fn collect_processes(
        top_n: usize,
        retain_all_for_delta: bool,
        at_unix_ms: u64,
        deadline: Instant,
    ) -> (Vec<ProcessSampleFact>, bool) {
        let prov = Provenance::observed("procfs:/proc/pid/stat", at_unix_ms);
        // SAFETY: `sysconf(_SC_PAGESIZE)` is a read-only POSIX query returning positive page size.
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page_bytes = if page_size > 0 {
            page_size as u64
        } else {
            4096
        };

        let Ok(entries) = std::fs::read_dir("/proc") else {
            return (Vec::new(), false);
        };

        let mut walked = 0usize;
        let mut truncated = false;
        let mut out = Vec::new();

        for entry in entries.flatten() {
            if Instant::now() >= deadline {
                break;
            }
            let Some(fname) = entry.file_name().to_str().map(str::to_string) else {
                continue;
            };
            if !fname.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            if walked >= MAX_PROCESS_WALK {
                truncated = true;
                break;
            }
            walked += 1;

            let stat_path = entry.path().join("stat");
            let Ok(raw) = read_bounded_text(&stat_path, 4096) else {
                continue;
            };
            let Some(parsed) = parse_proc_pid_stat(&raw) else {
                continue;
            };
            let rss_bytes = parsed.rss_pages.saturating_mul(page_bytes);
            out.push(ProcessSampleFact {
                entity_id: format!("proc:{}", parsed.pid),
                pid: parsed.pid,
                start_time: parsed.start_time,
                name: parsed.comm,
                rss_bytes: Reading::available(rss_bytes, prov.clone()),
                gpu_mem_bytes: Reading::unavailable(Reason::NotPresent, prov.clone()),
                cpu_ticks: Reading::available(parsed.cpu_ticks, prov.clone()),
                cpu_pct: Reading::unavailable(Reason::InsufficientSamples, prov.clone()),
            });
        }

        if retain_all_for_delta {
            (out, truncated)
        } else {
            (rank_top_processes(out, top_n, false), truncated)
        }
    }

    /// Collects a full passive Linux [`Facts`] snapshot honoring `request.families` and `deadline`.
    ///
    /// Accepts `request`, `deadline`, `start`, and `at_unix_ms`. Never sleeps, never spawns
    /// subprocesses, never scans `/proc/<pid>`, never opens outbound sockets, never stats remote
    /// mounts, and never wakes sleeping GPUs. Returns [`Facts`].
    pub fn collect_linux(
        request: &Request,
        deadline: Instant,
        start: Instant,
        at_unix_ms: u64,
    ) -> Facts {
        let reader = RealSysfsReader;
        let skip_prov = Provenance::observed("linux:budget", at_unix_ms);
        let excl_prov = Provenance::observed("linux:select", at_unix_ms);

        let mut facts = Facts::empty(
            at_unix_ms,
            std::env::consts::OS,
            std::env::consts::ARCH,
            Reason::ExcludedBySelect,
            &excl_prov,
        );

        let mut is_wsl2_with_dxg = false;
        if request.families.host {
            if Instant::now() >= deadline {
                facts.host = HostIdentityFacts::unavailable(
                    std::env::consts::OS,
                    std::env::consts::ARCH,
                    Reason::InstantBudgetSkipped,
                    &skip_prov,
                );
            } else {
                let (host, wsl2_dxg) = collect_host_identity(at_unix_ms);
                facts.host = host;
                is_wsl2_with_dxg = wsl2_dxg;
            }
        }

        if request.families.cpu {
            if Instant::now() >= deadline {
                facts.cpu = CpuFacts::unavailable(
                    std::env::consts::ARCH,
                    Reason::InstantBudgetSkipped,
                    &skip_prov,
                );
            } else {
                facts.cpu = collect_cpu(&reader, at_unix_ms, deadline);
            }
        }

        if request.families.memory {
            if Instant::now() >= deadline {
                facts.memory = MemoryFacts::unavailable(Reason::InstantBudgetSkipped, &skip_prov);
            } else {
                let meminfo = read_bounded_text(Path::new("/proc/meminfo"), MAX_TEXT_READ_BYTES)
                    .map(|s| parse_meminfo_full(&s))
                    .unwrap_or_default();
                let proc_cg = read_bounded_text(Path::new("/proc/self/cgroup"), 16 * 1024).ok();
                let proc_mi =
                    read_bounded_text(Path::new("/proc/self/mountinfo"), MAX_TEXT_READ_BYTES).ok();
                let cgroup = resolve_linux_cgroup_memory_state(
                    Path::new("/sys/fs/cgroup"),
                    proc_cg.as_deref(),
                    proc_mi.as_deref(),
                );
                let smbios = read_bounded_bytes(
                    Path::new("/sys/firmware/dmi/tables/DMI"),
                    MAX_TEXT_READ_BYTES,
                )
                .ok()
                .map(|b| parse_smbios_type17(&b));
                let zfs_arc = read_bounded_text(
                    Path::new("/proc/spl/kstat/zfs/arcstats"),
                    MAX_TEXT_READ_BYTES,
                )
                .ok()
                .and_then(|s| parse_zfs_arcstats(&s));
                let mem_psi = read_bounded_text(Path::new("/proc/pressure/memory"), 4096)
                    .ok()
                    .map(|s| parse_psi_file(&s));
                let cpu_psi_some = read_bounded_text(Path::new("/proc/pressure/cpu"), 4096)
                    .ok()
                    .and_then(|s| parse_psi_file(&s).some_avg10);
                let io_psi_some = read_bounded_text(Path::new("/proc/pressure/io"), 4096)
                    .ok()
                    .and_then(|s| parse_psi_file(&s).some_avg10);

                facts.memory = build_linux_memory_facts(
                    &meminfo,
                    &cgroup,
                    smbios.as_ref(),
                    zfs_arc,
                    mem_psi.as_ref(),
                    cpu_psi_some,
                    io_psi_some,
                    at_unix_ms,
                );
            }
        }

        if request.families.disk {
            if Instant::now() >= deadline {
                facts.warnings.push((
                    "instant_budget_skipped".to_string(),
                    "Disk discovery skipped because instant budget elapsed.".to_string(),
                ));
            } else {
                let (disks, trunc) = collect_disks(at_unix_ms, deadline);
                facts.disks = disks;
                if trunc {
                    facts.truncated_families.push("disk".to_string());
                }
            }
        }

        if request.families.net {
            if Instant::now() >= deadline {
                facts.default_gateway_v4 =
                    Reading::unavailable(Reason::InstantBudgetSkipped, skip_prov.clone());
                facts.default_gateway_v6 =
                    Reading::unavailable(Reason::InstantBudgetSkipped, skip_prov.clone());
            } else {
                let addrs = query_local_interface_addrs();
                let net_col = collect_linux_net_with_reader(&reader, &addrs, at_unix_ms, deadline);
                facts.interfaces = net_col.interfaces;
                facts.default_gateway_v4 = net_col.default_gateway_v4;
                facts.default_gateway_v6 = net_col.default_gateway_v6;
                if net_col.truncated {
                    facts.truncated_families.push("net".to_string());
                }
            }
        }

        if request.families.rdma {
            if Instant::now() >= deadline {
                facts.warnings.push((
                    "instant_budget_skipped".to_string(),
                    "RDMA discovery skipped because instant budget elapsed.".to_string(),
                ));
            } else {
                let (rdma, trunc) = collect_linux_rdma_with_reader(&reader, at_unix_ms, deadline);
                facts.rdma_ports = rdma;
                if trunc {
                    facts.truncated_families.push("rdma".to_string());
                }
            }
        }

        // Fast sysfs PCI/DRM sleep-gate scan runs BEFORE hwmon/sensors so sleeping GPUs are never woken.
        let mut sleeping_pci_slots = BTreeSet::new();
        let mut fast_gpu_col = None;
        if request.families.gpu || request.families.gpu_sleep_check {
            if Instant::now() >= deadline {
                facts.warnings.push((
                    "instant_budget_skipped".to_string(),
                    "GPU discovery skipped because instant budget elapsed.".to_string(),
                ));
            } else {
                let col = collect_linux_gpus_with_reader(
                    &reader,
                    None,
                    is_wsl2_with_dxg,
                    &facts.host,
                    at_unix_ms,
                    deadline,
                );
                sleeping_pci_slots = col.sleeping_pci_slots.clone();
                fast_gpu_col = Some(col);
            }
        }

        if request.families.temp
            || request.families.fan
            || request.families.power
            || request.families.battery
        {
            if Instant::now() >= deadline {
                facts.warnings.push((
                    "instant_budget_skipped".to_string(),
                    "Sensor discovery skipped because instant budget elapsed.".to_string(),
                ));
            } else {
                let sensor_col = collect_linux_sensors_with_reader(
                    &reader,
                    &sleeping_pci_slots,
                    &request.families,
                    at_unix_ms,
                    deadline,
                );
                facts.temps = sensor_col.temps;
                facts.fans = sensor_col.fans;
                facts.power_meters = sensor_col.power_meters;
                facts.batteries = sensor_col.batteries;
                facts
                    .truncated_families
                    .extend(sensor_col.truncated_families);
            }
        }

        // Run optional dynamic NVML enrichment LAST so slow driver init never starves fast sysfs/procfs families.
        if request.families.gpu {
            if Instant::now() < deadline {
                let nvml_loader = DynamicNvmlLoader;
                let gpu_col = collect_linux_gpus_with_reader(
                    &reader,
                    Some(&nvml_loader),
                    is_wsl2_with_dxg,
                    &facts.host,
                    at_unix_ms,
                    deadline,
                );
                facts.warnings.extend(gpu_col.warnings);
                if gpu_col.truncated {
                    facts.truncated_families.push("gpu".to_string());
                }
                facts.gpus = gpu_col.gpus;
            } else if let Some(col) = fast_gpu_col {
                facts.warnings.extend(col.warnings);
                if col.truncated {
                    facts.truncated_families.push("gpu".to_string());
                }
                facts.gpus = col.gpus;
            }
        } else if let Some(col) = fast_gpu_col {
            facts.warnings.extend(col.warnings);
            if col.truncated {
                facts.truncated_families.push("gpu".to_string());
            }
        }

        if request.families.memory || request.families.gpu {
            facts.pools =
                classify_pools(&facts.host, &mut facts.memory, &mut facts.gpus, at_unix_ms);
        }

        // Opt-in process walk (`--top 1..=100`): NEVER runs unless explicitly enabled!
        if let Some(top_n) = request.families.top_processes {
            facts.top_limit = Some(top_n);
            if Instant::now() >= deadline {
                facts.warnings.push((
                    "instant_budget_skipped".to_string(),
                    "Process walk skipped because collection budget elapsed.".to_string(),
                ));
            } else {
                let retain_all = matches!(request.mode, crate::hardware::CollectMode::Sampled);
                let (procs, trunc) = collect_processes(top_n, retain_all, at_unix_ms, deadline);
                facts.processes = procs;
                if trunc {
                    facts.warnings.push((
                        "process_walk_truncated".to_string(),
                        "Process walk reached the 4096-entry cap; results are partial.".to_string(),
                    ));
                }
            }
        }

        // Opt-in socket walk (`--ports`): NEVER runs unless explicitly enabled!
        if request.families.ports {
            if Instant::now() >= deadline {
                facts.warnings.push((
                    "instant_budget_skipped".to_string(),
                    "Listening port walk skipped because collection budget elapsed.".to_string(),
                ));
            } else {
                let (ports, trunc) =
                    net::collect_linux_ports(&facts.interfaces, at_unix_ms, deadline);
                facts.ports = ports;
                if trunc {
                    facts.warnings.push((
                        "socket_walk_truncated".to_string(),
                        "Socket walk reached the 4096-entry cap; results are partial.".to_string(),
                    ));
                }
            }
        }

        // Opt-in read-only firewall posture (`--firewall`, no sudo): NEVER runs unless explicitly enabled!
        if request.families.firewall {
            facts.firewall = Some(net::collect_linux_firewall(at_unix_ms, deadline));
        }

        facts.monotonic_elapsed_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
        facts
    }
}

#[cfg(target_os = "linux")]
pub use live::collect_linux;
