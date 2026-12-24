//! Module: glassbox-cli Linux GPU and PCIe acquisition.
//! File: hardware/linux/gpu.rs.
//! Responsibility: Probe Linux PCI/DRM GPUs with strict anti-wake sleep checks, dynamic RAII NVML loading, root-port-child PCIe ancestry walking, and vendor-specific VRAM/GTT/UMA parsing.

#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use crate::hardware::classify::{
    PCI_VENDOR_AMD, PCI_VENDOR_INTEL, UMA_DEVICE_GB10, UMA_VENDOR_NVIDIA, compute_pcie_link,
    deduplicate_gpus, is_linux_gb10_facts, is_mobile_gpu_name, normalize_pci_slot,
    parse_pcie_speed_gt_s,
};
use crate::hardware::facts::{
    GpuClass, GpuDeviceFact, HostIdentityFacts, PoolId, Provenance, Reading, Reason,
};
#[cfg(target_os = "linux")]
use crate::hardware::linux::{MAX_DEVICES_PER_FAMILY, MAX_TEXT_READ_BYTES, read_bounded_text};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Minimum AMD dedicated VRAM threshold (`512 MiB`) separating discrete GPUs from small BIOS carveouts.
const MIN_DISCRETE_VRAM_BYTES: u64 = 512 * 1024 * 1024;

/// Checks whether a PCI/DRM GPU device is sleeping or suspended based on sysfs power state.
///
/// Accepts optional `runtime_status` (from `power/runtime_status`) and `power_state` (from
/// `power_state`). Treats `"suspended"`, `"suspending"`, `"d3cold"`, and `"d3hot"`
/// (case-insensitive) as sleeping so callers skip hwmon and NVML probes before waking the device.
/// Returns `true` when sleeping, otherwise `false`. Performs no I/O and cannot fail.
pub fn is_device_sleeping(runtime_status: Option<&str>, power_state: Option<&str>) -> bool {
    let runtime_asleep = runtime_status.is_some_and(|s| {
        let lower = s.trim().to_ascii_lowercase();
        matches!(
            lower.as_str(),
            "suspended" | "suspending" | "d3cold" | "d3hot"
        )
    });
    if runtime_asleep {
        return true;
    }
    power_state.is_some_and(|s| {
        let lower = s.trim().to_ascii_lowercase();
        matches!(
            lower.as_str(),
            "d3cold" | "d3hot" | "suspended" | "suspending"
        )
    })
}

/// Checks whether a PCI/DRM GPU device has positive confirmation of an awake state (`"active"` / `"D0"`).
///
/// Accepts optional `runtime_status` (from `power/runtime_status`) and `power_state` (from
/// `power_state`). Returns `true` ONLY when at least one attribute positively confirms `"active"`
/// or `"D0"` (case-insensitive) and neither attribute reports sleeping, unknown, or unreadable
/// non-awake states. Performs no I/O and cannot fail.
pub fn is_device_confirmed_awake(runtime_status: Option<&str>, power_state: Option<&str>) -> bool {
    if is_device_sleeping(runtime_status, power_state) {
        return false;
    }
    let rt_clean = runtime_status
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    let ps_clean = power_state
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());

    let rt_ok = match rt_clean.as_deref() {
        Some("active") => true,
        None => false,
        Some(_) => return false,
    };
    let ps_ok = match ps_clean.as_deref() {
        Some("d0") => true,
        None => false,
        Some(_) => return false,
    };
    rt_ok || ps_ok
}

/// Injectable read-only filesystem abstraction for Linux sysfs/procfs hardware discovery.
pub trait SysfsReader {
    /// Reads a bounded UTF-8 text file from sysfs or procfs.
    ///
    /// Accepts `path: &Path`. Returns `Some(String)` on success or `None` when missing/unreadable.
    fn read_text(&self, path: &Path) -> Option<String>;

    /// Lists up to [`MAX_DEVICES_PER_FAMILY`] entry names in `path`, returning `(names, truncated)`.
    ///
    /// Accepts `path: &Path`. Returns `(Vec<String>, bool)` where `bool` is `true` if entries
    /// exceeded the 256-entry cap.
    fn read_dir_names(&self, path: &Path) -> (Vec<String>, bool);

    /// Reads a symlink target path.
    ///
    /// Accepts `path: &Path`. Returns `Some(PathBuf)` when `path` is a symlink, else `None`.
    fn read_link(&self, path: &Path) -> Option<PathBuf>;

    /// Canonicalizes a sysfs path to its real kernel device hierarchy path.
    ///
    /// Accepts `path: &Path`. Returns `Some(PathBuf)` on success, else `None`.
    fn canonicalize(&self, path: &Path) -> Option<PathBuf>;

    /// Checks whether a filesystem path exists without dereferencing unsafe device attributes.
    ///
    /// Accepts `path: &Path`. Returns `true` if present, else `false`.
    fn path_exists(&self, path: &Path) -> bool;
}

/// Live OS implementation of [`SysfsReader`] enforcing 64 KiB text caps and 256-entry directory bounds.
#[cfg(target_os = "linux")]
pub struct RealSysfsReader;

#[cfg(target_os = "linux")]
impl SysfsReader for RealSysfsReader {
    /// Reads up to 64 KiB of UTF-8 text from `path`.
    ///
    /// Accepts `path: &Path`. Returns `Some(String)` on success or `None` on I/O or UTF-8 failure.
    fn read_text(&self, path: &Path) -> Option<String> {
        read_bounded_text(path, MAX_TEXT_READ_BYTES).ok()
    }

    /// Reads up to 256 directory entry names from `path`, flagging truncation when more exist.
    ///
    /// Accepts `path: &Path`. Returns `(sorted_names, truncated)`.
    fn read_dir_names(&self, path: &Path) -> (Vec<String>, bool) {
        let Ok(entries) = std::fs::read_dir(path) else {
            return (Vec::new(), false);
        };
        let mut names = Vec::new();
        let mut truncated = false;
        for entry in entries.flatten() {
            if names.len() >= MAX_DEVICES_PER_FAMILY {
                truncated = true;
                break;
            }
            if let Some(name) = entry.file_name().to_str() {
                names.push(name.to_string());
            }
        }
        names.sort();
        (names, truncated)
    }

    /// Reads the symlink target of `path`.
    ///
    /// Accepts `path: &Path`. Returns `Some(PathBuf)` or `None`.
    fn read_link(&self, path: &Path) -> Option<PathBuf> {
        std::fs::read_link(path).ok()
    }

    /// Resolves the canonical kernel sysfs path for `path`.
    ///
    /// Accepts `path: &Path`. Returns `Some(PathBuf)` or `None`.
    fn canonicalize(&self, path: &Path) -> Option<PathBuf> {
        std::fs::canonicalize(path).ok()
    }

    /// Checks whether `path` exists via metadata without opening regular file contents.
    ///
    /// Accepts `path: &Path`. Returns `true` when `symlink_metadata` succeeds, else `false`.
    fn path_exists(&self, path: &Path) -> bool {
        std::fs::symlink_metadata(path).is_ok()
    }
}

/// Telemetry returned by an NVML backend for one enumerated NVIDIA device.
#[derive(Debug, Clone, PartialEq)]
pub struct NvmlDeviceTelemetry {
    /// Normalized PCI slot key (`domain:bus:dev.fn`), when available.
    pub pci_slot: Option<String>,
    /// PCI vendor ID (`0x10de`).
    pub vendor_id: Option<u16>,
    /// PCI device ID.
    pub device_id: Option<u16>,
    /// Device name reading.
    pub name: Reading<String>,
    /// Total VRAM bytes reading.
    pub vram_total_bytes: Reading<u64>,
    /// Used VRAM bytes reading.
    pub vram_used_bytes: Reading<u64>,
    /// Free VRAM bytes reading.
    pub vram_free_bytes: Reading<u64>,
    /// CUDA compute capability (`major.minor`) reading.
    pub compute_capability: Reading<String>,
    /// GPU compute utilization percentage reading.
    pub utilization_pct: Reading<f64>,
    /// Graphics clock MHz reading.
    pub clock_mhz: Reading<f64>,
    /// Memory clock MHz reading.
    pub mem_clock_mhz: Reading<f64>,
    /// Temperature Celsius reading.
    pub temp_c: Reading<f64>,
    /// Fan speed reading (Note: NVML reports percentage; RPM is read from hwmon when awake).
    pub fan_rpm: Reading<f64>,
    /// Power usage watts reading.
    pub power_w: Reading<f64>,
}

/// Injectable NVML query backend enabling safe dynamic loading on Linux and mock tests everywhere.
pub trait NvmlBackend {
    /// Queries live NVIDIA GPU telemetry without spawning subprocesses.
    ///
    /// Accepts `is_wsl2_with_dxg`, `at_unix_ms`, and `deadline`.
    /// Returns `Ok(Vec<NvmlDeviceTelemetry>)` on success or `Err(Reason)` when NVML is absent or
    /// initialization fails.
    fn query_devices(
        &self,
        is_wsl2_with_dxg: bool,
        at_unix_ms: u64,
        deadline: Instant,
    ) -> Result<Vec<NvmlDeviceTelemetry>, Reason>;
}

/// Parses a `0x`-prefixed or bare hexadecimal `u16` PCI ID string.
///
/// Accepts `text`. Returns `Some(u16)` on valid hexadecimal input, else `None`.
/// Performs no I/O and cannot fail.
pub fn parse_hex_u16(text: &str) -> Option<u16> {
    let trimmed = text.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    u16::from_str_radix(hex, 16).ok()
}

/// Parses a `0x`-prefixed or bare hexadecimal `u32` PCI class code string.
///
/// Accepts `text`. Returns `Some(u32)` on valid hexadecimal input, else `None`.
/// Performs no I/O and cannot fail.
pub fn parse_hex_u32(text: &str) -> Option<u32> {
    let trimmed = text.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    u32::from_str_radix(hex, 16).ok()
}

/// Extracts a `KEY=VALUE` entry from Linux sysfs `uevent` contents.
///
/// Accepts `uevent` text and target `key`. Returns `Some(&str)` for the first matching key,
/// or `None` when absent. Performs no I/O and cannot fail.
pub fn parse_uevent_value<'a>(uevent: &'a str, key: &str) -> Option<&'a str> {
    for line in uevent.lines() {
        if let Some((k, v)) = line.split_once('=')
            && k.trim() == key
        {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                return Some(trimmed);
            }
        }
    }
    None
}

/// Checks whether a sysfs path component looks like a PCI root bus (`pciXXXX:XX`).
///
/// Accepts `component`. Returns `true` when it starts with `"pci"` and contains `':'`.
/// Performs no I/O and cannot fail.
fn is_pci_root_bus_component(component: &str) -> bool {
    component.starts_with("pci") && component.contains(':')
}

/// Checks whether a sysfs path component looks like a PCI device address (`domain:bus:dev.fn`).
///
/// Accepts `component`. Returns `true` when it contains at least two colons and a dot.
/// Performs no I/O and cannot fail.
fn is_pci_bdf_component(component: &str) -> bool {
    component.matches(':').count() == 2 && component.contains('.')
}

/// Walks canonical Linux PCI ancestry from root bus through root port to its immediate child.
///
/// Accepts a canonical sysfs PCI device path (for example,
/// `/sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/0000:02:01.0/0000:03:00.0`).
/// Returns `Some(immediate_child_path)` pointing to the device immediately below the root port
/// (so switched GPUs such as Intel Arc read upstream bridge link attributes rather than the
/// internal endpoint), or `None` for root-bus integrated or C2C devices lacking a PCIe root port.
/// Performs no I/O and cannot fail.
pub fn resolve_pcie_downstream_link_dir(canonical_dev_path: &Path) -> Option<PathBuf> {
    let components: Vec<&std::ffi::OsStr> = canonical_dev_path.iter().collect();
    let root_bus_idx = components
        .iter()
        .position(|c| c.to_str().is_some_and(is_pci_root_bus_component))?;

    // Require at least two PCI BDF nodes after pciXXXX:XX:
    //   components[root_bus_idx + 1] = PCIe root port
    //   components[root_bus_idx + 2] = immediate child of the root port (GPU or upstream switch port)
    let root_port = components.get(root_bus_idx + 1)?.to_str()?;
    let immediate_child = components.get(root_bus_idx + 2)?.to_str()?;
    if !is_pci_bdf_component(root_port) || !is_pci_bdf_component(immediate_child) {
        return None;
    }

    let mut path = PathBuf::new();
    for comp in &components[..=root_bus_idx + 2] {
        path.push(comp);
    }
    Some(path)
}

/// Maps a 16-bit PCI vendor identifier to its canonical human-readable vendor name.
///
/// Accepts `vendor_id`. Returns `"NVIDIA"`, `"AMD"`, `"Intel"`, `"Apple"`, or `"Unknown"`.
/// Performs no I/O and cannot fail.
fn vendor_name_from_id(vendor_id: Option<u16>) -> String {
    match vendor_id {
        Some(UMA_VENDOR_NVIDIA) => "NVIDIA".to_string(),
        Some(PCI_VENDOR_AMD) => "AMD".to_string(),
        Some(PCI_VENDOR_INTEL) => "Intel".to_string(),
        Some(0x106b) => "Apple".to_string(),
        _ => "Unknown".to_string(),
    }
}

/// Reads PCIe link width and speed attributes from the resolved root-port-child sysfs directory.
///
/// Accepts `reader`, `canonical_dev_path`, and `at_unix_ms`.
/// Returns [`Reading::Available`] with computed [`crate::hardware::facts::PcieLinkFact`] when
/// root-port-child link attributes exist, or [`Reading::Unavailable`] with [`Reason::NotPresent`]
/// for root-bus integrated / C2C devices without PCIe links.
fn read_pcie_link_for_device(
    reader: &dyn SysfsReader,
    canonical_dev_path: &Path,
    at_unix_ms: u64,
) -> Reading<crate::hardware::facts::PcieLinkFact> {
    let prov = Provenance::observed("sysfs:pci_link", at_unix_ms);
    let Some(link_dir) = resolve_pcie_downstream_link_dir(canonical_dev_path) else {
        return Reading::unavailable(Reason::NotPresent, prov);
    };

    let cur_width = reader
        .read_text(&link_dir.join("current_link_width"))
        .and_then(|s| s.trim().parse::<u8>().ok());
    let max_width = reader
        .read_text(&link_dir.join("max_link_width"))
        .and_then(|s| s.trim().parse::<u8>().ok());
    let cur_speed = reader
        .read_text(&link_dir.join("current_link_speed"))
        .and_then(|s| parse_pcie_speed_gt_s(&s));
    let max_speed = reader
        .read_text(&link_dir.join("max_link_speed"))
        .and_then(|s| parse_pcie_speed_gt_s(&s));

    if cur_width.is_none() && max_width.is_none() && cur_speed.is_none() && max_speed.is_none() {
        return Reading::unavailable(Reason::NotPresent, prov);
    }

    let link = compute_pcie_link(None, None, cur_width, max_width, cur_speed, max_speed);
    let estimated = link.estimated;
    Reading::available(link, prov.with_estimated(estimated))
}

/// Reads Intel Arc discrete VRAM capacity from either `xe` tile files or `i915` `lmem_total_bytes`.
///
/// Accepts `reader`, `pci_dev_dir`, optional `drm_card_dir`, and `driver`.
/// Sums `tile*/physical_vram_size_bytes` once under `xe` or reads `lmem_total_bytes` under `i915`.
/// Returns `Some(total_bytes)` when discrete local VRAM is confirmed, else `None`.
fn read_intel_discrete_vram(
    reader: &dyn SysfsReader,
    pci_dev_dir: &Path,
    drm_card_dir: Option<&Path>,
    driver: Option<&str>,
) -> Option<u64> {
    if driver.is_some_and(|d| d.eq_ignore_ascii_case("xe")) {
        let (entries, _) = reader.read_dir_names(pci_dev_dir);
        let mut total = 0_u64;
        let mut found_tile = false;
        for entry in entries {
            if let Some(suffix) = entry.strip_prefix("tile")
                && !suffix.is_empty()
                && suffix.chars().all(|c| c.is_ascii_digit())
            {
                let vram_path = pci_dev_dir.join(&entry).join("physical_vram_size_bytes");
                if let Some(bytes) = reader
                    .read_text(&vram_path)
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    && bytes > 0
                {
                    total = total.saturating_add(bytes);
                    found_tile = true;
                }
            }
        }
        if found_tile && total > 0 {
            return Some(total);
        }
    }

    if let Some(card_dir) = drm_card_dir
        && let Some(bytes) = reader
            .read_text(&card_dir.join("lmem_total_bytes"))
            .and_then(|s| s.trim().parse::<u64>().ok())
        && bytes > 0
    {
        return Some(bytes);
    }

    if let Some(bytes) = reader
        .read_text(&pci_dev_dir.join("lmem_total_bytes"))
        .and_then(|s| s.trim().parse::<u64>().ok())
        && bytes > 0
    {
        return Some(bytes);
    }

    None
}

/// Checks whether a normalized PCI slot represents an Intel root integrated display (`0:00:02.0`).
///
/// Accepts `norm_slot`. Returns `true` for bus `00` device `02.0` on any domain, else `false`.
/// Performs no I/O and cannot fail.
fn is_intel_root_igpu_slot(norm_slot: &str) -> bool {
    norm_slot.ends_with(":00:02.0")
}

/// Constructs an unavailable placeholder [`GpuDeviceFact`] with consistent default reasons.
///
/// Accepts identity metadata and `default_reason`/`prov`. Returns an initialized [`GpuDeviceFact`].
/// Performs no I/O and cannot fail.
fn empty_gpu_fact(
    dedup_key: String,
    pci_slot: Option<String>,
    vendor_id: Option<u16>,
    device_id: Option<u16>,
    class: GpuClass,
    default_reason: Reason,
    prov: &Provenance,
) -> GpuDeviceFact {
    GpuDeviceFact {
        entity_id: String::new(),
        dedup_key,
        pci_slot,
        vendor_id,
        device_id,
        vendor_name: vendor_name_from_id(vendor_id),
        name: Reading::unavailable(default_reason, prov.clone()),
        class,
        pool_id: PoolId("host_ram".to_string()),
        driver: Reading::unavailable(default_reason, prov.clone()),
        runtime_status: Reading::unavailable(default_reason, prov.clone()),
        sleeping: false,
        pci_sleeping: false,
        vram_total_bytes: Reading::unavailable(default_reason, prov.clone()),
        vram_used_bytes: Reading::unavailable(default_reason, prov.clone()),
        vram_free_bytes: Reading::unavailable(default_reason, prov.clone()),
        gtt_total_bytes: Reading::unavailable(default_reason, prov.clone()),
        metal_recommended_max_bytes: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        compute_capability: Reading::unavailable(default_reason, prov.clone()),
        utilization_pct: Reading::unavailable(default_reason, prov.clone()),
        clock_mhz: Reading::unavailable(default_reason, prov.clone()),
        mem_clock_mhz: Reading::unavailable(default_reason, prov.clone()),
        temp_c: Reading::unavailable(default_reason, prov.clone()),
        fan_rpm: Reading::unavailable(default_reason, prov.clone()),
        power_w: Reading::unavailable(default_reason, prov.clone()),
        pcie_link: Reading::unavailable(default_reason, prov.clone()),
        is_mobile: false,
    }
}

/// Result returned by [`collect_linux_gpus_with_reader`].
#[derive(Debug, Clone)]
pub struct LinuxGpuCollection {
    /// Deduplicated GPU facts.
    pub gpus: Vec<GpuDeviceFact>,
    /// Normalized PCI slots detected as sleeping (used to gate hwmon sensor reads).
    pub sleeping_pci_slots: BTreeSet<String>,
    /// Non-fatal `(code, message)` warnings emitted during discovery.
    pub warnings: Vec<(String, String)>,
    /// True when sysfs DRM or PCI discovery hit the 256-entry cap.
    pub truncated: bool,
}

/// Collects Linux GPUs from sysfs PCI/DRM and optional NVML while enforcing strict anti-wake rules.
///
/// Accepts injectable `reader`, optional `nvml` backend, `is_wsl2_with_dxg`, `host`, `at_unix_ms`,
/// and `deadline`. Checks `runtime_status` and `power_state` BEFORE reading vendor VRAM/clock
/// attributes or initializing NVML, skips global NVML initialization whenever ANY NVIDIA PCI peer
/// is sleeping, supports GB10, AMD APU/discrete, Intel Arc (`xe`/`i915`), Asahi (`DRIVER=asahi`),
/// and WSL2 `/dev/dxg`, and deduplicates across sources by normalized PCI slot.
/// Returns [`LinuxGpuCollection`]. Never wakes sleeping GPUs and never spawns subprocesses.
pub fn collect_linux_gpus_with_reader(
    reader: &dyn SysfsReader,
    nvml: Option<&dyn NvmlBackend>,
    is_wsl2_with_dxg: bool,
    host: &HostIdentityFacts,
    at_unix_ms: u64,
    deadline: Instant,
) -> LinuxGpuCollection {
    let mut gpus: Vec<GpuDeviceFact> = Vec::new();
    let mut sleeping_pci_slots: BTreeSet<String> = BTreeSet::new();
    let mut warnings: Vec<(String, String)> = Vec::new();
    let mut truncated = false;
    let mut any_nvidia_sleeping_or_uncertain = false;
    let mut has_nvidia_pci = false;

    let sysfs_prov = Provenance::observed("sysfs:drm_pci", at_unix_ms);

    if Instant::now() >= deadline {
        return LinuxGpuCollection {
            gpus,
            sleeping_pci_slots,
            warnings,
            truncated,
        };
    }

    // Map canonical PCI slot -> DRM card path for Intel i915 / AMD DRM enrichment.
    let mut drm_card_by_slot: BTreeMap<String, PathBuf> = BTreeMap::new();
    let (drm_entries, drm_trunc) = reader.read_dir_names(Path::new("/sys/class/drm"));
    truncated |= drm_trunc;

    for name in drm_entries {
        if Instant::now() >= deadline {
            break;
        }
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let card_path = Path::new("/sys/class/drm").join(&name);
        let dev_path = card_path.join("device");

        // Check Asahi non-PCI platform DRM device (`DRIVER=asahi`, excluding `apple-drm`).
        let uevent = reader.read_text(&dev_path.join("uevent"));
        let driver = uevent
            .as_deref()
            .and_then(|u| parse_uevent_value(u, "DRIVER"))
            .map(str::to_string)
            .or_else(|| {
                reader
                    .read_link(&dev_path.join("driver"))
                    .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            });

        if driver
            .as_deref()
            .is_some_and(|d| d.eq_ignore_ascii_case("apple-drm"))
        {
            // Exclude display-only apple-drm nodes per ADR-002.
            continue;
        }

        if driver
            .as_deref()
            .is_some_and(|d| d.eq_ignore_ascii_case("asahi"))
        {
            let mut gpu = empty_gpu_fact(
                format!("asahi:{name}"),
                None,
                Some(0x106b),
                None,
                GpuClass::Unified,
                Reason::NotPresent,
                &sysfs_prov,
            );
            gpu.vendor_name = "Apple".to_string();
            gpu.name =
                Reading::available("Apple Silicon GPU (Asahi)".to_string(), sysfs_prov.clone());
            gpu.driver = Reading::available("asahi".to_string(), sysfs_prov.clone());
            gpu.pool_id = PoolId("unified".to_string());
            gpus.push(gpu);
            continue;
        }

        if let Some(slot_name) = reader
            .read_link(&dev_path)
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        {
            drm_card_by_slot.insert(normalize_pci_slot(&slot_name), card_path);
        }
    }

    // Enumerate PCI display/3D accelerators under /sys/bus/pci/devices (class 0x03xxxx).
    let (pci_entries, pci_trunc) = reader.read_dir_names(Path::new("/sys/bus/pci/devices"));
    truncated |= pci_trunc;
    if pci_trunc {
        // Truncated PCI inventory cannot guarantee no sleeping NVIDIA peer exists past the cap.
        any_nvidia_sleeping_or_uncertain = true;
    }

    for slot in pci_entries {
        if Instant::now() >= deadline {
            any_nvidia_sleeping_or_uncertain = true;
            break;
        }
        let dev_dir = Path::new("/sys/bus/pci/devices").join(&slot);
        let Some(class_code) = reader
            .read_text(&dev_dir.join("class"))
            .and_then(|s| parse_hex_u32(&s))
        else {
            continue;
        };
        if (class_code >> 16) != 0x03 {
            continue;
        }

        let vendor_id = reader
            .read_text(&dev_dir.join("vendor"))
            .and_then(|s| parse_hex_u16(&s));
        let device_id = reader
            .read_text(&dev_dir.join("device"))
            .and_then(|s| parse_hex_u16(&s));
        let norm_slot = normalize_pci_slot(&slot);

        // CRITICAL ANTI-WAKE GATE: inspect power/runtime_status and power_state FIRST.
        let runtime_status = reader
            .read_text(&dev_dir.join("power/runtime_status"))
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let power_state = reader
            .read_text(&dev_dir.join("power_state"))
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let sleeping = is_device_sleeping(runtime_status.as_deref(), power_state.as_deref());
        let confirmed_awake =
            is_device_confirmed_awake(runtime_status.as_deref(), power_state.as_deref());
        let nvidia_uncertain_power = vendor_id == Some(UMA_VENDOR_NVIDIA) && !confirmed_awake;

        if vendor_id == Some(UMA_VENDOR_NVIDIA) {
            has_nvidia_pci = true;
            if sleeping || !confirmed_awake {
                any_nvidia_sleeping_or_uncertain = true;
            }
        }
        if sleeping || nvidia_uncertain_power {
            sleeping_pci_slots.insert(norm_slot.clone());
        }

        let driver = reader
            .read_text(&dev_dir.join("uevent"))
            .as_deref()
            .and_then(|u| parse_uevent_value(u, "DRIVER"))
            .map(str::to_string)
            .or_else(|| {
                reader
                    .read_link(&dev_dir.join("driver"))
                    .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            });

        let default_reason = if sleeping || nvidia_uncertain_power {
            Reason::GpuSleeping
        } else {
            Reason::NotPresent
        };

        let mut gpu = empty_gpu_fact(
            norm_slot.clone(),
            Some(norm_slot.clone()),
            vendor_id,
            device_id,
            GpuClass::Unknown,
            default_reason,
            &sysfs_prov,
        );

        if let Some(drv) = &driver {
            gpu.driver = Reading::available(drv.clone(), sysfs_prov.clone());
        }
        if let Some(rt) = runtime_status.or(power_state) {
            gpu.runtime_status = Reading::available(rt, sysfs_prov.clone());
        }
        gpu.sleeping = sleeping;
        gpu.pci_sleeping = sleeping || nvidia_uncertain_power;

        // Classify static vendor/device identity before deciding safe awake reads.
        let is_gb10_dev =
            vendor_id == Some(UMA_VENDOR_NVIDIA) && device_id == Some(UMA_DEVICE_GB10);
        if is_gb10_dev {
            gpu.class = GpuClass::Unified;
            gpu.pool_id = PoolId("unified".to_string());
            gpu.name = Reading::available("NVIDIA GB10".to_string(), sysfs_prov.clone());
        }

        if sleeping || nvidia_uncertain_power {
            // Do NOT touch VRAM sysfs, PCIe link config space, or hwmon on a sleeping or uncertain-power GPU.
            if gpu.class == GpuClass::Unknown {
                gpu.class = match vendor_id {
                    Some(UMA_VENDOR_NVIDIA) => GpuClass::Discrete,
                    Some(PCI_VENDOR_INTEL) if is_intel_root_igpu_slot(&norm_slot) => {
                        GpuClass::Integrated
                    }
                    _ => GpuClass::Unknown,
                };
            }
            gpus.push(gpu);
            continue;
        }

        // Awake GPU: resolve canonical PCIe link dir from root port -> immediate child.
        let canonical_dev = reader
            .canonicalize(&dev_dir)
            .unwrap_or_else(|| dev_dir.clone());
        if !is_gb10_dev {
            gpu.pcie_link = read_pcie_link_for_device(reader, &canonical_dev, at_unix_ms);
        }

        match vendor_id {
            Some(PCI_VENDOR_AMD) => {
                let vram_total = reader
                    .read_text(&dev_dir.join("mem_info_vram_total"))
                    .and_then(|s| s.trim().parse::<u64>().ok());
                let vram_used = reader
                    .read_text(&dev_dir.join("mem_info_vram_used"))
                    .and_then(|s| s.trim().parse::<u64>().ok());
                let gtt_total = reader
                    .read_text(&dev_dir.join("mem_info_gtt_total"))
                    .and_then(|s| s.trim().parse::<u64>().ok());

                if let Some(total) = vram_total {
                    gpu.vram_total_bytes = Reading::available(total, sysfs_prov.clone());
                }
                if let Some(used) = vram_used {
                    gpu.vram_used_bytes = Reading::available(used, sysfs_prov.clone());
                    if let Some(total) = vram_total {
                        gpu.vram_free_bytes = Reading::available(
                            total.saturating_sub(used),
                            Provenance::derived("sysfs:amdgpu", at_unix_ms),
                        );
                    }
                }
                if let Some(gtt) = gtt_total {
                    gpu.gtt_total_bytes = Reading::available(gtt, sysfs_prov.clone());
                }

                // Distinguish integrated AMD APU (small carveout + GTT or root-attached iGPU)
                // from discrete AMD VRAM GPUs.
                let has_pcie_root_port = resolve_pcie_downstream_link_dir(&canonical_dev).is_some();
                gpu.class = match (vram_total, gtt_total) {
                    (Some(vram), Some(gtt))
                        if vram > 0
                            && gtt > 0
                            && (vram < MIN_DISCRETE_VRAM_BYTES
                                || (!has_pcie_root_port && gtt > vram)) =>
                    {
                        GpuClass::IntegratedApu
                    }
                    (Some(vram), _) if vram >= MIN_DISCRETE_VRAM_BYTES => GpuClass::Discrete,
                    (_, Some(gtt)) if gtt > 0 => GpuClass::IntegratedApu,
                    _ => GpuClass::Unknown,
                };
            }
            Some(PCI_VENDOR_INTEL) => {
                let drm_card = drm_card_by_slot.get(&norm_slot).map(PathBuf::as_path);
                let discrete_vram =
                    read_intel_discrete_vram(reader, &dev_dir, drm_card, driver.as_deref());
                if let Some(vram) = discrete_vram {
                    gpu.class = GpuClass::Discrete;
                    gpu.vram_total_bytes = Reading::available(vram, sysfs_prov.clone());
                } else if is_intel_root_igpu_slot(&norm_slot) {
                    gpu.class = GpuClass::Integrated;
                } else {
                    gpu.class = GpuClass::Unknown;
                }
            }
            Some(UMA_VENDOR_NVIDIA) if !is_gb10_dev => {
                gpu.class = GpuClass::Discrete;
            }
            _ => {}
        }

        gpus.push(gpu);
    }

    // NVML enrichment gate:
    // 1. NEVER initialize NVML if ANY NVIDIA PCI peer is sleeping, has uncertain power state, or
    //    PCI inventory was truncated/incomplete (global init can wake sleeping peers).
    // 2. Run NVML only when an awake NVIDIA PCI device is present or WSL2 `/dev/dxg` is present.
    let should_query_nvml = !any_nvidia_sleeping_or_uncertain
        && (has_nvidia_pci || is_wsl2_with_dxg || is_linux_gb10_facts(host, &gpus))
        && Instant::now() < deadline;

    if any_nvidia_sleeping_or_uncertain {
        let skipped_reason = Reason::GpuSleeping;
        for gpu in &mut gpus {
            if gpu.vendor_id == Some(UMA_VENDOR_NVIDIA) {
                for r in [
                    &mut gpu.vram_total_bytes,
                    &mut gpu.vram_used_bytes,
                    &mut gpu.vram_free_bytes,
                ] {
                    if r.reason() == Some(Reason::NotPresent) {
                        *r = Reading::unavailable(skipped_reason, sysfs_prov.clone());
                    }
                }
                if gpu.compute_capability.reason() == Some(Reason::NotPresent) {
                    gpu.compute_capability =
                        Reading::unavailable(skipped_reason, sysfs_prov.clone());
                }
                for r in [
                    &mut gpu.utilization_pct,
                    &mut gpu.clock_mhz,
                    &mut gpu.mem_clock_mhz,
                    &mut gpu.temp_c,
                    &mut gpu.fan_rpm,
                    &mut gpu.power_w,
                ] {
                    if r.reason() == Some(Reason::NotPresent) {
                        *r = Reading::unavailable(skipped_reason, sysfs_prov.clone());
                    }
                }
            }
        }
        let reason_detail = if pci_trunc {
            "Skipped NVML initialization because PCI inventory was truncated and sleeping NVIDIA peers cannot be ruled out."
        } else {
            "Skipped NVML initialization because an NVIDIA PCI peer is suspended, in D3cold, or has unconfirmed power state."
        };
        warnings.push((
            "nvml_skipped_sleeping_peer".to_string(),
            reason_detail.to_string(),
        ));
    } else if should_query_nvml && let Some(backend) = nvml {
        match backend.query_devices(is_wsl2_with_dxg, at_unix_ms, deadline) {
            Ok(nvml_devs) => {
                let nvml_prov = Provenance::observed("nvml", at_unix_ms);
                for dev in nvml_devs {
                    let dedup_key = dev
                        .pci_slot
                        .as_deref()
                        .map(normalize_pci_slot)
                        .unwrap_or_else(|| format!("nvml:{}", gpus.len()));
                    let is_gb10_row = (dev.vendor_id == Some(UMA_VENDOR_NVIDIA)
                        && dev.device_id == Some(UMA_DEVICE_GB10))
                        || dev
                            .name
                            .value()
                            .is_some_and(|n| n.to_ascii_lowercase().contains("gb10"));
                    let is_mobile = dev.name.value().is_some_and(|n| is_mobile_gpu_name(n));

                    let mut gpu = empty_gpu_fact(
                        dedup_key,
                        dev.pci_slot.map(|s| normalize_pci_slot(&s)),
                        dev.vendor_id.or(Some(UMA_VENDOR_NVIDIA)),
                        dev.device_id,
                        if is_gb10_row {
                            GpuClass::Unified
                        } else {
                            GpuClass::Discrete
                        },
                        Reason::NotPresent,
                        &nvml_prov,
                    );
                    gpu.vendor_name = "NVIDIA".to_string();
                    gpu.name = dev.name;
                    gpu.driver = Reading::available("nvidia".to_string(), nvml_prov.clone());
                    gpu.vram_total_bytes = dev.vram_total_bytes;
                    gpu.vram_used_bytes = dev.vram_used_bytes;
                    gpu.vram_free_bytes = dev.vram_free_bytes;
                    gpu.compute_capability = dev.compute_capability;
                    gpu.utilization_pct = dev.utilization_pct;
                    gpu.clock_mhz = dev.clock_mhz;
                    gpu.mem_clock_mhz = dev.mem_clock_mhz;
                    gpu.temp_c = dev.temp_c;
                    gpu.fan_rpm = dev.fan_rpm;
                    gpu.power_w = dev.power_w;
                    gpu.is_mobile = is_mobile;
                    gpus.push(gpu);
                }
            }
            Err(Reason::ToolMissing) => {
                // NVML absent is an ordinary optional degradation on non-NVIDIA or driverless hosts.
            }
            Err(reason) => {
                warnings.push((
                    "nvml_unavailable".to_string(),
                    format!("NVML query degraded ({}).", reason.as_str()),
                ));
            }
        }
    }

    let gpus = deduplicate_gpus(gpus);
    LinuxGpuCollection {
        gpus,
        sleeping_pci_slots,
        warnings,
        truncated,
    }
}

/// Live dynamic NVML loader using `libc::dlopen` + `libc::dlsym` with RAII shutdown/unload.
#[cfg(target_os = "linux")]
pub struct DynamicNvmlLoader;

#[cfg(target_os = "linux")]
mod nvml_ffi {
    use super::{NvmlBackend, NvmlDeviceTelemetry};
    use crate::hardware::classify::normalize_pci_slot;
    use crate::hardware::facts::{Provenance, Reading, Reason};
    use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
    use std::time::Instant;

    /// NVML return code: success.
    const NVML_SUCCESS: c_int = 0;
    /// NVML return code: feature not supported on this device (for example, GB10 UMA memory query).
    const NVML_ERROR_NOT_SUPPORTED: c_int = 3;
    /// NVML return code: permission denied.
    const NVML_ERROR_NO_PERMISSION: c_int = 4;
    /// NVML temperature sensor selector: GPU die temperature.
    const NVML_TEMPERATURE_GPU: c_uint = 0;
    /// NVML clock domain selector: graphics clock.
    const NVML_CLOCK_GRAPHICS: c_uint = 0;
    /// NVML clock domain selector: memory clock.
    const NVML_CLOCK_MEM: c_uint = 2;

    /// Opaque NVML device handle pointer.
    type NvmlDevice = *mut c_void;

    /// ABI layout matching `nvmlMemory_t`.
    #[repr(C)]
    #[derive(Default)]
    struct NvmlMemory {
        total: u64,
        free: u64,
        used: u64,
    }

    /// ABI layout matching `nvmlUtilization_t`.
    #[repr(C)]
    #[derive(Default)]
    struct NvmlUtilization {
        gpu: c_uint,
        memory: c_uint,
    }

    /// ABI layout matching `nvmlPciInfo_t` (for `nvmlDeviceGetPciInfo_v3`).
    #[repr(C)]
    struct NvmlPciInfo {
        bus_id_legacy: [c_char; 16],
        domain: c_uint,
        bus: c_uint,
        device: c_uint,
        pci_device_id: c_uint,
        pci_sub_system_id: c_uint,
        bus_id: [c_char; 32],
    }

    impl Default for NvmlPciInfo {
        /// Zero-initializes an [`NvmlPciInfo`] buffer.
        ///
        /// Accepts no arguments. Returns a zeroed [`NvmlPciInfo`]. Cannot fail.
        fn default() -> Self {
            Self {
                bus_id_legacy: [0; 16],
                domain: 0,
                bus: 0,
                device: 0,
                pci_device_id: 0,
                pci_sub_system_id: 0,
                bus_id: [0; 32],
            }
        }
    }

    type FnInit = unsafe extern "C" fn() -> c_int;
    type FnShutdown = unsafe extern "C" fn() -> c_int;
    type FnGetCount = unsafe extern "C" fn(*mut c_uint) -> c_int;
    type FnGetHandle = unsafe extern "C" fn(c_uint, *mut NvmlDevice) -> c_int;
    type FnGetName = unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> c_int;
    type FnGetPciInfo = unsafe extern "C" fn(NvmlDevice, *mut NvmlPciInfo) -> c_int;
    type FnGetMemoryInfo = unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> c_int;
    type FnGetUtil = unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> c_int;
    type FnGetClock = unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> c_int;
    type FnGetTemp = unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> c_int;
    type FnGetPower = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> c_int;
    type FnGetComputeCap = unsafe extern "C" fn(NvmlDevice, *mut c_int, *mut c_int) -> c_int;

    /// Scoped RAII guard guaranteeing `nvmlShutdown()` and `dlclose()` run on every exit path.
    struct NvmlLibGuard {
        handle: *mut c_void,
        shutdown_fn: Option<FnShutdown>,
        initialized: bool,
    }

    impl Drop for NvmlLibGuard {
        /// Shuts down NVML if initialized and unloads `libnvidia-ml.so.1` cleanly.
        ///
        /// Accepts `&mut self`. Returns `()`. Never panics.
        fn drop(&mut self) {
            if self.initialized
                && let Some(shutdown) = self.shutdown_fn
            {
                // SAFETY: `shutdown` was resolved from `self.handle`, which remains open until below.
                let _ = unsafe { shutdown() };
            }
            if !self.handle.is_null() {
                // SAFETY: `self.handle` was returned by `libc::dlopen` and is closed exactly once here.
                let _ = unsafe { libc::dlclose(self.handle) };
                self.handle = std::ptr::null_mut();
            }
        }
    }

    /// Resolves an optional raw symbol pointer from an open `dlopen` library handle.
    ///
    /// Accepts `lib` handle and NUL-terminated `sym`. Returns `Some(*mut c_void)` when non-null,
    /// else `None`.
    fn load_raw_sym(lib: *mut c_void, sym: &CStr) -> Option<*mut c_void> {
        // SAFETY: `lib` is a valid `dlopen` handle and `sym` is a valid NUL-terminated C string.
        let ptr = unsafe { libc::dlsym(lib, sym.as_ptr()) };
        if ptr.is_null() { None } else { Some(ptr) }
    }

    /// Converts an NVML C return code into a structured [`Reason`].
    ///
    /// Accepts `rc: c_int`. Returns the corresponding [`Reason`]. Cannot fail.
    fn map_nvml_err(rc: c_int) -> Reason {
        match rc {
            NVML_ERROR_NOT_SUPPORTED => Reason::NotPresent,
            NVML_ERROR_NO_PERMISSION => Reason::PermissionDenied,
            _ => Reason::InvalidData,
        }
    }

    /// Returns the ordered trusted search paths for `libnvidia-ml.so.1` on this architecture.
    ///
    /// Accepts `is_wsl2_with_dxg`. Returns static candidate library paths checked before soname
    /// fallback. Cannot fail.
    fn trusted_nvml_paths(is_wsl2_with_dxg: bool) -> Vec<&'static str> {
        let mut paths = Vec::new();
        if is_wsl2_with_dxg {
            paths.push("/usr/lib/wsl/lib/libnvidia-ml.so.1");
        }
        #[cfg(target_arch = "aarch64")]
        {
            paths.push("/usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1");
        }
        #[cfg(target_arch = "x86_64")]
        {
            paths.push("/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1");
        }
        paths.push("/usr/lib64/libnvidia-ml.so.1");
        paths.push("/usr/lib/libnvidia-ml.so.1");
        paths.push("libnvidia-ml.so.1");
        paths
    }

    impl NvmlBackend for super::DynamicNvmlLoader {
        /// Dynamically loads `libnvidia-ml.so.1`, resolves symbols independently, queries devices,
        /// and shuts down/unloads via RAII guard before returning.
        ///
        /// Accepts `is_wsl2_with_dxg`, `at_unix_ms`, and `deadline`.
        /// Returns `Ok(Vec<NvmlDeviceTelemetry>)` or `Err(Reason)`.
        fn query_devices(
            &self,
            is_wsl2_with_dxg: bool,
            at_unix_ms: u64,
            deadline: Instant,
        ) -> Result<Vec<NvmlDeviceTelemetry>, Reason> {
            if Instant::now() >= deadline {
                return Err(Reason::InstantBudgetSkipped);
            }

            let mut handle: *mut c_void = std::ptr::null_mut();
            for candidate in trusted_nvml_paths(is_wsl2_with_dxg) {
                let Ok(c_path) = CString::new(candidate) else {
                    continue;
                };
                // SAFETY: `c_path` is a valid NUL-terminated path and flags use local symbol scope.
                let opened =
                    unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
                if !opened.is_null() {
                    handle = opened;
                    break;
                }
            }
            if handle.is_null() {
                return Err(Reason::ToolMissing);
            }

            let shutdown_fn: Option<FnShutdown> = load_raw_sym(handle, c"nvmlShutdown")
                .map(|p| unsafe { std::mem::transmute::<*mut c_void, FnShutdown>(p) });
            let mut guard = NvmlLibGuard {
                handle,
                shutdown_fn,
                initialized: false,
            };

            let Some(init_ptr) = load_raw_sym(guard.handle, c"nvmlInit_v2")
                .or_else(|| load_raw_sym(guard.handle, c"nvmlInit"))
            else {
                return Err(Reason::ToolMissing);
            };
            // SAFETY: symbol signature matches NVML C ABI `nvmlReturn_t nvmlInit_v2(void)`.
            let init_fn: FnInit = unsafe { std::mem::transmute::<*mut c_void, FnInit>(init_ptr) };
            let rc = unsafe { init_fn() };
            if rc != NVML_SUCCESS {
                return Err(map_nvml_err(rc));
            }
            guard.initialized = true;

            let Some(count_ptr) = load_raw_sym(guard.handle, c"nvmlDeviceGetCount_v2")
                .or_else(|| load_raw_sym(guard.handle, c"nvmlDeviceGetCount"))
            else {
                return Err(Reason::ToolMissing);
            };
            let Some(handle_ptr) = load_raw_sym(guard.handle, c"nvmlDeviceGetHandleByIndex_v2")
                .or_else(|| load_raw_sym(guard.handle, c"nvmlDeviceGetHandleByIndex"))
            else {
                return Err(Reason::ToolMissing);
            };
            // SAFETY: symbol signatures match NVML C ABI.
            let get_count: FnGetCount =
                unsafe { std::mem::transmute::<*mut c_void, FnGetCount>(count_ptr) };
            let get_handle: FnGetHandle =
                unsafe { std::mem::transmute::<*mut c_void, FnGetHandle>(handle_ptr) };

            let get_name: Option<FnGetName> = load_raw_sym(guard.handle, c"nvmlDeviceGetName")
                .map(|p| unsafe { std::mem::transmute::<*mut c_void, FnGetName>(p) });
            let get_pci: Option<FnGetPciInfo> =
                load_raw_sym(guard.handle, c"nvmlDeviceGetPciInfo_v3")
                    .or_else(|| load_raw_sym(guard.handle, c"nvmlDeviceGetPciInfo_v2"))
                    .map(|p| unsafe { std::mem::transmute::<*mut c_void, FnGetPciInfo>(p) });
            let get_mem: Option<FnGetMemoryInfo> =
                load_raw_sym(guard.handle, c"nvmlDeviceGetMemoryInfo")
                    .map(|p| unsafe { std::mem::transmute::<*mut c_void, FnGetMemoryInfo>(p) });
            let get_util: Option<FnGetUtil> =
                load_raw_sym(guard.handle, c"nvmlDeviceGetUtilizationRates")
                    .map(|p| unsafe { std::mem::transmute::<*mut c_void, FnGetUtil>(p) });
            let get_clock: Option<FnGetClock> =
                load_raw_sym(guard.handle, c"nvmlDeviceGetClockInfo")
                    .map(|p| unsafe { std::mem::transmute::<*mut c_void, FnGetClock>(p) });
            let get_temp: Option<FnGetTemp> =
                load_raw_sym(guard.handle, c"nvmlDeviceGetTemperature")
                    .map(|p| unsafe { std::mem::transmute::<*mut c_void, FnGetTemp>(p) });
            let get_power: Option<FnGetPower> =
                load_raw_sym(guard.handle, c"nvmlDeviceGetPowerUsage")
                    .map(|p| unsafe { std::mem::transmute::<*mut c_void, FnGetPower>(p) });
            let get_cc: Option<FnGetComputeCap> =
                load_raw_sym(guard.handle, c"nvmlDeviceGetCudaComputeCapability")
                    .map(|p| unsafe { std::mem::transmute::<*mut c_void, FnGetComputeCap>(p) });

            let mut count: c_uint = 0;
            let rc = unsafe { get_count(&mut count) };
            if rc != NVML_SUCCESS {
                return Err(map_nvml_err(rc));
            }
            let capped = count.min(crate::hardware::linux::MAX_DEVICES_PER_FAMILY as c_uint);
            let prov = Provenance::observed("nvml", at_unix_ms);
            let mut results = Vec::new();

            for idx in 0..capped {
                if idx > 0 && Instant::now() >= deadline {
                    break;
                }
                let mut dev: NvmlDevice = std::ptr::null_mut();
                if unsafe { get_handle(idx, &mut dev) } != NVML_SUCCESS || dev.is_null() {
                    continue;
                }

                let name = if let Some(f) = get_name {
                    let mut buf = [0 as c_char; 96];
                    let rc = unsafe { f(dev, buf.as_mut_ptr(), buf.len() as c_uint) };
                    if rc == NVML_SUCCESS {
                        buf[buf.len() - 1] = 0;
                        // SAFETY: `buf` is guaranteed NUL-terminated.
                        let s = unsafe { CStr::from_ptr(buf.as_ptr()) }
                            .to_string_lossy()
                            .trim()
                            .to_string();
                        if s.is_empty() {
                            Reading::unavailable(Reason::InvalidData, prov.clone())
                        } else {
                            Reading::available(s, prov.clone())
                        }
                    } else {
                        Reading::unavailable(map_nvml_err(rc), prov.clone())
                    }
                } else {
                    Reading::unavailable(Reason::ToolMissing, prov.clone())
                };

                let (pci_slot, vendor_id, device_id) = if let Some(f) = get_pci {
                    let mut info = NvmlPciInfo::default();
                    if unsafe { f(dev, &mut info) } == NVML_SUCCESS {
                        info.bus_id[info.bus_id.len() - 1] = 0;
                        // SAFETY: `info.bus_id` is NUL-terminated.
                        let raw_bus = unsafe { CStr::from_ptr(info.bus_id.as_ptr()) }
                            .to_string_lossy()
                            .trim()
                            .to_string();
                        let slot = if raw_bus.is_empty() {
                            Some(format!(
                                "{:x}:{:02x}:{:02x}.0",
                                info.domain, info.bus, info.device
                            ))
                        } else {
                            Some(normalize_pci_slot(&raw_bus))
                        };
                        let vid = (info.pci_device_id & 0xffff) as u16;
                        let did = ((info.pci_device_id >> 16) & 0xffff) as u16;
                        (slot, (vid != 0).then_some(vid), (did != 0).then_some(did))
                    } else {
                        (None, Some(0x10de), None)
                    }
                } else {
                    (None, Some(0x10de), None)
                };

                let (vram_total_bytes, vram_used_bytes, vram_free_bytes) = if let Some(f) = get_mem
                {
                    let mut mem = NvmlMemory::default();
                    let rc = unsafe { f(dev, &mut mem) };
                    if rc == NVML_SUCCESS {
                        (
                            Reading::available(mem.total, prov.clone()),
                            Reading::available(mem.used, prov.clone()),
                            Reading::available(mem.free, prov.clone()),
                        )
                    } else {
                        let reason = map_nvml_err(rc);
                        (
                            Reading::unavailable(reason, prov.clone()),
                            Reading::unavailable(reason, prov.clone()),
                            Reading::unavailable(reason, prov.clone()),
                        )
                    }
                } else {
                    (
                        Reading::unavailable(Reason::ToolMissing, prov.clone()),
                        Reading::unavailable(Reason::ToolMissing, prov.clone()),
                        Reading::unavailable(Reason::ToolMissing, prov.clone()),
                    )
                };

                let compute_capability = if let Some(f) = get_cc {
                    let mut major: c_int = 0;
                    let mut minor: c_int = 0;
                    let rc = unsafe { f(dev, &mut major, &mut minor) };
                    if rc == NVML_SUCCESS && major > 0 && minor >= 0 {
                        Reading::available(format!("{major}.{minor}"), prov.clone())
                    } else if rc == NVML_SUCCESS {
                        Reading::unavailable(Reason::InvalidData, prov.clone())
                    } else {
                        Reading::unavailable(map_nvml_err(rc), prov.clone())
                    }
                } else {
                    Reading::unavailable(Reason::ToolMissing, prov.clone())
                };

                let utilization_pct = if let Some(f) = get_util {
                    let mut util = NvmlUtilization::default();
                    let rc = unsafe { f(dev, &mut util) };
                    if rc == NVML_SUCCESS && util.gpu <= 100 {
                        Reading::available(f64::from(util.gpu), prov.clone())
                    } else if rc == NVML_SUCCESS {
                        Reading::unavailable(Reason::InvalidData, prov.clone())
                    } else {
                        Reading::unavailable(map_nvml_err(rc), prov.clone())
                    }
                } else {
                    Reading::unavailable(Reason::ToolMissing, prov.clone())
                };

                let clock_mhz = if let Some(f) = get_clock {
                    let mut mhz: c_uint = 0;
                    let rc = unsafe { f(dev, NVML_CLOCK_GRAPHICS, &mut mhz) };
                    if rc == NVML_SUCCESS {
                        Reading::available(f64::from(mhz), prov.clone())
                    } else {
                        Reading::unavailable(map_nvml_err(rc), prov.clone())
                    }
                } else {
                    Reading::unavailable(Reason::ToolMissing, prov.clone())
                };

                let mem_clock_mhz = if let Some(f) = get_clock {
                    let mut mhz: c_uint = 0;
                    let rc = unsafe { f(dev, NVML_CLOCK_MEM, &mut mhz) };
                    if rc == NVML_SUCCESS {
                        Reading::available(f64::from(mhz), prov.clone())
                    } else {
                        Reading::unavailable(map_nvml_err(rc), prov.clone())
                    }
                } else {
                    Reading::unavailable(Reason::ToolMissing, prov.clone())
                };

                let temp_c = if let Some(f) = get_temp {
                    let mut temp: c_uint = 0;
                    let rc = unsafe { f(dev, NVML_TEMPERATURE_GPU, &mut temp) };
                    if rc == NVML_SUCCESS && temp <= 200 {
                        Reading::available(f64::from(temp), prov.clone())
                    } else if rc == NVML_SUCCESS {
                        Reading::unavailable(Reason::InvalidData, prov.clone())
                    } else {
                        Reading::unavailable(map_nvml_err(rc), prov.clone())
                    }
                } else {
                    Reading::unavailable(Reason::ToolMissing, prov.clone())
                };

                let power_w = if let Some(f) = get_power {
                    let mut mw: c_uint = 0;
                    let rc = unsafe { f(dev, &mut mw) };
                    if rc == NVML_SUCCESS {
                        Reading::available(f64::from(mw) / 1000.0, prov.clone())
                    } else {
                        Reading::unavailable(map_nvml_err(rc), prov.clone())
                    }
                } else {
                    Reading::unavailable(Reason::ToolMissing, prov.clone())
                };

                results.push(NvmlDeviceTelemetry {
                    pci_slot,
                    vendor_id,
                    device_id,
                    name,
                    vram_total_bytes,
                    vram_used_bytes,
                    vram_free_bytes,
                    compute_capability,
                    utilization_pct,
                    clock_mhz,
                    mem_clock_mhz,
                    temp_c,
                    fan_rpm: Reading::unavailable(Reason::NotPresent, prov.clone()),
                    power_w,
                });
            }

            Ok(results)
        }
    }
}
