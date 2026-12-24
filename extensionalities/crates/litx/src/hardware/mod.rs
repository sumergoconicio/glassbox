//! Module: glassbox-cli unified passive hardware acquisition facade.
//! File: hardware/mod.rs.
//! Responsibility: Expose shared hardware facts, classification, platform providers, and bounded passive `collect()` shared by `sysinfo` and `calc::probe`.

pub mod classify;
pub mod facts;
pub mod linux;
pub mod macos;
pub mod windows;

#[allow(unused_imports)]
pub use classify::{
    ProbeSnapshot, classify_net_interface, classify_pools, compute_pcie_link, deduplicate_gpus,
    is_apple_silicon_host, is_linux_gb10_facts, is_linux_gb10_uma, normalize_pci_slot,
    validate_link_speed_mbps,
};
pub use facts::*;
#[allow(unused_imports)]
pub use linux::{
    CgroupMount, CgroupMountKind, parse_cgroup_limit, parse_cgroup_mounts_from_mountinfo,
    parse_nvidia_smi_csv, parse_proc_meminfo, resolve_linux_cgroup_memory_limit_with_mountinfo,
};

use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Acquisition mode governing whether only passive instant probes, paired sampled probes, or legacy calc behavior applies.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)]
pub enum CollectMode {
    /// Passive instant snapshot: zero sleeps, zero subprocesses, zero remote stats, zero GPU wakeups.
    Instant,
    /// Paired or watched sampling session allowing bounded opt-in probes and raw process retention for delta joins.
    Sampled,
    /// Legacy calculator probe mode preserving explicit disk probe path targeting.
    LegacyCalc {
        /// Optional filesystem path whose free space should be checked.
        disk_probe_path: Option<PathBuf>,
    },
}

/// Boolean capability mask controlling which hardware families [`collect`] inspects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub struct FamilyMask {
    /// Collect host identity, OS release, boot ID, and uptime.
    pub host: bool,
    /// Collect CPU model, topology, clocks, tick counters, and load average.
    pub cpu: bool,
    /// Collect physical/OS memory, cgroup caps, swap, ZFS ARC, PSI, and SMBIOS DIMMs.
    pub memory: bool,
    /// Collect deduplicated GPU devices across all vendors.
    pub gpu: bool,
    /// Inspect PCI/DRM GPU sleep status to gate hwmon probes even if GPU metrics are deselected.
    pub gpu_sleep_check: bool,
    /// Collect verified local filesystem mounts and block-device I/O counters.
    pub disk: bool,
    /// Collect local network interfaces, addresses, gateways, and link speeds.
    pub net: bool,
    /// Collect active and inactive RDMA (RoCE / InfiniBand) HCA ports.
    pub rdma: bool,
    /// Collect temperature sensors.
    pub temp: bool,
    /// Collect fan tachometer sensors.
    pub fan: bool,
    /// Collect scoped power and energy meters.
    pub power: bool,
    /// Collect local battery telemetry.
    pub battery: bool,
    /// Opt-in top-N process inventory (`--top 1..=100`); `None` on plain passive runs.
    pub top_processes: Option<usize>,
    /// Opt-in listening TCP and bound unconnected UDP socket walk (`--ports`); `false` on plain runs.
    pub ports: bool,
    /// Opt-in read-only local firewall posture without `sudo` (`--firewall`); `false` on plain runs.
    pub firewall: bool,
    /// Opt-in public external IP lookup (`--external-ip`); `false` on plain runs.
    pub external_ip: bool,
}

impl FamilyMask {
    /// Returns a [`FamilyMask`] enabling all passive instant hardware families with every opt-in probe disabled.
    ///
    /// Accepts no arguments. Returns a [`FamilyMask`] with passive families `true` and all opt-in probes off.
    /// Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub fn all_instant() -> Self {
        Self {
            host: true,
            cpu: true,
            memory: true,
            gpu: true,
            gpu_sleep_check: true,
            disk: true,
            net: true,
            rdma: true,
            temp: true,
            fan: true,
            power: true,
            battery: true,
            top_processes: None,
            ports: false,
            firewall: false,
            external_ip: false,
        }
    }

    /// Returns a [`FamilyMask`] with every hardware family disabled.
    ///
    /// Accepts no arguments. Returns a [`FamilyMask`] with every field set to `false`/`None`.
    /// Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub fn empty() -> Self {
        Self {
            host: false,
            cpu: false,
            memory: false,
            gpu: false,
            gpu_sleep_check: false,
            disk: false,
            net: false,
            rdma: false,
            temp: false,
            fan: false,
            power: false,
            battery: false,
            top_processes: None,
            ports: false,
            firewall: false,
            external_ip: false,
        }
    }
}

/// Collection request specifying acquisition mode, active capability families, and optional disk target.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)]
pub struct Request {
    /// Collection mode (`Instant`, `Sampled`, or `LegacyCalc`).
    pub mode: CollectMode,
    /// Capability family mask restricting which OS providers run.
    pub families: FamilyMask,
    /// Optional target path for disk free-space probing.
    pub disk_probe_path: Option<PathBuf>,
}

impl Request {
    /// Builds an [`CollectMode::Instant`] request for the specified `families` mask.
    ///
    /// Accepts `families: FamilyMask`. Returns a [`Request`] with `disk_probe_path = None`.
    /// Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub fn instant(families: FamilyMask) -> Self {
        Self {
            mode: CollectMode::Instant,
            families,
            disk_probe_path: None,
        }
    }

    /// Builds an [`CollectMode::Sampled`] request for the specified `families` mask.
    ///
    /// Accepts `families: FamilyMask`. Returns a [`Request`] with `mode = CollectMode::Sampled`.
    /// Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub fn sampled(families: FamilyMask) -> Self {
        Self {
            mode: CollectMode::Sampled,
            families,
            disk_probe_path: None,
        }
    }

    /// Builds an [`CollectMode::Instant`] request with all passive families enabled.
    ///
    /// Accepts no arguments. Returns a [`Request`] with [`FamilyMask::all_instant`].
    /// Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub fn all_instant() -> Self {
        Self::instant(FamilyMask::all_instant())
    }
}

/// Returns the current wall-clock timestamp in Unix epoch milliseconds.
///
/// Accepts no arguments. Returns `u64` milliseconds since 1970-01-01T00:00:00Z (`0` if system
/// clock precedes the Unix epoch). Cannot panic.
fn current_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| u64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}

/// Collects passive local hardware [`Facts`] honoring `request.families` and `deadline`.
///
/// Accepts `request: &Request` and monotonic `deadline: Instant`.
/// Immediately returns [`Reason::InstantBudgetSkipped`] facts when `deadline` has already elapsed
/// without touching any OS provider. On live platforms, dispatches to the target OS collector
/// without sleeping, spawning subprocesses, walking `/proc/<pid>`, opening outbound sockets,
/// stat-ing remote mounts, or waking sleeping GPUs. Returns [`Facts`]. Cannot panic.
#[allow(dead_code)]
pub fn collect(request: &Request, deadline: Instant) -> Facts {
    let start = Instant::now();
    let at_unix_ms = current_unix_ms();

    if start >= deadline {
        let prov = Provenance::observed("hardware:budget", at_unix_ms);
        let mut skipped = Facts::empty(
            at_unix_ms,
            std::env::consts::OS,
            std::env::consts::ARCH,
            Reason::InstantBudgetSkipped,
            &prov,
        );
        skipped.warnings.push((
            "instant_budget_skipped".to_string(),
            "Instant collection budget was already exhausted before provider entry.".to_string(),
        ));
        skipped.monotonic_elapsed_ms = 0;
        return skipped;
    }

    #[cfg(target_os = "linux")]
    let mut facts = linux::collect_linux(request, deadline, start, at_unix_ms);

    #[cfg(target_os = "macos")]
    let mut facts = macos::collect_macos(request, deadline, start, at_unix_ms);

    #[cfg(target_os = "windows")]
    let mut facts = windows::collect_windows(request, deadline, start, at_unix_ms);

    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    let mut facts = {
        let prov = Provenance::observed("hardware:unsupported", at_unix_ms);
        let mut facts = Facts::empty(
            at_unix_ms,
            std::env::consts::OS,
            std::env::consts::ARCH,
            Reason::UnsupportedOs,
            &prov,
        );
        facts.monotonic_elapsed_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
        facts
    };

    // Opt-in public external IP lookup runs strictly when `--external-ip` was requested.
    if request.families.external_ip {
        let ext_prov = Provenance::observed("net_policy:api.ipify.org", at_unix_ms);
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            facts.external_ip = Some(Reading::unavailable(Reason::InstantBudgetSkipped, ext_prov));
        } else {
            match crate::calc::net_policy::fetch_external_ip_sync(remaining) {
                Ok(ip) => {
                    facts.external_ip = Some(Reading::available(ip, ext_prov));
                }
                Err(policy_err) => {
                    let reason = match policy_err.code {
                        "timeout" => Reason::SensorTimeout,
                        "policy_denied" | "response_too_large" | "invalid_response" => {
                            Reason::InvalidData
                        }
                        _ => Reason::NotPresent,
                    };
                    facts
                        .warnings
                        .push((policy_err.code.to_string(), policy_err.message.to_string()));
                    facts.external_ip = Some(Reading::unavailable(reason, ext_prov));
                }
            }
        }
        facts.monotonic_elapsed_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
    }

    facts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::linux::gpu::{
        NvmlBackend, NvmlDeviceTelemetry, SysfsReader, collect_linux_gpus_with_reader,
        is_device_sleeping, resolve_pcie_downstream_link_dir,
    };
    use crate::hardware::linux::net::{
        collect_linux_net_with_reader, collect_linux_rdma_with_reader,
        parse_proc_net_ipv6_route_default_gw, parse_proc_net_route_default_gw,
        parse_rdma_port_rate_gbps, parse_rdma_port_state,
    };
    use crate::hardware::linux::sensors::collect_linux_sensors_with_reader;
    use crate::hardware::linux::{
        build_linux_memory_facts, detect_wsl_from_inputs, is_excluded_mount_fs, parse_meminfo_full,
        parse_mountinfo_local_mounts, parse_proc_diskstats, parse_proc_stat, parse_smbios_type17,
        parse_zfs_arcstats, resolve_linux_cgroup_memory_state,
    };
    use crate::hardware::macos::{
        MacosMetalInput, MacosPowerSourceInput, MacosSmcInput, MacosSysctlInput,
        build_macos_facts_from_inputs, parse_macos_ifmedia, resolve_macos_metal_device_name,
    };
    use crate::hardware::windows::{
        MemoryStatusEx, WindowsDxgiAdapterInput, WindowsMemoryInput,
        build_windows_facts_from_inputs, compute_windows_igpu_shared_ceiling,
        parse_windows_nlm_category, parse_windows_wddm_vram,
    };
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;

    /// Deterministic in-memory [`SysfsReader`] recording file opens for anti-wake (`SI-V-03`) tests.
    struct MockSysfsReader {
        files: BTreeMap<PathBuf, String>,
        dirs: BTreeMap<PathBuf, Vec<String>>,
        links: BTreeMap<PathBuf, PathBuf>,
        canon: BTreeMap<PathBuf, PathBuf>,
        hwmon_sensor_opens: AtomicUsize,
    }

    impl MockSysfsReader {
        /// Creates an empty [`MockSysfsReader`].
        ///
        /// Accepts no arguments. Returns an empty mock reader with zero open counts. Cannot fail.
        fn new() -> Self {
            Self {
                files: BTreeMap::new(),
                dirs: BTreeMap::new(),
                links: BTreeMap::new(),
                canon: BTreeMap::new(),
                hwmon_sensor_opens: AtomicUsize::new(0),
            }
        }

        /// Inserts a mock UTF-8 sysfs text file.
        ///
        /// Accepts `path` and `content`. Returns `&mut Self` for chaining. Cannot fail.
        fn file(&mut self, path: &str, content: &str) -> &mut Self {
            self.files.insert(PathBuf::from(path), content.to_string());
            self
        }

        /// Inserts a mock sysfs directory listing.
        ///
        /// Accepts `path` and `entries`. Returns `&mut Self` for chaining. Cannot fail.
        fn dir(&mut self, path: &str, entries: &[&str]) -> &mut Self {
            self.dirs.insert(
                PathBuf::from(path),
                entries.iter().map(|s| (*s).to_string()).collect(),
            );
            self
        }

        /// Inserts a mock symlink target.
        ///
        /// Accepts `path` and `target`. Returns `&mut Self` for chaining. Cannot fail.
        fn link(&mut self, path: &str, target: &str) -> &mut Self {
            self.links
                .insert(PathBuf::from(path), PathBuf::from(target));
            self
        }

        /// Inserts a mock canonical path mapping.
        ///
        /// Accepts `path` and `canonical`. Returns `&mut Self` for chaining. Cannot fail.
        fn canonical(&mut self, path: &str, canonical: &str) -> &mut Self {
            self.canon
                .insert(PathBuf::from(path), PathBuf::from(canonical));
            self
        }
    }

    impl SysfsReader for MockSysfsReader {
        /// Reads mock sysfs text and increments `hwmon_sensor_opens` on any hwmon attribute read.
        ///
        /// Accepts `path`. Returns `Option<String>`.
        fn read_text(&self, path: &Path) -> Option<String> {
            let s = path.to_string_lossy();
            if s.starts_with("/sys/class/hwmon/")
                && (s.ends_with("_input") || s.ends_with("_average") || s.ends_with("/name"))
            {
                self.hwmon_sensor_opens.fetch_add(1, Ordering::SeqCst);
            }
            self.files.get(path).cloned()
        }

        /// Lists mock sysfs directory entries capped at 256.
        ///
        /// Accepts `path`. Returns `(entries, truncated)`.
        fn read_dir_names(&self, path: &Path) -> (Vec<String>, bool) {
            let Some(entries) = self.dirs.get(path) else {
                return (Vec::new(), false);
            };
            let truncated = entries.len() > linux::MAX_DEVICES_PER_FAMILY;
            let mut out: Vec<String> = entries
                .iter()
                .take(linux::MAX_DEVICES_PER_FAMILY)
                .cloned()
                .collect();
            out.sort();
            (out, truncated)
        }

        /// Reads a mock symlink target.
        ///
        /// Accepts `path`. Returns `Option<PathBuf>`.
        fn read_link(&self, path: &Path) -> Option<PathBuf> {
            self.links.get(path).cloned()
        }

        /// Resolves a mock canonical path.
        ///
        /// Accepts `path`. Returns `Option<PathBuf>`.
        fn canonicalize(&self, path: &Path) -> Option<PathBuf> {
            self.canon.get(path).cloned()
        }

        /// Checks whether `path` exists in mock files, dirs, or links.
        ///
        /// Accepts `path`. Returns `bool`.
        fn path_exists(&self, path: &Path) -> bool {
            self.files.contains_key(path)
                || self.dirs.contains_key(path)
                || self.links.contains_key(path)
        }
    }

    /// Mock [`NvmlBackend`] recording initialization calls for `SI-V-03` tests.
    struct MockNvmlBackend {
        init_calls: AtomicUsize,
        result: Result<Vec<NvmlDeviceTelemetry>, Reason>,
    }

    impl NvmlBackend for MockNvmlBackend {
        /// Records each invocation and returns the configured mock NVML telemetry.
        ///
        /// Accepts `_is_wsl2_with_dxg`, `_at_unix_ms`, and `_deadline`.
        /// Returns cloned mock result.
        fn query_devices(
            &self,
            _is_wsl2_with_dxg: bool,
            _at_unix_ms: u64,
            _deadline: Instant,
        ) -> Result<Vec<NvmlDeviceTelemetry>, Reason> {
            self.init_calls.fetch_add(1, Ordering::SeqCst);
            self.result.clone()
        }
    }

    /// Verifies `SI-V-03`: sleeping `D3cold` / `suspended` GPU prevents hwmon opens AND skips global NVML init even with an awake peer.
    ///
    /// Accepts no arguments. Asserts zero hwmon sensor opens, zero NVML init calls, `Reason::GpuSleeping`
    /// on sleeping GPU and hwmon sensors, and `Reason::InstantBudgetSkipped` on exhausted deadline.
    /// Panics on assertion mismatch.
    #[test]
    fn si_v03_anti_wake_blocks_hwmon_and_global_nvml_and_honors_budget() {
        assert!(is_device_sleeping(Some("suspended"), None));
        assert!(is_device_sleeping(Some("suspending"), None));
        assert!(is_device_sleeping(Some("active"), Some("D3cold")));
        assert!(is_device_sleeping(None, Some("D3hot")));
        assert!(!is_device_sleeping(Some("active"), Some("D0")));

        let mut reader = MockSysfsReader::new();
        reader
            .dir("/sys/class/drm", &[])
            .dir("/sys/bus/pci/devices", &["0000:01:00.0", "0000:02:00.0"])
            // Awake NVIDIA peer on 01:00.0
            .file("/sys/bus/pci/devices/0000:01:00.0/class", "0x030000\n")
            .file("/sys/bus/pci/devices/0000:01:00.0/vendor", "0x10de\n")
            .file("/sys/bus/pci/devices/0000:01:00.0/device", "0x2684\n")
            .file(
                "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status",
                "active\n",
            )
            .file("/sys/bus/pci/devices/0000:01:00.0/power_state", "D0\n")
            // Sleeping NVIDIA peer on 02:00.0 in D3cold
            .file("/sys/bus/pci/devices/0000:02:00.0/class", "0x030200\n")
            .file("/sys/bus/pci/devices/0000:02:00.0/vendor", "0x10de\n")
            .file("/sys/bus/pci/devices/0000:02:00.0/device", "0x2684\n")
            .file(
                "/sys/bus/pci/devices/0000:02:00.0/power/runtime_status",
                "suspended\n",
            )
            .file("/sys/bus/pci/devices/0000:02:00.0/power_state", "D3cold\n")
            // hwmon0 bound to sleeping 02:00.0 — MUST NEVER BE OPENED!
            .dir("/sys/class/hwmon", &["hwmon0"])
            .link("/sys/class/hwmon/hwmon0/device", "../../../0000:02:00.0")
            .canonical(
                "/sys/class/hwmon/hwmon0/device",
                "/sys/devices/pci0000:00/0000:00:02.0/0000:02:00.0",
            )
            .file("/sys/class/hwmon/hwmon0/name", "nouveau\n")
            .file("/sys/class/hwmon/hwmon0/temp1_input", "55000\n")
            .dir("/sys/class/hwmon/hwmon0", &["name", "temp1_input"]);

        let nvml = MockNvmlBackend {
            init_calls: AtomicUsize::new(0),
            result: Ok(Vec::new()),
        };
        let prov = Provenance::observed("test", 1_700_000_000_000);
        let host = HostIdentityFacts::unavailable("linux", "x86_64", Reason::NotPresent, &prov);
        let deadline = Instant::now() + Duration::from_secs(2);

        let gpu_col = collect_linux_gpus_with_reader(
            &reader,
            Some(&nvml),
            false,
            &host,
            1_700_000_000_000,
            deadline,
        );
        assert_eq!(
            nvml.init_calls.load(Ordering::SeqCst),
            0,
            "global NVML init must be skipped whenever any NVIDIA PCI peer is sleeping"
        );
        assert_eq!(gpu_col.gpus.len(), 2);
        let sleeping_gpu = gpu_col
            .gpus
            .iter()
            .find(|g| g.dedup_key == "0:02:00.0")
            .expect("sleeping GPU present");
        assert!(sleeping_gpu.sleeping);
        assert_eq!(sleeping_gpu.temp_c.reason(), Some(Reason::GpuSleeping));
        assert!(gpu_col.sleeping_pci_slots.contains("0:02:00.0"));

        let sensor_col = collect_linux_sensors_with_reader(
            &reader,
            &gpu_col.sleeping_pci_slots,
            &FamilyMask::all_instant(),
            1_700_000_000_000,
            deadline,
        );
        assert_eq!(
            reader.hwmon_sensor_opens.load(Ordering::SeqCst),
            0,
            "sleeping GPU hwmon attributes must never be opened"
        );
        assert_eq!(sensor_col.temps.len(), 1);
        assert_eq!(
            sensor_col.temps[0].temp_c.reason(),
            Some(Reason::GpuSleeping)
        );

        // Exhausted deadline must emit InstantBudgetSkipped without probing.
        let skipped = collect(&Request::all_instant(), Instant::now());
        assert_eq!(
            skipped.memory.effective_total_bytes.reason(),
            Some(Reason::InstantBudgetSkipped)
        );
        assert_eq!(
            skipped.cpu.load_avg_1m.reason(),
            Some(Reason::InstantBudgetSkipped)
        );
    }

    /// Verifies `SI-V-03`: missing optional NVML symbol degrades only that field while keeping sibling telemetry.
    ///
    /// Accepts no arguments. Returns `()` after checking isolated field degradation and GB10 UMA single pool.
    /// Panics on assertion mismatch.
    #[test]
    fn si_v03_and_v02_gb10_nvml_partial_degradation_and_roce() {
        let mut reader = MockSysfsReader::new();
        reader
            .dir("/sys/class/drm", &[])
            .dir("/sys/bus/pci/devices", &["0000:01:00.0"])
            .file("/sys/bus/pci/devices/0000:01:00.0/class", "0x030200\n")
            .file("/sys/bus/pci/devices/0000:01:00.0/vendor", "0x10de\n")
            .file("/sys/bus/pci/devices/0000:01:00.0/device", "0x2e12\n")
            .file(
                "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status",
                "active\n",
            )
            .canonical(
                "/sys/bus/pci/devices/0000:01:00.0",
                "/sys/devices/pci0000:00/0000:01:00.0",
            )
            // 200GbE RoCE port
            .dir("/sys/class/infiniband", &["rocep1s0f0"])
            .dir("/sys/class/infiniband/rocep1s0f0/ports", &["1"])
            .file(
                "/sys/class/infiniband/rocep1s0f0/ports/1/state",
                "4: ACTIVE\n",
            )
            .file(
                "/sys/class/infiniband/rocep1s0f0/ports/1/link_layer",
                "Ethernet\n",
            )
            .file(
                "/sys/class/infiniband/rocep1s0f0/ports/1/rate",
                "200 Gb/sec (2X NDR)\n",
            );

        let prov = Provenance::observed("nvml", 1_700_000_000_000);
        let nvml = MockNvmlBackend {
            init_calls: AtomicUsize::new(0),
            result: Ok(vec![NvmlDeviceTelemetry {
                pci_slot: Some("00000000:01:00.0".to_string()),
                vendor_id: Some(0x10de),
                device_id: Some(0x2e12),
                name: Reading::available("NVIDIA GB10".to_string(), prov.clone()),
                // GB10 UMA returns NOT_SUPPORTED on nvmlDeviceGetMemoryInfo:
                vram_total_bytes: Reading::unavailable(Reason::NotPresent, prov.clone()),
                vram_used_bytes: Reading::unavailable(Reason::NotPresent, prov.clone()),
                vram_free_bytes: Reading::unavailable(Reason::NotPresent, prov.clone()),
                compute_capability: Reading::available("12.1".to_string(), prov.clone()),
                utilization_pct: Reading::available(0.0, prov.clone()),
                clock_mhz: Reading::available(1500.0, prov.clone()),
                mem_clock_mhz: Reading::unavailable(Reason::ToolMissing, prov.clone()),
                temp_c: Reading::available(41.0, prov.clone()),
                fan_rpm: Reading::unavailable(Reason::NotPresent, prov.clone()),
                // Simulate missing optional symbol for power only:
                power_w: Reading::unavailable(Reason::ToolMissing, prov.clone()),
            }]),
        };

        let mut host =
            HostIdentityFacts::unavailable("linux", "aarch64", Reason::NotPresent, &prov);
        host.dmi_product_name = Reading::available("DGX Spark GX10".to_string(), prov.clone());
        let deadline = Instant::now() + Duration::from_secs(2);

        let mut gpu_col = collect_linux_gpus_with_reader(
            &reader,
            Some(&nvml),
            false,
            &host,
            1_700_000_000_000,
            deadline,
        );
        assert_eq!(nvml.init_calls.load(Ordering::SeqCst), 1);
        assert_eq!(gpu_col.gpus.len(), 1);
        assert_eq!(gpu_col.gpus[0].temp_c.value(), Some(&41.0));
        assert_eq!(gpu_col.gpus[0].utilization_pct.value(), Some(&0.0));
        assert_eq!(
            gpu_col.gpus[0]
                .compute_capability
                .value()
                .map(String::as_str),
            Some("12.1")
        );
        assert_eq!(gpu_col.gpus[0].power_w.reason(), Some(Reason::ToolMissing));
        // Root-bus C2C GB10 must not invent a PCIe link.
        assert!(!gpu_col.gpus[0].pcie_link.is_available());

        let meminfo = parse_meminfo_full(
            "MemTotal: 134217728 kB\nMemAvailable: 125829120 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
        );
        let mut memory = build_linux_memory_facts(
            &meminfo,
            &linux::CgroupMemoryState::default(),
            None,
            None,
            None,
            None,
            None,
            1_700_000_000_000,
        );
        // Genuine zero swap preserved as Available(0)!
        assert_eq!(memory.swap_total_bytes.value(), Some(&0));

        let pools = classify_pools(&host, &mut memory, &mut gpu_col.gpus, 1_700_000_000_000);
        assert_eq!(pools.len(), 1, "GB10 must produce exactly one unified pool");
        assert_eq!(pools[0].pool_id, PoolId("unified".to_string()));
        assert_eq!(pools[0].kind, PoolKindFact::Unified);
        assert_eq!(gpu_col.gpus[0].pool_id, PoolId("unified".to_string()));

        let (rdma, trunc) = collect_linux_rdma_with_reader(&reader, 1_700_000_000_000, deadline);
        assert!(!trunc);
        assert_eq!(rdma.len(), 1);
        assert!(rdma[0].active);
        assert_eq!(rdma[0].link_layer, "Ethernet");
        assert_eq!(rdma[0].rate_gbps.value(), Some(&200.0));
        assert_eq!(
            parse_rdma_port_state("1: DOWN"),
            ("DOWN".to_string(), false)
        );
        assert_eq!(
            parse_rdma_port_rate_gbps("100 Gb/sec (4X EDR)"),
            Some(100.0)
        );
    }

    /// Verifies `SI-V-02`: AMD APU BIOS carveout recovery without double-counting, Intel Arc bridge/xe/i915 + PCIe narrowed logic, and Asahi exclusion.
    ///
    /// Accepts no arguments. Returns `()` after asserting each vendor fixture. Panics on mismatch.
    #[test]
    fn si_v02_amd_apu_intel_arc_pcie_and_asahi_fixtures() {
        // 1. PCIe ancestry walker + narrowed vs idle gen drop + Gen1-6 bandwidth
        let arc_canon = Path::new(
            "/sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/0000:02:01.0/0000:03:00.0",
        );
        assert_eq!(
            resolve_pcie_downstream_link_dir(arc_canon),
            Some(PathBuf::from(
                "/sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0"
            ))
        );
        assert_eq!(
            resolve_pcie_downstream_link_dir(Path::new("/sys/devices/pci0000:00/0000:00:02.0")),
            None,
            "root-bus iGPU must not invent PCIe root-port link"
        );

        let idle_gen_drop =
            compute_pcie_link(None, None, Some(16), Some(16), Some(2.5), Some(16.0));
        assert!(
            !idle_gen_drop.narrowed,
            "idle gen drop alone must never set narrowed"
        );
        assert_eq!(idle_gen_drop.current_gen, Some(1));
        assert_eq!(idle_gen_drop.max_gen, Some(4));
        assert!(!idle_gen_drop.estimated);
        assert!(idle_gen_drop.is_complete);
        let bw1 = idle_gen_drop.bandwidth_gb_s.expect("gen1 bw");
        assert!((bw1 - 4.0).abs() < 1e-6);

        let narrowed_gen4_x8 =
            compute_pcie_link(None, None, Some(8), Some(16), Some(16.0), Some(16.0));
        assert!(narrowed_gen4_x8.narrowed);
        let expected_g4_x8 = 16.0 * 8.0 * (128.0 / 130.0) / 8.0;
        assert!((narrowed_gen4_x8.bandwidth_gb_s.expect("gen4 bw") - expected_g4_x8).abs() < 1e-6);

        let gen6_x16 = compute_pcie_link(Some(6), Some(6), Some(16), Some(16), None, None);
        assert!(
            gen6_x16.estimated,
            "Gen6 must be labeled estimated raw upper bound"
        );
        assert_eq!(gen6_x16.bandwidth_gb_s, Some(128.0));

        // 2. Confirmed lone AMD APU with 512 MiB BIOS carveout + 16 GiB GTT on 32 GiB host (31.5 GiB OS-visible)
        let prov = Provenance::observed("sysfs:amdgpu", 1_700_000_000_000);
        let host = HostIdentityFacts::unavailable("linux", "x86_64", Reason::NotPresent, &prov);
        let meminfo = parse_meminfo_full(
            "MemTotal: 33030144 kB\nMemAvailable: 26214400 kB\n", // 31.5 GiB visible, 25 GiB avail
        );
        let mut memory = build_linux_memory_facts(
            &meminfo,
            &linux::CgroupMemoryState::default(),
            None,
            None,
            None,
            None,
            None,
            1_700_000_000_000,
        );
        let orig_os_visible = memory.os_visible_total_bytes.value().copied();
        let orig_avail = memory.available_bytes.value().copied();

        let mut apu_reader = MockSysfsReader::new();
        apu_reader
            .dir("/sys/class/drm", &[])
            .dir("/sys/bus/pci/devices", &["0000:c4:00.0"])
            .file("/sys/bus/pci/devices/0000:c4:00.0/class", "0x030000\n")
            .file("/sys/bus/pci/devices/0000:c4:00.0/vendor", "0x1002\n")
            .file("/sys/bus/pci/devices/0000:c4:00.0/device", "0x15bf\n")
            .file(
                "/sys/bus/pci/devices/0000:c4:00.0/mem_info_vram_total",
                &format!("{}\n", 256 * MIB),
            )
            .file(
                "/sys/bus/pci/devices/0000:c4:00.0/mem_info_vram_used",
                &format!("{}\n", 64 * MIB),
            )
            .file(
                "/sys/bus/pci/devices/0000:c4:00.0/mem_info_gtt_total",
                &format!("{}\n", 16 * GIB),
            )
            .canonical(
                "/sys/bus/pci/devices/0000:c4:00.0",
                "/sys/devices/pci0000:00/0000:c4:00.0",
            );

        let mut apu_col = collect_linux_gpus_with_reader(
            &apu_reader,
            None,
            false,
            &host,
            1_700_000_000_000,
            Instant::now() + Duration::from_secs(2),
        );
        assert_eq!(apu_col.gpus.len(), 1);
        assert_eq!(apu_col.gpus[0].class, GpuClass::IntegratedApu);

        let pools = classify_pools(&host, &mut memory, &mut apu_col.gpus, 1_700_000_000_000);
        // Observed OS-visible and available RAM MUST NOT be mutated by modeled APU recovery!
        assert_eq!(
            memory.os_visible_total_bytes.value().copied(),
            orig_os_visible
        );
        assert_eq!(memory.available_bytes.value().copied(), orig_avail);
        assert_eq!(memory.amd_apu_carveout_bytes.value(), Some(&(256 * MIB)));
        assert_eq!(
            memory.amd_apu_recovered_ram_bytes.value(),
            Some(&(orig_os_visible.expect("vis") + 256 * MIB))
        );
        let apu_pool = pools
            .iter()
            .find(|p| p.kind == PoolKindFact::ApuCarveout)
            .expect("APU pool present");
        assert_eq!(
            apu_pool.modeled_working_set_bytes.provenance().class,
            MetricClass::Modeled
        );
        assert_eq!(
            apu_pool.modeled_working_set_bytes.value(),
            Some(&(16 * GIB + 256 * MIB))
        );

        // 3. Intel Arc discrete (`xe` tiles summed once) + Asahi `DRIVER=asahi` vs excluded `apple-drm`
        let mut intel_reader = MockSysfsReader::new();
        intel_reader
            .dir("/sys/class/drm", &["card0", "card1"])
            .file("/sys/class/drm/card0/device/uevent", "DRIVER=apple-drm\n")
            .file("/sys/class/drm/card1/device/uevent", "DRIVER=asahi\n")
            .dir("/sys/bus/pci/devices", &["0000:03:00.0"])
            .file("/sys/bus/pci/devices/0000:03:00.0/class", "0x030000\n")
            .file("/sys/bus/pci/devices/0000:03:00.0/vendor", "0x8086\n")
            .file("/sys/bus/pci/devices/0000:03:00.0/device", "0x56a0\n")
            .file("/sys/bus/pci/devices/0000:03:00.0/uevent", "DRIVER=xe\n")
            .dir("/sys/bus/pci/devices/0000:03:00.0", &["tile0", "tile1"])
            .file(
                "/sys/bus/pci/devices/0000:03:00.0/tile0/physical_vram_size_bytes",
                &format!("{}\n", 8 * GIB),
            )
            .file(
                "/sys/bus/pci/devices/0000:03:00.0/tile1/physical_vram_size_bytes",
                &format!("{}\n", 8 * GIB),
            )
            .canonical(
                "/sys/bus/pci/devices/0000:03:00.0",
                "/sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/0000:02:01.0/0000:03:00.0",
            )
            .file(
                "/sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/current_link_width",
                "16\n",
            )
            .file(
                "/sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/max_link_width",
                "16\n",
            )
            .file(
                "/sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/current_link_speed",
                "16.0 GT/s PCIe\n",
            )
            .file(
                "/sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/max_link_speed",
                "16.0 GT/s PCIe\n",
            );

        let intel_col = collect_linux_gpus_with_reader(
            &intel_reader,
            None,
            false,
            &host,
            1_700_000_000_000,
            Instant::now() + Duration::from_secs(2),
        );
        // Should contain Asahi (excluding apple-drm) + Intel Arc 16 GiB (two 8 GiB tiles).
        assert_eq!(intel_col.gpus.len(), 2);
        let arc = intel_col
            .gpus
            .iter()
            .find(|g| g.vendor_id == Some(0x8086))
            .expect("Intel Arc present");
        assert_eq!(arc.class, GpuClass::Discrete);
        assert_eq!(arc.vram_total_bytes.value(), Some(&(16 * GIB)));
        assert!(arc.pcie_link.value().expect("pcie link").is_complete);

        let asahi = intel_col
            .gpus
            .iter()
            .find(|g| g.driver.value().map(String::as_str) == Some("asahi"))
            .expect("Asahi GPU present");
        assert_eq!(asahi.class, GpuClass::Unified);
        assert!(!asahi.metal_recommended_max_bytes.is_available());
    }

    /// Verifies `SI-V-02`: macOS exact Metal recommendation, Windows DXGI/WDDM/LUID/NLM, WSL2, cgroup unknown-usage invalidation, SMBIOS, /proc/stat, mountinfo, and network classification.
    ///
    /// Accepts no arguments. Returns `()` after asserting every parser and classification invariant.
    /// Panics on assertion mismatch.
    #[test]
    fn si_v02_cross_os_macos_windows_cgroup_smbios_stat_and_net() {
        // 1. macOS Apple Silicon exact Metal working set distinct from current allocation & host avail
        let mac_facts = build_macos_facts_from_inputs(
            &MacosSysctlInput {
                hostname: Some("psychedervish".to_string()),
                os_release: Some("24.3.0".to_string()),
                os_product_version: Some("15.3".to_string()),
                arch: "aarch64".to_string(),
                cpu_brand: Some("Apple M4 Pro".to_string()),
                physical_cpu: Some(14),
                logical_cpu: Some(14),
                memsize_bytes: Some(48 * GIB),
                available_ram_bytes: Some(30 * GIB),
                boot_time_unix_secs: Some(1_700_000_000),
                now_unix_secs: 1_700_003_600,
                swap_total_bytes: Some(0),
                swap_used_bytes: Some(0),
                pressure_level: Some(1),
                load_avg_1m: Some(1.25),
            },
            Some(&MacosMetalInput {
                device_name: Some("Apple M4 Pro".to_string()),
                registry_id: Some(0x1000_0042),
                has_unified_memory: true,
                recommended_max_working_set_bytes: Some(36 * GIB),
                current_allocated_bytes: Some(4 * GIB),
            }),
            Some(&MacosSmcInput {
                cpu_temp_c: Some(48.5),
                gpu_temp_c: Some(44.0),
                fans_rpm: vec![("Left".to_string(), 0.0)],
                system_power_w: Some(18.2),
            }),
            &[MacosPowerSourceInput {
                name: "InternalBattery-0".to_string(),
                capacity_pct: Some(100.0),
                status: Some("Charged".to_string()),
                power_w: Some(0.0),
                max_capacity: Some(5000),
                design_capacity: Some(5200),
                cycle_count: Some(0),
            }],
            Vec::new(),
            Vec::new(),
            1_700_003_600_000,
        );
        assert_eq!(mac_facts.pools.len(), 1);
        assert_eq!(mac_facts.pools[0].pool_id, PoolId("unified".to_string()));
        assert_eq!(
            mac_facts.pools[0].metal_recommended_max_bytes.value(),
            Some(&(36 * GIB))
        );
        assert_eq!(
            mac_facts.pools[0].available_bytes.value(),
            Some(&(30 * GIB))
        );
        assert_eq!(mac_facts.gpus[0].vram_used_bytes.value(), Some(&(4 * GIB)));
        // Genuine zeros preserved on fan RPM and battery cycles!
        assert_eq!(mac_facts.fans[0].rpm.value(), Some(&0.0));
        assert_eq!(mac_facts.batteries[0].cycle_count.value(), Some(&0));
        assert_eq!(parse_macos_ifmedia(0x20 | 17), Some(1000.0));
        assert_eq!(parse_macos_ifmedia(0x20 | 30), Some(2500.0));

        // 2. Windows WDDM < 64 MiB rejection, LUID dedup preserving identical models, 50% estimated iGPU ceiling, NLM trust
        assert_eq!(parse_windows_wddm_vram(Some(32 * MIB), None), None);
        assert_eq!(
            parse_windows_wddm_vram(None, Some(&(24 * GIB).to_le_bytes())),
            Some(24 * GIB)
        );
        assert_eq!(
            parse_windows_wddm_vram(None, Some(&(2048 * MIB as u32).to_le_bytes())),
            Some(2048 * MIB)
        );
        let est_ceiling = compute_windows_igpu_shared_ceiling(32 * GIB, None, 1_700_000_000_000);
        assert_eq!(est_ceiling.value(), Some(&(16 * GIB)));
        assert!(est_ceiling.provenance().estimated);
        let explicit_ceiling =
            compute_windows_igpu_shared_ceiling(32 * GIB, Some(75), 1_700_000_000_000);
        assert_eq!(explicit_ceiling.value(), Some(&(24 * GIB)));
        assert!(!explicit_ceiling.provenance().estimated);
        assert_eq!(parse_windows_nlm_category(0), Some("public"));
        assert_eq!(parse_windows_nlm_category(1), Some("private"));
        assert_eq!(parse_windows_nlm_category(2), Some("domain"));

        let win_facts = build_windows_facts_from_inputs(
            Some("win-rig"),
            "x86_64",
            Some(1200.0),
            WindowsMemoryInput::Observed(MemoryStatusEx {
                dw_length: 64,
                ull_total_phys: 64 * GIB,
                ull_avail_phys: 40 * GIB,
                ull_total_page_file: 72 * GIB,
                ull_avail_page_file: 48 * GIB,
                ..MemoryStatusEx::default()
            }),
            &[
                WindowsDxgiAdapterInput {
                    description: "NVIDIA GeForce RTX 4090".to_string(),
                    vendor_id: 0x10de,
                    device_id: 0x2684,
                    adapter_luid: 0x0001_0001,
                    dedicated_video_memory: 24 * GIB,
                    shared_system_memory: 32 * GIB,
                    is_software: false,
                    wddm_qw_memory_size: None,
                    wddm_memory_size_bytes: None,
                },
                // Second identical RTX 4090 with distinct LUID MUST NOT be merged by display name!
                WindowsDxgiAdapterInput {
                    description: "NVIDIA GeForce RTX 4090".to_string(),
                    vendor_id: 0x10de,
                    device_id: 0x2684,
                    adapter_luid: 0x0001_0002,
                    dedicated_video_memory: 24 * GIB,
                    shared_system_memory: 32 * GIB,
                    is_software: false,
                    wddm_qw_memory_size: None,
                    wddm_memory_size_bytes: None,
                },
                // Software WARP adapter must be excluded.
                WindowsDxgiAdapterInput {
                    description: "Microsoft Basic Render Driver".to_string(),
                    vendor_id: 0x1414,
                    device_id: 0x008c,
                    adapter_luid: 0x0001_0003,
                    dedicated_video_memory: 0,
                    shared_system_memory: 32 * GIB,
                    is_software: true,
                    wddm_qw_memory_size: None,
                    wddm_memory_size_bytes: None,
                },
            ],
            None,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            1_700_000_000_000,
        );
        assert_eq!(
            win_facts.gpus.len(),
            2,
            "two distinct LUIDs must not merge by display name"
        );
        assert_eq!(win_facts.pools.len(), 3, "host_ram + gpu:0 + gpu:1");

        // Windows memory status distinction: ExcludedBySelect vs GlobalMemoryStatusEx failure vs BudgetSkipped.
        let win_excluded = build_windows_facts_from_inputs(
            Some("win-rig"),
            "x86_64",
            Some(10.0),
            WindowsMemoryInput::ExcludedBySelect,
            &[],
            None,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            1_700_000_000_000,
        );
        assert_eq!(
            win_excluded.memory.effective_total_bytes.reason(),
            Some(Reason::ExcludedBySelect)
        );
        assert_eq!(
            win_excluded.memory.available_bytes.reason(),
            Some(Reason::ExcludedBySelect)
        );

        let win_failed = build_windows_facts_from_inputs(
            Some("win-rig"),
            "x86_64",
            Some(10.0),
            WindowsMemoryInput::QueryFailed,
            &[],
            None,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            1_700_000_000_000,
        );
        assert_eq!(
            win_failed.memory.effective_total_bytes.reason(),
            Some(Reason::InvalidData)
        );
        assert_eq!(
            win_failed.memory.available_bytes.reason(),
            Some(Reason::InvalidData)
        );

        let win_skipped = build_windows_facts_from_inputs(
            Some("win-rig"),
            "x86_64",
            Some(10.0),
            WindowsMemoryInput::BudgetSkipped,
            &[],
            None,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            1_700_000_000_000,
        );
        assert_eq!(
            win_skipped.memory.effective_total_bytes.reason(),
            Some(Reason::InstantBudgetSkipped)
        );

        // macOS Metal device name resolution: MTLDevice.name preferred; CPU brand fallback ONLY on UMA.
        assert_eq!(
            resolve_macos_metal_device_name(
                Some("AMD Radeon Pro 5500M".to_string()),
                false,
                Some("Intel(R) Core(TM) i9-9880H CPU".to_string())
            ),
            Some("AMD Radeon Pro 5500M".to_string())
        );
        assert_eq!(
            resolve_macos_metal_device_name(
                None,
                false,
                Some("Intel(R) Core(TM) i9-9880H CPU".to_string())
            ),
            None,
            "discrete Intel Mac must never fall back to CPU brand string"
        );
        assert_eq!(
            resolve_macos_metal_device_name(None, true, Some("Apple M4 Pro".to_string())),
            Some("Apple M4 Pro".to_string()),
            "unified Apple Silicon may fall back to CPU brand string when MTLDevice.name is absent"
        );

        // 3. Linux WSL2 detection
        assert_eq!(
            detect_wsl_from_inputs("5.15.153.1-microsoft-standard-WSL2", true, true),
            Some(2)
        );
        assert_eq!(
            detect_wsl_from_inputs("4.4.0-19041-Microsoft", true, false),
            Some(1)
        );
        assert_eq!(
            detect_wsl_from_inputs("6.17.0-1026-nvidia", false, false),
            None
        );

        // 4. Linux cgroup unknown constrained usage invalidates available_bytes!
        let tmp_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tests/hardware-cg-unknown")
            .join(format!("{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(tmp_dir.join("pod1")).expect("create cgroup test dir");
        std::fs::write(tmp_dir.join("pod1/memory.max"), format!("{}\n", 16 * GIB))
            .expect("write memory.max");
        // Intentionally DO NOT write memory.current -> usage unknown under finite cap!
        let cg_missing = resolve_linux_cgroup_memory_state(&tmp_dir, Some("0::/pod1\n"), None);
        assert_eq!(cg_missing.limit_bytes, Some(16 * GIB));
        assert!(cg_missing.usage_missing_for_finite_limit);
        let mem_raw = parse_meminfo_full("MemTotal: 67108864 kB\nMemAvailable: 50331648 kB\n");
        let mem_constrained = build_linux_memory_facts(
            &mem_raw,
            &cg_missing,
            None,
            Some(4 * GIB),
            None,
            None,
            None,
            1_700_000_000_000,
        );
        assert_eq!(
            mem_constrained.effective_total_bytes.value(),
            Some(&(16 * GIB))
        );
        assert!(
            !mem_constrained.available_bytes.is_available(),
            "unknown constrained cgroup usage must invalidate available_bytes"
        );
        assert_eq!(mem_constrained.zfs_arc_bytes.value(), Some(&(4 * GIB)));

        // Now write memory.current = 10 GiB -> available capped at min(48 GiB, 6 GiB) = 6 GiB!
        std::fs::write(
            tmp_dir.join("pod1/memory.current"),
            format!("{}\n", 10 * GIB),
        )
        .expect("write memory.current");
        let cg_known = resolve_linux_cgroup_memory_state(&tmp_dir, Some("0::/pod1\n"), None);
        let mem_known = build_linux_memory_facts(
            &mem_raw,
            &cg_known,
            None,
            None,
            None,
            None,
            None,
            1_700_000_000_000,
        );
        assert_eq!(mem_known.available_bytes.value(), Some(&(6 * GIB)));
        let _ = std::fs::remove_dir_all(&tmp_dir);

        // 5. /proc/stat guest tick non-duplication & single idle+iowait subtraction
        // user=100 nice=20 sys=30 idle=500 iowait=50 irq=5 softirq=5 steal=10 guest=40 guest_nice=10
        let stat = parse_proc_stat(
            "cpu  100 20 30 500 50 5 5 10 40 10\ncpu0 50 10 15 250 25 2 3 5 20 5\n",
        )
        .expect("parse proc stat");
        // Total = 100+20+30+500+50+5+5+10 = 720 (guest/guest_nice NOT added again!)
        assert_eq!(stat.total_ticks, 720);
        // Busy = 720 - (500 + 50) = 170
        assert_eq!(stat.busy_ticks, 170);

        // 6. SMBIOS Type 17 binary table (two 32 GiB DIMMs at 5600 MT/s)
        let mut smbios = vec![0u8; 0x24];
        smbios[0] = 17; // Type 17
        smbios[1] = 0x22; // Length 34 bytes
        smbios[0x0C..0x0E].copy_from_slice(&0x7FFFu16.to_le_bytes()); // Extended size
        smbios[0x1C..0x20].copy_from_slice(&(32_768u32).to_le_bytes()); // 32 GiB in MiB
        smbios[0x20..0x22].copy_from_slice(&(5600u16).to_le_bytes()); // 5600 MT/s
        // Trailing double-NUL string terminator + second identical DIMM + Type 127 end
        let mut table = Vec::new();
        table.extend_from_slice(&smbios);
        table.extend_from_slice(&smbios);
        table.extend_from_slice(&[127, 4, 0, 0, 0, 0]);
        let parsed_smbios = parse_smbios_type17(&table);
        assert_eq!(parsed_smbios.installed_bytes, Some(64 * GIB));
        assert_eq!(parsed_smbios.dimm_transfer_mts, Some(5600));

        // 7. Mountinfo local filter + diskstats + ZFS arcstats
        assert!(is_excluded_mount_fs("nfs4", "10.0.0.1:/export"));
        assert!(is_excluded_mount_fs("autofs", "systemd-1"));
        assert!(is_excluded_mount_fs("fuse.sshfs", "host:/data"));
        assert!(is_excluded_mount_fs("cifs", "//nas/share"));
        assert!(!is_excluded_mount_fs("ext4", "/dev/nvme0n1p2"));
        let (mounts, _) = parse_mountinfo_local_mounts(
            "20 1 259:2 / / rw - ext4 /dev/nvme0n1p2 rw\n\
             21 20 0:44 / /mnt/nas rw - nfs4 10.0.0.1:/share rw\n\
             22 20 0:45 / /mnt/auto rw - autofs systemd-1 rw\n",
        );
        assert_eq!(mounts.len(), 1);
        assert_eq!(mounts[0].mount_point, "/");

        let ds = parse_proc_diskstats(" 259 2 nvme0n1p2 10 0 200 5 20 0 400 10 0 1 2\n");
        assert_eq!(ds.get("nvme0n1p2"), Some(&(200 * 512, 400 * 512)));
        assert_eq!(parse_zfs_arcstats("size 4 4294967296\n"), Some(4 * GIB));

        // 8. Network classification, route parsing, and invalid speed rejection
        assert_eq!(
            classify_net_interface(
                "eth0",
                false,
                false,
                false,
                Some("ethernet"),
                &["100.64.1.2".to_string()],
                &[]
            ),
            NetKind::Ethernet,
            "CGNAT IP on eth0 alone must never classify as Tailscale"
        );
        assert_eq!(
            classify_net_interface(
                "tailscale0",
                false,
                false,
                false,
                None,
                &["100.64.1.2".to_string()],
                &[]
            ),
            NetKind::Tailscale
        );
        assert_eq!(
            classify_net_interface(
                "utun4",
                false,
                false,
                false,
                None,
                &[],
                &["fd7a:115c:a1e0::1".to_string()]
            ),
            NetKind::Tailscale
        );
        assert_eq!(
            classify_net_interface(
                "wg0",
                false,
                false,
                false,
                None,
                &["10.9.0.1".to_string()],
                &[]
            ),
            NetKind::Wireguard
        );
        assert_eq!(validate_link_speed_mbps(-1, Some("up"), Some(true)), None);
        assert_eq!(
            validate_link_speed_mbps(1000, Some("down"), Some(false)),
            None
        );
        assert_eq!(
            validate_link_speed_mbps(2500, Some("up"), Some(true)),
            Some(2500.0)
        );

        let gw4 = parse_proc_net_route_default_gw(
            "Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT\n\
             eth0\t00000000\t0100A8C0\t0003\t0\t0\t100\t00000000\t0\t0\t0\n",
        );
        assert_eq!(gw4, Some(("eth0".to_string(), "192.168.0.1".to_string())));
        let gw6 = parse_proc_net_ipv6_route_default_gw(
            "00000000000000000000000000000000 00 00000000000000000000000000000000 00 fe800000000000000000000000000001 00000064 00000001 00000000 00000003 eth0\n",
        );
        assert_eq!(gw6, Some(("eth0".to_string(), "fe80::1".to_string())));

        // Verify net collector with MockSysfsReader rejects negative speed and down carrier cleanly.
        let mut net_reader = MockSysfsReader::new();
        net_reader
            .dir("/sys/class/net", &["eth0"])
            .file("/sys/class/net/eth0/operstate", "down\n")
            .file("/sys/class/net/eth0/carrier", "0\n")
            .file("/sys/class/net/eth0/speed", "1000\n")
            .file("/sys/class/net/eth0/type", "1\n")
            .file(
                "/proc/net/dev",
                "Inter-| Receive\n face |bytes\n eth0: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n",
            );
        let net_col = collect_linux_net_with_reader(
            &net_reader,
            &BTreeMap::new(),
            1_700_000_000_000,
            Instant::now() + Duration::from_secs(2),
        );
        assert_eq!(net_col.interfaces.len(), 1);
        assert!(!net_col.interfaces[0].link_speed_mbps.is_available());
        assert_eq!(net_col.interfaces[0].rx_bytes_total.value(), Some(&0));
    }

    /// Regression test for `final-nvml-partial-pci-sleep-gate`: truncated PCI inventory or
    /// unreadable/unknown NVIDIA `runtime_status` / `power_state` must skip global NVML init.
    #[test]
    fn final_nvml_partial_pci_and_unreadable_power_state_block_nvml_init() {
        use crate::hardware::linux::gpu::is_device_confirmed_awake;

        assert!(is_device_confirmed_awake(Some("active"), Some("D0")));
        assert!(is_device_confirmed_awake(Some("active"), None));
        assert!(is_device_confirmed_awake(None, Some("D0")));
        assert!(!is_device_confirmed_awake(None, None));
        assert!(!is_device_confirmed_awake(Some("unknown"), None));
        assert!(!is_device_confirmed_awake(Some("active"), Some("unknown")));
        assert!(!is_device_confirmed_awake(Some("suspended"), Some("D0")));

        let prov = Provenance::observed("test", 1_700_000_000_000);
        let host = HostIdentityFacts::unavailable("linux", "x86_64", Reason::NotPresent, &prov);
        let deadline = Instant::now() + Duration::from_secs(2);

        // Case 1: NVIDIA device with unreadable runtime_status and power_state blocks NVML.
        let mut unreadable_reader = MockSysfsReader::new();
        unreadable_reader
            .dir("/sys/class/drm", &[])
            .dir("/sys/bus/pci/devices", &["0000:01:00.0"])
            .file("/sys/bus/pci/devices/0000:01:00.0/class", "0x030000\n")
            .file("/sys/bus/pci/devices/0000:01:00.0/vendor", "0x10de\n")
            .file("/sys/bus/pci/devices/0000:01:00.0/device", "0x2684\n");

        let nvml_unreadable = MockNvmlBackend {
            init_calls: AtomicUsize::new(0),
            result: Ok(Vec::new()),
        };
        let col_unreadable = collect_linux_gpus_with_reader(
            &unreadable_reader,
            Some(&nvml_unreadable),
            false,
            &host,
            1_700_000_000_000,
            deadline,
        );
        assert_eq!(
            nvml_unreadable.init_calls.load(Ordering::SeqCst),
            0,
            "unreadable NVIDIA power state must skip global NVML init"
        );
        assert_eq!(col_unreadable.gpus.len(), 1);
        assert_eq!(
            col_unreadable.gpus[0].temp_c.reason(),
            Some(Reason::GpuSleeping)
        );
        assert!(col_unreadable.sleeping_pci_slots.contains("0:01:00.0"));

        // Case 2: Truncated PCI inventory (>256 PCI devices) blocks NVML even when visible NVIDIA peer is active/D0.
        let mut trunc_reader = MockSysfsReader::new();
        let mut many_slots: Vec<String> = Vec::with_capacity(linux::MAX_DEVICES_PER_FAMILY + 5);
        many_slots.push("0000:01:00.0".to_string());
        for i in 1..=(linux::MAX_DEVICES_PER_FAMILY + 4) {
            many_slots.push(format!("0000:{:02x}:{:02x}.0", (i / 32) + 2, i % 32));
        }
        let slot_refs: Vec<&str> = many_slots.iter().map(String::as_str).collect();
        trunc_reader
            .dir("/sys/class/drm", &[])
            .dir("/sys/bus/pci/devices", &slot_refs)
            .file("/sys/bus/pci/devices/0000:01:00.0/class", "0x030000\n")
            .file("/sys/bus/pci/devices/0000:01:00.0/vendor", "0x10de\n")
            .file("/sys/bus/pci/devices/0000:01:00.0/device", "0x2684\n")
            .file(
                "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status",
                "active\n",
            )
            .file("/sys/bus/pci/devices/0000:01:00.0/power_state", "D0\n");

        let nvml_trunc = MockNvmlBackend {
            init_calls: AtomicUsize::new(0),
            result: Ok(Vec::new()),
        };
        let col_trunc = collect_linux_gpus_with_reader(
            &trunc_reader,
            Some(&nvml_trunc),
            false,
            &host,
            1_700_000_000_000,
            deadline,
        );
        assert!(col_trunc.truncated);
        assert_eq!(
            nvml_trunc.init_calls.load(Ordering::SeqCst),
            0,
            "truncated PCI inventory must skip global NVML init"
        );
        assert_eq!(col_trunc.gpus.len(), 1);
        assert_eq!(col_trunc.gpus[0].temp_c.reason(), Some(Reason::GpuSleeping));
        assert!(
            col_trunc
                .warnings
                .iter()
                .any(|(code, _)| code == "nvml_skipped_sleeping_peer")
        );
    }

    /// Regression test for `final-linux-remote-block-mounts-probed`: ext4 on remote block devices
    /// (`/dev/rbd0`, `/dev/nbd0`, etc.) and sysfs remote transports (`iscsi`, `rbd`, `ceph`, `nbd`,
    /// `drbd`, `aoe`, `fcoe`) are rejected BEFORE any mount `open`/`fstatvfs`.
    #[test]
    fn final_linux_remote_block_mounts_filtered_before_probe() {
        use crate::hardware::linux::{is_remote_block_source, is_remote_sysfs_block_device_at};

        assert!(is_remote_block_source("/dev/rbd0"));
        assert!(is_remote_block_source("/dev/nbd0p1"));
        assert!(is_remote_block_source("/dev/drbd0"));
        assert!(is_remote_block_source("/dev/aoe0"));
        assert!(is_remote_block_source("/dev/iscsi0"));
        assert!(is_remote_block_source(
            "/dev/disk/by-path/ip-10.0.0.5:3260-iscsi-iqn.2020-lun-0"
        ));
        assert!(!is_remote_block_source("/dev/nvme0n1p2"));
        assert!(!is_remote_block_source("/dev/sda1"));

        let (mounts, _) = parse_mountinfo_local_mounts(
            "20 1 259:2 / / rw - ext4 /dev/nvme0n1p2 rw\n\
             21 20 252:0 / /mnt/ceph rw - ext4 /dev/rbd0 rw\n\
             22 20 43:0 / /mnt/nbd rw - ext4 /dev/nbd0 rw\n\
             23 20 147:0 / /mnt/drbd rw - xfs /dev/drbd0 rw\n\
             24 20 152:0 / /mnt/aoe rw - ext4 /dev/aoe0 rw\n\
             25 20 8:16 / /mnt/iscsi rw - ext4 /dev/iscsi0 rw\n",
        );
        assert_eq!(mounts.len(), 1);
        assert_eq!(mounts[0].mount_point, "/");

        // Realistic Open-iSCSI LUN exposed as generic `/dev/sda1` under `host4/session2` with
        // NO synthetic `TRANSPORT=iscsi` uevent marker MUST be rejected before open/fstatvfs.
        let tmp_sys = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tests/hardware-remote-blk")
            .join(format!("{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_sys);
        let iscsi_part =
            tmp_sys.join("devices/platform/host4/session2/target4:0:0/4:0:0:0/block/sda/sda1");
        let iscsi_disk = iscsi_part.parent().expect("sda parent");
        std::fs::create_dir_all(&iscsi_part).expect("create iscsi partition dir");
        std::fs::create_dir_all(iscsi_disk.join("device")).expect("create iscsi disk device dir");
        std::fs::write(iscsi_part.join("partition"), "1\n").expect("write partition");
        // Strictly generic SCSI uevent — zero `TRANSPORT=iscsi` marker!
        std::fs::write(
            iscsi_disk.join("device/uevent"),
            "DRIVER=sd\nSUBSYSTEM=scsi\nDEVTYPE=scsi_device\n",
        )
        .expect("write generic scsi uevent");
        let dev_block_dir = tmp_sys.join("dev/block");
        std::fs::create_dir_all(&dev_block_dir).expect("create dev/block");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&iscsi_part, dev_block_dir.join("8:1"))
                .expect("symlink 8:1");
        }
        assert!(
            is_remote_sysfs_block_device_at(&tmp_sys, "/dev/sda1", "8:1"),
            "Open-iSCSI generic SCSI leaf beneath host4/session2 must be rejected before open/fstatvfs"
        );

        // Also verify `<sys_root>/class/iscsi_host/host5` catches an iSCSI host without a `sessionN` path segment.
        let iscsi_host_part = tmp_sys
            .join("devices/pci0000:00/0000:00:1c.0/host5/target5:0:0/5:0:0:0/block/sdb/sdb1");
        std::fs::create_dir_all(&iscsi_host_part).expect("create iscsi_host part");
        std::fs::create_dir_all(tmp_sys.join("class/iscsi_host/host5"))
            .expect("create class/iscsi_host/host5");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&iscsi_host_part, dev_block_dir.join("8:17"))
                .expect("symlink 8:17");
        }
        assert!(
            is_remote_sysfs_block_device_at(&tmp_sys, "/dev/sdb1", "8:17"),
            "SCSI device under /sys/class/iscsi_host/host5 must be rejected as remote"
        );

        // Local SATA/SCSI control `/dev/sda1` under `pci0000:00/0000:00:1f.2/ata1/host0/...` MUST be accepted.
        let local_scsi_part = tmp_sys
            .join("devices/pci0000:00/0000:00:1f.2/ata1/host0/target0:0:0/0:0:0:0/block/sda/sda1");
        let local_scsi_disk = local_scsi_part.parent().expect("local sda parent");
        std::fs::create_dir_all(&local_scsi_part).expect("create local scsi part");
        std::fs::create_dir_all(local_scsi_disk.join("device")).expect("create local scsi dev");
        std::fs::write(local_scsi_part.join("partition"), "1\n").expect("write local partition");
        std::fs::write(
            local_scsi_disk.join("device/uevent"),
            "DRIVER=sd\nSUBSYSTEM=scsi\nDEVTYPE=scsi_device\n",
        )
        .expect("write local scsi uevent");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&local_scsi_part, dev_block_dir.join("8:33"))
                .expect("symlink 8:33");
        }
        assert!(
            !is_remote_sysfs_block_device_at(&tmp_sys, "/dev/sdc1", "8:33"),
            "local PCI/ATA SCSI partition under host0 must be accepted as local"
        );

        let local_dev = tmp_sys.join("devices/pci0000:00/0000:00:1d.0/nvme/nvme0/nvme0n1");
        std::fs::create_dir_all(local_dev.join("device")).expect("create local nvme sysfs dir");
        std::fs::write(
            local_dev.join("device/uevent"),
            "DRIVER=nvme\nSUBSYSTEM=pci\n",
        )
        .expect("write nvme uevent");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&local_dev, dev_block_dir.join("259:0"))
                .expect("symlink 259:0");
        }
        assert!(
            !is_remote_sysfs_block_device_at(&tmp_sys, "/dev/nvme0n1", "259:0"),
            "local NVMe block backing must be accepted"
        );
        let _ = std::fs::remove_dir_all(&tmp_sys);
    }

    /// Regression test for `final-mixed-apu-carveout-unmodeled`: one confirmed AMD integrated APU
    /// alongside a discrete GPU still models the APU carveout once and keeps discrete VRAM strictly
    /// excluded from recovered host RAM.
    #[test]
    fn final_mixed_amd_apu_plus_discrete_gpu_models_carveout_once() {
        let prov = Provenance::observed("sysfs:test", 1_700_000_000_000);
        let host = HostIdentityFacts::unavailable("linux", "x86_64", Reason::NotPresent, &prov);
        let meminfo = parse_meminfo_full(
            "MemTotal: 33030144 kB\nMemAvailable: 26214400 kB\n", // 31.5 GiB OS-visible
        );
        let mut memory = build_linux_memory_facts(
            &meminfo,
            &linux::CgroupMemoryState::default(),
            None,
            None,
            None,
            None,
            None,
            1_700_000_000_000,
        );
        let orig_vis = memory.os_visible_total_bytes.value().copied().expect("vis");

        let apu = GpuDeviceFact {
            entity_id: "gpu:0".to_string(),
            dedup_key: "0:c4:00.0".to_string(),
            pci_slot: Some("0:c4:00.0".to_string()),
            vendor_id: Some(0x1002),
            device_id: Some(0x15bf),
            vendor_name: "AMD".to_string(),
            name: Reading::available("AMD Radeon 780M".to_string(), prov.clone()),
            class: GpuClass::IntegratedApu,
            pool_id: PoolId("host_ram".to_string()),
            driver: Reading::available("amdgpu".to_string(), prov.clone()),
            runtime_status: Reading::available("active".to_string(), prov.clone()),
            sleeping: false,
            pci_sleeping: false,
            vram_total_bytes: Reading::available(512 * MIB, prov.clone()),
            vram_used_bytes: Reading::available(64 * MIB, prov.clone()),
            vram_free_bytes: Reading::available(448 * MIB, prov.clone()),
            gtt_total_bytes: Reading::available(16 * GIB, prov.clone()),
            metal_recommended_max_bytes: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
            compute_capability: Reading::unavailable(Reason::NotPresent, prov.clone()),
            utilization_pct: Reading::unavailable(Reason::NotPresent, prov.clone()),
            clock_mhz: Reading::unavailable(Reason::NotPresent, prov.clone()),
            mem_clock_mhz: Reading::unavailable(Reason::NotPresent, prov.clone()),
            temp_c: Reading::unavailable(Reason::NotPresent, prov.clone()),
            fan_rpm: Reading::unavailable(Reason::NotPresent, prov.clone()),
            power_w: Reading::unavailable(Reason::NotPresent, prov.clone()),
            pcie_link: Reading::unavailable(Reason::NotPresent, prov.clone()),
            is_mobile: false,
        };
        let mut discrete = apu.clone();
        discrete.entity_id = "gpu:1".to_string();
        discrete.dedup_key = "0:01:00.0".to_string();
        discrete.pci_slot = Some("0:01:00.0".to_string());
        discrete.vendor_id = Some(0x10de);
        discrete.device_id = Some(0x2684);
        discrete.vendor_name = "NVIDIA".to_string();
        discrete.name = Reading::available("NVIDIA GeForce RTX 4090".to_string(), prov.clone());
        discrete.class = GpuClass::Discrete;
        discrete.driver = Reading::available("nvidia".to_string(), prov.clone());
        discrete.vram_total_bytes = Reading::available(24 * GIB, prov.clone());
        discrete.vram_used_bytes = Reading::available(2 * GIB, prov.clone());
        discrete.vram_free_bytes = Reading::available(22 * GIB, prov.clone());
        discrete.gtt_total_bytes = Reading::unavailable(Reason::NotPresent, prov);

        let mut gpus = vec![apu, discrete];
        let pools = classify_pools(&host, &mut memory, &mut gpus, 1_700_000_000_000);

        // Recovered host RAM adds ONLY the 512 MiB APU carveout — never the 24 GiB discrete VRAM!
        assert_eq!(memory.amd_apu_carveout_bytes.value(), Some(&(512 * MIB)));
        assert_eq!(
            memory.amd_apu_recovered_ram_bytes.value(),
            Some(&(orig_vis + 512 * MIB))
        );
        assert_eq!(memory.os_visible_total_bytes.value(), Some(&orig_vis));
        assert_eq!(pools.len(), 3, "host_ram + gpu:0 (APU) + gpu:1 (Discrete)");
        assert_eq!(pools[0].kind, PoolKindFact::HostRam);
        assert_eq!(pools[0].carveout_bytes.value(), Some(&(512 * MIB)));
        assert_eq!(pools[1].kind, PoolKindFact::ApuCarveout);
        assert_eq!(pools[1].pool_id, PoolId("gpu:0".to_string()));
        assert_eq!(
            pools[1].modeled_working_set_bytes.value(),
            Some(&(16 * GIB + 512 * MIB))
        );
        assert_eq!(pools[2].kind, PoolKindFact::DiscreteVram);
        assert_eq!(pools[2].pool_id, PoolId("gpu:1".to_string()));
        assert_eq!(pools[2].installed_bytes.value(), Some(&(24 * GIB)));
        assert_eq!(gpus[0].pool_id, PoolId("gpu:0".to_string()));
        assert_eq!(gpus[1].pool_id, PoolId("gpu:1".to_string()));
    }

    /// Regression test for `final-macos-native-vitals-unwired`: verifies portable SMC fourcc and value decoding.
    #[test]
    fn final_macos_smc_fourcc_and_value_decoders() {
        use crate::hardware::macos::{decode_smc_value, smc_fourcc};

        assert_eq!(smc_fourcc(b"Tp09"), 0x5470_3039);
        assert_eq!(smc_fourcc(b"PSTR"), 0x5053_5452);

        let mut flt_bytes = [0u8; 32];
        flt_bytes[..4].copy_from_slice(&47.5_f32.to_le_bytes());
        assert_eq!(decode_smc_value(*b"flt ", 4, &flt_bytes), Some(47.5));

        let mut sp78_bytes = [0u8; 32];
        sp78_bytes[..2].copy_from_slice(&(52i16 * 256 + 128).to_be_bytes());
        assert_eq!(decode_smc_value(*b"sp78", 2, &sp78_bytes), Some(52.5));

        let mut fpe2_bytes = [0u8; 32];
        fpe2_bytes[..2].copy_from_slice(&(1200u16 * 4).to_be_bytes());
        assert_eq!(decode_smc_value(*b"fpe2", 2, &fpe2_bytes), Some(1200.0));

        let mut ui16_bytes = [0u8; 32];
        ui16_bytes[..2].copy_from_slice(&2u16.to_be_bytes());
        assert_eq!(decode_smc_value(*b"ui16", 2, &ui16_bytes), Some(2.0));
    }

    /// Regression test for `final-macos-native-vitals-unwired`: verifies `apply_macos_ioreport_delta`
    /// feeds paired IOReport channels through `parse_macos_ioreport_delta` and frequency residency
    /// parsers into `Facts` (`power_meters`, `gpus[0].power_w`, `gpus[0].utilization_pct`, `cpu.busy_pct`).
    #[test]
    fn final_macos_ioreport_apply_delta_populates_power_and_residency() {
        use crate::hardware::macos::{
            MacosIoReportChannel, MacosMetalInput, MacosSmcInput, MacosSysctlInput,
            apply_macos_ioreport_delta, build_macos_facts_from_inputs,
        };

        let sysctl = MacosSysctlInput {
            hostname: Some("m4-studio".to_string()),
            os_release: Some("24.2.0".to_string()),
            os_product_version: Some("15.2".to_string()),
            arch: "aarch64".to_string(),
            cpu_brand: Some("Apple M4 Max".to_string()),
            physical_cpu: Some(16),
            logical_cpu: Some(16),
            memsize_bytes: Some(128 * GIB),
            available_ram_bytes: Some(96 * GIB),
            boot_time_unix_secs: Some(1_700_000_000),
            now_unix_secs: 1_700_003_600,
            ..MacosSysctlInput::default()
        };
        let metal = MacosMetalInput {
            device_name: Some("Apple M4 Max".to_string()),
            registry_id: Some(0x1000_0042),
            has_unified_memory: true,
            recommended_max_working_set_bytes: Some(96 * GIB),
            current_allocated_bytes: Some(4 * GIB),
        };
        let smc = MacosSmcInput {
            cpu_temp_c: Some(48.0),
            gpu_temp_c: Some(45.0),
            fans_rpm: vec![("Fan 0".to_string(), 1100.0)],
            system_power_w: Some(28.5),
        };
        let at_ms = 1_700_003_600_000;
        let mut facts = build_macos_facts_from_inputs(
            &sysctl,
            Some(&metal),
            Some(&smc),
            &[],
            Vec::new(),
            Vec::new(),
            at_ms,
        );

        let prev = vec![
            MacosIoReportChannel {
                name: "CPU Energy".to_string(),
                unit: "uJ".to_string(),
                energy_value: 1_000_000,
                residency_bins: Vec::new(),
            },
            MacosIoReportChannel {
                name: "GPU Energy".to_string(),
                unit: "mJ".to_string(),
                energy_value: 5_000,
                residency_bins: Vec::new(),
            },
            MacosIoReportChannel {
                name: "CPU Stats".to_string(),
                unit: "ticks".to_string(),
                energy_value: 0,
                residency_bins: vec![1_000, 500, 500],
            },
            MacosIoReportChannel {
                name: "GPU Stats".to_string(),
                unit: "ticks".to_string(),
                energy_value: 0,
                residency_bins: vec![2_000, 1_000],
            },
        ];
        let now = vec![
            MacosIoReportChannel {
                name: "CPU Energy".to_string(),
                unit: "uJ".to_string(),
                energy_value: 5_000_000, // +4 J / 0.5 s = 8.0 W
                residency_bins: Vec::new(),
            },
            MacosIoReportChannel {
                name: "GPU Energy".to_string(),
                unit: "mJ".to_string(),
                energy_value: 11_000, // +6 J / 0.5 s = 12.0 W
                residency_bins: Vec::new(),
            },
            MacosIoReportChannel {
                name: "CPU Stats".to_string(),
                unit: "ticks".to_string(),
                energy_value: 0,
                residency_bins: vec![1_500, 1_000, 1_500], // delta: idle=500, active=1500 -> 75%
            },
            MacosIoReportChannel {
                name: "GPU Stats".to_string(),
                unit: "ticks".to_string(),
                energy_value: 0,
                residency_bins: vec![2_200, 1_800], // delta: idle=200, active=800 -> 80%
            },
        ];

        apply_macos_ioreport_delta(&mut facts, &prev, &now, Duration::from_millis(500), at_ms);

        let cpu_pwr = facts
            .power_meters
            .iter()
            .find(|m| m.entity_id == "power:ioreport:cpu")
            .expect("cpu ioreport meter");
        assert!(
            cpu_pwr.nested,
            "CPU component meter must be nested when whole-system SMC meter is present"
        );
        assert!((*cpu_pwr.watts.value().expect("cpu watts") - 8.0).abs() < 1e-6);

        let gpu_pwr = facts
            .power_meters
            .iter()
            .find(|m| m.entity_id == "power:ioreport:gpu")
            .expect("gpu ioreport meter");
        assert!(gpu_pwr.nested);
        assert!((*gpu_pwr.watts.value().expect("gpu watts") - 12.0).abs() < 1e-6);
        assert!((*facts.gpus[0].power_w.value().expect("gpu.power_w") - 12.0).abs() < 1e-6);
        assert!(
            (*facts.cpu.busy_pct.value().expect("cpu.busy_pct") - 75.0).abs() < 1e-6,
            "expected 75% CPU residency busy_pct"
        );
        assert!(
            (*facts.gpus[0]
                .utilization_pct
                .value()
                .expect("gpu.utilization_pct")
                - 80.0)
                .abs()
                < 1e-6,
            "expected 80% GPU residency utilization_pct"
        );
    }

    /// Regression test for `final-macos-native-vitals-unwired`: proves that when the outer
    /// `--sample`/`--watch` collector elapsed window (`100ms`) diverges from the actual native
    /// `IOReportCreateSamples` capture interval (`1000ms`), `MacosIoReportSample::delta_since` and
    /// `apply_macos_ioreport_delta` divide by the measured `1000ms` capture interval (`10.0 J / 1s = 10.0 W`,
    /// NOT `100.0 W`) and record `elapsed_ms = Some(1000)` in provenance, while guarding zero intervals.
    #[test]
    fn final_macos_ioreport_uses_exact_capture_interval_not_outer_elapsed() {
        use crate::hardware::macos::{
            MacosIoReportChannel, MacosIoReportSample, MacosMetalInput, MacosSysctlInput,
            apply_macos_ioreport_delta, apply_macos_ioreport_sample_delta,
            build_macos_facts_from_inputs,
        };
        use crate::sysinfo::sample::derive_facts;

        let sysctl = MacosSysctlInput {
            hostname: Some("m4-delayed".to_string()),
            os_release: Some("24.2.0".to_string()),
            os_product_version: Some("15.2".to_string()),
            arch: "aarch64".to_string(),
            cpu_brand: Some("Apple M4 Pro".to_string()),
            physical_cpu: Some(14),
            logical_cpu: Some(14),
            memsize_bytes: Some(48 * GIB),
            available_ram_bytes: Some(32 * GIB),
            boot_time_unix_secs: Some(1_700_000_000),
            now_unix_secs: 1_700_003_600,
            ..MacosSysctlInput::default()
        };
        let metal = MacosMetalInput {
            device_name: Some("Apple M4 Pro".to_string()),
            registry_id: Some(0x1000_0099),
            has_unified_memory: true,
            recommended_max_working_set_bytes: Some(36 * GIB),
            current_allocated_bytes: Some(2 * GIB),
        };
        let at_ms = 1_700_003_600_000;
        let prev_facts = build_macos_facts_from_inputs(
            &sysctl,
            Some(&metal),
            None,
            &[],
            Vec::new(),
            Vec::new(),
            at_ms,
        );
        let mut facts = build_macos_facts_from_inputs(
            &sysctl,
            Some(&metal),
            None,
            &[],
            Vec::new(),
            Vec::new(),
            at_ms + 1_000,
        );

        // Simulate outer `--sample`/`--watch` interval of 100ms while actual IOReportCreateSamples
        // captures were separated by 1000ms (e.g., 900ms delayed outer collector).
        let outer_elapsed = Duration::from_millis(100);
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_millis(1000);
        let prev_sample = MacosIoReportSample::from_channels(
            t0,
            vec![MacosIoReportChannel {
                name: "GPU Energy".to_string(),
                unit: "mJ".to_string(),
                energy_value: 2_000,
                residency_bins: Vec::new(),
            }],
        );
        let now_sample = MacosIoReportSample::from_channels(
            t1,
            vec![MacosIoReportChannel {
                name: "GPU Energy".to_string(),
                unit: "mJ".to_string(),
                energy_value: 12_000, // +10_000 mJ = +10.0 J
                residency_bins: Vec::new(),
            }],
        );

        let (delta, ioreport_elapsed) = now_sample
            .delta_since(&prev_sample)
            .expect("positive IOReport capture interval must produce delta");
        assert_eq!(ioreport_elapsed, Duration::from_millis(1000));
        assert_ne!(ioreport_elapsed, outer_elapsed);

        apply_macos_ioreport_delta(
            &mut facts,
            &delta.prev_channels,
            &delta.now_channels,
            ioreport_elapsed,
            at_ms + 1_000,
        );
        // Outer derive_facts runs with outer_elapsed = 100ms and must preserve IOReport watts + provenance.
        let derived = derive_facts(Some(&prev_facts), &facts, outer_elapsed);
        assert_eq!(derived.sampled_elapsed_ms, Some(100));

        let gpu_pwr = derived
            .power_meters
            .iter()
            .find(|m| m.entity_id == "power:ioreport:gpu")
            .expect("gpu ioreport meter");
        let watts = *gpu_pwr.watts.value().expect("gpu watts available");
        assert!(
            (watts - 10.0).abs() < 1e-6,
            "expected 10.0 W from 10.0 J / 1000ms (NOT 100.0 W from 100ms outer_elapsed), got {watts}"
        );
        assert_eq!(
            gpu_pwr.watts.provenance().elapsed_ms,
            Some(1000),
            "provenance interval_ms/elapsed_ms must reflect actual IOReport capture interval (1000ms)"
        );
        assert!((*derived.gpus[0].power_w.value().expect("gpu.power_w") - 10.0).abs() < 1e-6);
        assert_eq!(derived.gpus[0].power_w.provenance().elapsed_ms, Some(1000));

        // Zero capture interval must be rejected by both `delta_since` and `apply_macos_ioreport_delta`.
        let zero_now = MacosIoReportSample::from_channels(t0, now_sample.channels.clone());
        assert!(zero_now.delta_since(&prev_sample).is_none());
        let mut zero_facts = prev_facts.clone();
        assert!(
            apply_macos_ioreport_sample_delta(&mut zero_facts, &prev_sample, &zero_now, at_ms)
                .is_none()
        );
        apply_macos_ioreport_delta(
            &mut zero_facts,
            &delta.prev_channels,
            &delta.now_channels,
            Duration::ZERO,
            at_ms,
        );
        assert!(
            zero_facts.power_meters.is_empty(),
            "zero ioreport_elapsed must not emit power meters"
        );
    }

    /// Regression test for Azure/cloud virtual-VM sysfs attributes: inactive/unnegotiated RDMA VF
    /// rates (`"0 Gb/sec"`, `"Unknown"`, empty, or `!active`), empty/`"unknown"` NIC `speed`,
    /// empty hwmon/powercap/battery attributes, and ACPI absolute-zero temperature sentinels
    /// (`<= -273_000` m°C) must map to `Reason::NotPresent` (healthy exit `0`) while genuinely
    /// malformed non-zero attributes on active devices still map to `Reason::InvalidData`.
    #[test]
    fn cloud_vm_inactive_and_sentinel_sysfs_attributes_map_to_not_present_not_invalid_data() {
        use crate::hardware::linux::sensors::parse_hwmon_helper_output;

        let at_ms = 1_700_000_000_000;
        let deadline = Instant::now() + Duration::from_secs(2);

        // 1. RDMA VF ports: inactive, "0 Gb/sec", "Unknown", empty -> NotPresent; malformed active -> InvalidData.
        let mut rdma_reader = MockSysfsReader::new();
        rdma_reader
            .dir("/sys/class/infiniband", &["mlx5_0"])
            .dir(
                "/sys/class/infiniband/mlx5_0/ports",
                &["1", "2", "3", "4", "5"],
            )
            .file("/sys/class/infiniband/mlx5_0/ports/1/state", "1: DOWN\n")
            .file(
                "/sys/class/infiniband/mlx5_0/ports/1/link_layer",
                "Ethernet\n",
            )
            .file(
                "/sys/class/infiniband/mlx5_0/ports/1/rate",
                "bogus-while-down\n",
            )
            .file("/sys/class/infiniband/mlx5_0/ports/2/state", "4: ACTIVE\n")
            .file(
                "/sys/class/infiniband/mlx5_0/ports/2/link_layer",
                "Ethernet\n",
            )
            .file("/sys/class/infiniband/mlx5_0/ports/2/rate", "0 Gb/sec\n")
            .file("/sys/class/infiniband/mlx5_0/ports/3/state", "4: ACTIVE\n")
            .file(
                "/sys/class/infiniband/mlx5_0/ports/3/link_layer",
                "Ethernet\n",
            )
            .file("/sys/class/infiniband/mlx5_0/ports/3/rate", "Unknown\n")
            .file("/sys/class/infiniband/mlx5_0/ports/4/state", "4: ACTIVE\n")
            .file(
                "/sys/class/infiniband/mlx5_0/ports/4/link_layer",
                "Ethernet\n",
            )
            .file("/sys/class/infiniband/mlx5_0/ports/4/rate", "   \n")
            .file("/sys/class/infiniband/mlx5_0/ports/5/state", "4: ACTIVE\n")
            .file(
                "/sys/class/infiniband/mlx5_0/ports/5/link_layer",
                "Ethernet\n",
            )
            .file(
                "/sys/class/infiniband/mlx5_0/ports/5/rate",
                "corrupt Gb/sec\n",
            );

        let (rdma_ports, _) = collect_linux_rdma_with_reader(&rdma_reader, at_ms, deadline);
        assert_eq!(rdma_ports.len(), 5);
        for port_num in 1..=4u32 {
            let p = rdma_ports
                .iter()
                .find(|r| r.port == port_num)
                .expect("rdma port");
            assert_eq!(
                p.rate_gbps.reason(),
                Some(Reason::NotPresent),
                "port {port_num} should be NotPresent"
            );
        }
        let p5 = rdma_ports
            .iter()
            .find(|r| r.port == 5)
            .expect("rdma port 5");
        assert_eq!(p5.rate_gbps.reason(), Some(Reason::InvalidData));

        // 2. Virtual NIC speed: empty & "unknown" -> NotPresent; malformed non-numeric -> InvalidData.
        let mut net_reader = MockSysfsReader::new();
        net_reader
            .dir("/sys/class/net", &["eth0", "eth1", "eth2"])
            .file("/sys/class/net/eth0/operstate", "up\n")
            .file("/sys/class/net/eth0/carrier", "1\n")
            .file("/sys/class/net/eth0/type", "1\n")
            .file("/sys/class/net/eth0/speed", "\n")
            .file("/sys/class/net/eth1/operstate", "up\n")
            .file("/sys/class/net/eth1/carrier", "1\n")
            .file("/sys/class/net/eth1/type", "1\n")
            .file("/sys/class/net/eth1/speed", "Unknown\n")
            .file("/sys/class/net/eth2/operstate", "up\n")
            .file("/sys/class/net/eth2/carrier", "1\n")
            .file("/sys/class/net/eth2/type", "1\n")
            .file("/sys/class/net/eth2/speed", "not-a-speed\n");
        let net_col = collect_linux_net_with_reader(&net_reader, &BTreeMap::new(), at_ms, deadline);
        let iface_reason = |name: &str| {
            net_col
                .interfaces
                .iter()
                .find(|i| i.name == name)
                .expect("iface")
                .link_speed_mbps
                .reason()
        };
        assert_eq!(iface_reason("eth0"), Some(Reason::NotPresent));
        assert_eq!(iface_reason("eth1"), Some(Reason::NotPresent));
        assert_eq!(iface_reason("eth2"), Some(Reason::InvalidData));

        // 3. Hwmon empty attrs + ACPI absolute-zero sentinel (-273150 mC) -> NotPresent; bogus -> InvalidData.
        let mut sensor_reader = MockSysfsReader::new();
        sensor_reader
            .dir("/sys/class/hwmon", &["hwmon0"])
            .dir(
                "/sys/class/hwmon/hwmon0",
                &[
                    "name",
                    "temp1_input",
                    "temp2_input",
                    "temp3_input",
                    "fan1_input",
                    "fan2_input",
                    "power1_input",
                    "power2_input",
                ],
            )
            .file("/sys/class/hwmon/hwmon0/name", "acpitz\n")
            .file("/sys/class/hwmon/hwmon0/temp1_input", "-273150\n")
            .file("/sys/class/hwmon/hwmon0/temp2_input", "   \n")
            .file("/sys/class/hwmon/hwmon0/temp3_input", "999000\n")
            .file("/sys/class/hwmon/hwmon0/fan1_input", "\n")
            .file("/sys/class/hwmon/hwmon0/fan2_input", "-5\n")
            .file("/sys/class/hwmon/hwmon0/power1_input", "\n")
            .file("/sys/class/hwmon/hwmon0/power2_input", "bad_uw\n")
            .dir("/sys/class/powercap", &["intel-rapl:0"])
            .file("/sys/class/powercap/intel-rapl:0/name", "package-0\n")
            .file("/sys/class/powercap/intel-rapl:0/energy_uj", "\n")
            .dir("/sys/class/power_supply", &["BAT0"])
            .file("/sys/class/power_supply/BAT0/type", "Battery\n")
            .file("/sys/class/power_supply/BAT0/capacity", "\n")
            .file("/sys/class/power_supply/BAT0/cycle_count", "\n")
            .file("/sys/class/power_supply/BAT0/power_now", "\n");

        let scol = collect_linux_sensors_with_reader(
            &sensor_reader,
            &std::collections::BTreeSet::new(),
            &FamilyMask::all_instant(),
            at_ms,
            deadline,
        );
        let temp_reason = |id: &str| {
            scol.temps
                .iter()
                .find(|t| t.entity_id == id)
                .expect("temp")
                .temp_c
                .reason()
        };
        assert_eq!(temp_reason("temp:hwmon0:temp1"), Some(Reason::NotPresent));
        assert_eq!(temp_reason("temp:hwmon0:temp2"), Some(Reason::NotPresent));
        assert_eq!(temp_reason("temp:hwmon0:temp3"), Some(Reason::InvalidData));
        let fan_reason = |id: &str| {
            scol.fans
                .iter()
                .find(|f| f.entity_id == id)
                .expect("fan")
                .rpm
                .reason()
        };
        assert_eq!(fan_reason("fan:hwmon0:fan1"), Some(Reason::NotPresent));
        assert_eq!(fan_reason("fan:hwmon0:fan2"), Some(Reason::InvalidData));
        let pwr_reason = |id: &str| {
            scol.power_meters
                .iter()
                .find(|p| p.entity_id == id)
                .expect("pwr")
                .watts
                .reason()
        };
        assert_eq!(pwr_reason("power:hwmon0:power1"), Some(Reason::NotPresent));
        assert_eq!(pwr_reason("power:hwmon0:power2"), Some(Reason::InvalidData));
        let rapl = scol
            .power_meters
            .iter()
            .find(|p| p.entity_id == "powercap:intel-rapl:0")
            .expect("rapl");
        assert_eq!(rapl.energy_uj.reason(), Some(Reason::NotPresent));
        assert_eq!(
            scol.batteries[0].capacity_pct.reason(),
            Some(Reason::NotPresent)
        );
        assert_eq!(
            scol.batteries[0].cycle_count.reason(),
            Some(Reason::NotPresent)
        );
        assert_eq!(scol.batteries[0].power_w.reason(), Some(Reason::NotPresent));

        // 4. Supervised hwmon helper parser matches the same ACPI absolute-zero sentinel rule.
        let helper_out = b"NAME acpitz\nTEMP temp1 -273200\nTEMP temp2 999000\n";
        let hcol =
            parse_hwmon_helper_output("hwmon0", helper_out, &FamilyMask::all_instant(), at_ms);
        assert_eq!(hcol.temps[0].temp_c.reason(), Some(Reason::NotPresent));
        assert_eq!(hcol.temps[1].temp_c.reason(), Some(Reason::InvalidData));
    }
}
