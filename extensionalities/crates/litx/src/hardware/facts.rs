//! Module: glassbox-cli shared hardware telemetry facts.
//! File: hardware/facts.rs.
//! Responsibility: Define passive observation types, provenance metadata, unavailable reasons, memory pools, and typed device facts.

use serde::{Deserialize, Serialize};

/// Stable reason explaining why a hardware metric or device reading is unavailable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    /// Reading was denied by OS permissions or sandboxing.
    PermissionDenied,
    /// Metric or provider is not supported on this operating system or target.
    UnsupportedOs,
    /// Hardware device, sensor, or attribute is not present on this host.
    NotPresent,
    /// Optional system library or runtime symbol was not found.
    ToolMissing,
    /// Bounded sensor or device query exceeded its per-read timeout.
    SensorTimeout,
    /// Device is suspended or in a low-power state (`D3cold`/`D3hot`) and was not woken.
    GpuSleeping,
    /// Collection skipped this family because the instant soft budget was exhausted.
    InstantBudgetSkipped,
    /// Field was excluded by `--select` capability projection.
    ExcludedBySelect,
    /// Metric requires a paired delta sample or additional observations.
    InsufficientSamples,
    /// Counter decreased or reset across samples and was rejected.
    CounterReset,
    /// Observed source value was malformed, non-finite, or violated consistency bounds.
    InvalidData,
}

impl Reason {
    /// Returns the stable `snake_case` wire string for this unavailability reason.
    ///
    /// Accepts `self`. Returns a `'static` string slice matching serde serialization.
    /// Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PermissionDenied => "permission_denied",
            Self::UnsupportedOs => "unsupported_os",
            Self::NotPresent => "not_present",
            Self::ToolMissing => "tool_missing",
            Self::SensorTimeout => "sensor_timeout",
            Self::GpuSleeping => "gpu_sleeping",
            Self::InstantBudgetSkipped => "instant_budget_skipped",
            Self::ExcludedBySelect => "excluded_by_select",
            Self::InsufficientSamples => "insufficient_samples",
            Self::CounterReset => "counter_reset",
            Self::InvalidData => "invalid_data",
        }
    }
}

/// Epistemic classification of a telemetry value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricClass {
    /// Directly read from an authoritative kernel, firmware, or driver counter.
    Observed,
    /// Deterministic arithmetic derived from observed readings (for example, `total - free`).
    Derived,
    /// Heuristic or policy-bounded model estimate (never substituted into observed counters).
    Modeled,
}

impl MetricClass {
    /// Returns the stable `snake_case` wire string for this metric classification.
    ///
    /// Accepts `self`. Returns `"observed"`, `"derived"`, or `"modeled"`.
    /// Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Observed => "observed",
            Self::Derived => "derived",
            Self::Modeled => "modeled",
        }
    }
}

/// Acquisition provenance attached to every [`Reading`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provenance {
    /// Provider identifier (for example, `"procfs:/proc/meminfo"` or `"nvml"`).
    pub provider: String,
    /// Epistemic class distinguishing observed, derived, and modeled quantities.
    pub class: MetricClass,
    /// Optional scope qualifier (for example, `"package"`, `"system"`, or device slot).
    pub scope: Option<String>,
    /// Wall-clock acquisition timestamp in Unix epoch milliseconds.
    pub at_unix_ms: u64,
    /// Optional provider call duration in milliseconds.
    pub elapsed_ms: Option<u64>,
    /// Number of samples represented by this reading (`1` for instant snapshots).
    pub sample_count: u32,
    /// True when the value relies on an estimation heuristic or raw upper bound.
    pub estimated: bool,
    /// True when the reading reflects incomplete underlying coverage.
    pub partial: bool,
}

impl Provenance {
    /// Creates provenance metadata for a directly observed single-sample reading.
    ///
    /// Accepts `provider` identifier and `at_unix_ms` epoch timestamp.
    /// Returns a [`Provenance`] with [`MetricClass::Observed`] and `sample_count = 1`.
    /// Performs no I/O and cannot fail.
    pub fn observed(provider: impl Into<String>, at_unix_ms: u64) -> Self {
        Self {
            provider: provider.into(),
            class: MetricClass::Observed,
            scope: None,
            at_unix_ms,
            elapsed_ms: None,
            sample_count: 1,
            estimated: false,
            partial: false,
        }
    }

    /// Creates provenance metadata for a reading deterministically derived from observations.
    ///
    /// Accepts `provider` identifier and `at_unix_ms` epoch timestamp.
    /// Returns a [`Provenance`] with [`MetricClass::Derived`] and `sample_count = 1`.
    /// Performs no I/O and cannot fail.
    pub fn derived(provider: impl Into<String>, at_unix_ms: u64) -> Self {
        Self {
            provider: provider.into(),
            class: MetricClass::Derived,
            scope: None,
            at_unix_ms,
            elapsed_ms: None,
            sample_count: 1,
            estimated: false,
            partial: false,
        }
    }

    /// Creates provenance metadata for a modeled or policy-bounded reading.
    ///
    /// Accepts `provider` identifier and `at_unix_ms` epoch timestamp.
    /// Returns a [`Provenance`] with [`MetricClass::Modeled`], `estimated = true`, and `sample_count = 1`.
    /// Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub fn modeled(provider: impl Into<String>, at_unix_ms: u64) -> Self {
        Self {
            provider: provider.into(),
            class: MetricClass::Modeled,
            scope: None,
            at_unix_ms,
            elapsed_ms: None,
            sample_count: 1,
            estimated: true,
            partial: false,
        }
    }

    /// Attaches an optional scope label to this [`Provenance`].
    ///
    /// Accepts `self` and `scope`. Returns the updated [`Provenance`].
    /// Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub fn with_scope(mut self, scope: impl Into<String>) -> Self {
        self.scope = Some(scope.into());
        self
    }

    /// Attaches a measured elapsed duration in milliseconds to this [`Provenance`].
    ///
    /// Accepts `self` and `elapsed_ms`. Returns the updated [`Provenance`].
    /// Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub fn with_elapsed_ms(mut self, elapsed_ms: u64) -> Self {
        self.elapsed_ms = Some(elapsed_ms);
        self
    }

    /// Sets the `estimated` flag on this [`Provenance`].
    ///
    /// Accepts `self` and `estimated: bool`. Returns the updated [`Provenance`].
    /// Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub fn with_estimated(mut self, estimated: bool) -> Self {
        self.estimated = estimated;
        self
    }

    /// Sets the `partial` flag on this [`Provenance`].
    ///
    /// Accepts `self` and `partial: bool`. Returns the updated [`Provenance`].
    /// Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub fn with_partial(mut self, partial: bool) -> Self {
        self.partial = partial;
        self
    }
}

/// Typed hardware reading carrying either a verified value or a structured unavailability reason.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Reading<T> {
    /// A valid observation, derivation, or modeled value with provenance.
    Available(T, Provenance),
    /// A missing or skipped reading carrying an explicit [`Reason`] and provenance.
    Unavailable(Reason, Provenance),
}

impl<T> Reading<T> {
    /// Constructs an [`Reading::Available`] value with its [`Provenance`].
    ///
    /// Accepts `value: T` and `provenance: Provenance`. Returns `Reading::Available(value, provenance)`.
    /// Performs no I/O and cannot fail.
    pub fn available(value: T, provenance: Provenance) -> Self {
        Self::Available(value, provenance)
    }

    /// Constructs an [`Reading::Unavailable`] entry with a [`Reason`] and [`Provenance`].
    ///
    /// Accepts `reason: Reason` and `provenance: Provenance`.
    /// Returns `Reading::Unavailable(reason, provenance)`.
    /// Performs no I/O and cannot fail.
    pub fn unavailable(reason: Reason, provenance: Provenance) -> Self {
        Self::Unavailable(reason, provenance)
    }

    /// Returns a reference to the underlying value when available.
    ///
    /// Accepts `&self`. Returns `Some(&T)` for [`Reading::Available`] and `None` for [`Reading::Unavailable`].
    /// Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub fn value(&self) -> Option<&T> {
        match self {
            Self::Available(val, _) => Some(val),
            Self::Unavailable(_, _) => None,
        }
    }

    /// Returns the unavailability [`Reason`] when the reading is unavailable.
    ///
    /// Accepts `&self`. Returns `Some(Reason)` for [`Reading::Unavailable`] and `None` for [`Reading::Available`].
    /// Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub fn reason(&self) -> Option<Reason> {
        match self {
            Self::Available(_, _) => None,
            Self::Unavailable(reason, _) => Some(*reason),
        }
    }

    /// Returns a reference to the attached [`Provenance`] metadata.
    ///
    /// Accepts `&self`. Returns `&Provenance` for both variants.
    /// Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub fn provenance(&self) -> &Provenance {
        match self {
            Self::Available(_, prov) | Self::Unavailable(_, prov) => prov,
        }
    }

    /// Reports whether this reading holds an available value.
    ///
    /// Accepts `&self`. Returns `true` for [`Reading::Available`] and `false` otherwise.
    /// Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub fn is_available(&self) -> bool {
        matches!(self, Self::Available(_, _))
    }
}

/// Stable identifier linking physical memory pools and the devices aliasing them.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PoolId(pub String);

/// Structural kind of a physical or modeled memory pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolKindFact {
    /// Single unified memory pool shared by CPU and GPU (Apple Silicon, GB10, Asahi).
    Unified,
    /// Host system RAM pool on a discrete or CPU-only machine.
    HostRam,
    /// Dedicated VRAM pool belonging to a discrete GPU.
    DiscreteVram,
    /// Modeled integrated APU memory pool combining BIOS carveout and shared GTT.
    ApuCarveout,
}

impl PoolKindFact {
    /// Returns the stable `snake_case` wire string for this pool kind.
    ///
    /// Accepts `self`. Returns `"unified"`, `"host_ram"`, `"discrete_vram"`, or `"apu_carveout"`.
    /// Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unified => "unified",
            Self::HostRam => "host_ram",
            Self::DiscreteVram => "discrete_vram",
            Self::ApuCarveout => "apu_carveout",
        }
    }
}

/// Physical and modeled memory accounting for one distinct memory pool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryPoolFact {
    /// Stable pool identifier (for example, `"unified"`, `"host_ram"`, or `"gpu:0"`).
    pub pool_id: PoolId,
    /// Classification of the memory pool.
    pub kind: PoolKindFact,
    /// Verified physically installed capacity (for example, from SMBIOS type 17).
    pub installed_bytes: Reading<u64>,
    /// Total capacity visible to the operating system (for example, `/proc/meminfo` `MemTotal`).
    pub os_visible_total_bytes: Reading<u64>,
    /// Effective upper memory limit after applying container/cgroup caps.
    pub effective_limit_bytes: Reading<u64>,
    /// Live available headroom bounded by cgroup remainder when constrained.
    pub available_bytes: Reading<u64>,
    /// Live used bytes within this pool.
    pub used_bytes: Reading<u64>,
    /// Exact macOS Metal `recommendedMaxWorkingSetSize`, when observed.
    pub metal_recommended_max_bytes: Reading<u64>,
    /// AMD/integrated GPU Graphics Translation Table (GTT) pool size in bytes, when observed.
    pub gtt_total_bytes: Reading<u64>,
    /// BIOS-reserved APU VRAM carveout size in bytes, when observed.
    pub carveout_bytes: Reading<u64>,
    /// Modeled GPU working-set ceiling (kept separate from observed capacities).
    pub modeled_working_set_bytes: Reading<u64>,
}

/// Operating system, kernel, platform identity, and uptime observations for the host.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HostIdentityFacts {
    /// Hostname reported by the local OS.
    pub hostname: Reading<String>,
    /// Normalized OS family (`"linux"`, `"macos"`, `"windows"`).
    pub os: String,
    /// Pretty OS release string (for example, `"Ubuntu 24.04.1 LTS"`).
    pub os_pretty: Reading<String>,
    /// Kernel release string (for example, `"6.17.0-1026-nvidia"`).
    pub kernel_release: Reading<String>,
    /// Target CPU architecture (`"x86_64"`, `"aarch64"`).
    pub arch: String,
    /// Unique identifier for the current OS boot session.
    pub boot_id: Reading<String>,
    /// Monotonic host uptime in seconds.
    pub uptime_secs: Reading<f64>,
    /// Firmware DMI product name, when readable.
    pub dmi_product_name: Reading<String>,
    /// Windows Subsystem for Linux version (`1` or `2`), when running inside WSL.
    pub wsl_version: Reading<u8>,
    /// Apple Silicon chip brand string (`machdep.cpu.brand_string`), when available.
    pub apple_chip_brand: Reading<String>,
}

/// Processor topology, frequency, tick counters, and load average facts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CpuFacts {
    /// Processor model name string.
    pub model: Reading<String>,
    /// Target CPU architecture (`"x86_64"`, `"aarch64"`).
    pub arch: String,
    /// Physical core count.
    pub physical_cores: Reading<u32>,
    /// Logical hardware thread count.
    pub logical_threads: Reading<u32>,
    /// Aggregate current CPU frequency in MHz.
    pub frequency_mhz: Reading<f64>,
    /// Per-logical-core current frequency readings as `(core_index, mhz)`.
    pub per_core_freq_mhz: Vec<(u32, Reading<f64>)>,
    /// Aggregate CPU utilization percentage (requires delta pair on instant Linux).
    pub busy_pct: Reading<f64>,
    /// Per-core CPU utilization percentage as `(core_index, busy_pct)`.
    pub per_core_busy_pct: Vec<(u32, Reading<f64>)>,
    /// Cumulative total CPU ticks across non-duplicate categories.
    pub total_ticks: Reading<u64>,
    /// Cumulative busy CPU ticks (idle and iowait subtracted once).
    pub busy_ticks: Reading<u64>,
    /// Per-core cumulative `(core_id, total_ticks, busy_ticks)` counters for paired deltas.
    #[serde(default)]
    pub per_core_ticks: Vec<(u32, u64, u64)>,
    /// 1-minute OS load average.
    pub load_avg_1m: Reading<f64>,
}

/// Negotiated and maximum PCIe link speed, width, narrowing status, and one-way bandwidth ceiling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PcieLinkFact {
    /// Current negotiated PCIe generation (`1..=6`), when known.
    pub current_gen: Option<u8>,
    /// Maximum supported PCIe generation (`1..=6`), when known.
    pub max_gen: Option<u8>,
    /// Current negotiated PCIe lane width (for example, `8` or `16`), when known.
    pub current_width: Option<u8>,
    /// Maximum supported PCIe lane width, when known.
    pub max_width: Option<u8>,
    /// Current negotiated per-lane transfer rate in GT/s.
    pub current_speed_gt_s: Option<f64>,
    /// Maximum supported per-lane transfer rate in GT/s.
    pub max_speed_gt_s: Option<f64>,
    /// True only when both `current_width` and `max_width` are positive and `current_width < max_width`.
    pub narrowed: bool,
    /// Estimated one-way decimal bandwidth in GB/s, when link is complete.
    pub bandwidth_gb_s: Option<f64>,
    /// True when bandwidth is a raw upper-bound estimate (for example, Gen6 FLIT pending).
    pub estimated: bool,
    /// True when both positive current transfer rate and positive current width are known.
    pub is_complete: bool,
}

/// High-level GPU memory and attachment classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuClass {
    /// Shares a single unified memory pool with the CPU (Apple Silicon, GB10, Asahi).
    Unified,
    /// Dedicated discrete GPU with its own VRAM pool.
    Discrete,
    /// Integrated APU with BIOS VRAM carveout and shared GTT alias.
    IntegratedApu,
    /// Integrated GPU sharing host memory without a discrete VRAM pool.
    Integrated,
    /// GPU attachment class could not be established.
    Unknown,
}

impl GpuClass {
    /// Returns the stable `snake_case` wire string for this GPU class.
    ///
    /// Accepts `self`. Returns `"unified"`, `"discrete"`, `"integrated_apu"`, `"integrated"`, or `"unknown"`.
    /// Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unified => "unified",
            Self::Discrete => "discrete",
            Self::IntegratedApu => "integrated_apu",
            Self::Integrated => "integrated",
            Self::Unknown => "unknown",
        }
    }
}

/// Deduplicated facts for a single physical GPU device.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuDeviceFact {
    /// Stable entity identifier within this snapshot (for example, `"gpu:0"`).
    pub entity_id: String,
    /// Canonical deduplication key (normalized PCI `domain:bus:dev.fn`, registry ID, or LUID).
    pub dedup_key: String,
    /// Raw or normalized PCI slot string when PCI-attached.
    pub pci_slot: Option<String>,
    /// 16-bit PCI vendor ID when known.
    pub vendor_id: Option<u16>,
    /// 16-bit PCI device ID when known.
    pub device_id: Option<u16>,
    /// Human-readable vendor name (for example, `"NVIDIA"`, `"AMD"`, `"Intel"`, `"Apple"`).
    pub vendor_name: String,
    /// Device display name.
    pub name: Reading<String>,
    /// GPU architectural class.
    pub class: GpuClass,
    /// Memory pool aliased or owned by this GPU.
    pub pool_id: PoolId,
    /// Active kernel driver name (for example, `"nvidia"`, `"amdgpu"`, `"xe"`, `"asahi"`).
    pub driver: Reading<String>,
    /// Observed runtime power status (for example, `"active"`, `"suspended"`, `"D3cold"`).
    pub runtime_status: Reading<String>,
    /// True when the GPU was detected as sleeping and dynamic queries were skipped.
    pub sleeping: bool,
    /// True strictly when this GPU's own PCI `runtime_status` or DRM `power_state` is sleeping or
    /// unconfirmed (never inferred from global NVML suppression caused by another sleeping peer).
    #[serde(default)]
    pub pci_sleeping: bool,
    /// Total dedicated VRAM in bytes.
    pub vram_total_bytes: Reading<u64>,
    /// Used VRAM in bytes.
    pub vram_used_bytes: Reading<u64>,
    /// Free VRAM in bytes.
    pub vram_free_bytes: Reading<u64>,
    /// AMD/integrated GTT pool size in bytes.
    pub gtt_total_bytes: Reading<u64>,
    /// Exact macOS Metal `recommendedMaxWorkingSetSize` in bytes.
    pub metal_recommended_max_bytes: Reading<u64>,
    /// CUDA compute capability string (for example, `"12.1"` or `"8.9"`).
    pub compute_capability: Reading<String>,
    /// GPU compute utilization percentage (`0.0..=100.0`).
    pub utilization_pct: Reading<f64>,
    /// Current GPU graphics clock in MHz.
    pub clock_mhz: Reading<f64>,
    /// Current GPU memory clock in MHz.
    pub mem_clock_mhz: Reading<f64>,
    /// Current GPU temperature in degrees Celsius.
    pub temp_c: Reading<f64>,
    /// Current GPU fan speed in RPM (or unavailable when absent/sleeping).
    pub fan_rpm: Reading<f64>,
    /// Current GPU power draw in watts.
    pub power_w: Reading<f64>,
    /// PCIe link telemetry read at the root-port immediate child.
    pub pcie_link: Reading<PcieLinkFact>,
    /// True when the GPU SKU is a mobile/laptop variant (blocks desktop-only quant assumptions).
    pub is_mobile: bool,
}

/// Host memory, cgroup constraint, swap, ZFS ARC, pressure, and DIMM telemetry facts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryFacts {
    /// Physically installed RAM bytes (for example, from SMBIOS type 17).
    pub installed_bytes: Reading<u64>,
    /// OS-visible total RAM bytes (for example, `/proc/meminfo` `MemTotal`).
    pub os_visible_total_bytes: Reading<u64>,
    /// Tightest active finite Linux cgroup memory cap in bytes.
    pub cgroup_limit_bytes: Reading<u64>,
    /// Current cgroup memory usage matching the active limit.
    pub cgroup_usage_bytes: Reading<u64>,
    /// Effective total RAM bounded by any active finite cgroup limit.
    pub effective_total_bytes: Reading<u64>,
    /// Live available memory bytes (bounded by cgroup remainder; unavailable if constrained usage is unknown).
    pub available_bytes: Reading<u64>,
    /// Live used memory bytes.
    pub used_bytes: Reading<u64>,
    /// Total swap space in bytes.
    pub swap_total_bytes: Reading<u64>,
    /// Free swap space in bytes.
    pub swap_free_bytes: Reading<u64>,
    /// Used swap space in bytes.
    pub swap_used_bytes: Reading<u64>,
    /// ZFS ARC resident size in bytes (kept distinct from available memory).
    pub zfs_arc_bytes: Reading<u64>,
    /// Linux memory PSI `some` 10-second average percentage.
    pub psi_some_avg10: Reading<f64>,
    /// Linux memory PSI `full` 10-second average percentage.
    pub psi_full_avg10: Reading<f64>,
    /// Linux CPU PSI `some` 10-second average percentage.
    pub cpu_psi_some_avg10: Reading<f64>,
    /// Linux I/O PSI `some` 10-second average percentage.
    pub io_psi_some_avg10: Reading<f64>,
    /// Coarse OS memory pressure level (for example, `"normal"`, `"warn"`, `"critical"`).
    pub pressure_level: Reading<String>,
    /// Configured DIMM transfer rate in MT/s from SMBIOS type 17.
    pub dimm_transfer_mts: Reading<u32>,
    /// Observed AMD integrated APU BIOS VRAM carveout in bytes.
    pub amd_apu_carveout_bytes: Reading<u64>,
    /// Recovered physical RAM (`os_visible + carveout` once) for a confirmed lone AMD APU.
    pub amd_apu_recovered_ram_bytes: Reading<u64>,
}

/// Verified local filesystem mount capacity and associated block device I/O counters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiskMountFact {
    /// Stable entity identifier (for example, `"disk:0"`).
    pub entity_id: String,
    /// Mount point path (for example, `"/"` or `"C:\\"`).
    pub mount_point: String,
    /// Backing block device path or name.
    pub device: String,
    /// Local filesystem type (for example, `"ext4"`, `"apfs"`, `"ntfs"`).
    pub fs_type: String,
    /// Total filesystem capacity in bytes.
    pub total_bytes: Reading<u64>,
    /// Available filesystem bytes for unprivileged callers.
    pub available_bytes: Reading<u64>,
    /// Used filesystem bytes.
    pub used_bytes: Reading<u64>,
    /// Cumulative bytes read from the backing block device.
    pub read_bytes_total: Reading<u64>,
    /// Cumulative bytes written to the backing block device.
    pub write_bytes_total: Reading<u64>,
    /// Derived read throughput in bytes/sec (requires paired delta).
    pub read_bytes_per_sec: Reading<f64>,
    /// Derived write throughput in bytes/sec (requires paired delta).
    pub write_bytes_per_sec: Reading<f64>,
}

/// Network interface classification derived from interface kind and corroborated identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NetKind {
    /// Wired Ethernet interface.
    Ethernet,
    /// Wireless 802.11 Wi-Fi interface.
    Wifi,
    /// Corroborated Tailscale overlay tunnel interface.
    Tailscale,
    /// WireGuard VPN interface.
    Wireguard,
    /// Other VPN or point-to-point tunnel interface.
    Vpn,
    /// Virtual or hardware network bridge.
    Bridge,
    /// InfiniBand / RDMA network interface.
    Rdma,
    /// Host loopback interface.
    Loopback,
    /// Unclassified interface kind.
    Other,
}

impl NetKind {
    /// Returns the stable `snake_case` wire string for this network interface kind.
    ///
    /// Accepts `self`. Returns a `'static` snake_case identifier.
    /// Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ethernet => "ethernet",
            Self::Wifi => "wifi",
            Self::Tailscale => "tailscale",
            Self::Wireguard => "wireguard",
            Self::Vpn => "vpn",
            Self::Bridge => "bridge",
            Self::Rdma => "rdma",
            Self::Loopback => "loopback",
            Self::Other => "other",
        }
    }
}

/// Local network interface state, addresses, negotiated link speed, trust, and traffic counters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NetInterfaceFact {
    /// Stable entity identifier (for example, `"net:eth0"`).
    pub entity_id: String,
    /// OS interface name.
    pub name: String,
    /// Corroborated interface kind.
    pub kind: NetKind,
    /// Operational state string (for example, `"up"`, `"down"`, `"unknown"`).
    pub operstate: Reading<String>,
    /// Physical link carrier presence.
    pub carrier: Reading<bool>,
    /// Assigned IPv4 addresses.
    pub ipv4: Vec<String>,
    /// Assigned IPv6 addresses.
    pub ipv6: Vec<String>,
    /// Default IPv4 gateway reachable via this interface, if any.
    pub gateway_v4: Reading<String>,
    /// Default IPv6 gateway reachable via this interface, if any.
    pub gateway_v6: Reading<String>,
    /// Validated positive negotiated link speed in Mbps (down/negative speeds rejected).
    pub link_speed_mbps: Reading<f64>,
    /// Negotiated duplex mode (for example, `"full"`, `"half"`).
    pub duplex: Reading<String>,
    /// Active Wi-Fi security protocol, when passively readable without secret queries.
    pub wifi_security: Reading<String>,
    /// Network trust profile (`"private"`, `"public"`, `"domain"`, or zone), never from IP range alone.
    pub network_trust: Reading<String>,
    /// Cumulative received bytes.
    pub rx_bytes_total: Reading<u64>,
    /// Cumulative transmitted bytes.
    pub tx_bytes_total: Reading<u64>,
    /// Derived receive rate in bytes/sec (requires paired delta).
    pub rx_bytes_per_sec: Reading<f64>,
    /// Derived transmit rate in bytes/sec (requires paired delta).
    pub tx_bytes_per_sec: Reading<f64>,
}

/// Active or inactive RDMA (RoCE or InfiniBand) HCA port telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RdmaPortFact {
    /// Stable entity identifier (for example, `"rdma:rocep1s0f0:1"`).
    pub entity_id: String,
    /// RDMA device name under `/sys/class/infiniband`.
    pub device: String,
    /// 1-based port number on the HCA.
    pub port: u32,
    /// Port state string (for example, `"ACTIVE"` or `"DOWN"`).
    pub state: String,
    /// True when the port state is `ACTIVE`.
    pub active: bool,
    /// Link layer (`"Ethernet"` for RoCE or `"InfiniBand"`).
    pub link_layer: String,
    /// Negotiated link ceiling in Gb/s (for example, `200.0` for 200GbE RoCE).
    pub rate_gbps: Reading<f64>,
}

/// Temperature sensor observation from hwmon, SMC, or vendor driver.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TempSensorFact {
    /// Stable sensor entity identifier.
    pub entity_id: String,
    /// Human-readable sensor label.
    pub label: String,
    /// Underlying chip or driver name.
    pub chip: String,
    /// Temperature reading in degrees Celsius.
    pub temp_c: Reading<f64>,
}

/// Cooling fan tachometer observation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FanSensorFact {
    /// Stable fan entity identifier.
    pub entity_id: String,
    /// Human-readable fan label.
    pub label: String,
    /// Underlying chip or driver name.
    pub chip: String,
    /// Fan speed in RPM (genuine `0.0` RPM preserved as available).
    pub rpm: Reading<f64>,
}

/// Scoped power or energy meter observation with nesting flag to prevent double-summing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PowerMeterFact {
    /// Stable meter entity identifier.
    pub entity_id: String,
    /// Human-readable meter label.
    pub label: String,
    /// Power domain scope (for example, `"system"`, `"package"`, `"subdomain"`, `"gpu"`).
    pub scope: String,
    /// True when this meter is a sub-domain of a broader meter and must not be summed into totals.
    pub nested: bool,
    /// Instantaneous or average power draw in watts.
    pub watts: Reading<f64>,
    /// Cumulative energy counter in microjoules (`powercap` `energy_uj`).
    pub energy_uj: Reading<u64>,
    /// Counter wrap ceiling (`max_energy_range_uj`) in microjoules, when exposed.
    pub max_energy_range_uj: Option<u64>,
}

/// Battery charge, status, signed power flow, health, and cycle-count facts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatteryFact {
    /// Stable battery entity identifier (for example, `"battery:BAT0"`).
    pub entity_id: String,
    /// OS battery device name.
    pub name: String,
    /// Remaining charge percentage (`0.0..=100.0`).
    pub capacity_pct: Reading<f64>,
    /// Charging status string (for example, `"Charging"`, `"Discharging"`, `"Full"`).
    pub status: Reading<String>,
    /// Signed power flow in watts (negative while discharging, positive while charging).
    pub power_w: Reading<f64>,
    /// Battery health percentage (`full / design * 100.0`).
    pub health_pct: Reading<f64>,
    /// Charge cycle count (genuine `0` preserved as available).
    pub cycle_count: Reading<u64>,
}

/// Opt-in top-process observation keyed by `(pid, start_time)` without command-line arguments or environment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProcessSampleFact {
    /// Stable entity identifier (for example `"proc:1234"`).
    pub entity_id: String,
    /// Numeric process identifier.
    pub pid: u32,
    /// Kernel process start timestamp (jiffies / ticks) used to prevent PID reuse aliasing.
    pub start_time: u64,
    /// Sanitized short process name (`comm` only; never `cmdline`, `args`, or `environ`).
    pub name: String,
    /// Resident set size in bytes.
    pub rss_bytes: Reading<u64>,
    /// Observed GPU memory footprint in bytes when available.
    pub gpu_mem_bytes: Reading<u64>,
    /// Cumulative user + kernel CPU ticks for paired delta computation.
    pub cpu_ticks: Reading<u64>,
    /// Derived CPU utilization percentage across a matching `(pid, start_time)` pair.
    pub cpu_pct: Reading<f64>,
}

/// Opt-in local listening TCP or bound unconnected UDP socket observation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ListeningPortFact {
    /// Stable entity identifier (for example `"port:tcp:127.0.0.1:7420"`).
    pub entity_id: String,
    /// Transport protocol (`"tcp"`, `"tcp6"`, `"udp"`, `"udp6"`).
    pub proto: String,
    /// Socket state (`"listen"` for TCP LISTEN, `"bound_unconnected"` for UDP unconnected).
    pub state: String,
    /// Canonical local bound IP address.
    pub local_addr: String,
    /// Local bound port number.
    pub local_port: u16,
    /// Bind scope (`"loopback"`, `"lan"`, `"tailnet"`, `"all"`, or unavailable when ambiguous).
    pub bind_scope: Reading<String>,
    /// Accessible owning process ID, or `PermissionDenied` / `NotPresent` when inaccessible.
    pub pid: Reading<u32>,
    /// Accessible short owning process name (`comm` only; never arguments), or unavailable.
    pub owner: Reading<String>,
}

/// Opt-in local firewall posture collected strictly without privilege escalation (`sudo`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FirewallFacts {
    /// Whether the detected firewall backend is actively enabled (never guessed false when denied).
    pub enabled: Reading<bool>,
    /// Firewall backend name (`"nftables"`, `"ufw"`, `"iptables"`, `"alf"`, `"pf"`, `"windows_firewall"`).
    pub backend: Reading<String>,
    /// Total observed rule count (never reported as `0` on permission denial or complex opaque chains).
    pub rule_count: Reading<u64>,
    /// Comma-joined sorted allowed port specifications when unambiguously readable.
    pub allowed_ports: Reading<String>,
    /// Comma-joined sorted denied port specifications when unambiguously readable.
    pub denied_ports: Reading<String>,
}

impl FirewallFacts {
    /// Constructs a [`FirewallFacts`] where every field is unavailable for `reason`.
    ///
    /// Accepts `reason: Reason` and `prov: &Provenance`.
    /// Returns [`FirewallFacts`] preserving honest unavailability across all five fields.
    /// Performs no I/O and cannot fail.
    pub fn unavailable(reason: Reason, prov: &Provenance) -> Self {
        Self {
            enabled: Reading::unavailable(reason, prov.clone()),
            backend: Reading::unavailable(reason, prov.clone()),
            rule_count: Reading::unavailable(reason, prov.clone()),
            allowed_ports: Reading::unavailable(reason, prov.clone()),
            denied_ports: Reading::unavailable(reason, prov.clone()),
        }
    }
}

/// Derived L4 memory depletion slope (`oom_slope`, positive for depletion in GiB/min).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OomSlopeFact {
    /// Negative OLS slope of effective available GiB over actual elapsed minutes (`+` = depletion).
    pub slope_gib_per_min: Reading<f64>,
    /// Number of contiguous same-boot points included in the OLS fit.
    pub sample_count: u32,
    /// Actual elapsed span covered by the contiguous run in seconds.
    pub span_secs: f64,
    /// Provider identifier for the slope calculation (for example `"ring:ols"`).
    pub provider: String,
}

/// Bounded L5 memory ring arena summary (never exposes raw ring contents).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RingSummaryFact {
    /// Number of currently occupied fixed slots in the ring arena.
    pub slots_used: u64,
    /// Maximum fixed slot capacity strictly below `--max-ring-mb * 2^20`.
    pub slots_capacity: u64,
    /// Total precharged arena and bookkeeping bytes strictly below `--max-ring-mb * 2^20`.
    pub memory_bytes: u64,
    /// Total points evicted due to arena capacity limits.
    pub evicted_total: u64,
    /// True when the arena cap shortened retention below `--window`.
    pub retention_shortened: bool,
}

/// Bounded L5 supervised helper / SMU backoff lease summary (never exposes handles).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaseSummaryFact {
    /// Active un-reaped supervised helper leases.
    pub active_leases: u64,
    /// Cumulative helper timeouts observed in this session.
    pub timed_out_total: u64,
    /// True when any AMD SMU backoff timer is currently active.
    pub smu_backoff_active: bool,
}

/// Complete passive hardware telemetry snapshot collected by [`crate::hardware::collect`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Facts {
    /// Wall-clock acquisition start timestamp in Unix epoch milliseconds.
    pub collected_at_unix_ms: u64,
    /// Monotonic elapsed collection duration in milliseconds.
    pub monotonic_elapsed_ms: u64,
    /// Host identity, OS release, boot ID, and uptime facts.
    pub host: HostIdentityFacts,
    /// CPU model, topology, clocks, ticks, and load average facts.
    pub cpu: CpuFacts,
    /// Host RAM, cgroup cap, swap, ZFS ARC, pressure, and DIMM facts.
    pub memory: MemoryFacts,
    /// Deduplicated memory pools aliasing physical RAM and GPU memory.
    pub pools: Vec<MemoryPoolFact>,
    /// Deduplicated physical GPU devices across all vendors.
    pub gpus: Vec<GpuDeviceFact>,
    /// Verified local filesystem mounts and device I/O counters.
    pub disks: Vec<DiskMountFact>,
    /// Local network interfaces with corroborated classification.
    pub interfaces: Vec<NetInterfaceFact>,
    /// Discovered RDMA (RoCE / InfiniBand) HCA ports.
    pub rdma_ports: Vec<RdmaPortFact>,
    /// Host default IPv4 gateway address, when present.
    pub default_gateway_v4: Reading<String>,
    /// Host default IPv6 gateway address, when present.
    pub default_gateway_v6: Reading<String>,
    /// Temperature sensors across host and awake devices.
    pub temps: Vec<TempSensorFact>,
    /// Fan tachometer sensors across host and awake devices.
    pub fans: Vec<FanSensorFact>,
    /// Scoped power and energy meters.
    pub power_meters: Vec<PowerMeterFact>,
    /// Local battery telemetry.
    pub batteries: Vec<BatteryFact>,
    /// Opt-in top-N processes (`--top 1..=100`, empty when disabled).
    #[serde(default)]
    pub processes: Vec<ProcessSampleFact>,
    /// Active top-N ranking limit when `--top` was enabled.
    #[serde(default)]
    pub top_limit: Option<usize>,
    /// Opt-in listening TCP and bound unconnected UDP sockets (`--ports`, empty when disabled).
    #[serde(default)]
    pub ports: Vec<ListeningPortFact>,
    /// Opt-in read-only local firewall posture (`--firewall`, `None` when disabled).
    #[serde(default)]
    pub firewall: Option<FirewallFacts>,
    /// Opt-in public external IP lookup (`--external-ip`, `None` when disabled).
    #[serde(default)]
    pub external_ip: Option<Reading<String>>,
    /// Actual monotonic elapsed interval in milliseconds when derived from a sample pair.
    #[serde(default)]
    pub sampled_elapsed_ms: Option<u64>,
    /// Derived L4 memory depletion slope (`oom_slope`) in watch sessions.
    #[serde(default)]
    pub oom_slope: Option<OomSlopeFact>,
    /// Bounded L5 ring arena summary in watch sessions.
    #[serde(default)]
    pub ring_summary: Option<RingSummaryFact>,
    /// Bounded L5 helper lease and SMU backoff summary.
    #[serde(default)]
    pub lease_summary: Option<LeaseSummaryFact>,
    /// Non-fatal `(code, message)` collection warnings.
    pub warnings: Vec<(String, String)>,
    /// Family names whose device discovery hit the 256-entry bound.
    pub truncated_families: Vec<String>,
}

impl HostIdentityFacts {
    /// Builds a [`HostIdentityFacts`] with all optional fields unavailable for `reason`.
    ///
    /// Accepts `os`, `arch`, `reason`, and `prov`. Returns an initialized [`HostIdentityFacts`].
    /// Performs no I/O and cannot fail.
    pub fn unavailable(os: &str, arch: &str, reason: Reason, prov: &Provenance) -> Self {
        Self {
            hostname: Reading::unavailable(reason, prov.clone()),
            os: os.to_string(),
            os_pretty: Reading::unavailable(reason, prov.clone()),
            kernel_release: Reading::unavailable(reason, prov.clone()),
            arch: arch.to_string(),
            boot_id: Reading::unavailable(reason, prov.clone()),
            uptime_secs: Reading::unavailable(reason, prov.clone()),
            dmi_product_name: Reading::unavailable(reason, prov.clone()),
            wsl_version: Reading::unavailable(reason, prov.clone()),
            apple_chip_brand: Reading::unavailable(reason, prov.clone()),
        }
    }
}

impl CpuFacts {
    /// Builds a [`CpuFacts`] with all optional fields unavailable for `reason`.
    ///
    /// Accepts `arch`, `reason`, and `prov`. Returns an initialized [`CpuFacts`].
    /// Performs no I/O and cannot fail.
    pub fn unavailable(arch: &str, reason: Reason, prov: &Provenance) -> Self {
        Self {
            model: Reading::unavailable(reason, prov.clone()),
            arch: arch.to_string(),
            physical_cores: Reading::unavailable(reason, prov.clone()),
            logical_threads: Reading::unavailable(reason, prov.clone()),
            frequency_mhz: Reading::unavailable(reason, prov.clone()),
            per_core_freq_mhz: Vec::new(),
            busy_pct: Reading::unavailable(reason, prov.clone()),
            per_core_busy_pct: Vec::new(),
            total_ticks: Reading::unavailable(reason, prov.clone()),
            busy_ticks: Reading::unavailable(reason, prov.clone()),
            per_core_ticks: Vec::new(),
            load_avg_1m: Reading::unavailable(reason, prov.clone()),
        }
    }
}

impl MemoryFacts {
    /// Builds a [`MemoryFacts`] with all fields unavailable for `reason`.
    ///
    /// Accepts `reason` and `prov`. Returns an initialized [`MemoryFacts`].
    /// Performs no I/O and cannot fail.
    pub fn unavailable(reason: Reason, prov: &Provenance) -> Self {
        Self {
            installed_bytes: Reading::unavailable(reason, prov.clone()),
            os_visible_total_bytes: Reading::unavailable(reason, prov.clone()),
            cgroup_limit_bytes: Reading::unavailable(reason, prov.clone()),
            cgroup_usage_bytes: Reading::unavailable(reason, prov.clone()),
            effective_total_bytes: Reading::unavailable(reason, prov.clone()),
            available_bytes: Reading::unavailable(reason, prov.clone()),
            used_bytes: Reading::unavailable(reason, prov.clone()),
            swap_total_bytes: Reading::unavailable(reason, prov.clone()),
            swap_free_bytes: Reading::unavailable(reason, prov.clone()),
            swap_used_bytes: Reading::unavailable(reason, prov.clone()),
            zfs_arc_bytes: Reading::unavailable(reason, prov.clone()),
            psi_some_avg10: Reading::unavailable(reason, prov.clone()),
            psi_full_avg10: Reading::unavailable(reason, prov.clone()),
            cpu_psi_some_avg10: Reading::unavailable(reason, prov.clone()),
            io_psi_some_avg10: Reading::unavailable(reason, prov.clone()),
            pressure_level: Reading::unavailable(reason, prov.clone()),
            dimm_transfer_mts: Reading::unavailable(reason, prov.clone()),
            amd_apu_carveout_bytes: Reading::unavailable(reason, prov.clone()),
            amd_apu_recovered_ram_bytes: Reading::unavailable(reason, prov.clone()),
        }
    }
}

impl Facts {
    /// Builds an empty [`Facts`] snapshot whose scalar fields carry `reason` and `prov`.
    ///
    /// Accepts `collected_at_unix_ms`, `os`, `arch`, `reason`, and `prov`.
    /// Returns an initialized [`Facts`] with empty device vectors.
    /// Performs no I/O and cannot fail.
    pub fn empty(
        collected_at_unix_ms: u64,
        os: &str,
        arch: &str,
        reason: Reason,
        prov: &Provenance,
    ) -> Self {
        Self {
            collected_at_unix_ms,
            monotonic_elapsed_ms: 0,
            host: HostIdentityFacts::unavailable(os, arch, reason, prov),
            cpu: CpuFacts::unavailable(arch, reason, prov),
            memory: MemoryFacts::unavailable(reason, prov),
            pools: Vec::new(),
            gpus: Vec::new(),
            disks: Vec::new(),
            interfaces: Vec::new(),
            rdma_ports: Vec::new(),
            default_gateway_v4: Reading::unavailable(reason, prov.clone()),
            default_gateway_v6: Reading::unavailable(reason, prov.clone()),
            temps: Vec::new(),
            fans: Vec::new(),
            power_meters: Vec::new(),
            batteries: Vec::new(),
            processes: Vec::new(),
            top_limit: None,
            ports: Vec::new(),
            firewall: None,
            external_ip: None,
            sampled_elapsed_ms: None,
            oom_slope: None,
            ring_summary: None,
            lease_summary: None,
            warnings: Vec::new(),
            truncated_families: Vec::new(),
        }
    }
}
