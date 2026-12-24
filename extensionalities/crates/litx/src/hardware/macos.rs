//! Module: glassbox-cli macOS hardware acquisition and pure parsers.
//! File: hardware/macos.rs.
//! Responsibility: Parse macOS sysctl, Metal recommendedMaxWorkingSetSize, SMC, power source, and ifmedia inputs across all targets and collect live Darwin Facts with RAII resource guards.

use crate::hardware::classify::{classify_pools, deduplicate_gpus};
use crate::hardware::facts::{
    BatteryFact, CpuFacts, DiskMountFact, Facts, FanSensorFact, FirewallFacts, GpuClass,
    GpuDeviceFact, HostIdentityFacts, MemoryFacts, NetInterfaceFact, PoolId, PowerMeterFact,
    Provenance, Reading, Reason, TempSensorFact,
};

/// Pure input bundle representing macOS `sysctl` and load average values.
#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct MacosSysctlInput {
    /// Hostname (`kern.hostname`).
    pub hostname: Option<String>,
    /// Darwin kernel release (`kern.osrelease`).
    pub os_release: Option<String>,
    /// macOS product version (`kern.osproductversion`).
    pub os_product_version: Option<String>,
    /// Target architecture (`"aarch64"` or `"x86_64"`).
    pub arch: String,
    /// CPU brand string (`machdep.cpu.brand_string`).
    pub cpu_brand: Option<String>,
    /// Physical core count (`hw.physicalcpu`).
    pub physical_cpu: Option<u32>,
    /// Logical thread count (`hw.logicalcpu`).
    pub logical_cpu: Option<u32>,
    /// Installed physical memory (`hw.memsize`).
    pub memsize_bytes: Option<u64>,
    /// Available host RAM from Mach VM statistics, when observed.
    pub available_ram_bytes: Option<u64>,
    /// Boot epoch timestamp in seconds (`kern.boottime`).
    pub boot_time_unix_secs: Option<u64>,
    /// Current wall-clock epoch seconds for uptime calculation.
    pub now_unix_secs: u64,
    /// Total swap bytes (`vm.swapusage`).
    pub swap_total_bytes: Option<u64>,
    /// Used swap bytes (`vm.swapusage`).
    pub swap_used_bytes: Option<u64>,
    /// Memory pressure level (`kern.memorystatus_vm_pressure_level`: 1=normal, 2=warn, 4=critical).
    pub pressure_level: Option<u32>,
    /// 1-minute load average (`getloadavg`).
    pub load_avg_1m: Option<f64>,
}

/// Pure input bundle representing macOS Metal `MTLDevice` properties.
#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct MacosMetalInput {
    /// Device display name (for example, `"Apple M4 Pro"`).
    pub device_name: Option<String>,
    /// Stable IOKit / Metal `registryID` used for deduplication.
    pub registry_id: Option<u64>,
    /// True when `hasUnifiedMemory` reports a unified pool.
    pub has_unified_memory: bool,
    /// Exact `recommendedMaxWorkingSetSize` in bytes.
    pub recommended_max_working_set_bytes: Option<u64>,
    /// Current GPU allocation (`currentAllocatedSize`) in bytes (kept distinct from host free RAM).
    pub current_allocated_bytes: Option<u64>,
}

/// Pure input bundle representing bounded macOS SMC sensor readings.
#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct MacosSmcInput {
    /// CPU die temperature in Celsius.
    pub cpu_temp_c: Option<f64>,
    /// GPU die temperature in Celsius.
    pub gpu_temp_c: Option<f64>,
    /// Fan tachometers as `(label, rpm)`.
    pub fans_rpm: Vec<(String, f64)>,
    /// Whole-system power draw in watts (`PSTR` or equivalent).
    pub system_power_w: Option<f64>,
}

/// Pure input bundle representing an IOKit battery power source.
#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct MacosPowerSourceInput {
    /// Battery name (for example, `"InternalBattery-0"`).
    pub name: String,
    /// Remaining charge percentage (`0.0..=100.0`).
    pub capacity_pct: Option<f64>,
    /// Charging status string (`"Charging"`, `"Discharging"`, `"Charged"`).
    pub status: Option<String>,
    /// Signed power flow in watts.
    pub power_w: Option<f64>,
    /// Maximum capacity in mAh/mWh.
    pub max_capacity: Option<u64>,
    /// Design capacity in mAh/mWh.
    pub design_capacity: Option<u64>,
    /// Charge cycle count (genuine `0` preserved).
    pub cycle_count: Option<u64>,
}

/// Parses macOS sysctl hardware fields into [`HostIdentityFacts`], [`CpuFacts`], and [`MemoryFacts`].
///
/// Accepts `input: &MacosSysctlInput` and `at_unix_ms`. Keeps installed `hw.memsize`, available
/// memory, swap, and pressure levels cleanly separated. Returns `(HostIdentityFacts, CpuFacts, MemoryFacts)`.
/// Performs no I/O and cannot fail.
#[allow(dead_code)]
pub fn parse_macos_sysctl_hardware(
    input: &MacosSysctlInput,
    at_unix_ms: u64,
) -> (HostIdentityFacts, CpuFacts, MemoryFacts) {
    let prov = Provenance::observed("darwin:sysctl", at_unix_ms);
    let arch = if input.arch.is_empty() {
        "aarch64".to_string()
    } else {
        input.arch.clone()
    };

    let os_pretty = input.os_product_version.as_deref().map_or_else(
        || Reading::unavailable(Reason::NotPresent, prov.clone()),
        |v| Reading::available(format!("macOS {}", v.trim()), prov.clone()),
    );
    let boot_id = input.boot_time_unix_secs.map_or_else(
        || Reading::unavailable(Reason::NotPresent, prov.clone()),
        |bt| Reading::available(format!("boot-{bt}"), prov.clone()),
    );
    let uptime_secs = input.boot_time_unix_secs.map_or_else(
        || Reading::unavailable(Reason::NotPresent, prov.clone()),
        |bt| {
            let secs = input.now_unix_secs.saturating_sub(bt) as f64;
            Reading::available(
                secs,
                Provenance::derived("darwin:sysctl:boottime", at_unix_ms),
            )
        },
    );
    let apple_brand = input
        .cpu_brand
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(
            || Reading::unavailable(Reason::NotPresent, prov.clone()),
            |b| Reading::available(b.to_string(), prov.clone()),
        );

    let host = HostIdentityFacts {
        hostname: input
            .hostname
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(
                || Reading::unavailable(Reason::NotPresent, prov.clone()),
                |h| Reading::available(h.to_string(), prov.clone()),
            ),
        os: "macos".to_string(),
        os_pretty,
        kernel_release: input
            .os_release
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(
                || Reading::unavailable(Reason::NotPresent, prov.clone()),
                |r| Reading::available(r.to_string(), prov.clone()),
            ),
        arch: arch.clone(),
        boot_id,
        uptime_secs,
        dmi_product_name: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        wsl_version: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        apple_chip_brand: apple_brand.clone(),
    };

    let cpu = CpuFacts {
        model: apple_brand,
        arch,
        physical_cores: input.physical_cpu.map_or_else(
            || Reading::unavailable(Reason::NotPresent, prov.clone()),
            |c| Reading::available(c, prov.clone()),
        ),
        logical_threads: input.logical_cpu.map_or_else(
            || Reading::unavailable(Reason::NotPresent, prov.clone()),
            |t| Reading::available(t, prov.clone()),
        ),
        frequency_mhz: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        per_core_freq_mhz: Vec::new(),
        busy_pct: Reading::unavailable(Reason::InsufficientSamples, prov.clone()),
        per_core_busy_pct: Vec::new(),
        total_ticks: Reading::unavailable(Reason::NotPresent, prov.clone()),
        busy_ticks: Reading::unavailable(Reason::NotPresent, prov.clone()),
        per_core_ticks: Vec::new(),
        load_avg_1m: input
            .load_avg_1m
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map_or_else(
                || Reading::unavailable(Reason::NotPresent, prov.clone()),
                |l| Reading::available(l, prov.clone()),
            ),
    };

    let total_reading = input.memsize_bytes.filter(|&b| b > 0).map_or_else(
        || Reading::unavailable(Reason::NotPresent, prov.clone()),
        |b| Reading::available(b, prov.clone()),
    );
    let avail_reading = input.available_ram_bytes.map_or_else(
        || Reading::unavailable(Reason::NotPresent, prov.clone()),
        |b| Reading::available(b, Provenance::observed("darwin:mach_vm", at_unix_ms)),
    );
    let used_reading = match (input.memsize_bytes, input.available_ram_bytes) {
        (Some(tot), Some(avail)) => Reading::available(
            tot.saturating_sub(avail),
            Provenance::derived("darwin:sysctl+mach_vm", at_unix_ms),
        ),
        _ => Reading::unavailable(Reason::NotPresent, prov.clone()),
    };

    let swap_total = input.swap_total_bytes.map_or_else(
        || Reading::unavailable(Reason::NotPresent, prov.clone()),
        |b| Reading::available(b, prov.clone()),
    );
    let swap_used = input.swap_used_bytes.map_or_else(
        || Reading::unavailable(Reason::NotPresent, prov.clone()),
        |b| Reading::available(b, prov.clone()),
    );
    let swap_free = match (input.swap_total_bytes, input.swap_used_bytes) {
        (Some(tot), Some(used)) => Reading::available(
            tot.saturating_sub(used),
            Provenance::derived("darwin:sysctl", at_unix_ms),
        ),
        _ => Reading::unavailable(Reason::NotPresent, prov.clone()),
    };

    let pressure_level = match input.pressure_level {
        Some(1) => Reading::available("normal".to_string(), prov.clone()),
        Some(2) => Reading::available("warn".to_string(), prov.clone()),
        Some(4) => Reading::available("critical".to_string(), prov.clone()),
        Some(_) => Reading::unavailable(Reason::InvalidData, prov.clone()),
        None => Reading::unavailable(Reason::NotPresent, prov.clone()),
    };

    let memory = MemoryFacts {
        installed_bytes: total_reading.clone(),
        os_visible_total_bytes: total_reading.clone(),
        cgroup_limit_bytes: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        cgroup_usage_bytes: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        effective_total_bytes: total_reading,
        available_bytes: avail_reading,
        used_bytes: used_reading,
        swap_total_bytes: swap_total,
        swap_free_bytes: swap_free,
        swap_used_bytes: swap_used,
        zfs_arc_bytes: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        psi_some_avg10: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        psi_full_avg10: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        cpu_psi_some_avg10: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        io_psi_some_avg10: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        pressure_level,
        dimm_transfer_mts: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        amd_apu_carveout_bytes: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        amd_apu_recovered_ram_bytes: Reading::unavailable(Reason::UnsupportedOs, prov),
    };

    (host, cpu, memory)
}

/// Resolves the macOS Metal GPU display name from `MTLDevice.name` with a UMA-only CPU brand fallback.
///
/// Accepts `mtl_name` returned by `-[MTLDevice name]`, `has_unified_memory`, and optional
/// `cpu_brand` from `machdep.cpu.brand_string`. Returns the trimmed `mtl_name` when non-empty;
/// falls back to trimmed `cpu_brand` ONLY when `has_unified_memory` is `true` so discrete GPUs on
/// Intel Macs are never mislabeled with the CPU model. Returns `None` when no valid GPU name is
/// available. Performs no I/O and cannot fail.
#[allow(dead_code)]
pub fn resolve_macos_metal_device_name(
    mtl_name: Option<String>,
    has_unified_memory: bool,
    cpu_brand: Option<String>,
) -> Option<String> {
    if let Some(name) = mtl_name
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        return Some(name);
    }
    if has_unified_memory {
        cpu_brand
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    } else {
        None
    }
}

/// Converts a [`MacosMetalInput`] into a [`GpuDeviceFact`] keeping exact Metal working-set
/// recommendation, current allocation, and host availability strictly distinct.
///
/// Accepts `metal: &MacosMetalInput` and `at_unix_ms`. Returns `Some(GpuDeviceFact)` when a
/// Metal device is present, or `None` if both name and working-set fields are absent.
/// Performs no I/O and cannot fail.
#[allow(dead_code)]
pub fn parse_macos_metal_info(metal: &MacosMetalInput, at_unix_ms: u64) -> Option<GpuDeviceFact> {
    if metal.device_name.is_none()
        && metal.registry_id.is_none()
        && metal.recommended_max_working_set_bytes.is_none()
    {
        return None;
    }

    let prov = Provenance::observed("darwin:metal", at_unix_ms);
    let dedup_key = metal
        .registry_id
        .map(|id| format!("registry:{id:016x}"))
        .unwrap_or_else(|| "darwin:metal:default".to_string());
    let class = if metal.has_unified_memory {
        GpuClass::Unified
    } else {
        GpuClass::Discrete
    };
    let pool_id = if metal.has_unified_memory {
        PoolId("unified".to_string())
    } else {
        PoolId("gpu:0".to_string())
    };

    let metal_rec = match metal.recommended_max_working_set_bytes {
        Some(bytes) if bytes > 0 => Reading::available(bytes, prov.clone()),
        Some(_) => Reading::unavailable(Reason::InvalidData, prov.clone()),
        None => Reading::unavailable(Reason::NotPresent, prov.clone()),
    };

    // Keep currentAllocatedSize distinct from host free RAM and from recommendedMaxWorkingSetSize!
    let vram_used = match metal.current_allocated_bytes {
        Some(bytes) => Reading::available(bytes, prov.clone()),
        None => Reading::unavailable(Reason::NotPresent, prov.clone()),
    };

    Some(GpuDeviceFact {
        entity_id: "gpu:0".to_string(),
        dedup_key,
        pci_slot: None,
        vendor_id: Some(0x106b),
        device_id: None,
        vendor_name: "Apple".to_string(),
        name: metal
            .device_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(
                || Reading::unavailable(Reason::NotPresent, prov.clone()),
                |n| Reading::available(n.to_string(), prov.clone()),
            ),
        class,
        pool_id,
        driver: Reading::available("metal".to_string(), prov.clone()),
        runtime_status: Reading::available("active".to_string(), prov.clone()),
        sleeping: false,
        pci_sleeping: false,
        vram_total_bytes: Reading::unavailable(Reason::NotPresent, prov.clone()),
        vram_used_bytes: vram_used,
        vram_free_bytes: Reading::unavailable(Reason::NotPresent, prov.clone()),
        gtt_total_bytes: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        metal_recommended_max_bytes: metal_rec,
        compute_capability: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        utilization_pct: Reading::unavailable(Reason::InsufficientSamples, prov.clone()),
        clock_mhz: Reading::unavailable(Reason::NotPresent, prov.clone()),
        mem_clock_mhz: Reading::unavailable(Reason::NotPresent, prov.clone()),
        temp_c: Reading::unavailable(Reason::NotPresent, prov.clone()),
        fan_rpm: Reading::unavailable(Reason::NotPresent, prov.clone()),
        power_w: Reading::unavailable(Reason::NotPresent, prov.clone()),
        pcie_link: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        is_mobile: false,
    })
}

/// Converts macOS SMC sensor readings into typed temperature, fan, and power facts.
///
/// Accepts `smc: &MacosSmcInput` and `at_unix_ms`. Preserves genuine `0.0` RPM and `0.0` W
/// readings and rejects non-finite values. Returns `(temps, fans, power_meters)`.
/// Performs no I/O and cannot fail.
#[allow(dead_code)]
pub fn parse_macos_smc_readings(
    smc: &MacosSmcInput,
    at_unix_ms: u64,
) -> (Vec<TempSensorFact>, Vec<FanSensorFact>, Vec<PowerMeterFact>) {
    let prov = Provenance::observed("darwin:smc", at_unix_ms);
    let mut temps = Vec::new();
    let mut fans = Vec::new();
    let mut power_meters = Vec::new();

    if let Some(c) = smc.cpu_temp_c {
        let reading = if c.is_finite() && (-100.0..=250.0).contains(&c) {
            Reading::available(c, prov.clone())
        } else {
            Reading::unavailable(Reason::InvalidData, prov.clone())
        };
        temps.push(TempSensorFact {
            entity_id: "temp:smc:cpu".to_string(),
            label: "CPU Die".to_string(),
            chip: "AppleSMC".to_string(),
            temp_c: reading,
        });
    }

    if let Some(c) = smc.gpu_temp_c {
        let reading = if c.is_finite() && (-100.0..=250.0).contains(&c) {
            Reading::available(c, prov.clone())
        } else {
            Reading::unavailable(Reason::InvalidData, prov.clone())
        };
        temps.push(TempSensorFact {
            entity_id: "temp:smc:gpu".to_string(),
            label: "GPU Die".to_string(),
            chip: "AppleSMC".to_string(),
            temp_c: reading,
        });
    }

    for (idx, (label, rpm)) in smc.fans_rpm.iter().enumerate() {
        let reading = if rpm.is_finite() && *rpm >= 0.0 {
            Reading::available(*rpm, prov.clone())
        } else {
            Reading::unavailable(Reason::InvalidData, prov.clone())
        };
        fans.push(FanSensorFact {
            entity_id: format!("fan:smc:{idx}"),
            label: label.clone(),
            chip: "AppleSMC".to_string(),
            rpm: reading,
        });
    }

    if let Some(w) = smc.system_power_w {
        let reading = if w.is_finite() && w >= 0.0 {
            Reading::available(w, prov.clone().with_scope("system"))
        } else {
            Reading::unavailable(Reason::InvalidData, prov.clone())
        };
        power_meters.push(PowerMeterFact {
            entity_id: "power:smc:system".to_string(),
            label: "System Power".to_string(),
            scope: "system".to_string(),
            nested: false,
            watts: reading,
            energy_uj: Reading::unavailable(Reason::NotPresent, prov),
            max_energy_range_uj: None,
        });
    }

    (temps, fans, power_meters)
}

/// Converts a macOS IOKit battery power source input into a [`BatteryFact`].
///
/// Accepts `ps: &MacosPowerSourceInput` and `at_unix_ms`. Preserves genuine zero cycle count and
/// charge capacity. Computes `health_pct` when both `max_capacity` and `design_capacity > 0` are
/// present. Returns [`BatteryFact`]. Performs no I/O and cannot fail.
#[allow(dead_code)]
pub fn parse_macos_power_source(ps: &MacosPowerSourceInput, at_unix_ms: u64) -> BatteryFact {
    let prov = Provenance::observed("darwin:iokit_power", at_unix_ms);

    let capacity_pct = match ps.capacity_pct {
        Some(pct) if pct.is_finite() && (0.0..=100.0).contains(&pct) => {
            Reading::available(pct, prov.clone())
        }
        Some(_) => Reading::unavailable(Reason::InvalidData, prov.clone()),
        None => Reading::unavailable(Reason::NotPresent, prov.clone()),
    };
    let status = ps
        .status
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(
            || Reading::unavailable(Reason::NotPresent, prov.clone()),
            |s| Reading::available(s.to_string(), prov.clone()),
        );
    let power_w = match ps.power_w {
        Some(w) if w.is_finite() => Reading::available(w, prov.clone()),
        Some(_) => Reading::unavailable(Reason::InvalidData, prov.clone()),
        None => Reading::unavailable(Reason::NotPresent, prov.clone()),
    };
    let health_pct = match (ps.max_capacity, ps.design_capacity) {
        (Some(max_c), Some(des_c)) if des_c > 0 => {
            let pct = (max_c as f64 / des_c as f64) * 100.0;
            if pct.is_finite() {
                Reading::available(pct, Provenance::derived("darwin:iokit_power", at_unix_ms))
            } else {
                Reading::unavailable(Reason::InvalidData, prov.clone())
            }
        }
        _ => Reading::unavailable(Reason::NotPresent, prov.clone()),
    };
    let cycle_count = match ps.cycle_count {
        Some(c) => Reading::available(c, prov.clone()),
        None => Reading::unavailable(Reason::NotPresent, prov),
    };

    BatteryFact {
        entity_id: format!("battery:{}", ps.name),
        name: ps.name.clone(),
        capacity_pct,
        status,
        power_w,
        health_pct,
        cycle_count,
    }
}

/// Maps a BSD/Darwin `SIOCGIFMEDIA` active media bitfield into negotiated Ethernet speed in Mbps.
///
/// Accepts `active_media: u32` (from `ifmediareq.ifm_active`). Decodes `IFM_ETHER` (`0x20`)
/// subtype bits (`0x1f`) into standard Mbps ceilings (`10`, `100`, `1000`, `2500`, `5000`, `10000`).
/// Returns `None` when not Ethernet or link speed is unknown/down. Performs no I/O and cannot fail.
#[allow(dead_code)]
pub fn parse_macos_ifmedia(active_media: u32) -> Option<f64> {
    const IFM_NMASK: u32 = 0x0000_00e0;
    const IFM_ETHER: u32 = 0x0000_0020;
    const IFM_TMASK: u32 = 0x0000_001f;

    if (active_media & IFM_NMASK) != IFM_ETHER {
        return None;
    }
    let subtype = active_media & IFM_TMASK;
    match subtype {
        3 => Some(10.0),         // 10baseT
        6 => Some(100.0),        // 100baseTX
        16 | 17 => Some(1000.0), // 1000baseSX / 1000baseT
        21 => Some(10_000.0),    // 10Gbase-SR
        26 => Some(10_000.0),    // 10Gbase-T
        30 => Some(2500.0),      // 2500baseT
        31 => Some(5000.0),      // 5000baseT
        _ => None,
    }
}

/// Builds a complete macOS [`Facts`] snapshot from injectable pure input bundles.
///
/// Accepts `sysctl`, optional `metal`, optional `smc`, `batteries`, `disks`, `interfaces`, and
/// `at_unix_ms`. Runs GPU deduplication and unified pool classification so Apple Silicon produces
/// a single [`crate::hardware::PoolId`] (`"unified"`). Returns [`Facts`]. Performs no I/O.
#[allow(dead_code)]
pub fn build_macos_facts_from_inputs(
    sysctl: &MacosSysctlInput,
    metal: Option<&MacosMetalInput>,
    smc: Option<&MacosSmcInput>,
    batteries: &[MacosPowerSourceInput],
    disks: Vec<DiskMountFact>,
    interfaces: Vec<NetInterfaceFact>,
    at_unix_ms: u64,
) -> Facts {
    let prov = Provenance::observed("darwin:sysctl", at_unix_ms);
    let (host, cpu, mut memory) = parse_macos_sysctl_hardware(sysctl, at_unix_ms);
    let mut gpus = Vec::new();
    if let Some(m) = metal
        && let Some(gpu) = parse_macos_metal_info(m, at_unix_ms)
    {
        gpus.push(gpu);
    }
    let mut gpus = deduplicate_gpus(gpus);
    let pools = classify_pools(&host, &mut memory, &mut gpus, at_unix_ms);

    let (temps, fans, power_meters) = match smc {
        Some(s) => parse_macos_smc_readings(s, at_unix_ms),
        None => (Vec::new(), Vec::new(), Vec::new()),
    };
    let battery_facts: Vec<BatteryFact> = batteries
        .iter()
        .map(|b| parse_macos_power_source(b, at_unix_ms))
        .collect();

    Facts {
        collected_at_unix_ms: at_unix_ms,
        monotonic_elapsed_ms: 0,
        host,
        cpu,
        memory,
        pools,
        gpus,
        disks,
        interfaces,
        rdma_ports: Vec::new(),
        default_gateway_v4: Reading::unavailable(Reason::NotPresent, prov.clone()),
        default_gateway_v6: Reading::unavailable(Reason::NotPresent, prov),
        temps,
        fans,
        power_meters,
        batteries: battery_facts,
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

/// Validates a macOS Application Layer Firewall (`ALF`) globalstate integer from a readable system plist.
///
/// Accepts `globalstate: Option<i64>` and `at_unix_ms: u64`. Maps `1` or `2` to `enabled = true`,
/// `0` to `enabled = false`, and missing/masked values to `Unavailable(PermissionDenied)` so
/// sandboxed views never falsely report firewall off. Returns [`FirewallFacts`]. Performs no I/O.
#[allow(dead_code)]
pub fn parse_macos_alf_globalstate(globalstate: Option<i64>, at_unix_ms: u64) -> FirewallFacts {
    let prov = Provenance::observed("darwin:alf_plist", at_unix_ms);
    let mut fw = FirewallFacts::unavailable(Reason::NotPresent, &prov);
    fw.backend = Reading::available("alf".to_string(), prov.clone());
    match globalstate {
        Some(0) => fw.enabled = Reading::available(false, prov),
        Some(1 | 2) => fw.enabled = Reading::available(true, prov),
        Some(_) => fw.enabled = Reading::unavailable(Reason::InvalidData, prov),
        None => fw.enabled = Reading::unavailable(Reason::PermissionDenied, prov),
    }
    fw
}

/// Pure macOS IOReport channel sample validated across a `>= 100 ms` paired delta window.
#[derive(Debug, Clone, PartialEq)]
#[allow(dead_code)]
pub struct MacosIoReportChannel {
    /// Channel identifier (for example `"CPU Energy"` or `"GPU Energy"`).
    pub name: String,
    /// Unit string (`"nJ"`, `"uJ"`, `"mJ"`).
    pub unit: String,
    /// Cumulative energy counter value in `unit`.
    pub energy_value: u64,
    /// Frequency-residency state counts (must match length across paired snapshots).
    pub residency_bins: Vec<u64>,
}

/// Computes validated watts from a pair of [`MacosIoReportChannel`] snapshots over `elapsed`.
///
/// Accepts `prev`, `now`, `elapsed: std::time::Duration`, and `at_unix_ms: u64`.
/// Enforces `elapsed >= 100 ms`, matching channel names and units, equal frequency-residency bin
/// counts, and non-decreasing counters. Returns [`Reading<f64>`] in watts. Performs no I/O.
#[allow(dead_code)]
pub fn parse_macos_ioreport_delta(
    prev: &MacosIoReportChannel,
    now: &MacosIoReportChannel,
    elapsed: std::time::Duration,
    at_unix_ms: u64,
) -> Reading<f64> {
    let prov = Provenance::derived("darwin:ioreport", at_unix_ms)
        .with_elapsed_ms(u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX));
    if elapsed < std::time::Duration::from_millis(100) {
        return Reading::unavailable(Reason::InsufficientSamples, prov);
    }
    if prev.name != now.name
        || prev.unit != now.unit
        || prev.residency_bins.len() != now.residency_bins.len()
    {
        return Reading::unavailable(Reason::InvalidData, prov);
    }
    if now.energy_value < prev.energy_value {
        return Reading::unavailable(Reason::CounterReset, prov);
    }
    let scale_to_joules = match now.unit.as_str() {
        "nJ" => 1e-9,
        "uJ" => 1e-6,
        "mJ" => 1e-3,
        _ => return Reading::unavailable(Reason::InvalidData, prov),
    };
    let delta_j = (now.energy_value - prev.energy_value) as f64 * scale_to_joules;
    let watts = delta_j / elapsed.as_secs_f64();
    if watts.is_finite() && watts >= 0.0 {
        let mut p = prov;
        p.sample_count = 2;
        Reading::available(watts, p)
    } else {
        Reading::unavailable(Reason::InvalidData, prov)
    }
}

/// Computes validated active utilization percentage (`0.0..=100.0`) from paired frequency-residency
/// bin slices (`prev_bins`, `now_bins`) where bin `0` represents idle/off residency and bins `1..`
/// represent active frequency states.
///
/// Accepts `prev_bins`, `now_bins`, `elapsed`, and `at_unix_ms`. Enforces `elapsed >= 100 ms`,
/// matching length `>= 2`, and non-decreasing per-bin counters. Returns [`Reading<f64>`].
/// Performs no I/O and cannot panic.
#[allow(dead_code)]
pub fn parse_macos_ioreport_residency_pct(
    prev_bins: &[u64],
    now_bins: &[u64],
    elapsed: std::time::Duration,
    at_unix_ms: u64,
) -> Reading<f64> {
    let prov = Provenance::derived("darwin:ioreport", at_unix_ms)
        .with_elapsed_ms(u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX));
    if elapsed < std::time::Duration::from_millis(100) {
        return Reading::unavailable(Reason::InsufficientSamples, prov);
    }
    if prev_bins.len() < 2 || prev_bins.len() != now_bins.len() {
        return Reading::unavailable(Reason::InvalidData, prov);
    }
    let mut delta_total: u128 = 0;
    let mut delta_active: u128 = 0;
    for (idx, (&p, &n)) in prev_bins.iter().zip(now_bins.iter()).enumerate() {
        if n < p {
            return Reading::unavailable(Reason::CounterReset, prov);
        }
        let d = u128::from(n - p);
        delta_total = delta_total.saturating_add(d);
        if idx > 0 {
            delta_active = delta_active.saturating_add(d);
        }
    }
    if delta_total == 0 {
        return Reading::unavailable(Reason::InsufficientSamples, prov);
    }
    let pct = ((delta_active as f64) / (delta_total as f64) * 100.0).clamp(0.0, 100.0);
    if pct.is_finite() {
        let mut p = prov;
        p.sample_count = 2;
        Reading::available(pct, p)
    } else {
        Reading::unavailable(Reason::InvalidData, prov)
    }
}

/// Paired macOS `IOReport` channel snapshot input ready for [`apply_macos_ioreport_delta`].
#[derive(Debug, Clone, PartialEq)]
#[allow(dead_code)]
pub struct MacosIoReportDeltaInput {
    /// Baseline `IOReport` channels (or zero-baseline channels when derived from native delta).
    pub prev_channels: Vec<MacosIoReportChannel>,
    /// Current `IOReport` channels (or native delta channels).
    pub now_channels: Vec<MacosIoReportChannel>,
}

/// Captured macOS `IOReport` snapshot stamping the exact monotonic instant `IOReportCreateSamples`
/// completed, optionally owning its native `CFDictionaryRef` on macOS.
#[allow(dead_code)]
pub struct MacosIoReportSample {
    #[cfg(target_os = "macos")]
    raw: *const std::ffi::c_void,
    #[cfg(target_os = "macos")]
    cf_release: Option<unsafe extern "C" fn(*const std::ffi::c_void)>,
    /// Exact monotonic instant when `IOReportCreateSamples` completed.
    pub captured_at: std::time::Instant,
    /// Extracted `IOReport` channels from this sample.
    pub channels: Vec<MacosIoReportChannel>,
}

// SAFETY: on macOS, `raw` is an immutable `CFDictionaryRef` transferred linearly across sample/watch steps.
#[cfg(target_os = "macos")]
unsafe impl Send for MacosIoReportSample {}

#[cfg(target_os = "macos")]
impl Drop for MacosIoReportSample {
    fn drop(&mut self) {
        if !self.raw.is_null()
            && let Some(release) = self.cf_release
        {
            // SAFETY: `self.raw` was created by `IOReportCreateSamples` and matches `release`.
            unsafe { release(self.raw) };
        }
    }
}

impl MacosIoReportSample {
    /// Constructs a pure portable [`MacosIoReportSample`] with explicit capture timestamp and channels.
    ///
    /// Accepts `captured_at: std::time::Instant` and `channels: Vec<MacosIoReportChannel>`.
    /// Returns [`MacosIoReportSample`]. Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub fn from_channels(
        captured_at: std::time::Instant,
        channels: Vec<MacosIoReportChannel>,
    ) -> Self {
        Self {
            #[cfg(target_os = "macos")]
            raw: std::ptr::null(),
            #[cfg(target_os = "macos")]
            cf_release: None,
            captured_at,
            channels,
        }
    }

    /// Computes paired channels and the exact measured `IOReport` capture interval since `previous`.
    ///
    /// Uses `self.captured_at.saturating_duration_since(previous.captured_at)` — never an outer
    /// `--sample` or `--watch` wall or collection interval — and returns `None` when the measured
    /// interval is zero or either channel slice is empty.
    #[allow(dead_code)]
    pub fn delta_since(
        &self,
        previous: &MacosIoReportSample,
    ) -> Option<(MacosIoReportDeltaInput, std::time::Duration)> {
        let ioreport_elapsed = self
            .captured_at
            .saturating_duration_since(previous.captured_at);
        if ioreport_elapsed.is_zero() || previous.channels.is_empty() || self.channels.is_empty() {
            return None;
        }
        Some((
            MacosIoReportDeltaInput {
                prev_channels: previous.channels.clone(),
                now_channels: self.channels.clone(),
            },
            ioreport_elapsed,
        ))
    }
}

/// Applies paired macOS `IOReport` channel snapshots to [`Facts`], computing validated watts via
/// [`parse_macos_ioreport_delta`] and CPU/GPU active utilization from frequency-residency bins.
///
/// Accepts `facts`, `prev_channels`, `now_channels`, exact measured `ioreport_elapsed` (NOT the
/// outer `--sample`/`--watch` collection interval), and `at_unix_ms`. Guards against
/// `ioreport_elapsed.is_zero()`, enriches `facts.power_meters` (marking component meters
/// `nested = true` when a whole-system power meter is already present), populates
/// `facts.gpus[0].power_w` / `utilization_pct`, and updates `facts.cpu.busy_pct` when residency
/// counters are valid. Performs no I/O and cannot panic.
#[allow(dead_code)]
pub fn apply_macos_ioreport_delta(
    facts: &mut Facts,
    prev_channels: &[MacosIoReportChannel],
    now_channels: &[MacosIoReportChannel],
    ioreport_elapsed: std::time::Duration,
    at_unix_ms: u64,
) {
    if prev_channels.is_empty() || now_channels.is_empty() || ioreport_elapsed.is_zero() {
        return;
    }

    let has_system_power = facts
        .power_meters
        .iter()
        .any(|m| m.scope == "system" && !m.nested);

    for now_ch in now_channels {
        let Some(prev_ch) = prev_channels.iter().find(|p| p.name == now_ch.name) else {
            continue;
        };
        let lower = now_ch.name.trim().to_ascii_lowercase();

        // 1. Energy Model channels (`nJ`, `uJ`, `mJ`) -> watts via `parse_macos_ioreport_delta`.
        if matches!(now_ch.unit.as_str(), "nJ" | "uJ" | "mJ") {
            let watts = parse_macos_ioreport_delta(prev_ch, now_ch, ioreport_elapsed, at_unix_ms);
            let (slug, label, scope, nested, is_gpu) = if lower.contains("gpu") {
                (
                    "gpu".to_string(),
                    format!("{} (IOReport)", now_ch.name.trim()),
                    "gpu".to_string(),
                    true,
                    true,
                )
            } else if lower.contains("cpu") {
                (
                    "cpu".to_string(),
                    format!("{} (IOReport)", now_ch.name.trim()),
                    "package".to_string(),
                    has_system_power,
                    false,
                )
            } else {
                let clean_slug: String = lower
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                    .collect();
                (
                    clean_slug.trim_matches('_').to_string(),
                    format!("{} (IOReport)", now_ch.name.trim()),
                    "subdomain".to_string(),
                    true,
                    false,
                )
            };

            let entity_id = format!("power:ioreport:{slug}");
            let prov = watts.provenance().clone().with_scope(scope.clone());
            if is_gpu
                && watts.is_available()
                && let Some(gpu) = facts.gpus.first_mut()
                && !gpu.power_w.is_available()
            {
                gpu.power_w = watts.clone();
            }

            if let Some(existing) = facts
                .power_meters
                .iter_mut()
                .find(|m| m.entity_id == entity_id)
            {
                existing.watts = watts;
            } else {
                facts.power_meters.push(PowerMeterFact {
                    entity_id,
                    label,
                    scope,
                    nested,
                    watts,
                    energy_uj: Reading::unavailable(Reason::NotPresent, prov),
                    max_energy_range_uj: None,
                });
            }
        }

        // 2. Frequency-residency state channels (`CPU Stats` / `GPU Stats`) -> active utilization %.
        if now_ch.residency_bins.len() >= 2
            && prev_ch.residency_bins.len() == now_ch.residency_bins.len()
        {
            let busy = parse_macos_ioreport_residency_pct(
                &prev_ch.residency_bins,
                &now_ch.residency_bins,
                ioreport_elapsed,
                at_unix_ms,
            );
            if busy.is_available() {
                if lower.contains("gpu") {
                    if let Some(gpu) = facts.gpus.first_mut()
                        && !gpu.utilization_pct.is_available()
                    {
                        gpu.utilization_pct = busy;
                    }
                } else if lower.contains("cpu") && !facts.cpu.busy_pct.is_available() {
                    facts.cpu.busy_pct = busy;
                }
            }
        }
    }
}

/// Applies a paired delta between two timestamped [`MacosIoReportSample`] snapshots to [`Facts`]
/// using the exact measured `IOReport` capture interval from [`MacosIoReportSample::delta_since`].
///
/// Accepts `facts`, `previous`, `current`, and `at_unix_ms`. Ignores any outer `--sample` /
/// `--watch` wall or collection interval and returns `None` if the measured capture interval is
/// zero or either sample has no channels. Performs no I/O and cannot panic.
#[allow(dead_code)]
pub fn apply_macos_ioreport_sample_delta(
    facts: &mut Facts,
    previous: &MacosIoReportSample,
    current: &MacosIoReportSample,
    at_unix_ms: u64,
) -> Option<std::time::Duration> {
    let (delta, ioreport_elapsed) = current.delta_since(previous)?;
    apply_macos_ioreport_delta(
        facts,
        &delta.prev_channels,
        &delta.now_channels,
        ioreport_elapsed,
        at_unix_ms,
    );
    Some(ioreport_elapsed)
}

/// Encodes a 4-byte AppleSMC ASCII key (for example `*b"Tp09"` or `*b"PSTR"`) into its big-endian `u32` fourcc.
///
/// Accepts `key: &[u8; 4]`. Returns the packed big-endian `u32`. Performs no I/O and cannot fail.
#[allow(dead_code)]
pub fn smc_fourcc(key: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*key)
}

/// Decodes raw AppleSMC key bytes according to their 4-byte SMC `data_type` tag (`flt `, `sp78`, `fpe2`, `ui16`, `ui32`, `ui8 `).
///
/// Accepts `data_type: [u8; 4]`, `data_size: u32`, and `bytes: &[u8; 32]`.
/// Returns `Some(f64)` for valid finite decoded values, else `None`. Performs no I/O and cannot fail.
#[allow(dead_code)]
pub fn decode_smc_value(data_type: [u8; 4], data_size: u32, bytes: &[u8; 32]) -> Option<f64> {
    let val = match &data_type {
        b"flt " if data_size >= 4 => {
            f64::from(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        }
        b"sp78" if data_size >= 2 => f64::from(i16::from_be_bytes([bytes[0], bytes[1]])) / 256.0,
        b"fpe2" if data_size >= 2 => f64::from(u16::from_be_bytes([bytes[0], bytes[1]])) / 4.0,
        b"ui8 " if data_size >= 1 => f64::from(bytes[0]),
        b"ui16" if data_size >= 2 => f64::from(u16::from_be_bytes([bytes[0], bytes[1]])),
        b"ui32" if data_size >= 4 => {
            f64::from(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        }
        _ => return None,
    };
    val.is_finite().then_some(val)
}

#[cfg(target_os = "macos")]
mod live {
    use super::*;
    use crate::hardware::classify::classify_net_interface;
    use crate::hardware::linux::net::query_local_interface_addrs;
    use crate::hardware::{FamilyMask, Request};
    use std::ffi::{CStr, c_char, c_int, c_void};
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    /// RAII guard unloading a dynamically opened macOS framework or dylib handle.
    struct DlGuard(*mut c_void);
    impl Drop for DlGuard {
        /// Unloads the dynamically opened macOS framework handle.
        ///
        /// Accepts `&mut self`. Returns `()`. Never panics.
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was opened via `libc::dlopen`.
                unsafe { libc::dlclose(self.0) };
            }
        }
    }

    /// ABI layout matching Darwin `<mach/vm_statistics.h>` `vm_statistics64_data_t`.
    #[repr(C)]
    #[derive(Default)]
    struct VmStatistics64 {
        free_count: u32,
        active_count: u32,
        inactive_count: u32,
        wire_count: u32,
        zero_fill_count: u64,
        reactivations: u64,
        pageins: u64,
        pageouts: u64,
        faults: u64,
        cow_faults: u64,
        lookups: u64,
        hits: u64,
        purges: u64,
        purgeable_count: u32,
        speculative_count: u32,
        decompressions: u64,
        compressions: u64,
        swapins: u64,
        swapouts: u64,
        compressor_page_count: u32,
        throttled_count: u32,
        external_page_count: u32,
        internal_page_count: u32,
        total_uncompressed_pages_in_compressor: u64,
    }

    unsafe extern "C" {
        fn mach_host_self() -> u32;
        fn mach_task_self() -> u32;
        fn host_page_size(host: u32, out_page_size: *mut usize) -> c_int;
        fn host_statistics64(
            host: u32,
            flavor: c_int,
            host_info_out: *mut c_int,
            host_info_out_cnt: *mut u32,
        ) -> c_int;
        fn mach_port_deallocate(task: u32, name: u32) -> c_int;
    }

    /// Queries macOS available host memory via Mach `host_statistics64(HOST_VM_INFO64)`.
    ///
    /// Accepts no arguments. Computes `(free_count + inactive_count) * page_size` and deallocates
    /// the host Mach send right cleanly. Returns `Some(bytes)` on success or `None` on failure.
    fn query_mach_available_ram_bytes() -> Option<u64> {
        const HOST_VM_INFO64: c_int = 4;
        const KERN_SUCCESS: c_int = 0;

        struct MachHostGuard(u32);
        impl Drop for MachHostGuard {
            fn drop(&mut self) {
                if self.0 != 0 {
                    // SAFETY: `self.0` is an owned send right returned by `mach_host_self`.
                    unsafe {
                        let _ = mach_port_deallocate(mach_task_self(), self.0);
                    }
                }
            }
        }

        // SAFETY: standard libSystem Mach host send-right lookup.
        let host = unsafe { mach_host_self() };
        if host == 0 {
            return None;
        }
        let _host_guard = MachHostGuard(host);

        let mut page_size: usize = 0;
        let ps_rc = unsafe { host_page_size(host, &mut page_size) };
        let page_bytes = if ps_rc == KERN_SUCCESS && page_size > 0 {
            page_size as u64
        } else {
            sysctl_u64(c"hw.pagesize").filter(|&p| p > 0)?
        };

        let mut vm = VmStatistics64::default();
        let mut count = (std::mem::size_of::<VmStatistics64>() / std::mem::size_of::<u32>()) as u32;
        // SAFETY: `vm` matches Darwin `vm_statistics64_data_t` and `count` is in `natural_t` units.
        let rc = unsafe {
            host_statistics64(
                host,
                HOST_VM_INFO64,
                (&mut vm as *mut VmStatistics64).cast::<c_int>(),
                &mut count,
            )
        };
        if rc != KERN_SUCCESS {
            return None;
        }
        let avail_pages = u64::from(vm.free_count).saturating_add(u64::from(vm.inactive_count));
        Some(avail_pages.saturating_mul(page_bytes))
    }

    /// Queries macOS `AppleSmartBattery` devices via dynamically loaded IOKit & CoreFoundation.
    ///
    /// Accepts `deadline: Instant`. Releases every IOKit object and CF dictionary via RAII guards.
    /// Returns `Vec<MacosPowerSourceInput>` (empty when no battery exists or on sandbox failure).
    fn query_iokit_batteries(deadline: Instant) -> Vec<MacosPowerSourceInput> {
        if Instant::now() >= deadline {
            return Vec::new();
        }
        // SAFETY: trusted macOS system framework paths with local symbol scope.
        let iokit = unsafe {
            libc::dlopen(
                c"/System/Library/Frameworks/IOKit.framework/IOKit".as_ptr(),
                libc::RTLD_LAZY | libc::RTLD_LOCAL,
            )
        };
        if iokit.is_null() {
            return Vec::new();
        }
        let _iokit_guard = DlGuard(iokit);

        let cf = unsafe {
            libc::dlopen(
                c"/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation".as_ptr(),
                libc::RTLD_LAZY | libc::RTLD_LOCAL,
            )
        };
        if cf.is_null() {
            return Vec::new();
        }
        let _cf_guard = DlGuard(cf);

        type FnIoServiceMatching = unsafe extern "C" fn(*const c_char) -> *mut c_void;
        type FnIoGetMatchingServices = unsafe extern "C" fn(u32, *mut c_void, *mut u32) -> c_int;
        type FnIoIteratorNext = unsafe extern "C" fn(u32) -> u32;
        type FnIoCreateProps =
            unsafe extern "C" fn(u32, *mut *mut c_void, *const c_void, u32) -> c_int;
        type FnIoObjectRelease = unsafe extern "C" fn(u32) -> c_int;
        type FnCfRelease = unsafe extern "C" fn(*const c_void);
        type FnCfStrCreate =
            unsafe extern "C" fn(*const c_void, *const c_char, u32) -> *const c_void;
        type FnCfDictGet = unsafe extern "C" fn(*const c_void, *const c_void) -> *const c_void;
        type FnCfGetTypeId = unsafe extern "C" fn(*const c_void) -> usize;
        type FnCfTypeId = unsafe extern "C" fn() -> usize;
        type FnCfNumGetVal = unsafe extern "C" fn(*const c_void, isize, *mut c_void) -> bool;
        type FnCfBoolGetVal = unsafe extern "C" fn(*const c_void) -> bool;

        macro_rules! load_sym {
            ($lib:expr, $name:literal, $ty:ty) => {{
                let ptr = unsafe { libc::dlsym($lib, $name.as_ptr()) };
                if ptr.is_null() {
                    return Vec::new();
                }
                unsafe { std::mem::transmute::<*mut c_void, $ty>(ptr) }
            }};
        }

        let io_matching = load_sym!(iokit, c"IOServiceMatching", FnIoServiceMatching);
        let io_get_services = load_sym!(
            iokit,
            c"IOServiceGetMatchingServices",
            FnIoGetMatchingServices
        );
        let io_iter_next = load_sym!(iokit, c"IOIteratorNext", FnIoIteratorNext);
        let io_create_props =
            load_sym!(iokit, c"IORegistryEntryCreateCFProperties", FnIoCreateProps);
        let io_release = load_sym!(iokit, c"IOObjectRelease", FnIoObjectRelease);

        let cf_release = load_sym!(cf, c"CFRelease", FnCfRelease);
        let cf_str_create = load_sym!(cf, c"CFStringCreateWithCString", FnCfStrCreate);
        let cf_dict_get = load_sym!(cf, c"CFDictionaryGetValue", FnCfDictGet);
        let cf_get_type_id = load_sym!(cf, c"CFGetTypeID", FnCfGetTypeId);
        let cf_num_type_id = load_sym!(cf, c"CFNumberGetTypeID", FnCfTypeId);
        let cf_bool_type_id = load_sym!(cf, c"CFBooleanGetTypeID", FnCfTypeId);
        let cf_num_get_val = load_sym!(cf, c"CFNumberGetValue", FnCfNumGetVal);
        let cf_bool_get_val = load_sym!(cf, c"CFBooleanGetValue", FnCfBoolGetVal);

        struct IoObjGuard {
            obj: u32,
            release: FnIoObjectRelease,
        }
        impl Drop for IoObjGuard {
            fn drop(&mut self) {
                if self.obj != 0 {
                    unsafe {
                        let _ = (self.release)(self.obj);
                    }
                }
            }
        }

        struct CfGuard {
            ptr: *const c_void,
            release: FnCfRelease,
        }
        impl Drop for CfGuard {
            fn drop(&mut self) {
                if !self.ptr.is_null() {
                    unsafe { (self.release)(self.ptr) };
                }
            }
        }

        let matching = unsafe { io_matching(c"AppleSmartBattery".as_ptr()) };
        if matching.is_null() {
            return Vec::new();
        }
        let mut iter: u32 = 0;
        // `IOServiceGetMatchingServices` consumes one reference to `matching`.
        let rc = unsafe { io_get_services(0, matching, &mut iter) };
        if rc != 0 || iter == 0 {
            return Vec::new();
        }
        let _iter_guard = IoObjGuard {
            obj: iter,
            release: io_release,
        };

        const CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
        const CF_NUMBER_SINT64_TYPE: isize = 4;
        let num_tid = unsafe { cf_num_type_id() };
        let bool_tid = unsafe { cf_bool_type_id() };

        let read_cf_i64 = |dict: *const c_void, key_c: &CStr| -> Option<i64> {
            let cf_key =
                unsafe { cf_str_create(std::ptr::null(), key_c.as_ptr(), CF_STRING_ENCODING_UTF8) };
            if cf_key.is_null() {
                return None;
            }
            let _k = CfGuard {
                ptr: cf_key,
                release: cf_release,
            };
            let val = unsafe { cf_dict_get(dict, cf_key) };
            if val.is_null() || unsafe { cf_get_type_id(val) } != num_tid {
                return None;
            }
            let mut out: i64 = 0;
            let ok = unsafe {
                cf_num_get_val(
                    val,
                    CF_NUMBER_SINT64_TYPE,
                    (&mut out as *mut i64).cast::<c_void>(),
                )
            };
            ok.then_some(out)
        };

        let read_cf_bool = |dict: *const c_void, key_c: &CStr| -> Option<bool> {
            let cf_key =
                unsafe { cf_str_create(std::ptr::null(), key_c.as_ptr(), CF_STRING_ENCODING_UTF8) };
            if cf_key.is_null() {
                return None;
            }
            let _k = CfGuard {
                ptr: cf_key,
                release: cf_release,
            };
            let val = unsafe { cf_dict_get(dict, cf_key) };
            if val.is_null() || unsafe { cf_get_type_id(val) } != bool_tid {
                return None;
            }
            Some(unsafe { cf_bool_get_val(val) })
        };

        let mut batteries = Vec::new();
        for idx in 0..8usize {
            if Instant::now() >= deadline {
                break;
            }
            let service = unsafe { io_iter_next(iter) };
            if service == 0 {
                break;
            }
            let _svc_guard = IoObjGuard {
                obj: service,
                release: io_release,
            };

            let mut props_ptr: *mut c_void = std::ptr::null_mut();
            let prc = unsafe { io_create_props(service, &mut props_ptr, std::ptr::null(), 0) };
            if prc != 0 || props_ptr.is_null() {
                continue;
            }
            let _props_guard = CfGuard {
                ptr: props_ptr.cast_const(),
                release: cf_release,
            };

            let dict = props_ptr.cast_const();
            let cur_cap = read_cf_i64(dict, c"CurrentCapacity");
            let max_cap = read_cf_i64(dict, c"MaxCapacity");
            let raw_max_cap = read_cf_i64(dict, c"AppleRawMaxCapacity");
            let design_cap = read_cf_i64(dict, c"DesignCapacity");
            let cycles = read_cf_i64(dict, c"CycleCount");
            let is_charging = read_cf_bool(dict, c"IsCharging");
            let fully_charged = read_cf_bool(dict, c"FullyCharged");
            let external_connected = read_cf_bool(dict, c"ExternalConnected");
            let voltage_mv = read_cf_i64(dict, c"Voltage");
            let amperage_ma =
                read_cf_i64(dict, c"InstantAmperage").or_else(|| read_cf_i64(dict, c"Amperage"));

            let capacity_pct = match (cur_cap, max_cap) {
                (Some(c), Some(100)) if (0..=100).contains(&c) => Some(c as f64),
                (Some(c), Some(m)) if c >= 0 && m > 0 => {
                    Some(((c as f64 / m as f64) * 100.0).clamp(0.0, 100.0))
                }
                _ => None,
            };
            let status = if is_charging == Some(true) {
                Some("Charging".to_string())
            } else if fully_charged == Some(true) {
                Some("Charged".to_string())
            } else if external_connected == Some(false) {
                Some("Discharging".to_string())
            } else if external_connected == Some(true) {
                Some("Not Charging".to_string())
            } else {
                None
            };
            let power_w = match (voltage_mv, amperage_ma) {
                (Some(mv), Some(ma)) if mv > 0 => Some((mv as f64 * ma as f64) / 1_000_000.0),
                _ => None,
            };
            let health_max = raw_max_cap
                .filter(|&v| v > 0)
                .or_else(|| max_cap.filter(|&v| v > 100))
                .and_then(|v| u64::try_from(v).ok());
            let health_design = design_cap
                .filter(|&v| v > 0)
                .and_then(|v| u64::try_from(v).ok());

            batteries.push(MacosPowerSourceInput {
                name: format!("InternalBattery-{idx}"),
                capacity_pct,
                status,
                power_w,
                max_capacity: health_max,
                design_capacity: health_design,
                cycle_count: cycles.and_then(|c| u64::try_from(c).ok()),
            });
        }
        batteries
    }

    /// ABI layout matching Darwin `AppleSMC` `SMCKeyData_t` (`80` bytes).
    #[repr(C)]
    #[derive(Default, Copy, Clone)]
    struct SmcVersion {
        major: u8,
        minor: u8,
        build: u8,
        reserved: u8,
        release: u16,
    }

    #[repr(C)]
    #[derive(Default, Copy, Clone)]
    struct SmcPLimitData {
        version: u16,
        length: u16,
        cpu_p_limit: u32,
        gpu_p_limit: u32,
        mem_p_limit: u32,
    }

    #[repr(C)]
    #[derive(Default, Copy, Clone)]
    struct SmcKeyInfoData {
        data_size: u32,
        data_type: u32,
        data_attributes: u8,
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    struct SmcKeyData {
        key: u32,
        vers: SmcVersion,
        p_limit_data: SmcPLimitData,
        key_info: SmcKeyInfoData,
        result: u8,
        status: u8,
        data8: u8,
        data32: u32,
        bytes: [u8; 32],
    }

    impl Default for SmcKeyData {
        fn default() -> Self {
            Self {
                key: 0,
                vers: SmcVersion::default(),
                p_limit_data: SmcPLimitData::default(),
                key_info: SmcKeyInfoData::default(),
                result: 0,
                status: 0,
                data8: 0,
                data32: 0,
                bytes: [0u8; 32],
            }
        }
    }

    /// Queries bounded AppleSMC temperature, fan, and system power keys via dynamically loaded IOKit.
    ///
    /// Accepts `families: &FamilyMask` and `deadline: Instant`. Gracefully returns `None` when
    /// AppleSMC cannot be opened (e.g., sandboxed/headless) and releases all IOKit handles on Drop.
    fn query_apple_smc(families: &FamilyMask, deadline: Instant) -> Option<MacosSmcInput> {
        if !(families.temp || families.fan || families.power) || Instant::now() >= deadline {
            return None;
        }
        // SAFETY: trusted macOS system framework path with local symbol scope.
        let iokit = unsafe {
            libc::dlopen(
                c"/System/Library/Frameworks/IOKit.framework/IOKit".as_ptr(),
                libc::RTLD_LAZY | libc::RTLD_LOCAL,
            )
        };
        if iokit.is_null() {
            return None;
        }
        let _iokit_guard = DlGuard(iokit);

        type FnIoServiceMatching = unsafe extern "C" fn(*const c_char) -> *mut c_void;
        type FnIoGetMatchingService = unsafe extern "C" fn(u32, *mut c_void) -> u32;
        type FnIoServiceOpen = unsafe extern "C" fn(u32, u32, u32, *mut u32) -> c_int;
        type FnIoServiceClose = unsafe extern "C" fn(u32) -> c_int;
        type FnIoObjectRelease = unsafe extern "C" fn(u32) -> c_int;
        type FnIoCallStruct =
            unsafe extern "C" fn(u32, u32, *const c_void, usize, *mut c_void, *mut usize) -> c_int;

        macro_rules! load_smc_sym {
            ($name:literal, $ty:ty) => {{
                let ptr = unsafe { libc::dlsym(iokit, $name.as_ptr()) };
                if ptr.is_null() {
                    return None;
                }
                unsafe { std::mem::transmute::<*mut c_void, $ty>(ptr) }
            }};
        }

        let io_matching = load_smc_sym!(c"IOServiceMatching", FnIoServiceMatching);
        let io_get_service = load_smc_sym!(c"IOServiceGetMatchingService", FnIoGetMatchingService);
        let io_open = load_smc_sym!(c"IOServiceOpen", FnIoServiceOpen);
        let io_close = load_smc_sym!(c"IOServiceClose", FnIoServiceClose);
        let io_release = load_smc_sym!(c"IOObjectRelease", FnIoObjectRelease);
        let io_call_struct = load_smc_sym!(c"IOConnectCallStructMethod", FnIoCallStruct);

        struct IoObjGuard {
            obj: u32,
            release: FnIoObjectRelease,
        }
        impl Drop for IoObjGuard {
            fn drop(&mut self) {
                if self.obj != 0 {
                    unsafe {
                        let _ = (self.release)(self.obj);
                    }
                }
            }
        }

        struct IoConnGuard {
            conn: u32,
            close: FnIoServiceClose,
        }
        impl Drop for IoConnGuard {
            fn drop(&mut self) {
                if self.conn != 0 {
                    unsafe {
                        let _ = (self.close)(self.conn);
                    }
                }
            }
        }

        let matching = unsafe { io_matching(c"AppleSMC".as_ptr()) };
        if matching.is_null() {
            return None;
        }
        let service = unsafe { io_get_service(0, matching) };
        if service == 0 {
            return None;
        }
        let _svc_guard = IoObjGuard {
            obj: service,
            release: io_release,
        };

        let mut conn: u32 = 0;
        let open_rc = unsafe { io_open(service, mach_task_self(), 0, &mut conn) };
        if open_rc != 0 || conn == 0 {
            return None;
        }
        let _conn_guard = IoConnGuard {
            conn,
            close: io_close,
        };

        const KERNEL_INDEX_SMC: u32 = 2;
        const SMC_CMD_READ_KEYINFO: u8 = 9;
        const SMC_CMD_READ_BYTES: u8 = 5;

        let read_smc_key = |key: &[u8; 4]| -> Option<f64> {
            if Instant::now() >= deadline {
                return None;
            }
            let key_u32 = smc_fourcc(key);
            let mut input = SmcKeyData {
                key: key_u32,
                data8: SMC_CMD_READ_KEYINFO,
                ..SmcKeyData::default()
            };
            let mut output = SmcKeyData::default();
            let mut out_len = std::mem::size_of::<SmcKeyData>();
            let rc = unsafe {
                io_call_struct(
                    conn,
                    KERNEL_INDEX_SMC,
                    (&input as *const SmcKeyData).cast::<c_void>(),
                    std::mem::size_of::<SmcKeyData>(),
                    (&mut output as *mut SmcKeyData).cast::<c_void>(),
                    &mut out_len,
                )
            };
            if rc != 0 || output.result != 0 || output.key_info.data_size == 0 {
                return None;
            }

            let data_size = output.key_info.data_size;
            let data_type = output.key_info.data_type.to_be_bytes();
            input.key_info.data_size = data_size;
            input.data8 = SMC_CMD_READ_BYTES;
            output = SmcKeyData::default();
            out_len = std::mem::size_of::<SmcKeyData>();
            let rc2 = unsafe {
                io_call_struct(
                    conn,
                    KERNEL_INDEX_SMC,
                    (&input as *const SmcKeyData).cast::<c_void>(),
                    std::mem::size_of::<SmcKeyData>(),
                    (&mut output as *mut SmcKeyData).cast::<c_void>(),
                    &mut out_len,
                )
            };
            if rc2 != 0 || output.result != 0 {
                return None;
            }
            decode_smc_value(data_type, data_size, &output.bytes)
        };

        let mut smc = MacosSmcInput::default();
        if families.temp {
            for key in [b"Tp09", b"Tp01", b"Tp05", b"TC0P", b"TC0D", b"TC0E"] {
                if let Some(c) = read_smc_key(key)
                    && (0.0..=150.0).contains(&c)
                {
                    smc.cpu_temp_c = Some(c);
                    break;
                }
            }
            for key in [b"Tg05", b"Tg0D", b"Tg0L", b"Tg0T", b"TG0P", b"TG0D"] {
                if let Some(c) = read_smc_key(key)
                    && (0.0..=150.0).contains(&c)
                {
                    smc.gpu_temp_c = Some(c);
                    break;
                }
            }
        }
        if families.fan {
            let fan_count = read_smc_key(b"FNum")
                .map(|v| (v.round() as usize).min(4))
                .unwrap_or(2);
            let actual_keys: [&[u8; 4]; 4] = [b"F0Ac", b"F1Ac", b"F2Ac", b"F3Ac"];
            let max_keys: [&[u8; 4]; 4] = [b"F0Mx", b"F1Mx", b"F2Mx", b"F3Mx"];
            for idx in 0..fan_count {
                if let Some(rpm) = read_smc_key(actual_keys[idx])
                    && rpm >= 0.0
                {
                    // Probe F*Mx as a bounded sanity check when available without discarding 0 RPM.
                    let _ = read_smc_key(max_keys[idx]);
                    smc.fans_rpm.push((format!("Fan {idx}"), rpm));
                }
            }
        }
        if families.power {
            for key in [b"PSTR", b"PD0R", b"PDTR"] {
                if let Some(w) = read_smc_key(key)
                    && w >= 0.0
                {
                    smc.system_power_w = Some(w);
                    break;
                }
            }
        }

        if smc.cpu_temp_c.is_none()
            && smc.gpu_temp_c.is_none()
            && smc.fans_rpm.is_empty()
            && smc.system_power_w.is_none()
        {
            None
        } else {
            Some(smc)
        }
    }

    /// Reads a NUL-terminated UTF-8 string from macOS `sysctlbyname`.
    ///
    /// Accepts `name: &CStr`. Returns `Some(String)` when present and non-empty, else `None`.
    fn sysctl_string(name: &CStr) -> Option<String> {
        let mut buf = [0u8; 256];
        let mut len = buf.len();
        // SAFETY: `name` is NUL-terminated and `buf` has valid writable length `len`.
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                buf.as_mut_ptr().cast::<c_void>(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc != 0 || len == 0 {
            return None;
        }
        let slice = &buf[..len.min(buf.len())];
        CStr::from_bytes_until_nul(slice)
            .ok()
            .and_then(|c| c.to_str().ok())
            .or_else(|| std::str::from_utf8(slice).ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    }

    /// Reads a `u64` scalar from macOS `sysctlbyname`.
    ///
    /// Accepts `name: &CStr`. Returns `Some(u64)` on success, else `None`.
    fn sysctl_u64(name: &CStr) -> Option<u64> {
        let mut val: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: `val` is properly aligned and `len` matches `size_of::<u64>()`.
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&mut val as *mut u64).cast::<c_void>(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (rc == 0 && len == std::mem::size_of::<u64>()).then_some(val)
    }

    /// Reads a `u32` scalar from macOS `sysctlbyname`.
    ///
    /// Accepts `name: &CStr`. Returns `Some(u32)` on success, else `None`.
    fn sysctl_u32(name: &CStr) -> Option<u32> {
        let mut val: u32 = 0;
        let mut len = std::mem::size_of::<u32>();
        // SAFETY: `val` is properly aligned and `len` matches `size_of::<u32>()`.
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&mut val as *mut u32).cast::<c_void>(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (rc == 0 && len == std::mem::size_of::<u32>()).then_some(val)
    }

    /// Reads macOS `kern.boottime` epoch seconds via `sysctlbyname`.
    ///
    /// Accepts no arguments. Returns `Some(boot_secs)` on success, else `None`.
    fn sysctl_boottime_secs() -> Option<u64> {
        let mut tv: libc::timeval = unsafe { std::mem::zeroed() };
        let mut len = std::mem::size_of::<libc::timeval>();
        let rc = unsafe {
            libc::sysctlbyname(
                c"kern.boottime".as_ptr(),
                (&mut tv as *mut libc::timeval).cast::<c_void>(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (rc == 0 && tv.tv_sec > 0).then_some(tv.tv_sec as u64)
    }

    /// ABI layout matching Darwin `struct xsw_usage` for `vm.swapusage`.
    #[repr(C)]
    #[derive(Default)]
    struct XswUsage {
        xsu_total: u64,
        xsu_avail: u64,
        xsu_used: u64,
        xsu_pagesize: u32,
        xsu_encrypted: bool,
    }

    /// Reads macOS `vm.swapusage` `(total_bytes, used_bytes)` via `sysctlbyname`.
    ///
    /// Accepts no arguments. Returns `Some((total, used))` on success, else `None`.
    fn sysctl_swapusage() -> Option<(u64, u64)> {
        let mut xsw = XswUsage::default();
        let mut len = std::mem::size_of::<XswUsage>();
        let rc = unsafe {
            libc::sysctlbyname(
                c"vm.swapusage".as_ptr(),
                (&mut xsw as *mut XswUsage).cast::<c_void>(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (rc == 0).then_some((xsw.xsu_total, xsw.xsu_used))
    }

    /// Dynamically queries Metal `MTLCreateSystemDefaultDevice` with scoped RAII release guards.
    ///
    /// Accepts no arguments. Uses `dlopen` with `RTLD_LAZY | RTLD_LOCAL` against Metal.framework
    /// and libobjc, queries `recommendedMaxWorkingSetSize`, `currentAllocatedSize`,
    /// `hasUnifiedMemory`, and `registryID`, and releases the Objective-C device + handles on Drop.
    /// Returns `Some(MacosMetalInput)` on success or `None` if Metal is absent.
    fn query_metal_dynamic() -> Option<MacosMetalInput> {
        // SAFETY: trusted system framework paths with local symbol scope.
        let metal_lib = unsafe {
            libc::dlopen(
                c"/System/Library/Frameworks/Metal.framework/Metal".as_ptr(),
                libc::RTLD_LAZY | libc::RTLD_LOCAL,
            )
        };
        if metal_lib.is_null() {
            return None;
        }
        let _metal_guard = DlGuard(metal_lib);

        let objc_lib = unsafe {
            libc::dlopen(
                c"/usr/lib/libobjc.A.dylib".as_ptr(),
                libc::RTLD_LAZY | libc::RTLD_LOCAL,
            )
        };
        if objc_lib.is_null() {
            return None;
        }
        let _objc_guard = DlGuard(objc_lib);

        let create_sym =
            unsafe { libc::dlsym(metal_lib, c"MTLCreateSystemDefaultDevice".as_ptr()) };
        let sel_sym = unsafe { libc::dlsym(objc_lib, c"sel_registerName".as_ptr()) };
        let msg_sym = unsafe { libc::dlsym(objc_lib, c"objc_msgSend".as_ptr()) };
        let rel_sym = unsafe { libc::dlsym(objc_lib, c"objc_release".as_ptr()) };
        if create_sym.is_null() || sel_sym.is_null() || msg_sym.is_null() || rel_sym.is_null() {
            return None;
        }

        type FnCreateDev = unsafe extern "C" fn() -> *mut c_void;
        type FnSelReg = unsafe extern "C" fn(*const c_char) -> *mut c_void;
        type FnRelease = unsafe extern "C" fn(*mut c_void);
        type FnMsgU64 = unsafe extern "C" fn(*mut c_void, *mut c_void) -> u64;
        type FnMsgBool = unsafe extern "C" fn(*mut c_void, *mut c_void) -> bool;
        type FnMsgPtr = unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void;
        type FnMsgCStr = unsafe extern "C" fn(*mut c_void, *mut c_void) -> *const c_char;

        let create_dev: FnCreateDev =
            unsafe { std::mem::transmute::<*mut c_void, FnCreateDev>(create_sym) };
        let sel_reg: FnSelReg = unsafe { std::mem::transmute::<*mut c_void, FnSelReg>(sel_sym) };
        let objc_release: FnRelease =
            unsafe { std::mem::transmute::<*mut c_void, FnRelease>(rel_sym) };
        let msg_u64: FnMsgU64 = unsafe { std::mem::transmute::<*mut c_void, FnMsgU64>(msg_sym) };
        let msg_bool: FnMsgBool = unsafe { std::mem::transmute::<*mut c_void, FnMsgBool>(msg_sym) };
        let msg_ptr: FnMsgPtr = unsafe { std::mem::transmute::<*mut c_void, FnMsgPtr>(msg_sym) };
        let msg_cstr: FnMsgCStr = unsafe { std::mem::transmute::<*mut c_void, FnMsgCStr>(msg_sym) };

        let device = unsafe { create_dev() };
        if device.is_null() {
            return None;
        }

        struct ObjcObjGuard {
            obj: *mut c_void,
            release: FnRelease,
        }
        impl Drop for ObjcObjGuard {
            /// Releases the retained Objective-C Metal device handle.
            ///
            /// Accepts `&mut self`. Returns `()`. Never panics.
            fn drop(&mut self) {
                if !self.obj.is_null() {
                    // SAFETY: `self.obj` is owned from `MTLCreateSystemDefaultDevice`.
                    unsafe { (self.release)(self.obj) };
                }
            }
        }
        let _dev_guard = ObjcObjGuard {
            obj: device,
            release: objc_release,
        };

        let sel_rec = unsafe { sel_reg(c"recommendedMaxWorkingSetSize".as_ptr()) };
        let sel_cur = unsafe { sel_reg(c"currentAllocatedSize".as_ptr()) };
        let sel_uma = unsafe { sel_reg(c"hasUnifiedMemory".as_ptr()) };
        let sel_reg_id = unsafe { sel_reg(c"registryID".as_ptr()) };
        let sel_name = unsafe { sel_reg(c"name".as_ptr()) };
        let sel_utf8 = unsafe { sel_reg(c"UTF8String".as_ptr()) };

        let rec_bytes = unsafe { msg_u64(device, sel_rec) };
        let cur_bytes = unsafe { msg_u64(device, sel_cur) };
        let has_uma = unsafe { msg_bool(device, sel_uma) };
        let reg_id = unsafe { msg_u64(device, sel_reg_id) };

        // Query `MTLDevice.name` (`NSString` -> `UTF8String`); `name` returns a non-owned object
        // under Cocoa ownership conventions, valid while `device` remains retained by `_dev_guard`.
        let mtl_name = {
            let ns_name = unsafe { msg_ptr(device, sel_name) };
            if !ns_name.is_null() {
                let utf8_ptr = unsafe { msg_cstr(ns_name, sel_utf8) };
                if !utf8_ptr.is_null() {
                    // SAFETY: `UTF8String` returns a NUL-terminated UTF-8 C string owned by `ns_name`.
                    Some(
                        unsafe { CStr::from_ptr(utf8_ptr) }
                            .to_string_lossy()
                            .to_string(),
                    )
                } else {
                    None
                }
            } else {
                None
            }
        };
        let cpu_brand = if has_uma && mtl_name.is_none() {
            sysctl_string(c"machdep.cpu.brand_string")
        } else {
            None
        };

        Some(MacosMetalInput {
            device_name: resolve_macos_metal_device_name(mtl_name, has_uma, cpu_brand),
            registry_id: (reg_id > 0).then_some(reg_id),
            has_unified_memory: has_uma,
            recommended_max_working_set_bytes: (rec_bytes > 0).then_some(rec_bytes),
            current_allocated_bytes: Some(cur_bytes),
        })
    }

    /// Collects local non-blocking macOS filesystem mounts via `getfsstat(MNT_NOWAIT)`.
    ///
    /// Accepts `at_unix_ms`. Filters to `MNT_LOCAL` entries only so remote mounts are never queried.
    /// Returns `Vec<DiskMountFact>`.
    fn collect_local_disks(at_unix_ms: u64) -> Vec<DiskMountFact> {
        let count = unsafe { libc::getfsstat(std::ptr::null_mut(), 0, libc::MNT_NOWAIT) };
        if count <= 0 {
            return Vec::new();
        }
        let capped = (count as usize).min(crate::hardware::linux::MAX_DEVICES_PER_FAMILY);
        let mut buf: Vec<libc::statfs> = vec![unsafe { std::mem::zeroed() }; capped];
        let buf_bytes = (capped * std::mem::size_of::<libc::statfs>()) as libc::c_int;
        let got = unsafe { libc::getfsstat(buf.as_mut_ptr(), buf_bytes, libc::MNT_NOWAIT) };
        if got <= 0 {
            return Vec::new();
        }

        let prov = Provenance::observed("darwin:getfsstat", at_unix_ms);
        let mut disks = Vec::new();
        for (idx, fs) in buf.iter().take(got as usize).enumerate() {
            if (fs.f_flags & (libc::MNT_LOCAL as u32)) == 0 {
                continue;
            }
            let mount_point = unsafe { CStr::from_ptr(fs.f_mntonname.as_ptr()) }
                .to_string_lossy()
                .to_string();
            let device = unsafe { CStr::from_ptr(fs.f_mntfromname.as_ptr()) }
                .to_string_lossy()
                .to_string();
            let fs_type = unsafe { CStr::from_ptr(fs.f_fstypename.as_ptr()) }
                .to_string_lossy()
                .to_string();
            let bsize = u128::from(fs.f_bsize);
            let total = u64::try_from(u128::from(fs.f_blocks).saturating_mul(bsize)).ok();
            let avail = u64::try_from(u128::from(fs.f_bavail).saturating_mul(bsize)).ok();
            let free = u64::try_from(u128::from(fs.f_bfree).saturating_mul(bsize)).ok();
            let used = match (total, free) {
                (Some(t), Some(f)) => Some(t.saturating_sub(f)),
                _ => None,
            };

            disks.push(DiskMountFact {
                entity_id: format!("disk:{idx}"),
                mount_point,
                device,
                fs_type,
                total_bytes: total.map_or_else(
                    || Reading::unavailable(Reason::InvalidData, prov.clone()),
                    |v| Reading::available(v, prov.clone()),
                ),
                available_bytes: avail.map_or_else(
                    || Reading::unavailable(Reason::InvalidData, prov.clone()),
                    |v| Reading::available(v, prov.clone()),
                ),
                used_bytes: used.map_or_else(
                    || Reading::unavailable(Reason::InvalidData, prov.clone()),
                    |v| Reading::available(v, Provenance::derived("darwin:getfsstat", at_unix_ms)),
                ),
                read_bytes_total: Reading::unavailable(Reason::NotPresent, prov.clone()),
                write_bytes_total: Reading::unavailable(Reason::NotPresent, prov.clone()),
                read_bytes_per_sec: Reading::unavailable(Reason::InsufficientSamples, prov.clone()),
                write_bytes_per_sec: Reading::unavailable(
                    Reason::InsufficientSamples,
                    prov.clone(),
                ),
            });
        }
        disks
    }

    /// Collects live passive macOS [`Facts`] honoring `request.families` and `deadline`.
    ///
    /// Accepts `request`, `deadline`, `start`, and `at_unix_ms`. Returns [`Facts`].
    pub fn collect_macos(
        request: &Request,
        deadline: Instant,
        start: Instant,
        at_unix_ms: u64,
    ) -> Facts {
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let mut load = [0.0_f64; 3];
        let load_1m = if unsafe { libc::getloadavg(load.as_mut_ptr(), 1) } >= 1 {
            Some(load[0])
        } else {
            None
        };
        let available_ram_bytes = if request.families.memory && Instant::now() < deadline {
            query_mach_available_ram_bytes()
        } else {
            None
        };
        let swap = sysctl_swapusage();
        let sysctl = MacosSysctlInput {
            hostname: sysctl_string(c"kern.hostname"),
            os_release: sysctl_string(c"kern.osrelease"),
            os_product_version: sysctl_string(c"kern.osproductversion"),
            arch: std::env::consts::ARCH.to_string(),
            cpu_brand: sysctl_string(c"machdep.cpu.brand_string"),
            physical_cpu: sysctl_u32(c"hw.physicalcpu"),
            logical_cpu: sysctl_u32(c"hw.logicalcpu"),
            memsize_bytes: sysctl_u64(c"hw.memsize"),
            available_ram_bytes,
            boot_time_unix_secs: sysctl_boottime_secs(),
            now_unix_secs: now_secs,
            swap_total_bytes: swap.map(|(t, _)| t),
            swap_used_bytes: swap.map(|(_, u)| u),
            pressure_level: sysctl_u32(c"kern.memorystatus_vm_pressure_level"),
            load_avg_1m: load_1m,
        };

        let metal = if request.families.gpu && Instant::now() < deadline {
            query_metal_dynamic()
        } else {
            None
        };
        let smc = if (request.families.temp || request.families.fan || request.families.power)
            && Instant::now() < deadline
        {
            query_apple_smc(&request.families, deadline)
        } else {
            None
        };
        let batteries = if request.families.battery && Instant::now() < deadline {
            query_iokit_batteries(deadline)
        } else {
            Vec::new()
        };
        let disks = if request.families.disk && Instant::now() < deadline {
            collect_local_disks(at_unix_ms)
        } else {
            Vec::new()
        };
        let interfaces = if request.families.net && Instant::now() < deadline {
            let prov = Provenance::observed("darwin:getifaddrs", at_unix_ms);
            query_local_interface_addrs()
                .into_iter()
                .map(|(name, (ipv4, ipv6))| {
                    let kind = classify_net_interface(
                        &name,
                        false,
                        false,
                        name == "lo0",
                        None,
                        &ipv4,
                        &ipv6,
                    );
                    NetInterfaceFact {
                        entity_id: format!("net:{name}"),
                        name,
                        kind,
                        operstate: Reading::unavailable(Reason::NotPresent, prov.clone()),
                        carrier: Reading::unavailable(Reason::NotPresent, prov.clone()),
                        ipv4,
                        ipv6,
                        gateway_v4: Reading::unavailable(Reason::NotPresent, prov.clone()),
                        gateway_v6: Reading::unavailable(Reason::NotPresent, prov.clone()),
                        link_speed_mbps: Reading::unavailable(Reason::NotPresent, prov.clone()),
                        duplex: Reading::unavailable(Reason::NotPresent, prov.clone()),
                        wifi_security: Reading::unavailable(Reason::PermissionDenied, prov.clone()),
                        network_trust: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
                        rx_bytes_total: Reading::unavailable(Reason::NotPresent, prov.clone()),
                        tx_bytes_total: Reading::unavailable(Reason::NotPresent, prov.clone()),
                        rx_bytes_per_sec: Reading::unavailable(
                            Reason::InsufficientSamples,
                            prov.clone(),
                        ),
                        tx_bytes_per_sec: Reading::unavailable(
                            Reason::InsufficientSamples,
                            prov.clone(),
                        ),
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        let mut facts = build_macos_facts_from_inputs(
            &sysctl,
            metal.as_ref(),
            smc.as_ref(),
            &batteries,
            disks,
            interfaces,
            at_unix_ms,
        );
        if request.families.firewall {
            let fw_prov = Provenance::observed("darwin:firewall", at_unix_ms);
            facts.firewall = Some(FirewallFacts::unavailable(
                Reason::PermissionDenied,
                &fw_prov,
            ));
        }
        facts.monotonic_elapsed_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
        facts
    }

    type FnCfRelease = unsafe extern "C" fn(*const c_void);
    type FnCfStrCreate = unsafe extern "C" fn(*const c_void, *const c_char, u32) -> *const c_void;
    type FnCfStrGetCStr = unsafe extern "C" fn(*const c_void, *mut c_char, isize, u32) -> bool;
    type FnCfDictCreateMutableCopy =
        unsafe extern "C" fn(*const c_void, isize, *const c_void) -> *mut c_void;
    type FnIoReportCopyChannelsInGroup =
        unsafe extern "C" fn(*const c_void, *const c_void, u64, u64, u64) -> *mut c_void;
    type FnIoReportMergeChannels = unsafe extern "C" fn(*mut c_void, *const c_void, *const c_void);
    type FnIoReportCreateSubscription = unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        *mut *mut c_void,
        u64,
        *const c_void,
    ) -> *mut c_void;
    type FnIoReportCreateSamples =
        unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_void) -> *const c_void;
    type FnIoReportCreateSamplesDelta =
        unsafe extern "C" fn(*const c_void, *const c_void, *const c_void) -> *const c_void;
    type FnIoReportIterate = unsafe extern "C" fn(*const c_void, *mut c_void);
    type FnIoReportChannelGetStr = unsafe extern "C" fn(*const c_void) -> *const c_void;
    type FnIoReportSimpleGetInt = unsafe extern "C" fn(*const c_void, i32) -> i64;
    type FnIoReportStateGetCount = unsafe extern "C" fn(*const c_void) -> i32;
    type FnIoReportStateGetName = unsafe extern "C" fn(*const c_void, i32) -> *const c_void;
    type FnIoReportStateGetResidency = unsafe extern "C" fn(*const c_void, i32) -> u64;

    /// RAII guard releasing a CoreFoundation reference (`CFRelease`) on drop.
    struct IoCfGuard {
        ptr: *const c_void,
        release: FnCfRelease,
    }

    impl Drop for IoCfGuard {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: `self.ptr` is an owned CF reference matching `self.release`.
                unsafe { (self.release)(self.ptr) };
            }
        }
    }

    /// ABI-compatible Clang Objective-C block descriptor for `IOReportIterate`.
    #[repr(C)]
    struct IoReportBlockDescriptor {
        reserved: usize,
        size: usize,
    }

    /// ABI-compatible Clang Objective-C stack block literal for `IOReportIterate`.
    #[repr(C)]
    struct IoReportBlockLiteral {
        isa: *const c_void,
        flags: c_int,
        reserved: c_int,
        invoke: unsafe extern "C" fn(*mut IoReportBlockLiteral, *const c_void) -> c_int,
        descriptor: *const IoReportBlockDescriptor,
        ctx: *mut IoReportIterCtx,
    }

    /// Context passed into the `IOReportIterate` block callback.
    struct IoReportIterCtx {
        cf_str_get_cstr: FnCfStrGetCStr,
        get_name: FnIoReportChannelGetStr,
        get_group: Option<FnIoReportChannelGetStr>,
        get_unit: Option<FnIoReportChannelGetStr>,
        simple_get_int: FnIoReportSimpleGetInt,
        state_get_count: FnIoReportStateGetCount,
        state_get_name: FnIoReportStateGetName,
        state_get_residency: FnIoReportStateGetResidency,
        out: Vec<MacosIoReportChannel>,
    }

    /// Reads a CoreFoundation `CFStringRef` into an owned Rust `String`.
    unsafe fn cf_string_to_rust(cf_str: *const c_void, get_cstr: FnCfStrGetCStr) -> Option<String> {
        const CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
        if cf_str.is_null() {
            return None;
        }
        let mut buf = [0u8; 256];
        // SAFETY: `buf` is valid writable storage of `buf.len()` bytes.
        let ok = unsafe {
            get_cstr(
                cf_str,
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len() as isize,
                CF_STRING_ENCODING_UTF8,
            )
        };
        if !ok {
            return None;
        }
        CStr::from_bytes_until_nul(&buf)
            .ok()
            .and_then(|c| c.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    }

    /// Objective-C block trampoline invoked by `IOReportIterate` for every channel sample.
    unsafe extern "C" fn ioreport_iterate_cb(
        literal: *mut IoReportBlockLiteral,
        channel: *const c_void,
    ) -> c_int {
        if literal.is_null() || channel.is_null() {
            return 0;
        }
        // SAFETY: `literal` and `ctx` remain live on the stack for the duration of `IOReportIterate`.
        let ctx = unsafe { &mut *(*literal).ctx };
        let name = unsafe { cf_string_to_rust((ctx.get_name)(channel), ctx.cf_str_get_cstr) }
            .unwrap_or_default();
        if name.is_empty() {
            return 0;
        }
        let group = ctx
            .get_group
            .and_then(|f| unsafe { cf_string_to_rust(f(channel), ctx.cf_str_get_cstr) })
            .unwrap_or_default();
        let unit_raw = ctx
            .get_unit
            .and_then(|f| unsafe { cf_string_to_rust(f(channel), ctx.cf_str_get_cstr) })
            .unwrap_or_default();

        let state_count = unsafe { (ctx.state_get_count)(channel) };
        let mut residency_bins = Vec::new();
        if state_count > 0 && state_count <= 256 {
            let mut idle_residency: u64 = 0;
            let mut active_bins: Vec<u64> = Vec::new();
            for idx in 0..state_count {
                let state_name = unsafe {
                    cf_string_to_rust((ctx.state_get_name)(channel, idx), ctx.cf_str_get_cstr)
                }
                .unwrap_or_default()
                .to_ascii_uppercase();
                let res = unsafe { (ctx.state_get_residency)(channel, idx) };
                if state_name == "IDLE" || state_name == "OFF" || state_name == "DOWN" {
                    idle_residency = idle_residency.saturating_add(res);
                } else {
                    active_bins.push(res);
                }
            }
            if !active_bins.is_empty() {
                residency_bins.push(idle_residency);
                residency_bins.extend(active_bins);
            }
        }

        let raw_int = unsafe { (ctx.simple_get_int)(channel, 0) };
        let energy_value = u64::try_from(raw_int).unwrap_or(0);
        let normalized_unit = match unit_raw.trim() {
            "nJ" | "uJ" | "mJ" => unit_raw.trim().to_string(),
            _ if group.eq_ignore_ascii_case("Energy Model") && raw_int >= 0 => "mJ".to_string(),
            _ => "ticks".to_string(),
        };

        let qualified_name = if group.eq_ignore_ascii_case("GPU Stats")
            && !name.to_ascii_lowercase().contains("gpu")
        {
            format!("GPU {name}")
        } else if group.eq_ignore_ascii_case("CPU Stats")
            && !name.to_ascii_lowercase().contains("cpu")
        {
            format!("CPU {name}")
        } else {
            name
        };

        ctx.out.push(MacosIoReportChannel {
            name: qualified_name,
            unit: normalized_unit,
            energy_value,
            residency_bins,
        });
        0
    }

    /// Dynamically loaded macOS `libIOReport.dylib` subscription session with RAII cleanup.
    pub struct MacosIoReportSession {
        _ior_lib: DlGuard,
        _cf_lib: DlGuard,
        _sys_lib: DlGuard,
        cf_release: FnCfRelease,
        cf_str_get_cstr: FnCfStrGetCStr,
        stack_block_isa: *const c_void,
        subscription: *mut c_void,
        subbed_channels: *mut c_void,
        create_samples: FnIoReportCreateSamples,
        create_samples_delta: FnIoReportCreateSamplesDelta,
        iterate: FnIoReportIterate,
        get_name: FnIoReportChannelGetStr,
        get_group: Option<FnIoReportChannelGetStr>,
        get_unit: Option<FnIoReportChannelGetStr>,
        simple_get_int: FnIoReportSimpleGetInt,
        state_get_count: FnIoReportStateGetCount,
        state_get_name: FnIoReportStateGetName,
        state_get_residency: FnIoReportStateGetResidency,
    }

    // SAFETY: The session holds owned dylib handles and CF subscription objects accessed exclusively by `&self` on one thread at a time.
    unsafe impl Send for MacosIoReportSession {}

    impl Drop for MacosIoReportSession {
        fn drop(&mut self) {
            if !self.subbed_channels.is_null() {
                // SAFETY: owned `CFMutableDictionaryRef` returned by `IOReportCreateSubscription`.
                unsafe { (self.cf_release)(self.subbed_channels.cast_const()) };
            }
            if !self.subscription.is_null() {
                // SAFETY: owned `IOReportSubscriptionRef` returned by `IOReportCreateSubscription`.
                unsafe { (self.cf_release)(self.subscription.cast_const()) };
            }
        }
    }

    impl MacosIoReportSession {
        /// Dynamically opens `/usr/lib/libIOReport.dylib` and `CoreFoundation.framework` and
        /// subscribes to `"Energy Model"`, `"CPU Stats"`, and `"GPU Stats"`.
        ///
        /// Gracefully returns `None` when `libIOReport.dylib` is unavailable or sandboxed,
        /// releasing all partial handles and CF references cleanly.
        pub fn open() -> Option<Self> {
            // SAFETY: trusted macOS system library paths with local symbol scope.
            let ior_ptr = unsafe {
                libc::dlopen(
                    c"/usr/lib/libIOReport.dylib".as_ptr(),
                    libc::RTLD_LAZY | libc::RTLD_LOCAL,
                )
            };
            if ior_ptr.is_null() {
                return None;
            }
            let ior_lib = DlGuard(ior_ptr);

            let cf_ptr = unsafe {
                libc::dlopen(
                    c"/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation".as_ptr(),
                    libc::RTLD_LAZY | libc::RTLD_LOCAL,
                )
            };
            if cf_ptr.is_null() {
                return None;
            }
            let cf_lib = DlGuard(cf_ptr);

            let sys_ptr = unsafe {
                libc::dlopen(
                    c"/usr/lib/libSystem.B.dylib".as_ptr(),
                    libc::RTLD_LAZY | libc::RTLD_LOCAL,
                )
            };
            if sys_ptr.is_null() {
                return None;
            }
            let sys_lib = DlGuard(sys_ptr);

            macro_rules! load_req {
                ($lib:expr, $name:literal, $ty:ty) => {{
                    let ptr = unsafe { libc::dlsym($lib, $name.as_ptr()) };
                    if ptr.is_null() {
                        return None;
                    }
                    unsafe { std::mem::transmute::<*mut c_void, $ty>(ptr) }
                }};
            }
            macro_rules! load_opt {
                ($lib:expr, $name:literal, $ty:ty) => {{
                    let ptr = unsafe { libc::dlsym($lib, $name.as_ptr()) };
                    if ptr.is_null() {
                        None
                    } else {
                        Some(unsafe { std::mem::transmute::<*mut c_void, $ty>(ptr) })
                    }
                }};
            }

            let cf_release = load_req!(cf_ptr, c"CFRelease", FnCfRelease);
            let cf_str_create = load_req!(cf_ptr, c"CFStringCreateWithCString", FnCfStrCreate);
            let cf_str_get_cstr = load_req!(cf_ptr, c"CFStringGetCString", FnCfStrGetCStr);
            let cf_dict_copy = load_req!(
                cf_ptr,
                c"CFDictionaryCreateMutableCopy",
                FnCfDictCreateMutableCopy
            );
            let stack_block_isa =
                unsafe { libc::dlsym(sys_ptr, c"_NSConcreteStackBlock".as_ptr()) };
            if stack_block_isa.is_null() {
                return None;
            }

            let copy_group = load_req!(
                ior_ptr,
                c"IOReportCopyChannelsInGroup",
                FnIoReportCopyChannelsInGroup
            );
            let merge_channels =
                load_opt!(ior_ptr, c"IOReportMergeChannels", FnIoReportMergeChannels);
            let create_sub = load_req!(
                ior_ptr,
                c"IOReportCreateSubscription",
                FnIoReportCreateSubscription
            );
            let create_samples =
                load_req!(ior_ptr, c"IOReportCreateSamples", FnIoReportCreateSamples);
            let create_samples_delta = load_req!(
                ior_ptr,
                c"IOReportCreateSamplesDelta",
                FnIoReportCreateSamplesDelta
            );
            let iterate = load_req!(ior_ptr, c"IOReportIterate", FnIoReportIterate);
            let get_name = load_req!(
                ior_ptr,
                c"IOReportChannelGetChannelName",
                FnIoReportChannelGetStr
            );
            let get_group = load_opt!(ior_ptr, c"IOReportChannelGetGroup", FnIoReportChannelGetStr);
            let get_unit = load_opt!(
                ior_ptr,
                c"IOReportChannelGetUnitLabel",
                FnIoReportChannelGetStr
            );
            let simple_get_int = load_req!(
                ior_ptr,
                c"IOReportSimpleGetIntegerValue",
                FnIoReportSimpleGetInt
            );
            let state_get_count =
                load_req!(ior_ptr, c"IOReportStateGetCount", FnIoReportStateGetCount);
            let state_get_name = load_req!(
                ior_ptr,
                c"IOReportStateGetNameForIndex",
                FnIoReportStateGetName
            );
            let state_get_residency = load_req!(
                ior_ptr,
                c"IOReportStateGetResidency",
                FnIoReportStateGetResidency
            );

            const CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
            let mut merged: *mut c_void = std::ptr::null_mut();
            let groups = [c"Energy Model", c"CPU Stats", c"GPU Stats"];

            for grp_c in groups {
                let cf_grp = unsafe {
                    cf_str_create(std::ptr::null(), grp_c.as_ptr(), CF_STRING_ENCODING_UTF8)
                };
                if cf_grp.is_null() {
                    continue;
                }
                let _grp_guard = IoCfGuard {
                    ptr: cf_grp,
                    release: cf_release,
                };
                let ch_dict = unsafe { copy_group(cf_grp, std::ptr::null(), 0, 0, 0) };
                if ch_dict.is_null() {
                    continue;
                }
                let _ch_guard = IoCfGuard {
                    ptr: ch_dict.cast_const(),
                    release: cf_release,
                };
                if merged.is_null() {
                    merged = unsafe { cf_dict_copy(std::ptr::null(), 0, ch_dict.cast_const()) };
                } else if let Some(merge_fn) = merge_channels {
                    unsafe { merge_fn(merged, ch_dict.cast_const(), std::ptr::null()) };
                }
            }

            if merged.is_null() {
                return None;
            }
            let _merged_guard = IoCfGuard {
                ptr: merged.cast_const(),
                release: cf_release,
            };

            let mut subbed: *mut c_void = std::ptr::null_mut();
            let sub =
                unsafe { create_sub(std::ptr::null(), merged, &mut subbed, 0, std::ptr::null()) };
            if sub.is_null() || subbed.is_null() {
                if !subbed.is_null() {
                    unsafe { cf_release(subbed.cast_const()) };
                }
                if !sub.is_null() {
                    unsafe { cf_release(sub.cast_const()) };
                }
                return None;
            }

            Some(Self {
                _ior_lib: ior_lib,
                _cf_lib: cf_lib,
                _sys_lib: sys_lib,
                cf_release,
                cf_str_get_cstr,
                stack_block_isa: stack_block_isa.cast_const(),
                subscription: sub,
                subbed_channels: subbed,
                create_samples,
                create_samples_delta,
                iterate,
                get_name,
                get_group,
                get_unit,
                simple_get_int,
                state_get_count,
                state_get_name,
                state_get_residency,
            })
        }

        /// Extracts [`MacosIoReportChannel`] entries from an `IOReport` sample dictionary via `IOReportIterate`.
        fn extract_channels(&self, sample_dict: *const c_void) -> Vec<MacosIoReportChannel> {
            if sample_dict.is_null() {
                return Vec::new();
            }
            let mut ctx = IoReportIterCtx {
                cf_str_get_cstr: self.cf_str_get_cstr,
                get_name: self.get_name,
                get_group: self.get_group,
                get_unit: self.get_unit,
                simple_get_int: self.simple_get_int,
                state_get_count: self.state_get_count,
                state_get_name: self.state_get_name,
                state_get_residency: self.state_get_residency,
                out: Vec::new(),
            };
            let desc = IoReportBlockDescriptor {
                reserved: 0,
                size: std::mem::size_of::<IoReportBlockLiteral>(),
            };
            let mut block = IoReportBlockLiteral {
                isa: self.stack_block_isa,
                flags: 0,
                reserved: 0,
                invoke: ioreport_iterate_cb,
                descriptor: &desc,
                ctx: &mut ctx,
            };
            // SAFETY: `block` matches the Clang stack block ABI and stays alive across `IOReportIterate`.
            unsafe {
                (self.iterate)(
                    sample_dict,
                    (&mut block as *mut IoReportBlockLiteral).cast(),
                );
            }
            ctx.out
        }

        /// Captures one raw `IOReport` sample snapshot via `IOReportCreateSamples`, stamping
        /// `captured_at` at the exact monotonic instant `IOReportCreateSamples` completes.
        pub fn capture_sample(&self) -> Option<MacosIoReportSample> {
            let raw = unsafe {
                (self.create_samples)(self.subscription, self.subbed_channels, std::ptr::null())
            };
            let captured_at = Instant::now();
            if raw.is_null() {
                return None;
            }
            let channels = self.extract_channels(raw);
            Some(MacosIoReportSample {
                raw,
                cf_release: Some(self.cf_release),
                captured_at,
                channels,
            })
        }

        /// Computes and applies a paired native `IOReport` delta between `prev` and `now` using
        /// the exact measured capture interval `now.captured_at.saturating_duration_since(prev.captured_at)`.
        ///
        /// Validates the native `IOReportCreateSamplesDelta` dictionary (releasing it cleanly via
        /// RAII) and feeds the paired channels through [`apply_macos_ioreport_delta`] and
        /// [`parse_macos_ioreport_delta`] with the exact `ioreport_elapsed` duration.
        pub fn apply_paired_delta(
            &self,
            facts: &mut Facts,
            prev: &MacosIoReportSample,
            now: &MacosIoReportSample,
            at_unix_ms: u64,
        ) {
            let ioreport_elapsed = now.captured_at.saturating_duration_since(prev.captured_at);
            if ioreport_elapsed.is_zero() {
                return;
            }
            if !prev.raw.is_null() && !now.raw.is_null() {
                let delta_raw =
                    unsafe { (self.create_samples_delta)(prev.raw, now.raw, std::ptr::null()) };
                if !delta_raw.is_null() {
                    let _delta_guard = IoCfGuard {
                        ptr: delta_raw,
                        release: self.cf_release,
                    };
                    // Extract native delta channels; convert to zero-baseline pair so `parse_macos_ioreport_delta`
                    // validates window >= 100ms, unit scaling, and residency bin lengths uniformly.
                    let delta_ch = self.extract_channels(delta_raw);
                    if !delta_ch.is_empty() {
                        let zero_prev: Vec<MacosIoReportChannel> = delta_ch
                            .iter()
                            .map(|c| MacosIoReportChannel {
                                name: c.name.clone(),
                                unit: c.unit.clone(),
                                energy_value: 0,
                                residency_bins: vec![0u64; c.residency_bins.len()],
                            })
                            .collect();
                        apply_macos_ioreport_delta(
                            facts,
                            &zero_prev,
                            &delta_ch,
                            ioreport_elapsed,
                            at_unix_ms,
                        );
                        return;
                    }
                }
            }
            let _ = apply_macos_ioreport_sample_delta(facts, prev, now, at_unix_ms);
        }
    }

    /// Convenience paired `IOReport` sampler capturing two snapshots separated by `duration` (`>= 100 ms`).
    #[allow(dead_code)]
    pub fn sample_ioreport_delta(
        duration: std::time::Duration,
        facts: &mut Facts,
        at_unix_ms: u64,
    ) -> bool {
        let Some(session) = MacosIoReportSession::open() else {
            return false;
        };
        let Some(prev) = session.capture_sample() else {
            return false;
        };
        std::thread::sleep(duration);
        let Some(now) = session.capture_sample() else {
            return false;
        };
        session.apply_paired_delta(facts, &prev, &now, at_unix_ms);
        true
    }
}

#[cfg(target_os = "macos")]
pub use live::{MacosIoReportSession, collect_macos, sample_ioreport_delta};
