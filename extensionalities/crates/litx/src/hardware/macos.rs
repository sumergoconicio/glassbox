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

#[cfg(target_os = "macos")]
mod live {
    use super::*;
    use crate::hardware::Request;
    use crate::hardware::classify::classify_net_interface;
    use crate::hardware::linux::net::query_local_interface_addrs;
    use std::ffi::{CStr, c_char, c_void};
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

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
        struct DlGuard(*mut c_void);
        impl Drop for DlGuard {
            /// Unloads the dynamically opened macOS framework handle.
            ///
            /// Accepts `&mut self`. Returns `()`. Never panics.
            fn drop(&mut self) {
                if !self.0.is_null() {
                    // SAFETY: `self.0` was opened via `dlopen`.
                    unsafe { libc::dlclose(self.0) };
                }
            }
        }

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
            available_ram_bytes: None,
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
            None,
            &[],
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
}

#[cfg(target_os = "macos")]
pub use live::collect_macos;
