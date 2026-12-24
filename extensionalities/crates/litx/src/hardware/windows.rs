//! Module: glassbox-cli Windows hardware acquisition and pure parsers.
//! File: hardware/windows.rs.
//! Responsibility: Parse Win32 memory status, DXGI/WDDM adapter VRAM, shared iGPU ceilings, and Network List Manager trust categories across all targets and collect live Windows Facts with per-field degradation.

use crate::hardware::classify::{
    PCI_VENDOR_AMD, PCI_VENDOR_INTEL, UMA_VENDOR_NVIDIA, classify_pools, deduplicate_gpus,
    is_mobile_gpu_name,
};
use crate::hardware::facts::{
    BatteryFact, CpuFacts, DiskMountFact, Facts, FirewallFacts, GpuClass, GpuDeviceFact,
    HostIdentityFacts, MemoryFacts, NetInterfaceFact, PoolId, Provenance, Reading, Reason,
};

/// Minimum valid WDDM registry VRAM size (`64 MiB`); smaller values are rejected as suspect/truncated.
#[allow(dead_code)]
pub const MIN_VALID_WDDM_VRAM_BYTES: u64 = 64 * 1024 * 1024;

/// Win32 `MEMORYSTATUSEX` ABI layout consumed by `kernel32::GlobalMemoryStatusEx`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[allow(dead_code)]
pub struct MemoryStatusEx {
    /// Structure byte length (`64`).
    pub dw_length: u32,
    /// Approximate percentage of physical memory in use (`0..=100`).
    pub dw_memory_load: u32,
    /// Total physical memory in bytes.
    pub ull_total_phys: u64,
    /// Available physical memory in bytes.
    pub ull_avail_phys: u64,
    /// Total page file limit in bytes.
    pub ull_total_page_file: u64,
    /// Available page file in bytes.
    pub ull_avail_page_file: u64,
    /// Total virtual address space in bytes.
    pub ull_total_virtual: u64,
    /// Available virtual address space in bytes.
    pub ull_avail_virtual: u64,
    /// Reserved extended virtual field.
    pub ull_avail_extended_virtual: u64,
}

/// Windows physical memory query input distinguishing observed data, API failure, and deselection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum WindowsMemoryInput {
    /// `GlobalMemoryStatusEx` succeeded and populated [`MemoryStatusEx`].
    Observed(MemoryStatusEx),
    /// `GlobalMemoryStatusEx` failed (returned `0`) or could not be queried.
    QueryFailed,
    /// Memory collection was deselected by the active [`crate::hardware::Request`] family mask.
    ExcludedBySelect,
    /// Instant collection budget elapsed before querying memory.
    BudgetSkipped,
}

/// Converts a Win32 [`MemoryStatusEx`] snapshot into structured [`MemoryFacts`].
///
/// Accepts `status: &MemoryStatusEx` and `at_unix_ms`. Preserves genuine zero available bytes
/// when total RAM is positive, clamps available bytes at total, and marks Linux-only fields
/// [`Reason::UnsupportedOs`]. Returns [`MemoryFacts`]. Performs no I/O and cannot fail.
#[allow(dead_code)]
pub fn parse_windows_memory_status(status: &MemoryStatusEx, at_unix_ms: u64) -> MemoryFacts {
    let prov = Provenance::observed("win32:GlobalMemoryStatusEx", at_unix_ms);
    let unsup_prov = Provenance::observed("win32:memory", at_unix_ms);

    let (total_r, avail_r, used_r) = if status.ull_total_phys > 0 {
        let total = status.ull_total_phys;
        let avail = status.ull_avail_phys.min(total);
        (
            Reading::available(total, prov.clone()),
            Reading::available(avail, prov.clone()),
            Reading::available(
                total.saturating_sub(avail),
                Provenance::derived("win32:GlobalMemoryStatusEx", at_unix_ms),
            ),
        )
    } else {
        (
            Reading::unavailable(Reason::InvalidData, prov.clone()),
            Reading::unavailable(Reason::InvalidData, prov.clone()),
            Reading::unavailable(Reason::InvalidData, prov.clone()),
        )
    };

    let swap_total = status
        .ull_total_page_file
        .saturating_sub(status.ull_total_phys);
    let swap_avail = status
        .ull_avail_page_file
        .saturating_sub(status.ull_avail_phys)
        .min(swap_total);

    let (swap_tot_r, swap_free_r, swap_used_r) =
        if status.ull_total_page_file >= status.ull_total_phys && status.ull_total_phys > 0 {
            (
                Reading::available(
                    swap_total,
                    Provenance::derived("win32:GlobalMemoryStatusEx", at_unix_ms),
                ),
                Reading::available(
                    swap_avail,
                    Provenance::derived("win32:GlobalMemoryStatusEx", at_unix_ms),
                ),
                Reading::available(
                    swap_total.saturating_sub(swap_avail),
                    Provenance::derived("win32:GlobalMemoryStatusEx", at_unix_ms),
                ),
            )
        } else {
            (
                Reading::unavailable(Reason::NotPresent, prov.clone()),
                Reading::unavailable(Reason::NotPresent, prov.clone()),
                Reading::unavailable(Reason::NotPresent, prov.clone()),
            )
        };

    MemoryFacts {
        installed_bytes: total_r.clone(),
        os_visible_total_bytes: total_r.clone(),
        cgroup_limit_bytes: Reading::unavailable(Reason::UnsupportedOs, unsup_prov.clone()),
        cgroup_usage_bytes: Reading::unavailable(Reason::UnsupportedOs, unsup_prov.clone()),
        effective_total_bytes: total_r,
        available_bytes: avail_r,
        used_bytes: used_r,
        swap_total_bytes: swap_tot_r,
        swap_free_bytes: swap_free_r,
        swap_used_bytes: swap_used_r,
        zfs_arc_bytes: Reading::unavailable(Reason::UnsupportedOs, unsup_prov.clone()),
        psi_some_avg10: Reading::unavailable(Reason::UnsupportedOs, unsup_prov.clone()),
        psi_full_avg10: Reading::unavailable(Reason::UnsupportedOs, unsup_prov.clone()),
        cpu_psi_some_avg10: Reading::unavailable(Reason::UnsupportedOs, unsup_prov.clone()),
        io_psi_some_avg10: Reading::unavailable(Reason::UnsupportedOs, unsup_prov.clone()),
        pressure_level: Reading::unavailable(Reason::UnsupportedOs, unsup_prov.clone()),
        dimm_transfer_mts: Reading::unavailable(Reason::NotPresent, prov),
        amd_apu_carveout_bytes: Reading::unavailable(Reason::UnsupportedOs, unsup_prov.clone()),
        amd_apu_recovered_ram_bytes: Reading::unavailable(Reason::UnsupportedOs, unsup_prov),
    }
}

/// Validates Windows WDDM registry VRAM values without 32-bit WMI `AdapterRAM` truncation.
///
/// Accepts `qw_memory_size` (`HardwareInformation.qwMemorySize`) and `raw_memory_size` (raw
/// little-endian bytes of `HardwareInformation.MemorySize`, 8-byte or unsigned 4-byte).
/// Prefers `qw_memory_size`, falls back to unsigned 8-byte then 4-byte `MemorySize`, and rejects
/// any suspect value strictly below [`MIN_VALID_WDDM_VRAM_BYTES`] (`64 MiB`).
/// Returns `Some(bytes)` on valid VRAM size, otherwise `None`. Performs no I/O and cannot fail.
#[allow(dead_code)]
pub fn parse_windows_wddm_vram(
    qw_memory_size: Option<u64>,
    raw_memory_size: Option<&[u8]>,
) -> Option<u64> {
    if let Some(qw) = qw_memory_size
        && qw >= MIN_VALID_WDDM_VRAM_BYTES
    {
        return Some(qw);
    }

    if let Some(bytes) = raw_memory_size {
        let parsed = if bytes.len() == 8 {
            Some(u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]))
        } else if bytes.len() == 4 {
            Some(u64::from(u32::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3],
            ])))
        } else {
            None
        };
        if let Some(val) = parsed
            && val >= MIN_VALID_WDDM_VRAM_BYTES
        {
            return Some(val);
        }
    }

    None
}

/// Models the Windows lone-iGPU shared memory ceiling from `SystemPartitionCommitLimitPercentage`.
///
/// Accepts `host_total_ram_bytes`, optional `commit_limit_pct` (from registry/policy), and
/// `at_unix_ms`. Uses the provided percentage (`1..=100`) when present (`estimated = false`), or
/// defaults to a 50% shared ceiling explicitly labeled `MetricClass::Modeled` and `estimated = true`.
/// Returns [`Reading<u64>`]. Performs no I/O and cannot fail.
#[allow(dead_code)]
pub fn compute_windows_igpu_shared_ceiling(
    host_total_ram_bytes: u64,
    commit_limit_pct: Option<u32>,
    at_unix_ms: u64,
) -> Reading<u64> {
    if host_total_ram_bytes == 0 {
        return Reading::unavailable(
            Reason::InvalidData,
            Provenance::modeled("win32:igpu_shared_ceiling", at_unix_ms),
        );
    }

    let (pct, estimated) = match commit_limit_pct {
        Some(p) if (1..=100).contains(&p) => (u64::from(p), false),
        _ => (50, true),
    };
    let scaled = (u128::from(host_total_ram_bytes) * u128::from(pct)) / 100;
    let bytes = u64::try_from(scaled).unwrap_or(u64::MAX);
    let prov = Provenance::modeled("win32:igpu_shared_ceiling", at_unix_ms)
        .with_scope("system_partition_commit_limit")
        .with_estimated(estimated);
    Reading::available(bytes, prov)
}

/// Pure input bundle representing a Windows DXGI adapter paired with optional WDDM registry data.
#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct WindowsDxgiAdapterInput {
    /// Adapter description string (`DXGI_ADAPTER_DESC1::Description`).
    pub description: String,
    /// PCI vendor ID (`0x10de`, `0x1002`, `0x8086`, ...).
    pub vendor_id: u16,
    /// PCI device ID.
    pub device_id: u16,
    /// Unique 64-bit adapter LUID (`LowPart | (HighPart << 32)`).
    pub adapter_luid: u64,
    /// DXGI `DedicatedVideoMemory` in bytes.
    pub dedicated_video_memory: u64,
    /// DXGI `SharedSystemMemory` in bytes.
    pub shared_system_memory: u64,
    /// True when `DXGI_ADAPTER_FLAG_SOFTWARE` (Microsoft Basic Render Driver / WARP) is set.
    pub is_software: bool,
    /// Optional WDDM `HardwareInformation.qwMemorySize`.
    pub wddm_qw_memory_size: Option<u64>,
    /// Optional raw WDDM `HardwareInformation.MemorySize` bytes (4 or 8 bytes LE).
    pub wddm_memory_size_bytes: Option<Vec<u8>>,
}

/// Parses a [`WindowsDxgiAdapterInput`] into a deduplicable [`GpuDeviceFact`].
///
/// Accepts `input: &WindowsDxgiAdapterInput` and `at_unix_ms`. Skips software WARP adapters, keys
/// deduplication strictly on `adapter_luid` (never display name), validates VRAM via DXGI and
/// WDDM (`>= 64 MiB`), never turns process budgets into global free VRAM, and detects mobile SKUs.
/// Returns `Some(GpuDeviceFact)` or `None` for software adapters. Performs no I/O and cannot fail.
#[allow(dead_code)]
pub fn parse_windows_dxgi_adapter(
    input: &WindowsDxgiAdapterInput,
    at_unix_ms: u64,
) -> Option<GpuDeviceFact> {
    if input.is_software {
        return None;
    }

    let prov = Provenance::observed("win32:dxgi", at_unix_ms);
    let vendor_name = match input.vendor_id {
        UMA_VENDOR_NVIDIA => "NVIDIA".to_string(),
        PCI_VENDOR_AMD => "AMD".to_string(),
        PCI_VENDOR_INTEL => "Intel".to_string(),
        _ => "Unknown".to_string(),
    };

    let wddm_vram = parse_windows_wddm_vram(
        input.wddm_qw_memory_size,
        input.wddm_memory_size_bytes.as_deref(),
    );
    let dedicated_vram = if input.dedicated_video_memory >= MIN_VALID_WDDM_VRAM_BYTES {
        Some(input.dedicated_video_memory)
    } else {
        wddm_vram
    };

    let is_discrete = dedicated_vram.is_some_and(|v| v >= 512 * 1024 * 1024);
    let class = if is_discrete {
        GpuClass::Discrete
    } else if input.vendor_id == PCI_VENDOR_AMD && dedicated_vram.is_some() {
        GpuClass::IntegratedApu
    } else {
        GpuClass::Integrated
    };

    let vram_total_bytes = match dedicated_vram {
        Some(v) => Reading::available(v, prov.clone()),
        None => Reading::unavailable(Reason::InvalidData, prov.clone()),
    };
    let gtt_total_bytes = if input.shared_system_memory > 0 {
        Reading::available(input.shared_system_memory, prov.clone())
    } else {
        Reading::unavailable(Reason::NotPresent, prov.clone())
    };

    let name_trimmed = input.description.trim();
    let is_mobile = is_mobile_gpu_name(name_trimmed);

    Some(GpuDeviceFact {
        entity_id: String::new(),
        dedup_key: format!("luid:{:016x}", input.adapter_luid),
        pci_slot: None,
        vendor_id: (input.vendor_id != 0).then_some(input.vendor_id),
        device_id: (input.device_id != 0).then_some(input.device_id),
        vendor_name,
        name: if name_trimmed.is_empty() {
            Reading::unavailable(Reason::NotPresent, prov.clone())
        } else {
            Reading::available(name_trimmed.to_string(), prov.clone())
        },
        class,
        pool_id: PoolId("host_ram".to_string()),
        driver: Reading::unavailable(Reason::NotPresent, prov.clone()),
        runtime_status: Reading::available("active".to_string(), prov.clone()),
        sleeping: false,
        pci_sleeping: false,
        vram_total_bytes,
        // Per ADR-002: Windows process budgets cannot establish global free/used VRAM.
        vram_used_bytes: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        vram_free_bytes: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        gtt_total_bytes,
        metal_recommended_max_bytes: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        compute_capability: Reading::unavailable(Reason::NotPresent, prov.clone()),
        utilization_pct: Reading::unavailable(Reason::NotPresent, prov.clone()),
        clock_mhz: Reading::unavailable(Reason::NotPresent, prov.clone()),
        mem_clock_mhz: Reading::unavailable(Reason::NotPresent, prov.clone()),
        temp_c: Reading::unavailable(Reason::NotPresent, prov.clone()),
        fan_rpm: Reading::unavailable(Reason::NotPresent, prov.clone()),
        power_w: Reading::unavailable(Reason::NotPresent, prov.clone()),
        pcie_link: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        is_mobile,
    })
}

/// Maps a Windows Network List Manager (`NLM_NETWORK_CATEGORY`) code into a trust string.
///
/// Accepts `category: u32` (`0` = Public, `1` = Private, `2` = DomainAuthenticated).
/// Returns `Some("public" | "private" | "domain")` or `None` for unrecognized values.
/// Performs no I/O and cannot fail.
#[allow(dead_code)]
pub fn parse_windows_nlm_category(category: u32) -> Option<&'static str> {
    match category {
        0 => Some("public"),
        1 => Some("private"),
        2 => Some("domain"),
        _ => None,
    }
}

/// Builds a complete Windows [`Facts`] snapshot from pure testable inputs.
///
/// Accepts `hostname`, `arch`, `uptime_secs`, `mem_input`, `adapters`, optional `igpu_commit_pct`,
/// `disks`, `interfaces`, `batteries`, and `at_unix_ms`. Distinguishes observed memory from
/// `GlobalMemoryStatusEx` failure (`Reason::InvalidData`), deselection (`Reason::ExcludedBySelect`),
/// and budget expiry (`Reason::InstantBudgetSkipped`). Runs LUID deduplication and pool
/// classification (including lone-iGPU shared ceiling modeling). Returns [`Facts`]. Performs no I/O.
#[allow(dead_code, clippy::too_many_arguments)]
pub fn build_windows_facts_from_inputs(
    hostname: Option<&str>,
    arch: &str,
    uptime_secs: Option<f64>,
    mem_input: WindowsMemoryInput,
    adapters: &[WindowsDxgiAdapterInput],
    igpu_commit_pct: Option<u32>,
    disks: Vec<DiskMountFact>,
    interfaces: Vec<NetInterfaceFact>,
    batteries: Vec<BatteryFact>,
    at_unix_ms: u64,
) -> Facts {
    let prov = Provenance::observed("win32:system", at_unix_ms);
    let host = HostIdentityFacts {
        hostname: hostname
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(
                || Reading::unavailable(Reason::NotPresent, prov.clone()),
                |h| Reading::available(h.to_string(), prov.clone()),
            ),
        os: "windows".to_string(),
        os_pretty: Reading::available("Windows".to_string(), prov.clone()),
        kernel_release: Reading::unavailable(Reason::NotPresent, prov.clone()),
        arch: arch.to_string(),
        boot_id: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        uptime_secs: uptime_secs
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map_or_else(
                || Reading::unavailable(Reason::NotPresent, prov.clone()),
                |u| Reading::available(u, Provenance::observed("win32:GetTickCount64", at_unix_ms)),
            ),
        dmi_product_name: Reading::unavailable(Reason::NotPresent, prov.clone()),
        wsl_version: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
        apple_chip_brand: Reading::unavailable(Reason::UnsupportedOs, prov.clone()),
    };

    let cpu = CpuFacts::unavailable(arch, Reason::NotPresent, &prov);
    let mut memory = match mem_input {
        WindowsMemoryInput::Observed(ref status) => parse_windows_memory_status(status, at_unix_ms),
        WindowsMemoryInput::QueryFailed => MemoryFacts::unavailable(
            Reason::InvalidData,
            &Provenance::observed("win32:GlobalMemoryStatusEx", at_unix_ms),
        ),
        WindowsMemoryInput::ExcludedBySelect => MemoryFacts::unavailable(
            Reason::ExcludedBySelect,
            &Provenance::observed("win32:select", at_unix_ms),
        ),
        WindowsMemoryInput::BudgetSkipped => MemoryFacts::unavailable(
            Reason::InstantBudgetSkipped,
            &Provenance::observed("win32:budget", at_unix_ms),
        ),
    };
    let raw_gpus: Vec<GpuDeviceFact> = adapters
        .iter()
        .filter_map(|a| parse_windows_dxgi_adapter(a, at_unix_ms))
        .collect();
    let mut gpus = deduplicate_gpus(raw_gpus);
    let mut pools = classify_pools(&host, &mut memory, &mut gpus, at_unix_ms);

    // For a lone integrated GPU on Windows, attach the modeled shared commit-limit ceiling.
    if gpus.len() == 1
        && matches!(
            gpus[0].class,
            GpuClass::Integrated | GpuClass::IntegratedApu
        )
        && let Some(&total_ram) = memory.effective_total_bytes.value()
    {
        let ceiling = compute_windows_igpu_shared_ceiling(total_ram, igpu_commit_pct, at_unix_ms);
        if let Some(host_pool) = pools.first_mut()
            && !host_pool.modeled_working_set_bytes.is_available()
        {
            host_pool.modeled_working_set_bytes = ceiling;
        }
    }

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
        temps: Vec::new(),
        fans: Vec::new(),
        power_meters: Vec::new(),
        batteries,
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

/// Converts optional Windows Firewall COM profile states into honest [`FirewallFacts`].
///
/// Accepts `any_profile_enabled: Option<bool>`, `rule_count: Option<u64>`, and `at_unix_ms: u64`.
/// Never fabricates `enabled=false` or `rule_count=0` when COM access is denied.
/// Returns [`FirewallFacts`]. Performs no I/O.
#[allow(dead_code)]
pub fn parse_windows_firewall_state(
    any_profile_enabled: Option<bool>,
    rule_count: Option<u64>,
    at_unix_ms: u64,
) -> FirewallFacts {
    let prov = Provenance::observed("win32:netfw_com", at_unix_ms);
    FirewallFacts {
        enabled: match any_profile_enabled {
            Some(v) => Reading::available(v, prov.clone()),
            None => Reading::unavailable(Reason::PermissionDenied, prov.clone()),
        },
        backend: Reading::available("windows_firewall".to_string(), prov.clone()),
        rule_count: match rule_count {
            Some(c) => Reading::available(c, prov.clone()),
            None => Reading::unavailable(Reason::PermissionDenied, prov.clone()),
        },
        allowed_ports: Reading::unavailable(Reason::NotPresent, prov.clone()),
        denied_ports: Reading::unavailable(Reason::NotPresent, prov),
    }
}

#[cfg(target_os = "windows")]
mod live {
    use super::*;
    use crate::hardware::Request;
    use std::time::Instant;

    /// Win32 `SYSTEM_POWER_STATUS` ABI layout for `GetSystemPowerStatus`.
    #[repr(C)]
    #[derive(Default)]
    struct SystemPowerStatus {
        ac_line_status: u8,
        battery_flag: u8,
        battery_life_percent: u8,
        system_status_flag: u8,
        battery_life_time: u32,
        battery_full_life_time: u32,
    }

    /// Win32 `DRIVE_FIXED` return value from `GetDriveTypeW`.
    const DRIVE_FIXED: u32 = 3;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        fn GetTickCount64() -> u64;
        fn GetSystemPowerStatus(lp_system_power_status: *mut SystemPowerStatus) -> i32;
        fn GetLogicalDrives() -> u32;
        fn GetDriveTypeW(lp_root_path_name: *const u16) -> u32;
        fn GetDiskFreeSpaceExW(
            lp_directory_name: *const u16,
            lp_free_bytes_available_to_caller: *mut u64,
            lp_total_number_of_bytes: *mut u64,
            lp_total_number_of_free_bytes: *mut u64,
        ) -> i32;
    }

    /// Enumerates local fixed Windows drive letters (`DRIVE_FIXED`) without touching network shares.
    ///
    /// Accepts `at_unix_ms` and `deadline`. Returns `Vec<DiskMountFact>`.
    fn collect_fixed_disks(at_unix_ms: u64, deadline: Instant) -> Vec<DiskMountFact> {
        let mask = unsafe { GetLogicalDrives() };
        let prov = Provenance::observed("win32:GetDiskFreeSpaceExW", at_unix_ms);
        let mut disks = Vec::new();

        for bit in 0..26u32 {
            if Instant::now() >= deadline {
                break;
            }
            if (mask & (1u32 << bit)) == 0 {
                continue;
            }
            let letter = (b'A' + bit as u8) as char;
            let root_str = format!("{letter}:\\");
            let wide: Vec<u16> = root_str.encode_utf16().chain(std::iter::once(0)).collect();
            if unsafe { GetDriveTypeW(wide.as_ptr()) } != DRIVE_FIXED {
                continue;
            }

            let mut avail = 0u64;
            let mut total = 0u64;
            let mut free = 0u64;
            let ok =
                unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, &mut total, &mut free) };
            if ok == 0 {
                continue;
            }

            let idx = disks.len();
            disks.push(DiskMountFact {
                entity_id: format!("disk:{idx}"),
                mount_point: root_str.clone(),
                device: root_str,
                fs_type: "fixed".to_string(),
                total_bytes: Reading::available(total, prov.clone()),
                available_bytes: Reading::available(avail, prov.clone()),
                used_bytes: Reading::available(
                    total.saturating_sub(free),
                    Provenance::derived("win32:GetDiskFreeSpaceExW", at_unix_ms),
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

    /// Collects live passive Windows [`Facts`] via Win32 APIs with honest per-field degradation.
    ///
    /// Accepts `request`, `deadline`, `start`, and `at_unix_ms`. Returns [`Facts`].
    pub fn collect_windows(
        request: &Request,
        deadline: Instant,
        start: Instant,
        at_unix_ms: u64,
    ) -> Facts {
        let mem_input = if !request.families.memory {
            WindowsMemoryInput::ExcludedBySelect
        } else if Instant::now() >= deadline {
            WindowsMemoryInput::BudgetSkipped
        } else {
            let mut status = MemoryStatusEx {
                dw_length: u32::try_from(std::mem::size_of::<MemoryStatusEx>()).unwrap_or(64),
                ..MemoryStatusEx::default()
            };
            // SAFETY: `status` is initialized with `dw_length == size_of::<MemoryStatusEx>()`.
            if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 {
                WindowsMemoryInput::Observed(status)
            } else {
                WindowsMemoryInput::QueryFailed
            }
        };

        let uptime_secs = if request.families.host && Instant::now() < deadline {
            Some((unsafe { GetTickCount64() } as f64) / 1000.0)
        } else {
            None
        };
        let hostname = if request.families.host {
            std::env::var("COMPUTERNAME").ok()
        } else {
            None
        };

        let disks = if request.families.disk && Instant::now() < deadline {
            collect_fixed_disks(at_unix_ms, deadline)
        } else {
            Vec::new()
        };

        let mut batteries = Vec::new();
        if request.families.battery && Instant::now() < deadline {
            let mut sps = SystemPowerStatus::default();
            if unsafe { GetSystemPowerStatus(&mut sps) } != 0
                && (sps.battery_flag & 128) == 0
                && sps.battery_flag != 255
            {
                let prov = Provenance::observed("win32:GetSystemPowerStatus", at_unix_ms);
                let cap = if sps.battery_life_percent <= 100 {
                    Reading::available(f64::from(sps.battery_life_percent), prov.clone())
                } else {
                    Reading::unavailable(Reason::NotPresent, prov.clone())
                };
                let status_str = if (sps.battery_flag & 8) != 0 {
                    "Charging"
                } else if sps.ac_line_status == 0 {
                    "Discharging"
                } else if sps.ac_line_status == 1 {
                    "AC"
                } else {
                    "Unknown"
                };
                batteries.push(BatteryFact {
                    entity_id: "battery:system".to_string(),
                    name: "SystemBattery".to_string(),
                    capacity_pct: cap,
                    status: Reading::available(status_str.to_string(), prov.clone()),
                    power_w: Reading::unavailable(Reason::NotPresent, prov.clone()),
                    health_pct: Reading::unavailable(Reason::NotPresent, prov.clone()),
                    cycle_count: Reading::unavailable(Reason::NotPresent, prov),
                });
            }
        }

        let mut facts = build_windows_facts_from_inputs(
            hostname.as_deref(),
            std::env::consts::ARCH,
            uptime_secs,
            mem_input,
            &[],
            None,
            disks,
            Vec::new(),
            batteries,
            at_unix_ms,
        );
        if request.families.firewall {
            let fw_prov = Provenance::observed("win32:netfw_com", at_unix_ms);
            facts.firewall = Some(FirewallFacts::unavailable(Reason::UnsupportedOs, &fw_prov));
        }
        facts.monotonic_elapsed_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
        facts
    }
}

#[cfg(target_os = "windows")]
pub use live::collect_windows;
