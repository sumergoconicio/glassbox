//! Module: glassbox-cli shared hardware classification and deduplication.
//! File: hardware/classify.rs.
//! Responsibility: Normalize PCI identifiers, classify unified/discrete/APU memory pools, compute PCIe link ceilings, deduplicate GPUs, and classify network interfaces.

use crate::hardware::facts::{
    GpuClass, GpuDeviceFact, HostIdentityFacts, MemoryFacts, MemoryPoolFact, NetKind, PcieLinkFact,
    PoolId, PoolKindFact, Provenance, Reading, Reason,
};
use std::collections::BTreeMap;
use std::net::{Ipv4Addr, Ipv6Addr};

/// NVIDIA PCI vendor identifier (`0x10de`).
pub const UMA_VENDOR_NVIDIA: u16 = 0x10de;
/// NVIDIA Grace-Blackwell DGX Spark GB10 PCI device identifier (`0x2e12`).
pub const UMA_DEVICE_GB10: u16 = 0x2e12;
/// AMD PCI vendor identifier (`0x1002`).
pub const PCI_VENDOR_AMD: u16 = 0x1002;
/// Intel PCI vendor identifier (`0x8086`).
#[allow(dead_code)]
pub const PCI_VENDOR_INTEL: u16 = 0x8086;

/// Raw read-only host telemetry snapshot consumed by legacy `classify_hardware_from_snapshot`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProbeSnapshot {
    /// Operating system identifier (for example, `"linux"`, `"macos"`, `"windows"`).
    pub os: String,
    /// CPU architecture identifier (for example, `"aarch64"`, `"x86_64"`).
    pub arch: String,
    /// Total installed physical RAM in bytes (`0` when unavailable).
    pub total_ram_bytes: u64,
    /// Currently available physical RAM in bytes, when reported by the OS.
    pub available_ram_bytes: Option<u64>,
    /// Finite cgroup memory cap in bytes when running inside a constrained Linux container.
    pub cgroup_mem_limit_bytes: Option<u64>,
    /// System DMI product name (for example, `"DGX Spark GX10"`), when readable.
    pub dmi_product_name: Option<String>,
    /// Enumerated PCI display/accelerator devices as `(vendor_id, device_id, pci_slot)`.
    pub pci_devices: Vec<(u16, u16, String)>,
    /// Discrete AMD GPU VRAM sizes read from sysfs as `(pci_slot, vram_total_bytes)`.
    pub amd_vram_bytes: Vec<(String, u64)>,
    /// Optional `nvidia-smi` GPU rows as `(gpu_name, pci_bus_id, vram_total_bytes)`.
    pub nvidia_smi_gpus: Vec<(String, String, u64)>,
    /// Apple Silicon CPU brand string (`machdep.cpu.brand_string`), when available.
    pub apple_chip_brand: Option<String>,
    /// Free disk space on the target filesystem in bytes, when probed.
    pub free_disk_bytes: Option<u64>,
}

/// Canonicalizes a PCI bus/slot string so `00000000:01:00.0` and `0000:01:00.0` deduplicate cleanly.
///
/// Accepts a raw `slot` string. Returns a lowercase normalized `domain:bus:dev.fn` key with
/// leading zero padding trimmed from the domain segment. Performs no I/O and cannot fail.
pub fn normalize_pci_slot(slot: &str) -> String {
    let trimmed = slot.trim().to_ascii_lowercase();
    let mut parts = trimmed.split(':');
    let Some(first) = parts.next() else {
        return trimmed;
    };
    let Some(second) = parts.next() else {
        return trimmed;
    };
    if let Some(third) = parts.next() {
        let domain = first.trim_start_matches('0');
        let domain = if domain.is_empty() { "0" } else { domain };
        format!("{domain}:{second}:{third}")
    } else {
        format!("0:{first}:{second}")
    }
}

/// Checks whether a Linux [`ProbeSnapshot`] matches the NVIDIA Grace-Blackwell GB10/GX10 UMA allowlist.
///
/// Accepts `snapshot`. Matches when DMI product contains `"gx10"`, `"gb10"`, or `"dgx spark"`,
/// PCI enumeration reports `0x10de:0x2e12`, or `nvidia-smi` reports a `"gb10"` device name.
/// Returns `true` on allowlist match, otherwise `false`. Performs no I/O and cannot fail.
pub fn is_linux_gb10_uma(snapshot: &ProbeSnapshot) -> bool {
    let dmi_matches = snapshot.dmi_product_name.as_deref().is_some_and(|name| {
        let lower = name.to_ascii_lowercase();
        lower.contains("gx10") || lower.contains("gb10") || lower.contains("dgx spark")
    });
    if dmi_matches {
        return true;
    }
    let pci_matches = snapshot
        .pci_devices
        .iter()
        .any(|&(vendor, device, _)| vendor == UMA_VENDOR_NVIDIA && device == UMA_DEVICE_GB10);
    if pci_matches {
        return true;
    }
    snapshot
        .nvidia_smi_gpus
        .iter()
        .any(|(name, _, _)| name.to_ascii_lowercase().contains("gb10"))
}

/// Checks whether observed Linux [`HostIdentityFacts`] and GPU facts identify a GB10 UMA platform.
///
/// Accepts `host` and `gpus`. Matches DMI `"gx10"`/`"gb10"`/`"dgx spark"`, PCI `0x10de:0x2e12`,
/// or GPU display name containing `"gb10"` on Linux hosts. Returns `true` when matched, else `false`.
/// Performs no I/O and cannot fail.
pub fn is_linux_gb10_facts(host: &HostIdentityFacts, gpus: &[GpuDeviceFact]) -> bool {
    if !host.os.eq_ignore_ascii_case("linux") {
        return false;
    }
    let dmi_matches = host.dmi_product_name.value().is_some_and(|name| {
        let lower = name.to_ascii_lowercase();
        lower.contains("gx10") || lower.contains("gb10") || lower.contains("dgx spark")
    });
    if dmi_matches {
        return true;
    }
    gpus.iter().any(|gpu| {
        (gpu.vendor_id == Some(UMA_VENDOR_NVIDIA) && gpu.device_id == Some(UMA_DEVICE_GB10))
            || gpu
                .name
                .value()
                .is_some_and(|n| n.to_ascii_lowercase().contains("gb10"))
    })
}

/// Checks whether [`HostIdentityFacts`] identifies a macOS Apple Silicon host.
///
/// Accepts `host`. Returns `true` on `macos` with `aarch64` architecture or an `"apple"` chip
/// brand string, otherwise `false`. Performs no I/O and cannot fail.
pub fn is_apple_silicon_host(host: &HostIdentityFacts) -> bool {
    host.os.eq_ignore_ascii_case("macos")
        && (host.arch.eq_ignore_ascii_case("aarch64")
            || host
                .apple_chip_brand
                .value()
                .is_some_and(|b| b.to_ascii_lowercase().contains("apple")))
}

/// Checks whether a GPU device is an Asahi Linux Apple Silicon unified GPU (`DRIVER=asahi`).
///
/// Accepts `gpu`. Returns `true` when the kernel driver equals `"asahi"` (case-insensitive),
/// excluding display-only `apple-drm` nodes. Performs no I/O and cannot fail.
pub fn is_asahi_linux_gpu(gpu: &GpuDeviceFact) -> bool {
    gpu.driver
        .value()
        .is_some_and(|d| d.eq_ignore_ascii_case("asahi"))
}

/// Detects whether a GPU display name indicates a mobile or laptop variant.
///
/// Accepts `name`. Returns `true` when the model string indicates a laptop/mobile/Max-Q SKU
/// so desktop-only hardware quantization assumptions are withheld. Performs no I/O and cannot fail.
pub fn is_mobile_gpu_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("laptop")
        || lower.contains("mobile")
        || lower.contains("max-q")
        || lower.contains("max q")
}

/// Parses a sysfs PCIe link speed string (such as `"16.0 GT/s PCIe"`) into GT/s.
///
/// Accepts `raw`. Extracts the leading finite positive floating-point value in GT/s.
/// Returns `Some(gt_s)` on success or `None` for `"Unknown"`, negative, or non-finite values.
/// Performs no I/O and cannot fail.
pub fn parse_pcie_speed_gt_s(raw: &str) -> Option<f64> {
    let token = raw.split_whitespace().next()?;
    let val = token.parse::<f64>().ok()?;
    if val.is_finite() && val > 0.0 {
        Some(val)
    } else {
        None
    }
}

/// Maps a PCIe per-lane transfer rate in GT/s to its standard PCIe generation (`1..=6`).
///
/// Accepts `gt_s`. Maps `2.5` -> Gen1, `5.0` -> Gen2, `8.0` -> Gen3, `16.0` -> Gen4,
/// `32.0` -> Gen5, and `64.0` -> Gen6 within a small tolerance. Returns `None` for unknown rates.
/// Performs no I/O and cannot fail.
pub fn pcie_gen_from_gt_s(gt_s: f64) -> Option<u8> {
    if !gt_s.is_finite() || gt_s <= 0.0 {
        return None;
    }
    const TABLE: &[(f64, u8)] = &[
        (2.5, 1),
        (5.0, 2),
        (8.0, 3),
        (16.0, 4),
        (32.0, 5),
        (64.0, 6),
    ];
    for &(nominal, generation) in TABLE {
        if (gt_s - nominal).abs() <= 0.25 {
            return Some(generation);
        }
    }
    None
}

/// Maps a PCIe generation (`1..=6`) to its nominal per-lane transfer rate in GT/s.
///
/// Accepts `generation`. Returns `Some(gt_s)` for Gen1–6, or `None` for unsupported generations.
/// Performs no I/O and cannot fail.
pub fn pcie_gt_s_from_gen(generation: u8) -> Option<f64> {
    match generation {
        1 => Some(2.5),
        2 => Some(5.0),
        3 => Some(8.0),
        4 => Some(16.0),
        5 => Some(32.0),
        6 => Some(64.0),
        _ => None,
    }
}

/// Computes a [`PcieLinkFact`] from observed PCIe generation, width, and GT/s link parameters.
///
/// Accepts optional current/max PCIe generation, lane width, and GT/s speed values.
/// Sets `narrowed` strictly when both `current_width` and `max_width` are positive and
/// `current_width < max_width` (idle generation drops alone never set `narrowed`).
/// Computes one-way decimal GB/s as `gt_s * lanes * efficiency / 8.0` using `8/10` for Gen1–2,
/// `128/130` for Gen3–5, and raw `1.0` with `estimated = true` for Gen6 pending FLIT framing.
/// Returns a [`PcieLinkFact`]. Performs no I/O and cannot fail.
pub fn compute_pcie_link(
    current_gen: Option<u8>,
    max_gen: Option<u8>,
    current_width: Option<u8>,
    max_width: Option<u8>,
    current_speed_gt_s: Option<f64>,
    max_speed_gt_s: Option<f64>,
) -> PcieLinkFact {
    let cur_speed = current_speed_gt_s
        .filter(|v| v.is_finite() && *v > 0.0)
        .or_else(|| current_gen.and_then(pcie_gt_s_from_gen));
    let mx_speed = max_speed_gt_s
        .filter(|v| v.is_finite() && *v > 0.0)
        .or_else(|| max_gen.and_then(pcie_gt_s_from_gen));

    let cur_gen = current_gen
        .filter(|g| (1..=6).contains(g))
        .or_else(|| cur_speed.and_then(pcie_gen_from_gt_s));
    let mx_gen = max_gen
        .filter(|g| (1..=6).contains(g))
        .or_else(|| mx_speed.and_then(pcie_gen_from_gt_s));

    let cur_width = current_width.filter(|&w| w > 0);
    let mx_width = max_width.filter(|&w| w > 0);

    let narrowed = matches!((cur_width, mx_width), (Some(cur), Some(max)) if cur < max);
    let is_complete = cur_speed.is_some() && cur_width.is_some();

    let (bandwidth_gb_s, estimated) = match (cur_speed, cur_width, cur_gen) {
        (Some(gt_s), Some(lanes), Some(1 | 2)) => {
            (Some(gt_s * f64::from(lanes) * (8.0 / 10.0) / 8.0), false)
        }
        (Some(gt_s), Some(lanes), Some(3..=5)) => {
            (Some(gt_s * f64::from(lanes) * (128.0 / 130.0) / 8.0), false)
        }
        (Some(gt_s), Some(lanes), Some(6)) => (Some(gt_s * f64::from(lanes) / 8.0), true),
        (Some(gt_s), Some(lanes), _) => (Some(gt_s * f64::from(lanes) / 8.0), true),
        _ => (None, false),
    };

    PcieLinkFact {
        current_gen: cur_gen,
        max_gen: mx_gen,
        current_width: cur_width,
        max_width: mx_width,
        current_speed_gt_s: cur_speed,
        max_speed_gt_s: mx_speed,
        narrowed,
        bandwidth_gb_s,
        estimated,
        is_complete,
    }
}

/// Replaces `dst` with `src` when `src` provides an available value or a more specific reason.
///
/// Accepts `dst: &mut Reading<T>` and `src: Reading<T>`. Mutates `dst` in place when `src`
/// supplies an available value for an unavailable slot, or when `dst` holds the generic
/// `Reason::NotPresent` placeholder and `src` carries a more specific unavailability reason
/// (such as `Reason::ToolMissing`, `Reason::PermissionDenied`, or `Reason::GpuSleeping`).
/// Performs no I/O and cannot fail.
fn prefer_available<T>(dst: &mut Reading<T>, src: Reading<T>) {
    if !dst.is_available()
        && (src.is_available()
            || (dst.reason() == Some(Reason::NotPresent)
                && src.reason().is_some_and(|r| r != Reason::NotPresent)))
    {
        *dst = src;
    }
}

/// Merges two [`GpuDeviceFact`] observations referring to the same physical hardware key.
///
/// Accepts `base: &mut GpuDeviceFact` and `other: GpuDeviceFact`. Preserves PCI identifiers,
/// prefers available telemetry readings without overwriting existing observations, and keeps
/// `sleeping = base.sleeping || other.sleeping`. Performs no I/O and cannot fail.
fn merge_gpu_record(base: &mut GpuDeviceFact, other: GpuDeviceFact) {
    if base.pci_slot.is_none() {
        base.pci_slot = other.pci_slot;
    }
    if base.vendor_id.is_none() {
        base.vendor_id = other.vendor_id;
    }
    if base.device_id.is_none() {
        base.device_id = other.device_id;
    }
    if base.vendor_name.is_empty() || base.vendor_name == "Unknown" {
        base.vendor_name = other.vendor_name;
    }
    if base.class == GpuClass::Unknown && other.class != GpuClass::Unknown {
        base.class = other.class;
    }
    base.sleeping = base.sleeping || other.sleeping;
    base.pci_sleeping = base.pci_sleeping || other.pci_sleeping;
    base.is_mobile = base.is_mobile || other.is_mobile;

    prefer_available(&mut base.name, other.name);
    prefer_available(&mut base.driver, other.driver);
    prefer_available(&mut base.runtime_status, other.runtime_status);
    prefer_available(&mut base.vram_total_bytes, other.vram_total_bytes);
    prefer_available(&mut base.vram_used_bytes, other.vram_used_bytes);
    prefer_available(&mut base.vram_free_bytes, other.vram_free_bytes);
    prefer_available(&mut base.gtt_total_bytes, other.gtt_total_bytes);
    prefer_available(
        &mut base.metal_recommended_max_bytes,
        other.metal_recommended_max_bytes,
    );
    prefer_available(&mut base.compute_capability, other.compute_capability);
    prefer_available(&mut base.utilization_pct, other.utilization_pct);
    prefer_available(&mut base.clock_mhz, other.clock_mhz);
    prefer_available(&mut base.mem_clock_mhz, other.mem_clock_mhz);
    prefer_available(&mut base.temp_c, other.temp_c);
    prefer_available(&mut base.fan_rpm, other.fan_rpm);
    prefer_available(&mut base.power_w, other.power_w);
    prefer_available(&mut base.pcie_link, other.pcie_link);

    if let Some(name) = base.name.value()
        && is_mobile_gpu_name(name)
    {
        base.is_mobile = true;
    }
}

/// Deduplicates GPU device facts strictly by canonical hardware identity key, never by display name.
///
/// Accepts `gpus: Vec<GpuDeviceFact>`. Merges records sharing a non-empty `dedup_key` (normalized
/// PCI `domain:bus:dev.fn`, macOS registry ID, or Windows adapter LUID), preserves distinct
/// identical-model GPUs on separate slots, and assigns deterministic `entity_id` values
/// (`"gpu:0"`, `"gpu:1"`, ...). Returns deduplicated `Vec<GpuDeviceFact>`. Performs no I/O and cannot fail.
pub fn deduplicate_gpus(gpus: Vec<GpuDeviceFact>) -> Vec<GpuDeviceFact> {
    let mut index_by_key: BTreeMap<String, usize> = BTreeMap::new();
    let mut out: Vec<GpuDeviceFact> = Vec::new();

    for mut gpu in gpus {
        let key = if !gpu.dedup_key.trim().is_empty() {
            gpu.dedup_key.trim().to_ascii_lowercase()
        } else if let Some(slot) = gpu.pci_slot.as_deref() {
            normalize_pci_slot(slot)
        } else {
            String::new()
        };
        gpu.dedup_key = key.clone();

        if !key.is_empty()
            && let Some(&existing_idx) = index_by_key.get(&key)
        {
            merge_gpu_record(&mut out[existing_idx], gpu);
            continue;
        }

        let idx = out.len();
        if !key.is_empty() {
            index_by_key.insert(key, idx);
        }
        out.push(gpu);
    }

    for (idx, gpu) in out.iter_mut().enumerate() {
        gpu.entity_id = format!("gpu:{idx}");
    }

    out
}

/// Classifies physical and modeled memory pools from host identity, memory, and deduplicated GPUs.
///
/// Accepts `host`, mutable `memory`, mutable `gpus`, and `at_unix_ms`.
/// Enforces single-pool accounting for Apple Silicon, Linux GB10 (`10de:2e12`/DMI), and Asahi
/// Linux (never summing host RAM + device VRAM); models BIOS carveout recovery once for a lone
/// confirmed AMD integrated APU without altering observed RAM fields; and emits separate
/// `host_ram` + per-device `gpu:N` pools for discrete GPUs while preserving visible integrated
/// GPUs. Returns ordered `Vec<MemoryPoolFact>`. Performs no I/O and cannot fail.
pub fn classify_pools(
    host: &HostIdentityFacts,
    memory: &mut MemoryFacts,
    gpus: &mut [GpuDeviceFact],
    at_unix_ms: u64,
) -> Vec<MemoryPoolFact> {
    let na_prov = Provenance::observed("classify:pools", at_unix_ms);

    let is_gb10 = is_linux_gb10_facts(host, gpus);
    let is_apple = is_apple_silicon_host(host);
    let is_asahi = gpus.iter().any(is_asahi_linux_gpu);
    let all_unified = !gpus.is_empty() && gpus.iter().all(|gpu| gpu.class == GpuClass::Unified);

    if is_gb10 || is_apple || is_asahi || all_unified {
        let unified_id = PoolId("unified".to_string());
        let mut metal_max = Reading::unavailable(Reason::NotPresent, na_prov.clone());

        for gpu in gpus.iter_mut() {
            gpu.class = GpuClass::Unified;
            gpu.pool_id = unified_id.clone();
            if !metal_max.is_available() && gpu.metal_recommended_max_bytes.is_available() {
                metal_max = gpu.metal_recommended_max_bytes.clone();
            }
        }

        let pool = MemoryPoolFact {
            pool_id: unified_id,
            kind: PoolKindFact::Unified,
            installed_bytes: memory.installed_bytes.clone(),
            os_visible_total_bytes: memory.os_visible_total_bytes.clone(),
            effective_limit_bytes: memory.effective_total_bytes.clone(),
            available_bytes: memory.available_bytes.clone(),
            used_bytes: memory.used_bytes.clone(),
            metal_recommended_max_bytes: metal_max,
            gtt_total_bytes: Reading::unavailable(Reason::NotPresent, na_prov.clone()),
            carveout_bytes: Reading::unavailable(Reason::NotPresent, na_prov.clone()),
            modeled_working_set_bytes: Reading::unavailable(Reason::NotPresent, na_prov),
        };
        return vec![pool];
    }

    // Check for exactly ONE confirmed AMD integrated APU with excluded BIOS carveout + shared GTT
    // (works for both APU-only hosts and mixed APU + discrete GPU hosts without ever folding
    // discrete GPU VRAM into recovered host RAM).
    let amd_apu_indices: Vec<usize> = gpus
        .iter()
        .enumerate()
        .filter_map(|(idx, gpu)| {
            if gpu.vendor_id == Some(PCI_VENDOR_AMD)
                && gpu.class == GpuClass::IntegratedApu
                && gpu.vram_total_bytes.value().copied().is_some_and(|v| v > 0)
                && gpu.gtt_total_bytes.value().copied().is_some_and(|g| g > 0)
            {
                Some(idx)
            } else {
                None
            }
        })
        .collect();

    let confirmed_apu_idx = (amd_apu_indices.len() == 1).then(|| amd_apu_indices[0]);
    let mut apu_modeled_working_set: Option<Reading<u64>> = None;

    if let Some(apu_idx) = confirmed_apu_idx
        && let Some(&carveout) = gpus[apu_idx].vram_total_bytes.value()
        && let Some(&gtt) = gpus[apu_idx].gtt_total_bytes.value()
    {
        let os_visible = memory.os_visible_total_bytes.value().copied();
        let installed = memory.installed_bytes.value().copied();
        let effective_cap = memory.effective_total_bytes.value().copied().or(os_visible);

        // Prefer verified SMBIOS installed RAM when >= OS visible, else os_visible + carveout once.
        let recovered_ram = match (installed, os_visible) {
            (Some(inst), Some(vis)) if inst >= vis => Some(inst),
            (Some(inst), None) if inst > 0 => Some(inst),
            (_, Some(vis)) => Some(vis.saturating_add(carveout)),
            _ => None,
        };

        memory.amd_apu_carveout_bytes = Reading::available(
            carveout,
            gpus[apu_idx].vram_total_bytes.provenance().clone(),
        );
        if let Some(rec) = recovered_ram {
            memory.amd_apu_recovered_ram_bytes = Reading::available(
                rec,
                Provenance::derived("classify:amd_apu_carveout", at_unix_ms),
            );
        }

        apu_modeled_working_set = Some(match (recovered_ram, effective_cap) {
            (Some(rec), Some(eff)) => {
                let cap_bound = if memory.cgroup_limit_bytes.is_available() {
                    eff
                } else {
                    rec
                };
                let modeled = rec.min(carveout.saturating_add(gtt)).min(cap_bound);
                Reading::available(
                    modeled,
                    Provenance::modeled("classify:amd_apu_pool", at_unix_ms)
                        .with_scope("apu_carveout"),
                )
            }
            (Some(rec), None) => Reading::available(
                rec.min(carveout.saturating_add(gtt)),
                Provenance::modeled("classify:amd_apu_pool", at_unix_ms).with_scope("apu_carveout"),
            ),
            _ => Reading::unavailable(Reason::InvalidData, na_prov.clone()),
        });
    }

    // Default discrete / mixed / APU+discrete / CPU-only topology.
    let host_pool_id = PoolId("host_ram".to_string());
    let mut pools = vec![MemoryPoolFact {
        pool_id: host_pool_id.clone(),
        kind: PoolKindFact::HostRam,
        installed_bytes: memory.installed_bytes.clone(),
        os_visible_total_bytes: memory.os_visible_total_bytes.clone(),
        effective_limit_bytes: memory.effective_total_bytes.clone(),
        available_bytes: memory.available_bytes.clone(),
        used_bytes: memory.used_bytes.clone(),
        metal_recommended_max_bytes: Reading::unavailable(Reason::NotPresent, na_prov.clone()),
        gtt_total_bytes: Reading::unavailable(Reason::NotPresent, na_prov.clone()),
        carveout_bytes: if confirmed_apu_idx.is_some() {
            memory.amd_apu_carveout_bytes.clone()
        } else {
            Reading::unavailable(Reason::NotPresent, na_prov.clone())
        },
        modeled_working_set_bytes: Reading::unavailable(Reason::NotPresent, na_prov.clone()),
    }];

    for (idx, gpu) in gpus.iter_mut().enumerate() {
        if confirmed_apu_idx == Some(idx) {
            let apu_pool_id = PoolId(format!("gpu:{idx}"));
            gpu.pool_id = apu_pool_id.clone();
            pools.push(MemoryPoolFact {
                pool_id: apu_pool_id,
                kind: PoolKindFact::ApuCarveout,
                installed_bytes: Reading::unavailable(Reason::NotPresent, na_prov.clone()),
                os_visible_total_bytes: Reading::unavailable(Reason::NotPresent, na_prov.clone()),
                effective_limit_bytes: memory.effective_total_bytes.clone(),
                available_bytes: gpu.vram_free_bytes.clone(),
                used_bytes: gpu.vram_used_bytes.clone(),
                metal_recommended_max_bytes: Reading::unavailable(
                    Reason::NotPresent,
                    na_prov.clone(),
                ),
                gtt_total_bytes: gpu.gtt_total_bytes.clone(),
                carveout_bytes: gpu.vram_total_bytes.clone(),
                modeled_working_set_bytes: apu_modeled_working_set
                    .clone()
                    .unwrap_or_else(|| Reading::unavailable(Reason::InvalidData, na_prov.clone())),
            });
        } else if gpu.class == GpuClass::Discrete {
            let gpu_pool_id = PoolId(format!("gpu:{idx}"));
            gpu.pool_id = gpu_pool_id.clone();
            pools.push(MemoryPoolFact {
                pool_id: gpu_pool_id,
                kind: PoolKindFact::DiscreteVram,
                installed_bytes: gpu.vram_total_bytes.clone(),
                os_visible_total_bytes: gpu.vram_total_bytes.clone(),
                effective_limit_bytes: gpu.vram_total_bytes.clone(),
                available_bytes: gpu.vram_free_bytes.clone(),
                used_bytes: gpu.vram_used_bytes.clone(),
                metal_recommended_max_bytes: Reading::unavailable(
                    Reason::NotPresent,
                    na_prov.clone(),
                ),
                gtt_total_bytes: gpu.gtt_total_bytes.clone(),
                carveout_bytes: Reading::unavailable(Reason::NotPresent, na_prov.clone()),
                modeled_working_set_bytes: Reading::unavailable(
                    Reason::NotPresent,
                    na_prov.clone(),
                ),
            });
        } else {
            // Preserve visible integrated GPUs referencing host RAM without creating a fake VRAM pool.
            gpu.pool_id = host_pool_id.clone();
        }
    }

    pools
}

/// Checks whether an IPv4 address lies inside the CGNAT range (`100.64.0.0/10`) used by Tailscale.
///
/// Accepts `ip_str`. Returns `true` when `ip_str` parses as an IPv4 address in `100.64.0.0/10`,
/// otherwise `false`. Never establishes trust on its own. Performs no I/O and cannot fail.
pub fn is_tailscale_ipv4(ip_str: &str) -> bool {
    let bare = ip_str.split('/').next().unwrap_or(ip_str).trim();
    let Ok(addr) = bare.parse::<Ipv4Addr>() else {
        return false;
    };
    let octets = addr.octets();
    octets[0] == 100 && (64..=127).contains(&octets[1])
}

/// Checks whether an IPv6 address lies inside the Tailscale ULA prefix (`fd7a:115c:a1e0::/48`).
///
/// Accepts `ip_str`. Returns `true` when `ip_str` parses as an IPv6 address whose first 48 bits
/// equal `fd7a:115c:a1e0`, otherwise `false`. Never establishes trust on its own. Performs no I/O and cannot fail.
pub fn is_tailscale_ipv6(ip_str: &str) -> bool {
    let bare = ip_str
        .split('%')
        .next()
        .unwrap_or(ip_str)
        .split('/')
        .next()
        .unwrap_or(ip_str)
        .trim();
    let Ok(addr) = bare.parse::<Ipv6Addr>() else {
        return false;
    };
    let segs = addr.segments();
    segs[0] == 0xfd7a && segs[1] == 0x115c && segs[2] == 0xa1e0
}

/// Classifies a network interface from its OS name, driver/kind hints, and corroborated addresses.
///
/// Accepts `name`, `is_wireless`, `is_bridge`, `is_loopback`, `kind_hint`, `ipv4`, and `ipv6`.
/// Corroborates Tailscale only when interface naming/tunnel identity aligns with `100.64.0.0/10`
/// or `fd7a:115c:a1e0::/48` (an IP range alone on Ethernet never classifies as Tailscale or
/// trusted). Classifies WireGuard offline from interface name/kind. Returns [`NetKind`].
/// Performs no I/O and cannot fail.
pub fn classify_net_interface(
    name: &str,
    is_wireless: bool,
    is_bridge: bool,
    is_loopback: bool,
    kind_hint: Option<&str>,
    ipv4: &[String],
    ipv6: &[String],
) -> NetKind {
    let lower = name.trim().to_ascii_lowercase();
    let hint = kind_hint.map(|s| s.trim().to_ascii_lowercase());

    if is_loopback || lower == "lo" || lower == "lo0" || hint.as_deref() == Some("loopback") {
        return NetKind::Loopback;
    }
    if is_bridge
        || matches!(hint.as_deref(), Some("bridge" | "virbr" | "br"))
        || lower.starts_with("br-")
        || lower.starts_with("virbr")
        || lower == "docker0"
    {
        return NetKind::Bridge;
    }

    let has_ts_ip =
        ipv4.iter().any(|ip| is_tailscale_ipv4(ip)) || ipv6.iter().any(|ip| is_tailscale_ipv6(ip));
    let is_tunnel_name =
        lower.starts_with("tailscale") || lower.starts_with("utun") || lower.starts_with("tun");

    if lower.starts_with("tailscale")
        || hint.as_deref() == Some("tailscale")
        || (is_tunnel_name && has_ts_ip)
    {
        return NetKind::Tailscale;
    }

    let is_wg_name = lower == "wg"
        || (lower.starts_with("wg")
            && lower
                .as_bytes()
                .get(2)
                .is_some_and(|b| b.is_ascii_digit() || *b == b'-' || *b == b'_'));
    if hint.as_deref() == Some("wireguard") || is_wg_name {
        return NetKind::Wireguard;
    }

    if matches!(hint.as_deref(), Some("tun" | "tap" | "ppp" | "vpn"))
        || lower.starts_with("tun")
        || lower.starts_with("utun")
        || lower.starts_with("tap")
        || lower.starts_with("ppp")
        || lower.starts_with("zt")
        || lower.starts_with("nordlynx")
        || lower.starts_with("mullvad")
    {
        return NetKind::Vpn;
    }

    if hint.as_deref() == Some("infiniband")
        || (lower.starts_with("ib")
            && lower
                .as_bytes()
                .get(2)
                .is_some_and(|b| b.is_ascii_digit() || *b == b'p' || *b == b's'))
    {
        return NetKind::Rdma;
    }

    if is_wireless || hint.as_deref() == Some("wifi") || lower.starts_with("wl") {
        return NetKind::Wifi;
    }

    if hint.as_deref() == Some("ethernet")
        || lower.starts_with("eth")
        || lower.starts_with("en")
        || lower.starts_with("em")
        || lower.starts_with("p")
    {
        return NetKind::Ethernet;
    }

    NetKind::Other
}

/// Validates a negotiated network link speed in Mbps, rejecting sentinel, negative, or down links.
///
/// Accepts `raw_mbps`, optional `operstate`, and optional `carrier`.
/// Returns `None` when `raw_mbps <= 0`, equals `i32::MAX` or `u32::MAX` sentinels, or the link is
/// down (`operstate == "down"` or `carrier == Some(false)`). Returns `Some(mbps)` otherwise.
/// Performs no I/O and cannot fail.
pub fn validate_link_speed_mbps(
    raw_mbps: i64,
    operstate: Option<&str>,
    carrier: Option<bool>,
) -> Option<f64> {
    if raw_mbps <= 0 || raw_mbps >= i64::from(i32::MAX) {
        return None;
    }
    if carrier == Some(false) {
        return None;
    }
    if operstate.is_some_and(|s| s.eq_ignore_ascii_case("down")) {
        return None;
    }
    let mbps = raw_mbps as f64;
    if mbps.is_finite() && mbps > 0.0 {
        Some(mbps)
    } else {
        None
    }
}
