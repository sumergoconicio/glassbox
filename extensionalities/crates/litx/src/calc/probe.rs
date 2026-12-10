//! Module: glassbox-cli read-only local hardware probe.
//! File: calc/probe.rs.
//! Responsibility: Detect local RAM, unified or discrete GPU memory, bandwidth, and free disk space without probing inference binaries on PATH.

use glassbox_calc::{ComputeCeilings, GpuRank, HardwareProfile, MemoryTopology, ProbeConfidence};
use std::collections::BTreeSet;
use std::path::Path;

/// One mebibyte in bytes (`1,048,576`).
const MIB: u64 = 1024 * 1024;
/// One gibibyte in bytes (`1,073,741,824`).
const GIB: u64 = 1024 * 1024 * 1024;
/// Minimum VRAM size required to treat an AMD DRM device as a discrete inference GPU (512 MiB).
const MIN_DISCRETE_VRAM_BYTES: u64 = 512 * MIB;

#[cfg(target_os = "linux")]
/// NVIDIA PCI vendor identifier (`0x10de`).
const PCI_VENDOR_NVIDIA: u16 = 0x10de;
/// NVIDIA PCI vendor identifier used by the pure UMA classifier (`0x10de`).
const UMA_VENDOR_NVIDIA: u16 = 0x10de;
/// NVIDIA Grace-Blackwell DGX Spark GB10 PCI device identifier (`0x2e12`).
const UMA_DEVICE_GB10: u16 = 0x2e12;
#[cfg(target_os = "linux")]
/// AMD PCI vendor identifier (`0x1002`).
const PCI_VENDOR_AMD: u16 = 0x1002;
#[cfg(target_os = "linux")]
/// Maximum PCI or DRM device entries inspected during a Linux sysfs scan.
const MAX_SYSFS_DEVICES: usize = 256;
#[cfg(any(target_os = "linux", target_os = "windows"))]
/// Maximum wall-clock time permitted for an optional read-only `nvidia-smi` query.
const NVIDIA_SMI_TIMEOUT_MS: u64 = 1500;
#[cfg(any(target_os = "linux", target_os = "windows"))]
/// Polling interval while waiting for a bounded `nvidia-smi` subprocess.
const NVIDIA_SMI_POLL_MS: u64 = 25;
#[cfg(any(target_os = "linux", target_os = "windows"))]
/// Maximum bytes read from `nvidia-smi` stdout to bound memory use.
const NVIDIA_SMI_MAX_STDOUT_BYTES: usize = 64 * 1024;
#[cfg(target_os = "linux")]
/// Maximum bytes read from `/proc/self/cgroup` to bound memory use.
const PROC_SELF_CGROUP_MAX_BYTES: usize = 16 * 1024;
#[cfg(target_os = "linux")]
/// Maximum bytes read from `/proc/self/mountinfo` to bound memory use.
const PROC_SELF_MOUNTINFO_MAX_BYTES: usize = 64 * 1024;
#[cfg(any(target_os = "linux", test))]
/// Maximum directory depth permitted when traversing a Linux cgroup relative path.
const MAX_CGROUP_PATH_DEPTH: usize = 64;
#[cfg(any(target_os = "linux", test))]
/// Maximum cgroup mount entries collected from `/proc/self/mountinfo`.
const MAX_CGROUP_MOUNTS: usize = 256;

/// Actionable hint appended whenever GPU model or bandwidth cannot be identified automatically.
const UNKNOWN_HW_HINT: &str = "GPU model or memory bandwidth could not be identified automatically. Use --host <PROFILE>, --vram / --ram, or --unified to specify target hardware.";

/// Raw read-only host telemetry snapshot consumed by [`classify_hardware_from_snapshot`].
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

/// Known Apple Silicon memory bandwidth and compute specifications.
struct AppleChipSpec {
    pattern: &'static str,
    display_label: &'static str,
    peak_bw_gb_s: f64,
    sustained_bw_gb_s: f64,
    fp16_tflops: f64,
}

/// Ordered most-specific-first lookup table for Apple Silicon M1–M4 chips.
const APPLE_CHIP_SPECS: &[AppleChipSpec] = &[
    AppleChipSpec {
        pattern: "m4 ultra",
        display_label: "Apple M4 Ultra",
        peak_bw_gb_s: 819.0,
        sustained_bw_gb_s: 680.0,
        fp16_tflops: 72.0,
    },
    AppleChipSpec {
        pattern: "m4 max",
        display_label: "Apple M4 Max",
        peak_bw_gb_s: 546.0,
        sustained_bw_gb_s: 455.0,
        fp16_tflops: 36.0,
    },
    AppleChipSpec {
        pattern: "m4 pro",
        display_label: "Apple M4 Pro",
        peak_bw_gb_s: 273.0,
        sustained_bw_gb_s: 232.0,
        fp16_tflops: 18.0,
    },
    AppleChipSpec {
        pattern: "m4",
        display_label: "Apple M4",
        peak_bw_gb_s: 120.0,
        sustained_bw_gb_s: 100.0,
        fp16_tflops: 8.5,
    },
    AppleChipSpec {
        pattern: "m3 ultra",
        display_label: "Apple M3 Ultra",
        peak_bw_gb_s: 800.0,
        sustained_bw_gb_s: 660.0,
        fp16_tflops: 56.0,
    },
    AppleChipSpec {
        pattern: "m3 max",
        display_label: "Apple M3 Max",
        peak_bw_gb_s: 400.0,
        sustained_bw_gb_s: 330.0,
        fp16_tflops: 28.0,
    },
    AppleChipSpec {
        pattern: "m3 pro",
        display_label: "Apple M3 Pro",
        peak_bw_gb_s: 150.0,
        sustained_bw_gb_s: 125.0,
        fp16_tflops: 11.0,
    },
    AppleChipSpec {
        pattern: "m3",
        display_label: "Apple M3",
        peak_bw_gb_s: 100.0,
        sustained_bw_gb_s: 82.0,
        fp16_tflops: 7.0,
    },
    AppleChipSpec {
        pattern: "m2 ultra",
        display_label: "Apple M2 Ultra",
        peak_bw_gb_s: 800.0,
        sustained_bw_gb_s: 660.0,
        fp16_tflops: 54.4,
    },
    AppleChipSpec {
        pattern: "m2 max",
        display_label: "Apple M2 Max",
        peak_bw_gb_s: 400.0,
        sustained_bw_gb_s: 330.0,
        fp16_tflops: 27.2,
    },
    AppleChipSpec {
        pattern: "m2 pro",
        display_label: "Apple M2 Pro",
        peak_bw_gb_s: 200.0,
        sustained_bw_gb_s: 165.0,
        fp16_tflops: 13.6,
    },
    AppleChipSpec {
        pattern: "m2",
        display_label: "Apple M2",
        peak_bw_gb_s: 100.0,
        sustained_bw_gb_s: 82.0,
        fp16_tflops: 7.1,
    },
    AppleChipSpec {
        pattern: "m1 ultra",
        display_label: "Apple M1 Ultra",
        peak_bw_gb_s: 800.0,
        sustained_bw_gb_s: 660.0,
        fp16_tflops: 41.6,
    },
    AppleChipSpec {
        pattern: "m1 max",
        display_label: "Apple M1 Max",
        peak_bw_gb_s: 400.0,
        sustained_bw_gb_s: 330.0,
        fp16_tflops: 20.8,
    },
    AppleChipSpec {
        pattern: "m1 pro",
        display_label: "Apple M1 Pro",
        peak_bw_gb_s: 200.0,
        sustained_bw_gb_s: 165.0,
        fp16_tflops: 10.4,
    },
    AppleChipSpec {
        pattern: "m1",
        display_label: "Apple M1",
        peak_bw_gb_s: 68.25,
        sustained_bw_gb_s: 56.0,
        fp16_tflops: 5.2,
    },
];

/// Known discrete GPU bandwidth and precision capability table entries.
struct DiscreteGpuSpec {
    pattern: &'static str,
    peak_bw_gb_s: f64,
    sustained_bw_gb_s: f64,
    fp16_tflops: Option<f64>,
    fp8_tflops: Option<f64>,
    fp4_tflops: Option<f64>,
    int8_tflops: Option<f64>,
    hw_quants: &'static [&'static str],
}

/// Ordered most-specific-first lookup table for common discrete inference GPUs.
const DISCRETE_GPU_SPECS: &[DiscreteGpuSpec] = &[
    DiscreteGpuSpec {
        pattern: "rtx 5090",
        peak_bw_gb_s: 1792.0,
        sustained_bw_gb_s: 1480.0,
        fp16_tflops: Some(209.5),
        fp8_tflops: Some(419.0),
        fp4_tflops: Some(838.0),
        int8_tflops: Some(419.0),
        hw_quants: &["FP8", "NVFP4"],
    },
    DiscreteGpuSpec {
        pattern: "rtx 5080",
        peak_bw_gb_s: 960.0,
        sustained_bw_gb_s: 800.0,
        fp16_tflops: Some(112.0),
        fp8_tflops: Some(224.0),
        fp4_tflops: Some(448.0),
        int8_tflops: Some(224.0),
        hw_quants: &["FP8", "NVFP4"],
    },
    DiscreteGpuSpec {
        pattern: "rtx 4090",
        peak_bw_gb_s: 1008.0,
        sustained_bw_gb_s: 840.0,
        fp16_tflops: Some(165.0),
        fp8_tflops: Some(330.0),
        fp4_tflops: None,
        int8_tflops: Some(330.0),
        hw_quants: &["FP8"],
    },
    DiscreteGpuSpec {
        pattern: "rtx 4080",
        peak_bw_gb_s: 717.0,
        sustained_bw_gb_s: 595.0,
        fp16_tflops: Some(97.5),
        fp8_tflops: Some(195.0),
        fp4_tflops: None,
        int8_tflops: Some(195.0),
        hw_quants: &["FP8"],
    },
    DiscreteGpuSpec {
        pattern: "rtx 4070",
        peak_bw_gb_s: 504.0,
        sustained_bw_gb_s: 420.0,
        fp16_tflops: Some(58.0),
        fp8_tflops: Some(116.0),
        fp4_tflops: None,
        int8_tflops: Some(116.0),
        hw_quants: &["FP8"],
    },
    DiscreteGpuSpec {
        pattern: "rtx 4060",
        peak_bw_gb_s: 272.0,
        sustained_bw_gb_s: 225.0,
        fp16_tflops: Some(60.5),
        fp8_tflops: Some(121.0),
        fp4_tflops: None,
        int8_tflops: Some(121.0),
        hw_quants: &["FP8"],
    },
    DiscreteGpuSpec {
        pattern: "rtx 3090",
        peak_bw_gb_s: 936.0,
        sustained_bw_gb_s: 780.0,
        fp16_tflops: Some(142.0),
        fp8_tflops: None,
        fp4_tflops: None,
        int8_tflops: Some(284.0),
        hw_quants: &[],
    },
    DiscreteGpuSpec {
        pattern: "rtx 3080",
        peak_bw_gb_s: 760.0,
        sustained_bw_gb_s: 630.0,
        fp16_tflops: Some(119.0),
        fp8_tflops: None,
        fp4_tflops: None,
        int8_tflops: Some(238.0),
        hw_quants: &[],
    },
    DiscreteGpuSpec {
        pattern: "rtx 3060",
        peak_bw_gb_s: 360.0,
        sustained_bw_gb_s: 300.0,
        fp16_tflops: Some(51.0),
        fp8_tflops: None,
        fp4_tflops: None,
        int8_tflops: Some(102.0),
        hw_quants: &[],
    },
    DiscreteGpuSpec {
        pattern: "gtx 1650",
        peak_bw_gb_s: 144.0,
        sustained_bw_gb_s: 115.0,
        fp16_tflops: Some(4.4),
        fp8_tflops: None,
        fp4_tflops: None,
        int8_tflops: Some(8.8),
        hw_quants: &[],
    },
    DiscreteGpuSpec {
        pattern: "rx 7900 xtx",
        peak_bw_gb_s: 960.0,
        sustained_bw_gb_s: 780.0,
        fp16_tflops: Some(123.0),
        fp8_tflops: None,
        fp4_tflops: None,
        int8_tflops: Some(123.0),
        hw_quants: &[],
    },
    DiscreteGpuSpec {
        pattern: "rx 7900 xt",
        peak_bw_gb_s: 800.0,
        sustained_bw_gb_s: 650.0,
        fp16_tflops: Some(103.0),
        fp8_tflops: None,
        fp4_tflops: None,
        int8_tflops: Some(103.0),
        hw_quants: &[],
    },
];

/// Probes local machine hardware in read-only mode without searching `PATH` for inference binaries.
///
/// Accepts an optional `disk_probe_path` whose filesystem free space is checked (defaulting to the
/// current working directory). Returns a classified [`HardwareProfile`] representing detected RAM,
/// unified or discrete GPU capacity, bandwidth (when known), and free disk bytes. Never panics or
/// fails on missing probes; degrades cleanly to [`ProbeConfidence::Partial`] with override guidance.
pub fn probe_local_hardware(disk_probe_path: Option<&Path>) -> HardwareProfile {
    let snapshot = collect_local_snapshot(disk_probe_path);
    classify_hardware_from_snapshot(&snapshot)
}

/// Classifies a captured [`ProbeSnapshot`] into a normalized [`HardwareProfile`].
///
/// Accepts a read-only `snapshot: &ProbeSnapshot`. Applies the Linux UMA allowlist guard (so
/// Grace-Blackwell GB10/GX10 unified memory is never double-counted with `nvidia-smi`), macOS
/// Apple Silicon Metal working-set classification, PCI-slot-deduplicated discrete NVIDIA/AMD rank
/// construction, and clean partial fallbacks. Returns a deterministic [`HardwareProfile`].
/// Performs no I/O and cannot fail.
pub fn classify_hardware_from_snapshot(snapshot: &ProbeSnapshot) -> HardwareProfile {
    let effective_ram_bytes = resolve_effective_ram_bytes(snapshot);

    if snapshot.os.eq_ignore_ascii_case("linux") && is_linux_gb10_uma(snapshot) {
        return classify_linux_gb10_uma(snapshot, effective_ram_bytes);
    }

    if snapshot.os.eq_ignore_ascii_case("macos")
        && (snapshot.arch.eq_ignore_ascii_case("aarch64")
            || snapshot
                .apple_chip_brand
                .as_deref()
                .is_some_and(|b| b.to_ascii_lowercase().contains("apple")))
    {
        return classify_macos_apple_silicon(snapshot, effective_ram_bytes);
    }

    let discrete_ranks = build_discrete_gpu_ranks(snapshot);
    if !discrete_ranks.is_empty() {
        return classify_discrete_host(snapshot, effective_ram_bytes, discrete_ranks);
    }

    classify_partial_fallback(snapshot, effective_ram_bytes)
}

/// Computes integer percentage of `total` using checked `u128` arithmetic without overflow.
///
/// Accepts `total` bytes and integer `percent` (`0..=100`). Returns `floor(total * percent / 100)`
/// as `u64`. Performs no I/O and cannot fail.
fn scale_percent_u64(total: u64, percent: u64) -> u64 {
    let scaled = (u128::from(total) * u128::from(percent.min(100))) / 100;
    u64::try_from(scaled).unwrap_or(u64::MAX)
}

/// Resolves effective host RAM bytes by bounding physical RAM against any finite cgroup limit.
///
/// Accepts `snapshot`. Returns `min(total_ram_bytes, cgroup_limit)` when a positive cgroup cap is
/// active, or `total_ram_bytes` otherwise. Performs no I/O and cannot fail.
fn resolve_effective_ram_bytes(snapshot: &ProbeSnapshot) -> u64 {
    match snapshot.cgroup_mem_limit_bytes {
        Some(limit) if limit > 0 => {
            if snapshot.total_ram_bytes > 0 {
                snapshot.total_ram_bytes.min(limit)
            } else {
                limit
            }
        }
        _ => snapshot.total_ram_bytes,
    }
}

/// Checks whether a Linux [`ProbeSnapshot`] matches the NVIDIA Grace-Blackwell GB10/GX10 UMA allowlist.
///
/// Accepts `snapshot`. Matches when DMI product contains `"gx10"`, `"gb10"`, or `"dgx spark"`,
/// PCI enumeration reports `0x10de:0x2e12`, or `nvidia-smi` reports a `"gb10"` device name.
/// Returns `true` on allowlist match, otherwise `false`. Performs no I/O and cannot fail.
fn is_linux_gb10_uma(snapshot: &ProbeSnapshot) -> bool {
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

/// Builds a single-pool [`HardwareProfile`] for a Linux NVIDIA Grace-Blackwell GB10 UMA host.
///
/// Accepts `snapshot` and `effective_ram_bytes`. Models unified memory at 94% capped at
/// `total - 4 GiB` (approximately 120–121 GiB on a 128 GiB GB10), sets `273 GB/s` peak and
/// `230 GB/s` sustained bandwidth, enables `"FP8"` and `"NVFP4"`, and never double-counts
/// `nvidia-smi` memory as a separate discrete pool. Performs no I/O and cannot fail.
fn classify_linux_gb10_uma(snapshot: &ProbeSnapshot, effective_ram_bytes: u64) -> HardwareProfile {
    let working_set = if effective_ram_bytes > 8 * GIB {
        scale_percent_u64(effective_ram_bytes, 94).min(effective_ram_bytes.saturating_sub(4 * GIB))
    } else {
        scale_percent_u64(effective_ram_bytes, 75)
    };
    let gib_total = effective_ram_bytes as f64 / (GIB as f64);
    let display_name = if effective_ram_bytes > 0 {
        format!("NVIDIA DGX Spark GB10 ({gib_total:.0} GiB Unified)")
    } else {
        "NVIDIA DGX Spark GB10 (Unified)".to_string()
    };
    let mut notes = vec![
        "Matched Linux UMA allowlist (NVIDIA Grace-Blackwell GB10); modeled as a single unified memory pool."
            .to_string(),
    ];
    if snapshot.cgroup_mem_limit_bytes.is_some()
        && snapshot.total_ram_bytes > effective_ram_bytes
        && effective_ram_bytes > 0
    {
        notes.push(
            "Unified memory capacity was bounded by the active Linux cgroup memory limit."
                .to_string(),
        );
    }

    HardwareProfile {
        profile_id: "local-probed".to_string(),
        display_name,
        memory_topology: MemoryTopology::Unified {
            total_bytes: effective_ram_bytes,
            gpu_working_set_bytes: working_set,
            sustained_bw_gb_s: Some(230.0),
            peak_bw_gb_s: Some(273.0),
        },
        interconnect_bw_gb_s: None,
        interconnect_latency_us: None,
        nvme_read_gb_s: None,
        compute_ceilings: ComputeCeilings {
            fp16_bf16_tflops: Some(125.0),
            fp8_tflops: Some(250.0),
            fp4_tflops: Some(500.0),
            int8_dp4a_tflops: Some(250.0),
        },
        supported_hw_quants: vec!["FP8".to_string(), "NVFP4".to_string()],
        free_disk_bytes: snapshot.free_disk_bytes,
        probe_confidence: if effective_ram_bytes > 0 {
            ProbeConfidence::Exact
        } else {
            ProbeConfidence::Partial
        },
        notes,
    }
}

/// Builds a unified-memory [`HardwareProfile`] for a macOS Apple Silicon host.
///
/// Accepts `snapshot` and `effective_ram_bytes`. Matches `apple_chip_brand` against
/// [`APPLE_CHIP_SPECS`], applies a conservative Metal working-set cap (75% for `<= 32 GiB`, 78%
/// above `32 GiB`), and marks [`ProbeConfidence::Partial`] with override guidance if the chip's
/// memory bandwidth is not in the built-in table. Performs no I/O and cannot fail.
fn classify_macos_apple_silicon(
    snapshot: &ProbeSnapshot,
    effective_ram_bytes: u64,
) -> HardwareProfile {
    let working_pct = if effective_ram_bytes > 32 * GIB {
        78
    } else {
        75
    };
    let working_set = scale_percent_u64(effective_ram_bytes, working_pct);
    let matched_spec = snapshot
        .apple_chip_brand
        .as_deref()
        .and_then(lookup_apple_chip_spec);
    let gib_total = effective_ram_bytes as f64 / (GIB as f64);

    let (display_name, peak_bw, sustained_bw, compute_ceilings, probe_confidence, mut notes) =
        if let Some(spec) = matched_spec {
            let label = if effective_ram_bytes > 0 {
                format!("{} ({gib_total:.0} GiB Unified)", spec.display_label)
            } else {
                format!("{} (Unified)", spec.display_label)
            };
            (
                label,
                Some(spec.peak_bw_gb_s),
                Some(spec.sustained_bw_gb_s),
                ComputeCeilings {
                    fp16_bf16_tflops: Some(spec.fp16_tflops),
                    fp8_tflops: None,
                    fp4_tflops: None,
                    int8_dp4a_tflops: None,
                },
                if effective_ram_bytes > 0 {
                    ProbeConfidence::Exact
                } else {
                    ProbeConfidence::Partial
                },
                vec![format!(
                    "macOS Metal recommended GPU working set modeled conservatively at {working_pct}% of unified RAM."
                )],
            )
        } else {
            let brand = snapshot
                .apple_chip_brand
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("Apple Silicon");
            let label = if effective_ram_bytes > 0 {
                format!("{brand} ({gib_total:.0} GiB Unified)")
            } else {
                format!("{brand} (Unified)")
            };
            (
                label,
                None,
                None,
                ComputeCeilings::default(),
                ProbeConfidence::Partial,
                vec![
                    format!(
                        "macOS Metal recommended GPU working set modeled conservatively at {working_pct}% of unified RAM."
                    ),
                    UNKNOWN_HW_HINT.to_string(),
                ],
            )
        };

    if effective_ram_bytes == 0 {
        notes.push(
            "System RAM size could not be read; pass --unified <SIZE> or --host <PROFILE>."
                .to_string(),
        );
    }

    HardwareProfile {
        profile_id: "local-probed".to_string(),
        display_name,
        memory_topology: MemoryTopology::Unified {
            total_bytes: effective_ram_bytes,
            gpu_working_set_bytes: working_set,
            sustained_bw_gb_s: sustained_bw,
            peak_bw_gb_s: peak_bw,
        },
        interconnect_bw_gb_s: None,
        interconnect_latency_us: None,
        nvme_read_gb_s: None,
        compute_ceilings,
        supported_hw_quants: Vec::new(),
        free_disk_bytes: snapshot.free_disk_bytes,
        probe_confidence,
        notes,
    }
}

/// Looks up an Apple Silicon chip specification from `machdep.cpu.brand_string`.
///
/// Accepts `brand_string`. Returns `Some(&AppleChipSpec)` for the most specific matching M-series
/// model, or `None` when unrecognized. Performs no I/O and cannot fail.
fn lookup_apple_chip_spec(brand_string: &str) -> Option<&'static AppleChipSpec> {
    let lower = brand_string.to_ascii_lowercase();
    APPLE_CHIP_SPECS
        .iter()
        .find(|spec| lower.contains(spec.pattern))
}

/// Looks up known bandwidth and precision specs for a discrete GPU model name.
///
/// Accepts `gpu_name`. Returns `Some(&DiscreteGpuSpec)` on substring match, or `None` when the
/// GPU model is not in the built-in table. Performs no I/O and cannot fail.
fn lookup_discrete_gpu_spec(gpu_name: &str) -> Option<&'static DiscreteGpuSpec> {
    let lower = gpu_name.to_ascii_lowercase();
    DISCRETE_GPU_SPECS
        .iter()
        .find(|spec| lower.contains(spec.pattern))
}

/// Canonicalizes a PCI bus/slot string so `00000000:01:00.0` and `0000:01:00.0` deduplicate cleanly.
///
/// Accepts a raw `slot` string. Returns a lowercase normalized `domain:bus:dev.fn` key with
/// leading zero padding trimmed from the domain segment. Performs no I/O and cannot fail.
fn normalize_pci_slot(slot: &str) -> String {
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

/// Deduplicates and normalizes discrete NVIDIA and AMD GPU ranks from `snapshot`.
///
/// Accepts `snapshot`. Merges `nvidia_smi_gpus` and qualifying `amd_vram_bytes` (`>= 512 MiB`)
/// deduplicated by canonicalized PCI slot, populating known bandwidth specs where available.
/// Returns an ordered `Vec<GpuRank>`. Performs no I/O and cannot fail.
fn build_discrete_gpu_ranks(snapshot: &ProbeSnapshot) -> Vec<GpuRank> {
    let mut seen_slots = BTreeSet::new();
    let mut ranks = Vec::new();

    for (name, pci_bus_id, vram_bytes) in &snapshot.nvidia_smi_gpus {
        if *vram_bytes == 0 {
            continue;
        }
        let slot_key = normalize_pci_slot(pci_bus_id);
        if !slot_key.is_empty() && !seen_slots.insert(slot_key) {
            continue;
        }
        let spec = lookup_discrete_gpu_spec(name);
        let rank_index = u32::try_from(ranks.len()).unwrap_or(u32::MAX);
        ranks.push(GpuRank {
            rank_index,
            name: name.trim().to_string(),
            vram_total_bytes: *vram_bytes,
            vram_usable_bytes: scale_percent_u64(*vram_bytes, 90),
            sustained_bw_gb_s: spec.map(|s| s.sustained_bw_gb_s),
            peak_bw_gb_s: spec.map(|s| s.peak_bw_gb_s),
        });
    }

    for (pci_slot, vram_bytes) in &snapshot.amd_vram_bytes {
        if *vram_bytes < MIN_DISCRETE_VRAM_BYTES {
            continue;
        }
        let slot_key = normalize_pci_slot(pci_slot);
        if !slot_key.is_empty() && !seen_slots.insert(slot_key) {
            continue;
        }
        let rank_index = u32::try_from(ranks.len()).unwrap_or(u32::MAX);
        let vram_gib = *vram_bytes as f64 / (GIB as f64);
        ranks.push(GpuRank {
            rank_index,
            name: format!("AMD Discrete GPU ({vram_gib:.0} GiB VRAM)"),
            vram_total_bytes: *vram_bytes,
            vram_usable_bytes: scale_percent_u64(*vram_bytes, 90),
            sustained_bw_gb_s: None,
            peak_bw_gb_s: None,
        });
    }

    ranks
}

/// Computes the order-independent intersection of hardware quantization capabilities across discrete GPU ranks.
///
/// Accepts `gpu_ranks: &[GpuRank]`. Resolves each rank via [`lookup_discrete_gpu_spec`] and
/// intersects their `hw_quants` sets in deterministic lexicographical order. Returns an empty
/// `Vec` whenever `gpu_ranks` is empty or any rank fails to match a known catalog specification so
/// unsupported low-precision modes (`FP8`, `NVFP4`) are never advertised on heterogeneous hosts.
/// Performs no I/O and cannot fail.
fn intersect_discrete_gpu_hw_quants(gpu_ranks: &[GpuRank]) -> Vec<String> {
    let mut intersection: Option<BTreeSet<&'static str>> = None;
    for rank in gpu_ranks {
        let Some(spec) = lookup_discrete_gpu_spec(&rank.name) else {
            return Vec::new();
        };
        let rank_quants: BTreeSet<&'static str> = spec.hw_quants.iter().copied().collect();
        intersection = Some(match intersection {
            None => rank_quants,
            Some(current) => current.intersection(&rank_quants).copied().collect(),
        });
    }
    intersection
        .map(|set| set.into_iter().map(str::to_string).collect())
        .unwrap_or_default()
}

/// Computes conservative, order-independent [`ComputeCeilings`] across all discrete GPU ranks.
///
/// Accepts `gpu_ranks: &[GpuRank]`. Takes the per-precision minimum across all ranks when every
/// rank matches a known catalog entry and supports that precision, yielding `None` for any
/// precision unsupported by at least one rank (or [`ComputeCeilings::default`] if `gpu_ranks` is
/// empty or any rank is unknown). Performs no I/O and cannot fail.
fn intersect_discrete_gpu_compute_ceilings(gpu_ranks: &[GpuRank]) -> ComputeCeilings {
    if gpu_ranks.is_empty() {
        return ComputeCeilings::default();
    }
    let mut specs = Vec::with_capacity(gpu_ranks.len());
    for rank in gpu_ranks {
        let Some(spec) = lookup_discrete_gpu_spec(&rank.name) else {
            return ComputeCeilings::default();
        };
        specs.push(spec);
    }

    /// Computes the minimum finite precision ceiling across `specs`, or `None` if any rank omits it.
    ///
    /// Accepts `specs: &[&DiscreteGpuSpec]` and field extractor `get`. Returns `Some(min_tflops)`
    /// when every spec supplies `Some(val)`, otherwise `None`. Cannot fail.
    fn min_common_tflops(
        specs: &[&DiscreteGpuSpec],
        get: fn(&DiscreteGpuSpec) -> Option<f64>,
    ) -> Option<f64> {
        let mut min_val: Option<f64> = None;
        for spec in specs {
            let val = get(spec)?;
            min_val = Some(min_val.map_or(val, |cur| cur.min(val)));
        }
        min_val
    }

    ComputeCeilings {
        fp16_bf16_tflops: min_common_tflops(&specs, |s| s.fp16_tflops),
        fp8_tflops: min_common_tflops(&specs, |s| s.fp8_tflops),
        fp4_tflops: min_common_tflops(&specs, |s| s.fp4_tflops),
        int8_dp4a_tflops: min_common_tflops(&specs, |s| s.int8_tflops),
    }
}

/// Builds a discrete-GPU [`HardwareProfile`] from deduplicated GPU ranks and system RAM.
///
/// Accepts `snapshot`, `effective_ram_bytes`, and non-empty `gpu_ranks`. Intersects hardware quant
/// capabilities and compute ceilings conservatively across all ranks independent of PCI
/// enumeration order, or marks [`ProbeConfidence::Partial`] with override guidance when any rank's
/// bandwidth is unknown. Performs no I/O and cannot fail.
fn classify_discrete_host(
    snapshot: &ProbeSnapshot,
    effective_ram_bytes: u64,
    gpu_ranks: Vec<GpuRank>,
) -> HardwareProfile {
    let all_bw_known = gpu_ranks
        .iter()
        .all(|rank| rank.peak_bw_gb_s.is_some() || rank.sustained_bw_gb_s.is_some());

    let compute_ceilings = intersect_discrete_gpu_compute_ceilings(&gpu_ranks);
    let supported_hw_quants = intersect_discrete_gpu_hw_quants(&gpu_ranks);

    let display_name = if gpu_ranks.len() == 1 {
        let rank = &gpu_ranks[0];
        let vram_gib = rank.vram_total_bytes as f64 / (GIB as f64);
        if effective_ram_bytes > 0 {
            let ram_gib = effective_ram_bytes as f64 / (GIB as f64);
            format!(
                "{} ({vram_gib:.0} GiB VRAM + {ram_gib:.0} GiB RAM)",
                rank.name
            )
        } else {
            format!("{} ({vram_gib:.0} GiB VRAM)", rank.name)
        }
    } else {
        let total_vram: u64 = gpu_ranks
            .iter()
            .fold(0_u64, |acc, r| acc.saturating_add(r.vram_total_bytes));
        let vram_gib = total_vram as f64 / (GIB as f64);
        format!(
            "{}x Discrete GPUs ({vram_gib:.0} GiB VRAM)",
            gpu_ranks.len()
        )
    };

    let mut notes = Vec::new();
    let probe_confidence = if all_bw_known && effective_ram_bytes > 0 {
        ProbeConfidence::Exact
    } else {
        if !all_bw_known {
            notes.push(UNKNOWN_HW_HINT.to_string());
        }
        ProbeConfidence::Partial
    };

    HardwareProfile {
        profile_id: "local-probed".to_string(),
        display_name,
        memory_topology: MemoryTopology::Discrete {
            gpu_ranks,
            host_ram_total_bytes: effective_ram_bytes,
            host_ram_usable_bytes: scale_percent_u64(effective_ram_bytes, 75),
            host_ram_bw_gb_s: None,
            pcie_bw_gb_s: None,
        },
        interconnect_bw_gb_s: None,
        interconnect_latency_us: None,
        nvme_read_gb_s: None,
        compute_ceilings,
        supported_hw_quants,
        free_disk_bytes: snapshot.free_disk_bytes,
        probe_confidence,
        notes,
    }
}

/// Builds a partial fallback [`HardwareProfile`] when no GPU or memory bandwidth could be identified.
///
/// Accepts `snapshot` and `effective_ram_bytes`. Preserves detected RAM and free disk space,
/// leaves bandwidth as `None`, sets [`ProbeConfidence::Partial`], and attaches an actionable note
/// referencing `--host`, `--vram`, `--ram`, and `--unified`. Performs no I/O and cannot fail.
fn classify_partial_fallback(
    snapshot: &ProbeSnapshot,
    effective_ram_bytes: u64,
) -> HardwareProfile {
    let display_name = if effective_ram_bytes > 0 {
        let ram_gib = effective_ram_bytes as f64 / (GIB as f64);
        format!("Local Host ({ram_gib:.0} GiB RAM, GPU unprobed)")
    } else {
        "Local Host (Hardware unprobed)".to_string()
    };

    HardwareProfile {
        profile_id: "local-probed".to_string(),
        display_name,
        memory_topology: MemoryTopology::Discrete {
            gpu_ranks: Vec::new(),
            host_ram_total_bytes: effective_ram_bytes,
            host_ram_usable_bytes: scale_percent_u64(effective_ram_bytes, 75),
            host_ram_bw_gb_s: None,
            pcie_bw_gb_s: None,
        },
        interconnect_bw_gb_s: None,
        interconnect_latency_us: None,
        nvme_read_gb_s: None,
        compute_ceilings: ComputeCeilings::default(),
        supported_hw_quants: Vec::new(),
        free_disk_bytes: snapshot.free_disk_bytes,
        probe_confidence: ProbeConfidence::Partial,
        notes: vec![UNKNOWN_HW_HINT.to_string()],
    }
}

/// Parses Linux `/proc/meminfo` text to extract `(MemTotal, MemAvailable)` in bytes.
///
/// Accepts raw `/proc/meminfo` contents. Converts KiB values into bytes with checked arithmetic.
/// Returns `(total_bytes, available_bytes)` where missing fields yield `0` / `None`.
/// Performs no I/O and cannot fail.
#[cfg(any(target_os = "linux", test))]
pub fn parse_proc_meminfo(content: &str) -> (u64, Option<u64>) {
    let mut total_bytes = 0_u64;
    let mut avail_bytes = None;

    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            if let Some(kib) = parse_leading_u64(rest) {
                total_bytes = kib.saturating_mul(1024);
            }
        } else if let Some(rest) = line.strip_prefix("MemAvailable:")
            && let Some(kib) = parse_leading_u64(rest)
        {
            avail_bytes = Some(kib.saturating_mul(1024));
        }
    }

    (total_bytes, avail_bytes)
}

/// Parses a Linux cgroup v1 or v2 memory limit file (`memory.max` or `memory.limit_in_bytes`).
///
/// Accepts raw file text. Ignores `"max"` and sentinel values (`>= 1 << 60`) indicating unlimited
/// memory. Returns `Some(limit_bytes)` when a positive finite cap is present, otherwise `None`.
/// Performs no I/O and cannot fail.
#[cfg(any(target_os = "linux", test))]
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

/// Parses `nvidia-smi --query-gpu=name,pci.bus_id,memory.total --format=csv,noheader,nounits` output.
///
/// Accepts raw CSV stdout text. Converts `memory.total` from MiB to bytes via checked arithmetic
/// and ignores malformed or empty rows (including `[N/A]` UMA rows). Returns
/// `Vec<(name, pci_bus_id, vram_bytes)>`. Performs no I/O and cannot fail.
#[cfg(any(target_os = "linux", target_os = "windows", test))]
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

/// Parses the first ASCII whitespace-separated `u64` token from `text`.
///
/// Accepts a string slice. Returns `Some(u64)` when the leading token parses cleanly, else `None`.
/// Performs no I/O and cannot fail.
#[cfg(any(target_os = "linux", test))]
fn parse_leading_u64(text: &str) -> Option<u64> {
    text.split_whitespace().next()?.parse::<u64>().ok()
}

/// Collects a read-only [`ProbeSnapshot`] from the live host operating system.
///
/// Accepts optional `disk_probe_path` for free-disk queries. Uses only read-only OS interfaces
/// (`/proc/meminfo`, `/sys`, `sysctlbyname`, `statvfs`, Win32 `GlobalMemoryStatusEx` /
/// `GetDiskFreeSpaceExW`, and an optional 1.5 s-bounded `nvidia-smi` query on non-UMA Linux and
/// Windows hosts). Never searches `PATH` for inference engines. Cannot fail; missing or restricted
/// telemetry fields are left as `None`/empty.
fn collect_local_snapshot(disk_probe_path: Option<&Path>) -> ProbeSnapshot {
    let mut snapshot = ProbeSnapshot {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        free_disk_bytes: probe_free_disk_bytes(disk_probe_path),
        ..ProbeSnapshot::default()
    };

    #[cfg(target_os = "linux")]
    collect_linux_telemetry(&mut snapshot);

    #[cfg(target_os = "macos")]
    collect_macos_telemetry(&mut snapshot);

    #[cfg(target_os = "windows")]
    collect_windows_telemetry(&mut snapshot);

    snapshot
}

/// Resolves the target directory whose filesystem free space should be queried.
///
/// Accepts optional `disk_probe_path: Option<&Path>`. Returns `path` directly when it is an
/// existing directory, its existing non-empty parent directory when `path` is a file or
/// non-directory target, or the current working directory (falling back to `"."`) when no
/// existing directory can be derived. Performs only metadata checks and cannot fail.
#[cfg(any(unix, target_os = "windows", test))]
fn resolve_disk_probe_dir(disk_probe_path: Option<&Path>) -> std::path::PathBuf {
    match disk_probe_path {
        Some(path) if path.is_dir() => path.to_path_buf(),
        Some(path) => path
            .parent()
            .filter(|p| !p.as_os_str().is_empty() && p.exists())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| {
                std::env::current_dir().unwrap_or_else(|_| Path::new(".").to_path_buf())
            }),
        None => std::env::current_dir().unwrap_or_else(|_| Path::new(".").to_path_buf()),
    }
}

/// Probes free disk space in bytes for `disk_probe_path` (or current working directory if `None`).
///
/// Accepts optional `disk_probe_path`. On Unix hosts, resolves an existing directory path via
/// [`resolve_disk_probe_dir`] and calls `libc::statvfs`, computing `f_bavail * f_frsize` in
/// `u128`. Returns `Some(free_bytes)` on success or `None` when unavailable.
#[cfg(unix)]
fn probe_free_disk_bytes(disk_probe_path: Option<&Path>) -> Option<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let candidate = resolve_disk_probe_dir(disk_probe_path);
    let c_path = CString::new(candidate.as_os_str().as_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) };
    if rc != 0 {
        return None;
    }
    let block_size = if stat.f_frsize > 0 {
        u128::from(stat.f_frsize)
    } else {
        u128::from(stat.f_bsize)
    };
    let free_bytes = u128::from(stat.f_bavail).saturating_mul(block_size);
    u64::try_from(free_bytes).ok()
}

/// Probes free disk space in bytes on Windows using `kernel32::GetDiskFreeSpaceExW`.
///
/// Accepts optional `disk_probe_path`. Resolves an existing directory path via
/// [`resolve_disk_probe_dir`], encodes it as a NUL-terminated UTF-16 string, and queries
/// `GetDiskFreeSpaceExW` for `free_bytes_available_to_caller`. Returns `Some(free_bytes)` on
/// success or `None` when the path contains interior NULs or the Win32 call fails.
#[cfg(target_os = "windows")]
fn probe_free_disk_bytes(disk_probe_path: Option<&Path>) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;

    let candidate = resolve_disk_probe_dir(disk_probe_path);
    let mut wide: Vec<u16> = candidate.as_os_str().encode_wide().collect();
    if wide.contains(&0) {
        return None;
    }
    wide.push(0);

    let mut free_bytes_available_to_caller: u64 = 0;
    let mut total_number_of_bytes: u64 = 0;
    let mut total_number_of_free_bytes: u64 = 0;
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut free_bytes_available_to_caller,
            &mut total_number_of_bytes,
            &mut total_number_of_free_bytes,
        )
    };
    if ok != 0 {
        Some(free_bytes_available_to_caller)
    } else {
        None
    }
}

/// Fallback free-disk probe for platforms without POSIX `statvfs` or Win32 `GetDiskFreeSpaceExW`.
///
/// Accepts optional `disk_probe_path`. Returns `None`. Performs no I/O and cannot fail.
#[cfg(not(any(unix, target_os = "windows")))]
fn probe_free_disk_bytes(_disk_probe_path: Option<&Path>) -> Option<u64> {
    None
}

/// Win32 `MEMORYSTATUSEX` ABI layout consumed by `kernel32::GlobalMemoryStatusEx`.
#[cfg(any(target_os = "windows", test))]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[allow(dead_code)]
struct MemoryStatusEx {
    dw_length: u32,
    dw_memory_load: u32,
    ull_total_phys: u64,
    ull_avail_phys: u64,
    ull_total_page_file: u64,
    ull_avail_page_file: u64,
    ull_total_virtual: u64,
    ull_avail_virtual: u64,
    ull_avail_extended_virtual: u64,
}

#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    fn GetDiskFreeSpaceExW(
        lp_directory_name: *const u16,
        lp_free_bytes_available_to_caller: *mut u64,
        lp_total_number_of_bytes: *mut u64,
        lp_total_number_of_free_bytes: *mut u64,
    ) -> i32;
}

/// Converts a populated Win32 [`MemoryStatusEx`] structure into `(total_ram_bytes, available_ram_bytes)`.
///
/// Accepts `status: &MemoryStatusEx`. Returns `(0, None)` when `ull_total_phys == 0`, or
/// `(ull_total_phys, Some(min(ull_avail_phys, ull_total_phys)))` when `ull_avail_phys > 0`
/// (and `(ull_total_phys, None)` when `ull_avail_phys == 0`). Performs no I/O and cannot fail.
#[cfg(any(target_os = "windows", test))]
fn windows_memory_status_to_ram_bytes(status: &MemoryStatusEx) -> (u64, Option<u64>) {
    if status.ull_total_phys == 0 {
        return (0, None);
    }
    let avail =
        (status.ull_avail_phys > 0).then(|| status.ull_avail_phys.min(status.ull_total_phys));
    (status.ull_total_phys, avail)
}

/// Populates Windows physical RAM via `GlobalMemoryStatusEx` and discrete NVIDIA GPUs via bounded `nvidia-smi`.
///
/// Accepts mutable `snapshot`. Queries physical memory using `kernel32::GlobalMemoryStatusEx`
/// and runs the 1.5 s-bounded `nvidia-smi` CSV query so Windows workstations acquire RAM, free
/// disk, and NVIDIA GPU telemetry natively without new external crates. Never panics or propagates
/// probe errors.
#[cfg(target_os = "windows")]
fn collect_windows_telemetry(snapshot: &mut ProbeSnapshot) {
    let mut status = MemoryStatusEx {
        dw_length: u32::try_from(std::mem::size_of::<MemoryStatusEx>()).unwrap_or(64),
        ..MemoryStatusEx::default()
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok != 0 {
        let (total, avail) = windows_memory_status_to_ram_bytes(&status);
        snapshot.total_ram_bytes = total;
        snapshot.available_ram_bytes = avail;
    }

    snapshot.nvidia_smi_gpus = probe_nvidia_smi_bounded();
}

/// Reads a bounded UTF-8 text file (up to `max_bytes`) for read-only Linux procfs/sysfs queries.
///
/// Accepts filesystem `path` and byte cap `max_bytes`. Returns `Some(String)` on success or
/// `None` if the file is missing, unreadable, or invalid UTF-8.
#[cfg(any(target_os = "linux", test))]
fn read_bounded_sys_text(path: &Path, max_bytes: usize) -> Option<String> {
    use std::io::Read;

    let file = std::fs::File::open(path).ok()?;
    let mut limited = file.take(u64::try_from(max_bytes).unwrap_or(u64::MAX));
    let mut buf = Vec::new();
    limited.read_to_end(&mut buf).ok()?;
    String::from_utf8(buf).ok()
}

/// Validates and splits a Linux cgroup relative path extracted from `/proc/self/cgroup`.
///
/// Accepts `raw_path` (which must begin with `'/'` and contain no NUL bytes, backslashes, empty
/// interior segments, `.` or `..` components, and at most [`MAX_CGROUP_PATH_DEPTH`] components).
/// Returns `Some(components)` (empty for `"/"`) when safe, or `None` when the path is malformed,
/// exceeds depth bounds, or attempts directory traversal. Performs no I/O and cannot panic.
#[cfg(any(target_os = "linux", test))]
fn parse_cgroup_rel_components(raw_path: &str) -> Option<Vec<&str>> {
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

/// Walks a Linux cgroup directory chain from leaf to `base_dir` and returns the minimum finite cap.
///
/// Accepts `base_dir` (such as `/sys/fs/cgroup` or `/sys/fs/cgroup/memory`), validated path
/// `components`, and the memory limit filename (`"memory.max"` or `"memory.limit_in_bytes"`).
/// Reads each directory's limit file (bounded to 128 bytes) from leaf up to `base_dir` and returns
/// `Some(min_bytes)` for the tightest finite positive limit found, or `None` when all files are
/// unlimited, missing, or unreadable. Never fails or propagates I/O errors.
#[cfg(any(target_os = "linux", test))]
fn min_cgroup_chain_limit(base_dir: &Path, components: &[&str], limit_file: &str) -> Option<u64> {
    let mut min_limit: Option<u64> = None;
    for depth in (0..=components.len()).rev() {
        let mut dir = base_dir.to_path_buf();
        for &part in &components[..depth] {
            dir.push(part);
        }
        if let Some(limit) =
            read_bounded_sys_text(&dir.join(limit_file), 128).and_then(|s| parse_cgroup_limit(&s))
        {
            min_limit = Some(min_limit.map_or(limit, |cur| cur.min(limit)));
        }
    }
    min_limit
}

/// Linux cgroup mount filesystem kind discovered from `/proc/self/mountinfo`.
#[cfg(any(target_os = "linux", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CgroupMountKind {
    /// Unified cgroup v2 (`cgroup2`) hierarchy reading `memory.max`.
    V2,
    /// Legacy cgroup v1 (`cgroup`) hierarchy with the `memory` controller reading
    /// `memory.limit_in_bytes`.
    V1Memory,
}

/// Parsed Linux cgroup mount entry extracted from `/proc/self/mountinfo`.
#[cfg(any(target_os = "linux", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CgroupMount {
    /// Cgroup filesystem version and controller kind.
    pub(crate) kind: CgroupMountKind,
    /// Root path within the cgroup hierarchy mounted at `mount_point` (field 4, unescaped).
    pub(crate) mount_root: String,
    /// Filesystem path where the cgroup hierarchy root is mounted (field 5, unescaped).
    pub(crate) mount_point: String,
}

/// Unescapes Linux `/proc/self/mountinfo` 3-digit octal escape sequences (such as `\040`, `\011`,
/// `\012`, and `\134`) into a UTF-8 string.
///
/// Accepts a raw whitespace-delimited mountinfo field `raw`. Decodes valid `\ooo` octal byte
/// sequences (`0o001..=0o377`) while leaving incomplete or out-of-range backslash sequences
/// intact. Returns `Some(String)` on valid UTF-8 free of NUL bytes, or `None` if decoding yields
/// a NUL byte or invalid UTF-8. Performs no I/O and cannot panic.
#[cfg(any(target_os = "linux", test))]
fn unescape_mountinfo_field(raw: &str) -> Option<String> {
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

/// Parses Linux cgroup v2 (`cgroup2`) and cgroup v1 `memory` controller mounts from
/// `/proc/self/mountinfo` text.
///
/// Accepts raw `/proc/self/mountinfo` contents `mountinfo`. Splits each line on the `" - "`
/// separator, extracts unescaped `mount_root` (left field `[3]`), `mount_point` (left field `[4]`),
/// `fs_type` (right field `[0]`), and `super_options` (right field `[2]`), and retains entries
/// whose `fs_type` is `"cgroup2"` or `"cgroup"` with `"memory"` in its comma-separated super
/// options. Rejects malformed lines, non-absolute or parent-traversing mount points, invalid
/// `mount_root` paths, and caps collected entries at [`MAX_CGROUP_MOUNTS`]. Returns
/// `Vec<CgroupMount>`. Performs no I/O and cannot panic.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_cgroup_mounts_from_mountinfo(mountinfo: &str) -> Vec<CgroupMount> {
    use std::path::Component;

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

/// Resolves the tightest active Linux cgroup v2 or v1 memory limit using `/proc/self/mountinfo`
/// mount discovery with fallback to `fallback_cgroup_root`.
///
/// Accepts `fallback_cgroup_root` (typically `/sys/fs/cgroup`), optional raw `/proc/self/cgroup`
/// text `proc_self_cgroup`, and optional raw `/proc/self/mountinfo` text `proc_self_mountinfo`.
/// Extracts the process's validated cgroup v2 (`0::/<path>`) and cgroup v1 `memory` controller
/// paths. When `proc_self_mountinfo` yields matching cgroup mounts, adjusts each process cgroup
/// path relative to the mount's `mount_root` on a strict path-component boundary (skipping mounts
/// whose `mount_root` is not an ancestor of the process cgroup path) and walks upward from leaf to
/// `mount_point`, returning the minimum finite positive limit across all matched mounts. When
/// `proc_self_mountinfo` is `None` or yields zero cgroup mounts, falls back to walking
/// `fallback_cgroup_root` (`memory.max`) and `fallback_cgroup_root/memory`
/// (`memory.limit_in_bytes`). Returns `None` if no finite cap applies; never propagates I/O errors.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn resolve_linux_cgroup_memory_limit_with_mountinfo(
    fallback_cgroup_root: &Path,
    proc_self_cgroup: Option<&str>,
    proc_self_mountinfo: Option<&str>,
) -> Option<u64> {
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

    let v2_parts = v2_components.as_deref().unwrap_or(&[]);
    let v1_parts = v1_mem_components.as_deref().unwrap_or(&[]);

    if let Some(mountinfo) = proc_self_mountinfo {
        let mounts = parse_cgroup_mounts_from_mountinfo(mountinfo);
        if !mounts.is_empty() {
            let mut min_limit: Option<u64> = None;
            for mount in &mounts {
                let Some(root_parts) = parse_cgroup_rel_components(&mount.mount_root) else {
                    continue;
                };
                let (proc_parts, limit_file) = match mount.kind {
                    CgroupMountKind::V2 => (v2_parts, "memory.max"),
                    CgroupMountKind::V1Memory => (v1_parts, "memory.limit_in_bytes"),
                };
                let Some(rel_parts) = proc_parts.strip_prefix(root_parts.as_slice()) else {
                    continue;
                };
                if let Some(limit) =
                    min_cgroup_chain_limit(Path::new(&mount.mount_point), rel_parts, limit_file)
                {
                    min_limit = Some(min_limit.map_or(limit, |cur| cur.min(limit)));
                }
            }
            return min_limit;
        }
    }

    let v2_limit = min_cgroup_chain_limit(fallback_cgroup_root, v2_parts, "memory.max");
    let v1_limit = min_cgroup_chain_limit(
        &fallback_cgroup_root.join("memory"),
        v1_parts,
        "memory.limit_in_bytes",
    );

    match (v2_limit, v1_limit) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    }
}

/// Resolves the tightest active Linux cgroup v2 or v1 memory limit using a fixed `cgroup_root`.
///
/// Accepts `cgroup_root` (typically `/sys/fs/cgroup`) and optional raw `/proc/self/cgroup` text
/// `proc_self_cgroup`. Delegates to [`resolve_linux_cgroup_memory_limit_with_mountinfo`] with
/// `proc_self_mountinfo = None`. Returns `Some(limit_bytes)` for the tightest finite positive cap,
/// or `None` when no finite cap applies; never propagates I/O errors.
#[cfg(test)]
pub(crate) fn resolve_linux_cgroup_memory_limit(
    cgroup_root: &Path,
    proc_self_cgroup: Option<&str>,
) -> Option<u64> {
    resolve_linux_cgroup_memory_limit_with_mountinfo(cgroup_root, proc_self_cgroup, None)
}

/// Parses a `0x`-prefixed hexadecimal `u16` PCI vendor or device identifier from sysfs text.
///
/// Accepts raw sysfs string `text`. Returns `Some(u16)` on valid hex, or `None` otherwise.
/// Performs no I/O and cannot fail.
#[cfg(target_os = "linux")]
fn parse_hex_u16(text: &str) -> Option<u16> {
    let trimmed = text.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    u16::from_str_radix(hex, 16).ok()
}

/// Parses a `0x`-prefixed hexadecimal `u32` PCI class code from sysfs text.
///
/// Accepts raw sysfs string `text`. Returns `Some(u32)` on valid hex, or `None` otherwise.
/// Performs no I/O and cannot fail.
#[cfg(target_os = "linux")]
fn parse_hex_u32(text: &str) -> Option<u32> {
    let trimmed = text.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    u32::from_str_radix(hex, 16).ok()
}

/// Populates Linux `/proc/meminfo`, cgroup limits, DMI, sysfs PCI/DRM devices, and optional `nvidia-smi`.
///
/// Accepts mutable `snapshot`. Skips `nvidia-smi` automatically when the Linux UMA allowlist
/// already matches (such as DGX Spark GB10/GX10), and otherwise enforces a 1.5 s timeout + child
/// reap on `nvidia-smi`. Never panics or propagates probe errors.
#[cfg(target_os = "linux")]
fn collect_linux_telemetry(snapshot: &mut ProbeSnapshot) {
    if let Some(meminfo) = read_bounded_sys_text(Path::new("/proc/meminfo"), 64 * 1024) {
        let (total, avail) = parse_proc_meminfo(&meminfo);
        snapshot.total_ram_bytes = total;
        snapshot.available_ram_bytes = avail;
    }

    let proc_self_cgroup =
        read_bounded_sys_text(Path::new("/proc/self/cgroup"), PROC_SELF_CGROUP_MAX_BYTES);
    let proc_self_mountinfo = read_bounded_sys_text(
        Path::new("/proc/self/mountinfo"),
        PROC_SELF_MOUNTINFO_MAX_BYTES,
    );
    snapshot.cgroup_mem_limit_bytes = resolve_linux_cgroup_memory_limit_with_mountinfo(
        Path::new("/sys/fs/cgroup"),
        proc_self_cgroup.as_deref(),
        proc_self_mountinfo.as_deref(),
    );

    snapshot.dmi_product_name =
        read_bounded_sys_text(Path::new("/sys/class/dmi/id/product_name"), 256)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

    let mut seen_pci_slots = BTreeSet::new();

    // Scan /sys/class/drm/card*/device for AMD discrete VRAM and GPU PCI IDs.
    if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
        for entry in entries.take(MAX_SYSFS_DEVICES).flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            if !name_str.starts_with("card") || name_str.contains('-') {
                continue;
            }
            let dev_dir = entry.path().join("device");
            let Some(vendor) =
                read_bounded_sys_text(&dev_dir.join("vendor"), 32).and_then(|s| parse_hex_u16(&s))
            else {
                continue;
            };
            let Some(device) =
                read_bounded_sys_text(&dev_dir.join("device"), 32).and_then(|s| parse_hex_u16(&s))
            else {
                continue;
            };
            let slot = std::fs::read_link(&dev_dir)
                .ok()
                .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
                .unwrap_or_else(|| name_str.to_string());

            let norm_slot = normalize_pci_slot(&slot);
            if seen_pci_slots.insert(norm_slot) {
                snapshot.pci_devices.push((vendor, device, slot.clone()));
            }

            if vendor == PCI_VENDOR_AMD
                && let Some(vram_bytes) =
                    read_bounded_sys_text(&dev_dir.join("mem_info_vram_total"), 64)
                        .and_then(|s| s.trim().parse::<u64>().ok())
            {
                snapshot.amd_vram_bytes.push((slot, vram_bytes));
            }
        }
    }

    // Also scan /sys/bus/pci/devices for headless display/3D accelerators (class 0x03xxxx).
    if let Ok(entries) = std::fs::read_dir("/sys/bus/pci/devices") {
        for entry in entries.take(MAX_SYSFS_DEVICES).flatten() {
            let dev_dir = entry.path();
            let Some(class_code) =
                read_bounded_sys_text(&dev_dir.join("class"), 32).and_then(|s| parse_hex_u32(&s))
            else {
                continue;
            };
            if (class_code >> 16) != 0x03 {
                continue;
            }
            let Some(vendor) =
                read_bounded_sys_text(&dev_dir.join("vendor"), 32).and_then(|s| parse_hex_u16(&s))
            else {
                continue;
            };
            let Some(device) =
                read_bounded_sys_text(&dev_dir.join("device"), 32).and_then(|s| parse_hex_u16(&s))
            else {
                continue;
            };
            let slot = entry.file_name().to_string_lossy().into_owned();
            let norm_slot = normalize_pci_slot(&slot);
            if seen_pci_slots.insert(norm_slot) {
                snapshot.pci_devices.push((vendor, device, slot));
            }
        }
    }

    // Never run nvidia-smi when Linux UMA allowlist already matched (e.g. DGX Spark GB10).
    if is_linux_gb10_uma(snapshot) {
        return;
    }

    let has_nvidia_pci = snapshot
        .pci_devices
        .iter()
        .any(|&(vendor, _, _)| vendor == PCI_VENDOR_NVIDIA);
    if has_nvidia_pci || snapshot.pci_devices.is_empty() {
        snapshot.nvidia_smi_gpus = probe_nvidia_smi_bounded();
    }
}

/// Executes a subprocess while draining bounded stdout on the calling thread under one deadline.
///
/// Accepts a pre-built `cmd: &mut Command`, a total wall-clock `timeout`, and a `max_bytes` cap on
/// retained stdout. Configures `stdin`/`stderr` to null and `stdout` to piped, puts `stdout` into
/// non-blocking mode (`O_NONBLOCK`), and drives a single-threaded `libc::poll` + `try_wait()` loop
/// with zero detached threads. Continuously drains available bytes (retaining at most `max_bytes`
/// and discarding overflow so large outputs never block or trigger SIGPIPE) until the child exits
/// and `stdout` reaches EOF. Returns `Some(String)` on exit 0 with valid UTF-8 stdout, or `None`
/// if spawning fails, `fcntl`/`poll`/read fails, the command exits non-zero, stdout is invalid
/// UTF-8, or the deadline expires (closing `stdout` and killing/reaping the child if still running).
#[cfg(target_os = "linux")]
fn run_bounded_stdout_command(
    cmd: &mut std::process::Command,
    timeout: std::time::Duration,
    max_bytes: usize,
) -> Option<String> {
    use std::io::{ErrorKind, Read};
    use std::os::fd::AsRawFd;
    use std::process::{ExitStatus, Stdio};
    use std::time::{Duration, Instant};

    let deadline = Instant::now() + timeout;
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    let Some(mut stdout) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return None;
    };

    let fd = stdout.as_raw_fd();
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 || unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
        drop(stdout);
        let _ = child.kill();
        let _ = child.wait();
        return None;
    }

    let mut buf = Vec::new();
    let mut truncated = false;
    let mut stdout_eof = false;
    let mut exit_status: Option<ExitStatus> = None;
    let mut chunk = [0u8; 8192];

    loop {
        while !stdout_eof {
            if Instant::now() >= deadline {
                break;
            }
            match stdout.read(&mut chunk) {
                Ok(0) => {
                    stdout_eof = true;
                }
                Ok(n) => {
                    if buf.len() < max_bytes {
                        let keep = (max_bytes - buf.len()).min(n);
                        buf.extend_from_slice(&chunk[..keep]);
                        if keep < n {
                            truncated = true;
                        }
                    } else {
                        truncated = true;
                    }
                }
                Err(err) if err.kind() == ErrorKind::WouldBlock => break,
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(_) => {
                    drop(stdout);
                    if exit_status.is_none() {
                        let _ = child.kill();
                        let _ = child.wait();
                    }
                    return None;
                }
            }
        }

        if exit_status.is_none() {
            match child.try_wait() {
                Ok(Some(status)) => {
                    exit_status = Some(status);
                    if !status.success() {
                        drop(stdout);
                        return None;
                    }
                }
                Ok(None) => {}
                Err(_) => {
                    drop(stdout);
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
            }
        }

        if stdout_eof && exit_status.is_some() {
            break;
        }

        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            drop(stdout);
            if exit_status.is_none() {
                let _ = child.kill();
                let _ = child.wait();
            }
            return None;
        }

        if !stdout_eof {
            let poll_ms = remaining
                .as_millis()
                .clamp(1, u128::from(NVIDIA_SMI_POLL_MS));
            let poll_timeout_ms = libc::c_int::try_from(poll_ms).unwrap_or(1);
            let mut pfd = libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            };
            let rc = unsafe { libc::poll(&mut pfd, 1, poll_timeout_ms) };
            if rc < 0 {
                if std::io::Error::last_os_error().kind() == ErrorKind::Interrupted {
                    continue;
                }
                drop(stdout);
                if exit_status.is_none() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
                return None;
            }
            if (pfd.revents & libc::POLLNVAL) != 0 {
                drop(stdout);
                if exit_status.is_none() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
                return None;
            }
        } else {
            std::thread::sleep(Duration::from_millis(NVIDIA_SMI_POLL_MS).min(remaining));
        }
    }

    drop(stdout);
    let status = exit_status?;
    if !status.success() {
        return None;
    }

    match String::from_utf8(buf) {
        Ok(text) => Some(text),
        Err(err) => {
            let utf8_err = err.utf8_error();
            if truncated && utf8_err.error_len().is_none() {
                let valid_up_to = utf8_err.valid_up_to();
                let mut bytes = err.into_bytes();
                bytes.truncate(valid_up_to);
                String::from_utf8(bytes).ok()
            } else {
                None
            }
        }
    }
}

/// Executes a Windows subprocess while draining bounded stdout under one shared wall-clock deadline.
///
/// Accepts a pre-built `cmd: &mut Command`, a total wall-clock `timeout`, and a `max_bytes` cap on
/// retained stdout. Configures `stdin`/`stderr` to null and `stdout` to piped, drains `stdout` on
/// a bounded reader thread (retaining at most `max_bytes` and discarding overflow so large output
/// never deadlocks the pipe), polls `child.try_wait()` until the shared deadline, and kills/reaps
/// the child on timeout. Returns `Some(String)` on exit 0 with valid UTF-8 stdout, or `None` if
/// spawning fails, the command exits non-zero, stdout is invalid UTF-8, or the deadline expires.
#[cfg(target_os = "windows")]
fn run_bounded_stdout_command(
    cmd: &mut std::process::Command,
    timeout: std::time::Duration,
    max_bytes: usize,
) -> Option<String> {
    use std::io::Read;
    use std::process::Stdio;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    let deadline = Instant::now() + timeout;
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    let Some(mut stdout) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return None;
    };

    let (tx, rx) = mpsc::channel();
    let _reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let mut truncated = false;
        let mut chunk = [0u8; 8192];
        loop {
            match stdout.read(&mut chunk) {
                Ok(0) => {
                    let _ = tx.send(Ok((buf, truncated)));
                    break;
                }
                Ok(n) => {
                    if buf.len() < max_bytes {
                        let keep = (max_bytes - buf.len()).min(n);
                        buf.extend_from_slice(&chunk[..keep]);
                        if keep < n {
                            truncated = true;
                        }
                    } else {
                        truncated = true;
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => {
                    let _ = tx.send(Err(()));
                    break;
                }
            }
        }
    });

    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(NVIDIA_SMI_POLL_MS).min(remaining));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    };

    if !status.success() {
        return None;
    }

    let remaining = deadline.saturating_duration_since(Instant::now());
    let (buf, truncated) = match rx.recv_timeout(remaining) {
        Ok(Ok(pair)) => pair,
        _ => return None,
    };

    match String::from_utf8(buf) {
        Ok(text) => Some(text),
        Err(err) => {
            let utf8_err = err.utf8_error();
            if truncated && utf8_err.error_len().is_none() {
                let valid_up_to = utf8_err.valid_up_to();
                let mut bytes = err.into_bytes();
                bytes.truncate(valid_up_to);
                String::from_utf8(bytes).ok()
            } else {
                None
            }
        }
    }
}

/// Runs read-only `nvidia-smi` with a strict 1.5 s wall-clock timeout and guaranteed child reap.
///
/// Accepts no arguments. Executes `nvidia-smi --query-gpu=name,pci.bus_id,memory.total
/// --format=csv,noheader,nounits` through [`run_bounded_stdout_command`] so stdout draining and
/// process exit share a single 1.5 s deadline and 64 KiB cap. Returns parsed GPU rows, or an empty
/// vector if `nvidia-smi` is absent, fails, exits non-zero, or times out.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn probe_nvidia_smi_bounded() -> Vec<(String, String, u64)> {
    use std::process::Command;
    use std::time::Duration;

    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,pci.bus_id,memory.total",
        "--format=csv,noheader,nounits",
    ]);
    let Some(text) = run_bounded_stdout_command(
        &mut cmd,
        Duration::from_millis(NVIDIA_SMI_TIMEOUT_MS),
        NVIDIA_SMI_MAX_STDOUT_BYTES,
    ) else {
        return Vec::new();
    };
    parse_nvidia_smi_csv(&text)
}

/// Populates macOS unified memory total and Apple Silicon CPU brand via `libc::sysctlbyname`.
///
/// Accepts mutable `snapshot`. Reads `hw.memsize` (`u64`) and `machdep.cpu.brand_string` using
/// read-only `sysctlbyname` queries without spawning subprocesses. Never fails; leaves fields
/// unset if a sysctl call returns non-zero.
#[cfg(target_os = "macos")]
fn collect_macos_telemetry(snapshot: &mut ProbeSnapshot) {
    use std::ffi::CStr;

    let mut memsize: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    let name = c"hw.memsize";
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&mut memsize as *mut u64).cast::<libc::c_void>(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && size == std::mem::size_of::<u64>() {
        snapshot.total_ram_bytes = memsize;
    }

    let mut brand_buf = [0u8; 256];
    let mut brand_len = brand_buf.len();
    let brand_name = c"machdep.cpu.brand_string";
    let rc = unsafe {
        libc::sysctlbyname(
            brand_name.as_ptr(),
            brand_buf.as_mut_ptr().cast::<libc::c_void>(),
            &mut brand_len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && brand_len > 0 {
        let slice = &brand_buf[..brand_len.min(brand_buf.len())];
        let brand = CStr::from_bytes_until_nul(slice)
            .ok()
            .and_then(|c| c.to_str().ok())
            .or_else(|| std::str::from_utf8(slice).ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        snapshot.apple_chip_brand = brand;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies Linux Grace-Blackwell GB10/GX10 is classified as a single Unified pool without double-counting.
    ///
    /// Accepts no arguments. Returns `()` after asserting Unified topology, working-set bounds,
    /// bandwidth, and supported hardware quants. Panics on assertion mismatch.
    #[test]
    fn linux_gb10_uma_single_pool_no_double_count() {
        let snapshot = ProbeSnapshot {
            os: "linux".to_string(),
            arch: "aarch64".to_string(),
            total_ram_bytes: 128 * GIB,
            available_ram_bytes: Some(120 * GIB),
            cgroup_mem_limit_bytes: None,
            dmi_product_name: Some("DGX Spark GX10".to_string()),
            pci_devices: vec![(0x10de, 0x2e12, "0000:01:00.0".to_string())],
            amd_vram_bytes: Vec::new(),
            // Even if nvidia-smi reported 128 GiB, UMA guard must never add a second discrete pool.
            nvidia_smi_gpus: vec![(
                "NVIDIA GB10".to_string(),
                "00000000:01:00.0".to_string(),
                128 * GIB,
            )],
            apple_chip_brand: None,
            free_disk_bytes: Some(500 * GIB),
        };

        let profile = classify_hardware_from_snapshot(&snapshot);
        assert_eq!(profile.probe_confidence, ProbeConfidence::Exact);
        assert_eq!(profile.gpu_rank_count(), 1);
        assert!(profile.supports_hw_quant("FP8"));
        assert!(profile.supports_hw_quant("NVFP4"));
        match profile.memory_topology {
            MemoryTopology::Unified {
                total_bytes,
                gpu_working_set_bytes,
                sustained_bw_gb_s,
                peak_bw_gb_s,
            } => {
                assert_eq!(total_bytes, 128 * GIB);
                assert!((119 * GIB..=122 * GIB).contains(&gpu_working_set_bytes));
                assert_eq!(sustained_bw_gb_s, Some(230.0));
                assert_eq!(peak_bw_gb_s, Some(273.0));
            }
            MemoryTopology::Discrete { .. } => panic!("GB10 must be classified as Unified"),
        }
    }

    /// Verifies Linux discrete NVIDIA and AMD GPUs are deduplicated by PCI slot cleanly.
    ///
    /// Accepts no arguments. Returns `()` after checking deduplicated rank count and bandwidth.
    /// Panics on assertion mismatch.
    #[test]
    fn linux_discrete_gpu_deduplication_and_specs() {
        let snapshot = ProbeSnapshot {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            total_ram_bytes: 64 * GIB,
            available_ram_bytes: Some(50 * GIB),
            cgroup_mem_limit_bytes: None,
            dmi_product_name: Some("Workstation".to_string()),
            pci_devices: vec![(0x10de, 0x2684, "0000:01:00.0".to_string())],
            amd_vram_bytes: Vec::new(),
            nvidia_smi_gpus: vec![
                (
                    "NVIDIA GeForce RTX 4090".to_string(),
                    "00000000:01:00.0".to_string(),
                    24 * GIB,
                ),
                (
                    "NVIDIA GeForce RTX 4090".to_string(),
                    "0000:01:00.0".to_string(),
                    24 * GIB,
                ),
            ],
            apple_chip_brand: None,
            free_disk_bytes: Some(200 * GIB),
        };

        let profile = classify_hardware_from_snapshot(&snapshot);
        assert_eq!(profile.probe_confidence, ProbeConfidence::Exact);
        assert!(profile.supports_hw_quant("FP8"));
        match profile.memory_topology {
            MemoryTopology::Discrete {
                gpu_ranks,
                host_ram_total_bytes,
                ..
            } => {
                assert_eq!(gpu_ranks.len(), 1);
                assert_eq!(gpu_ranks[0].vram_total_bytes, 24 * GIB);
                assert_eq!(gpu_ranks[0].peak_bw_gb_s, Some(1008.0));
                assert_eq!(host_ram_total_bytes, 64 * GIB);
            }
            MemoryTopology::Unified { .. } => panic!("RTX 4090 must be classified as Discrete"),
        }
    }

    /// Verifies macOS Apple Silicon classification matches M4 Pro bandwidth and degrades on unknown chips.
    ///
    /// Accepts no arguments. Returns `()` after asserting exact M4 Pro and partial unknown chip.
    /// Panics on assertion mismatch.
    #[test]
    fn macos_apple_silicon_known_and_unknown_chip() {
        let m4_pro = ProbeSnapshot {
            os: "macos".to_string(),
            arch: "aarch64".to_string(),
            total_ram_bytes: 48 * GIB,
            apple_chip_brand: Some("Apple M4 Pro".to_string()),
            free_disk_bytes: Some(120 * GIB),
            ..ProbeSnapshot::default()
        };
        let profile = classify_hardware_from_snapshot(&m4_pro);
        assert_eq!(profile.probe_confidence, ProbeConfidence::Exact);
        match profile.memory_topology {
            MemoryTopology::Unified {
                total_bytes,
                peak_bw_gb_s,
                sustained_bw_gb_s,
                ..
            } => {
                assert_eq!(total_bytes, 48 * GIB);
                assert_eq!(peak_bw_gb_s, Some(273.0));
                assert_eq!(sustained_bw_gb_s, Some(232.0));
            }
            MemoryTopology::Discrete { .. } => panic!("Apple Silicon must be Unified"),
        }

        let unknown_m = ProbeSnapshot {
            os: "macos".to_string(),
            arch: "aarch64".to_string(),
            total_ram_bytes: 64 * GIB,
            apple_chip_brand: Some("Apple M9 Prototype".to_string()),
            free_disk_bytes: Some(100 * GIB),
            ..ProbeSnapshot::default()
        };
        let partial = classify_hardware_from_snapshot(&unknown_m);
        assert_eq!(partial.probe_confidence, ProbeConfidence::Partial);
        assert!(partial.notes.iter().any(|n| n.contains("--host")));
    }

    /// Verifies Windows/unknown GPU fallback preserves RAM and disk with actionable override hints.
    ///
    /// Accepts no arguments. Returns `()` after asserting Partial confidence and hint text.
    /// Panics on assertion mismatch.
    #[test]
    fn windows_and_unknown_gpu_fallback_partial() {
        let snapshot = ProbeSnapshot {
            os: "windows".to_string(),
            arch: "x86_64".to_string(),
            total_ram_bytes: 32 * GIB,
            free_disk_bytes: Some(80 * GIB),
            ..ProbeSnapshot::default()
        };
        let profile = classify_hardware_from_snapshot(&snapshot);
        assert_eq!(profile.probe_confidence, ProbeConfidence::Partial);
        assert_eq!(profile.free_disk_bytes, Some(80 * GIB));
        assert!(profile.notes.iter().any(|n| n.contains("--vram")));
        assert!(profile.notes.iter().any(|n| n.contains("--unified")));
    }

    /// Verifies pure parsers for `/proc/meminfo`, cgroup limits, and `nvidia-smi` CSV rows.
    ///
    /// Accepts no arguments. Returns `()` after asserting parsed byte totals. Panics on mismatch.
    #[test]
    fn parsers_handle_meminfo_cgroup_and_nvidia_smi() {
        let meminfo = "MemTotal:       134217728 kB\nMemFree:         1000000 kB\nMemAvailable:   125829120 kB\n";
        let (total, avail) = parse_proc_meminfo(meminfo);
        assert_eq!(total, 128 * GIB);
        assert_eq!(avail, Some(120 * GIB));

        assert_eq!(parse_cgroup_limit("max\n"), None);
        assert_eq!(parse_cgroup_limit("9223372036854771712\n"), None);
        assert_eq!(parse_cgroup_limit("68719476736\n"), Some(64 * GIB));

        let csv =
            "NVIDIA GeForce RTX 4060, 00000000:01:00.0, 8192\nNVIDIA GB10, 0000:00:00.0, [N/A]\n";
        let gpus = parse_nvidia_smi_csv(csv);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].0, "NVIDIA GeForce RTX 4060");
        assert_eq!(gpus[0].2, 8192 * MIB);
    }

    /// RAII temporary directory rooted under `extensionalities/target/tests/probe/`.
    struct ProbeTempDir {
        path: std::path::PathBuf,
    }

    impl ProbeTempDir {
        /// Creates a unique isolated temporary directory for probe unit tests.
        ///
        /// Accepts a descriptive `label`. Returns a [`ProbeTempDir`] whose directory is removed
        /// automatically on drop. Panics if directory creation fails.
        fn new(label: &str) -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SEQ: AtomicU64 = AtomicU64::new(0);

            let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/tests/probe")
                .join(format!(
                    "{label}-{}-{}",
                    std::process::id(),
                    SEQ.fetch_add(1, Ordering::Relaxed)
                ));
            if path.exists() {
                let _ = std::fs::remove_dir_all(&path);
            }
            std::fs::create_dir_all(&path).expect("create probe test temp dir");
            let path = std::fs::canonicalize(&path).unwrap_or(path);
            Self { path }
        }

        /// Writes a UTF-8 file relative to this temp directory, creating parent directories.
        ///
        /// Accepts relative path `rel` and string `content`. Returns `()`.
        /// Panics on filesystem error.
        fn write(&self, rel: &str, content: &str) {
            let file_path = self.path.join(rel);
            if let Some(parent) = file_path.parent() {
                std::fs::create_dir_all(parent).expect("create parent dirs");
            }
            std::fs::write(&file_path, content).expect("write probe test fixture");
        }

        /// Returns the root path of this temporary directory.
        ///
        /// Accepts `&self`. Returns `&Path`. Cannot fail.
        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for ProbeTempDir {
        /// Removes the temporary test directory tree best-effort on scope exit.
        ///
        /// Accepts `&mut self`. Returns `()`. Ignores removal errors.
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    /// Verifies nested cgroup v2 leaf limits tighter than root `"max"` are resolved accurately.
    ///
    /// Accepts no arguments. Returns `()` after asserting the minimum limit across the ancestor
    /// chain is returned. Panics on assertion mismatch.
    #[test]
    fn linux_cgroup_nested_v2_leaf_tighter_than_root_max() {
        let tmp = ProbeTempDir::new("cgroup-v2-leaf");
        let root = tmp.path().join("cgroup");
        tmp.write("cgroup/memory.max", "max\n");
        tmp.write("cgroup/kubepods/memory.max", &format!("{}\n", 64 * GIB));
        tmp.write(
            "cgroup/kubepods/pod123/memory.max",
            &format!("{}\n", 16 * GIB),
        );

        let limit = resolve_linux_cgroup_memory_limit(&root, Some("0::/kubepods/pod123\n"));
        assert_eq!(limit, Some(16 * GIB));
    }

    /// Verifies a cgroup v2 `"max"` leaf inherits a finite parent ancestor limit.
    ///
    /// Accepts no arguments. Returns `()` after asserting the finite parent cap is returned.
    /// Panics on assertion mismatch.
    #[test]
    fn linux_cgroup_v2_max_leaf_inherits_finite_parent_limit() {
        let tmp = ProbeTempDir::new("cgroup-v2-inherit");
        let root = tmp.path().join("cgroup");
        tmp.write("cgroup/memory.max", "max\n");
        tmp.write("cgroup/user.slice/memory.max", &format!("{}\n", 32 * GIB));
        tmp.write("cgroup/user.slice/session-1.scope/memory.max", "max\n");

        let limit =
            resolve_linux_cgroup_memory_limit(&root, Some("0::/user.slice/session-1.scope\n"));
        assert_eq!(limit, Some(32 * GIB));
    }

    /// Verifies nested cgroup v1 `memory` controller limits are resolved across ancestors.
    ///
    /// Accepts no arguments. Returns `()` after asserting the nested v1 limit is selected over
    /// the unlimited root sentinel. Panics on assertion mismatch.
    #[test]
    fn linux_cgroup_nested_v1_memory_controller_limit() {
        let tmp = ProbeTempDir::new("cgroup-v1-nested");
        let root = tmp.path().join("cgroup");
        tmp.write(
            "cgroup/memory/memory.limit_in_bytes",
            "9223372036854771712\n",
        );
        tmp.write(
            "cgroup/memory/docker/memory.limit_in_bytes",
            &format!("{}\n", 24 * GIB),
        );
        tmp.write(
            "cgroup/memory/docker/ctr01/memory.limit_in_bytes",
            &format!("{}\n", 8 * GIB),
        );

        let proc_cgroup = "12:cpu,cpuacct:/docker/ctr01\n4:memory:/docker/ctr01\n";
        let limit = resolve_linux_cgroup_memory_limit(&root, Some(proc_cgroup));
        assert_eq!(limit, Some(8 * GIB));
    }

    /// Verifies path traversal (`..`) and over-deep cgroup paths are safely rejected.
    ///
    /// Accepts no arguments. Returns `()` after asserting files outside `cgroup_root` are never
    /// read and excessive depth is rejected. Panics on assertion mismatch.
    #[test]
    fn linux_cgroup_path_traversal_and_depth_safely_rejected() {
        let tmp = ProbeTempDir::new("cgroup-traversal");
        let root = tmp.path().join("cgroup");
        // Place a decoy tighter limit outside cgroup_root that traversal would attempt to reach.
        tmp.write("outside/memory.max", &format!("{}\n", GIB));
        tmp.write("outside/memory.limit_in_bytes", &format!("{}\n", GIB));
        tmp.write("cgroup/memory.max", "max\n");
        tmp.write(
            "cgroup/memory/memory.limit_in_bytes",
            "9223372036854771712\n",
        );

        assert_eq!(parse_cgroup_rel_components("/../outside"), None);
        assert_eq!(parse_cgroup_rel_components("/a/../../outside"), None);
        assert_eq!(
            parse_cgroup_rel_components("relative/no-leading-slash"),
            None
        );

        let too_deep = format!("/{}", ["a"; MAX_CGROUP_PATH_DEPTH + 1].join("/"));
        assert_eq!(parse_cgroup_rel_components(&too_deep), None);

        let v2_escape = resolve_linux_cgroup_memory_limit(&root, Some("0::/../outside\n"));
        assert_eq!(v2_escape, None);

        let v1_escape = resolve_linux_cgroup_memory_limit(&root, Some("4:memory:/../../outside\n"));
        assert_eq!(v1_escape, None);

        // Fallback when /proc/self/cgroup is absent still reads root limits cleanly.
        tmp.write("cgroup/memory.max", &format!("{}\n", 48 * GIB));
        assert_eq!(
            resolve_linux_cgroup_memory_limit(&root, None),
            Some(48 * GIB)
        );
    }

    /// Verifies `/proc/self/mountinfo` parsing extracts cgroup2 and v1 memory mounts with unescaping.
    ///
    /// Accepts no arguments. Returns `()` after asserting octal escapes, super-option filtering,
    /// and non-cgroup exclusion. Panics on assertion mismatch.
    #[test]
    fn linux_mountinfo_parses_cgroup2_v1_memory_and_octal_escapes() {
        let mountinfo = "\
28 22 0:25 / /sys/fs/cgroup rw,nosuid,nodev,noexec shared:4 - cgroup2 cgroup2 rw,nsdelegate\n\
29 22 0:26 / /mnt/my\\040cgroup/mem\\011v1 rw - cgroup cgroup rw,memory,cpuacct\n\
30 22 0:27 / /sys/fs/cgroup/cpu rw - cgroup cgroup rw,cpu,cpuacct\n\
31 22 0:28 /kubepods/pod1 /custom/pod\\040cg rw shared:9 - cgroup2 cgroup2 rw\n\
32 22 0:29 /.. /outside/ns rw - cgroup2 cgroup2 rw\n\
33 22 0:30 / /sys/fs/../outside rw - cgroup2 cgroup2 rw\n\
34 22 8:1 / / rw,relatime shared:1 - ext4 /dev/sda1 rw\n";

        let mounts = parse_cgroup_mounts_from_mountinfo(mountinfo);
        assert_eq!(
            mounts,
            vec![
                CgroupMount {
                    kind: CgroupMountKind::V2,
                    mount_root: "/".to_string(),
                    mount_point: "/sys/fs/cgroup".to_string(),
                },
                CgroupMount {
                    kind: CgroupMountKind::V1Memory,
                    mount_root: "/".to_string(),
                    mount_point: "/mnt/my cgroup/mem\tv1".to_string(),
                },
                CgroupMount {
                    kind: CgroupMountKind::V2,
                    mount_root: "/kubepods/pod1".to_string(),
                    mount_point: "/custom/pod cg".to_string(),
                },
            ]
        );
    }

    /// Escapes backslashes and spaces in a filesystem path for synthetic `/proc/self/mountinfo` lines.
    ///
    /// Accepts `path`. Replaces `\` with `\134` and `' '` with `\040` so test fixtures remain valid
    /// even when the repository path contains spaces. Returns the escaped `String`. Cannot fail.
    fn escape_mountinfo_path(path: &Path) -> String {
        path.to_string_lossy()
            .replace('\\', "\\134")
            .replace(' ', "\\040")
    }

    /// Verifies custom cgroup v2 mount point outside `/sys/fs/cgroup` resolves nested limits.
    ///
    /// Accepts no arguments. Returns `()` after asserting the custom cgroup2 mount limit is
    /// returned while ignoring the fallback path. Panics on assertion mismatch.
    #[test]
    fn linux_cgroup_mountinfo_custom_v2_mount_point() {
        let tmp = ProbeTempDir::new("cgroup-mountinfo-custom-v2");
        let fallback_root = tmp.path().join("unused_sys_fs_cgroup");
        let custom_v2 = tmp.path().join("custom_cg2");
        tmp.write("custom_cg2/memory.max", "max\n");
        tmp.write("custom_cg2/work/memory.max", &format!("{}\n", 24 * GIB));
        tmp.write(
            "custom_cg2/work/job1/memory.max",
            &format!("{}\n", 12 * GIB),
        );
        // Fallback path has a decoy value that must not be read when mountinfo lists mounts.
        tmp.write("unused_sys_fs_cgroup/memory.max", &format!("{}\n", 2 * GIB));

        let mountinfo = format!(
            "41 20 0:30 / {} rw,nosuid shared:7 - cgroup2 cgroup2 rw,nsdelegate\n",
            escape_mountinfo_path(&custom_v2)
        );
        let limit = resolve_linux_cgroup_memory_limit_with_mountinfo(
            &fallback_root,
            Some("0::/work/job1\n"),
            Some(&mountinfo),
        );
        assert_eq!(limit, Some(12 * GIB));
    }

    /// Verifies non-root container `mount_root` (`/kubepods/pod1`) maps relative cgroup paths cleanly.
    ///
    /// Accepts no arguments. Returns `()` after asserting both exact-root and nested-child limits
    /// resolve relative to `mount_root`. Panics on assertion mismatch.
    #[test]
    fn linux_cgroup_mountinfo_non_root_container_mount_root() {
        let tmp = ProbeTempDir::new("cgroup-mountinfo-nonroot");
        let fallback_root = tmp.path().join("unused_fallback");
        let pod_mount = tmp.path().join("pod_cg");
        tmp.write("pod_cg/memory.max", &format!("{}\n", 32 * GIB));
        tmp.write("pod_cg/app/memory.max", &format!("{}\n", 10 * GIB));

        let mountinfo = format!(
            "52 20 0:35 /kubepods/pod1 {} rw - cgroup2 cgroup2 rw\n",
            escape_mountinfo_path(&pod_mount)
        );

        // Process at exact mount_root reads mount_point/memory.max directly.
        let exact_limit = resolve_linux_cgroup_memory_limit_with_mountinfo(
            &fallback_root,
            Some("0::/kubepods/pod1\n"),
            Some(&mountinfo),
        );
        assert_eq!(exact_limit, Some(32 * GIB));

        // Process in child sub-cgroup reads mount_point/app/memory.max and walks to mount_point.
        let child_limit = resolve_linux_cgroup_memory_limit_with_mountinfo(
            &fallback_root,
            Some("0::/kubepods/pod1/app\n"),
            Some(&mountinfo),
        );
        assert_eq!(child_limit, Some(10 * GIB));
    }

    /// Verifies custom cgroup v1 `memory` mount point with octal-escaped space (`\040`) resolves.
    ///
    /// Accepts no arguments. Returns `()` after asserting the unescaped custom v1 memory mount
    /// returns the nested container limit. Panics on assertion mismatch.
    #[test]
    fn linux_cgroup_mountinfo_custom_v1_memory_with_octal_space() {
        let tmp = ProbeTempDir::new("cgroup-mountinfo-v1-space");
        let fallback_root = tmp.path().join("unused_fallback");
        let v1_mount = tmp.path().join("my cgroup").join("mem");
        tmp.write(
            "my cgroup/mem/memory.limit_in_bytes",
            "9223372036854771712\n",
        );
        tmp.write(
            "my cgroup/mem/ctr01/memory.limit_in_bytes",
            &format!("{}\n", 6 * GIB),
        );

        let escaped_mount = escape_mountinfo_path(&v1_mount);
        let mountinfo = format!(
            "60 20 0:40 /docker {} rw,nosuid - cgroup cgroup rw,memory\n",
            escaped_mount
        );
        let limit = resolve_linux_cgroup_memory_limit_with_mountinfo(
            &fallback_root,
            Some("4:memory:/docker/ctr01\n"),
            Some(&mountinfo),
        );
        assert_eq!(limit, Some(6 * GIB));
    }

    /// Verifies mounts with unrelated or non-boundary-prefix `mount_root` values are safely skipped.
    ///
    /// Accepts no arguments. Returns `()` after asserting unrelated mounts never pollute the
    /// resolved memory limit and only matching ancestor mounts apply. Panics on assertion mismatch.
    #[test]
    fn linux_cgroup_mountinfo_unrelated_mount_root_safely_skipped() {
        let tmp = ProbeTempDir::new("cgroup-mountinfo-unrelated");
        let fallback_root = tmp.path().join("unused_fallback");
        let unrelated_mount = tmp.path().join("other_pod");
        let prefix_collision_mount = tmp.path().join("pod1_collision");
        let matching_mount = tmp.path().join("pod10_real");

        // Decoy tighter limits on unrelated / partial-component-prefix mounts.
        tmp.write("other_pod/memory.max", &format!("{}\n", GIB));
        tmp.write("pod1_collision/memory.max", &format!("{}\n", 2 * GIB));
        tmp.write("pod10_real/memory.max", &format!("{}\n", 20 * GIB));

        let unrelated_only = format!(
            "70 20 0:41 /other/slice {} rw - cgroup2 cgroup2 rw\n\
             71 20 0:42 /kubepods/pod1 {} rw - cgroup2 cgroup2 rw\n",
            escape_mountinfo_path(&unrelated_mount),
            escape_mountinfo_path(&prefix_collision_mount)
        );
        let skipped = resolve_linux_cgroup_memory_limit_with_mountinfo(
            &fallback_root,
            Some("0::/kubepods/pod10\n"),
            Some(&unrelated_only),
        );
        assert_eq!(skipped, None);

        let with_matching = format!(
            "{unrelated_only}72 20 0:43 /kubepods/pod10 {} rw - cgroup2 cgroup2 rw\n",
            escape_mountinfo_path(&matching_mount)
        );
        let matched = resolve_linux_cgroup_memory_limit_with_mountinfo(
            &fallback_root,
            Some("0::/kubepods/pod10\n"),
            Some(&with_matching),
        );
        assert_eq!(matched, Some(20 * GIB));
    }

    /// Verifies `run_bounded_stdout_command` drains >128 KiB stdout without deadlock and truncates cleanly.
    ///
    /// Accepts no arguments. Returns `()` after asserting exit 0 output is truncated to `max_bytes`.
    /// Panics on assertion mismatch.
    #[cfg(target_os = "linux")]
    #[test]
    fn bounded_stdout_command_drains_large_output_and_truncates() {
        use std::process::Command;
        use std::time::Duration;

        // Pure POSIX sh emitting 163,840 bytes (> 128 KiB) without relying on external tools.
        let script = r#"s="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
s="$s$s$s$s$s$s$s$s"
s="$s$s$s$s$s$s$s$s"
i=0
while [ "$i" -lt 80 ]; do
  printf '%s' "$s"
  i=$((i + 1))
done"#;
        let mut cmd = Command::new("sh");
        cmd.args(["-c", script]);

        let max_bytes = 64 * 1024;
        let out = run_bounded_stdout_command(&mut cmd, Duration::from_secs(3), max_bytes)
            .expect("large stdout command must succeed without deadlocking or SIGPIPE");
        assert_eq!(out.len(), max_bytes);
        assert!(out.bytes().all(|b| b == b'a'));
    }

    /// Verifies `run_bounded_stdout_command` kills a sleeping child promptly at the timeout deadline.
    ///
    /// Accepts no arguments. Returns `()` after asserting `None` is returned well under 1 second.
    /// Panics on assertion mismatch.
    #[cfg(target_os = "linux")]
    #[test]
    fn bounded_stdout_command_kills_sleeping_child_within_timeout() {
        use std::process::Command;
        use std::time::{Duration, Instant};

        let start = Instant::now();
        let mut cmd = Command::new("sleep");
        cmd.arg("5");

        let out = run_bounded_stdout_command(&mut cmd, Duration::from_millis(150), 4096);
        let elapsed = start.elapsed();
        assert!(
            out.is_none(),
            "sleeping child must time out and return None"
        );
        assert!(
            elapsed < Duration::from_secs(1),
            "timed-out child took too long: {elapsed:?}"
        );
    }

    /// Verifies `run_bounded_stdout_command` bounds stdout draining when a grandchild holds stdout open.
    ///
    /// Accepts no arguments. Returns `()` after asserting `None` is returned promptly at the
    /// shared deadline rather than waiting for the 5-second background grandchild. Panics on mismatch.
    #[cfg(target_os = "linux")]
    #[test]
    fn bounded_stdout_command_bounds_grandchild_holding_stdout_open() {
        use std::process::Command;
        use std::time::{Duration, Instant};

        let start = Instant::now();
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "echo ok; (sleep 5) &"]);

        let out = run_bounded_stdout_command(&mut cmd, Duration::from_millis(150), 4096);
        let elapsed = start.elapsed();
        assert!(
            out.is_none(),
            "grandchild keeping stdout open must expire at the shared deadline"
        );
        assert!(
            elapsed < Duration::from_secs(1),
            "grandchild keeping stdout open blocked past deadline: {elapsed:?}"
        );
    }

    /// Verifies `run_bounded_stdout_command` kills a child that closes stdout early and keeps running.
    ///
    /// Accepts no arguments. Returns `()` after asserting `None` is returned promptly without
    /// busy-spinning on `POLLHUP`. Panics on assertion mismatch.
    #[cfg(target_os = "linux")]
    #[test]
    fn bounded_stdout_command_handles_early_stdout_eof_before_exit() {
        use std::process::Command;
        use std::time::{Duration, Instant};

        let start = Instant::now();
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "exec >&-; sleep 5"]);

        let out = run_bounded_stdout_command(&mut cmd, Duration::from_millis(150), 4096);
        let elapsed = start.elapsed();
        assert!(
            out.is_none(),
            "child that closes stdout and sleeps must time out and return None"
        );
        assert!(
            elapsed < Duration::from_secs(1),
            "early-EOF sleeping child took too long: {elapsed:?}"
        );
    }

    /// Verifies heterogeneous multi-GPU hosts intersect hardware precision capabilities independently of PCI order (`709145db5fe2`).
    ///
    /// Accepts no arguments. Classifies `[RTX 5090, RTX 3090]` vs `[RTX 3090, RTX 5090]`,
    /// `[RTX 5090, RTX 4090]` vs `[RTX 4090, RTX 5090]`, and `[RTX 5090, Unknown GPU]` vs
    /// `[Unknown GPU, RTX 5090]`, asserting identical order-independent `supported_hw_quants` and
    /// `compute_ceilings` with neither `NVFP4` nor `FP8` advertised unless every rank supports it.
    /// Panics on assertion mismatch.
    #[test]
    fn mixed_discrete_gpus_intersect_precision_independently_of_order() {
        let make_snapshot = |gpus: Vec<(&str, &str, u64)>| ProbeSnapshot {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            total_ram_bytes: 128 * GIB,
            available_ram_bytes: Some(112 * GIB),
            dmi_product_name: Some("Mixed-GPU Workstation".to_string()),
            nvidia_smi_gpus: gpus
                .into_iter()
                .map(|(name, slot, vram)| (name.to_string(), slot.to_string(), vram))
                .collect(),
            free_disk_bytes: Some(500 * GIB),
            ..ProbeSnapshot::default()
        };

        // 1. RTX 5090 + RTX 3090 in both enumeration orders -> neither NVFP4 nor FP8.
        let p_5090_3090 = classify_hardware_from_snapshot(&make_snapshot(vec![
            ("NVIDIA GeForce RTX 5090", "00000000:01:00.0", 32 * GIB),
            ("NVIDIA GeForce RTX 3090", "00000000:02:00.0", 24 * GIB),
        ]));
        let p_3090_5090 = classify_hardware_from_snapshot(&make_snapshot(vec![
            ("NVIDIA GeForce RTX 3090", "00000000:02:00.0", 24 * GIB),
            ("NVIDIA GeForce RTX 5090", "00000000:01:00.0", 32 * GIB),
        ]));
        assert_eq!(
            p_5090_3090.supported_hw_quants,
            p_3090_5090.supported_hw_quants
        );
        assert!(p_5090_3090.supported_hw_quants.is_empty());
        assert!(!p_5090_3090.supports_hw_quant("NVFP4"));
        assert!(!p_5090_3090.supports_hw_quant("FP8"));
        assert_eq!(p_5090_3090.compute_ceilings, p_3090_5090.compute_ceilings);
        assert_eq!(p_5090_3090.compute_ceilings.fp8_tflops, None);
        assert_eq!(p_5090_3090.compute_ceilings.fp4_tflops, None);
        assert_eq!(p_5090_3090.compute_ceilings.fp16_bf16_tflops, Some(142.0));

        // 2. RTX 5090 + RTX 4090 in both enumeration orders -> common FP8 only, no NVFP4.
        let p_5090_4090 = classify_hardware_from_snapshot(&make_snapshot(vec![
            ("NVIDIA GeForce RTX 5090", "00000000:01:00.0", 32 * GIB),
            ("NVIDIA GeForce RTX 4090", "00000000:02:00.0", 24 * GIB),
        ]));
        let p_4090_5090 = classify_hardware_from_snapshot(&make_snapshot(vec![
            ("NVIDIA GeForce RTX 4090", "00000000:02:00.0", 24 * GIB),
            ("NVIDIA GeForce RTX 5090", "00000000:01:00.0", 32 * GIB),
        ]));
        assert_eq!(p_5090_4090.supported_hw_quants, vec!["FP8".to_string()]);
        assert_eq!(
            p_5090_4090.supported_hw_quants,
            p_4090_5090.supported_hw_quants
        );
        assert!(!p_5090_4090.supports_hw_quant("NVFP4"));
        assert_eq!(p_5090_4090.compute_ceilings, p_4090_5090.compute_ceilings);

        // 3. Known RTX 5090 + unknown discrete GPU in either order -> empty supported_hw_quants.
        let p_known_unknown = classify_hardware_from_snapshot(&make_snapshot(vec![
            ("NVIDIA GeForce RTX 5090", "00000000:01:00.0", 32 * GIB),
            ("NVIDIA Future Prototype GPU", "00000000:02:00.0", 24 * GIB),
        ]));
        let p_unknown_known = classify_hardware_from_snapshot(&make_snapshot(vec![
            ("NVIDIA Future Prototype GPU", "00000000:02:00.0", 24 * GIB),
            ("NVIDIA GeForce RTX 5090", "00000000:01:00.0", 32 * GIB),
        ]));
        assert!(p_known_unknown.supported_hw_quants.is_empty());
        assert_eq!(
            p_known_unknown.supported_hw_quants,
            p_unknown_known.supported_hw_quants
        );
        assert_eq!(
            p_known_unknown.compute_ceilings,
            p_unknown_known.compute_ceilings
        );
    }

    /// Verifies Windows `MemoryStatusEx` ABI layout, RAM conversion helper, `resolve_disk_probe_dir`, and discrete Windows snapshot classification (`V-IC-08`).
    ///
    /// Accepts no arguments. Validates `size_of::<MemoryStatusEx>() == 64`, tests normal, clamped,
    /// and zero-field `windows_memory_status_to_ram_bytes` conversions, exercises
    /// `resolve_disk_probe_dir` across existing dirs, files, missing children, and `None`, and
    /// verifies a Windows host snapshot with `nvidia-smi` RTX 4090 telemetry classifies with
    /// `ProbeConfidence::Exact`. Panics on assertion mismatch.
    #[test]
    fn windows_memory_status_disk_probe_dir_and_discrete_gpu_classification() {
        assert_eq!(
            std::mem::size_of::<MemoryStatusEx>(),
            64,
            "Win32 MEMORYSTATUSEX must match 64-byte ABI layout"
        );

        let normal = MemoryStatusEx {
            dw_length: 64,
            ull_total_phys: 64 * GIB,
            ull_avail_phys: 48 * GIB,
            ..MemoryStatusEx::default()
        };
        assert_eq!(
            windows_memory_status_to_ram_bytes(&normal),
            (64 * GIB, Some(48 * GIB))
        );

        let clamped = MemoryStatusEx {
            dw_length: 64,
            ull_total_phys: 32 * GIB,
            ull_avail_phys: 40 * GIB,
            ..MemoryStatusEx::default()
        };
        assert_eq!(
            windows_memory_status_to_ram_bytes(&clamped),
            (32 * GIB, Some(32 * GIB))
        );

        let zero_avail = MemoryStatusEx {
            dw_length: 64,
            ull_total_phys: 16 * GIB,
            ull_avail_phys: 0,
            ..MemoryStatusEx::default()
        };
        assert_eq!(
            windows_memory_status_to_ram_bytes(&zero_avail),
            (16 * GIB, None)
        );

        let zero_total = MemoryStatusEx::default();
        assert_eq!(windows_memory_status_to_ram_bytes(&zero_total), (0, None));

        // Verify resolve_disk_probe_dir resolves existing dirs, existing files' parents,
        // missing files inside existing parents, and None -> current dir.
        let tmp = ProbeTempDir::new("disk-probe-dir");
        tmp.write("subdir/model.gguf", "stub");
        let sub = tmp.path().join("subdir");
        let file = sub.join("model.gguf");
        let missing_in_sub = sub.join("does-not-exist.gguf");

        assert_eq!(resolve_disk_probe_dir(Some(&sub)), sub);
        assert_eq!(resolve_disk_probe_dir(Some(&file)), sub);
        assert_eq!(resolve_disk_probe_dir(Some(&missing_in_sub)), sub);
        assert!(resolve_disk_probe_dir(None).exists());

        // Verify a Windows snapshot populated from GlobalMemoryStatusEx + GetDiskFreeSpaceExW +
        // nvidia-smi classifies cleanly as a discrete Exact host.
        let (total_ram, avail_ram) = windows_memory_status_to_ram_bytes(&normal);
        let win_snapshot = ProbeSnapshot {
            os: "windows".to_string(),
            arch: "x86_64".to_string(),
            total_ram_bytes: total_ram,
            available_ram_bytes: avail_ram,
            nvidia_smi_gpus: parse_nvidia_smi_csv(
                "NVIDIA GeForce RTX 4090, 00000000:01:00.0, 24576\n",
            ),
            free_disk_bytes: Some(400 * GIB),
            ..ProbeSnapshot::default()
        };
        let profile = classify_hardware_from_snapshot(&win_snapshot);
        assert_eq!(profile.probe_confidence, ProbeConfidence::Exact);
        assert_eq!(profile.free_disk_bytes, Some(400 * GIB));
        assert!(profile.supports_hw_quant("FP8"));
        match profile.memory_topology {
            MemoryTopology::Discrete {
                gpu_ranks,
                host_ram_total_bytes,
                ..
            } => {
                assert_eq!(gpu_ranks.len(), 1);
                assert_eq!(gpu_ranks[0].vram_total_bytes, 24 * GIB);
                assert_eq!(host_ram_total_bytes, 64 * GIB);
            }
            MemoryTopology::Unified { .. } => {
                panic!("Windows RTX 4090 host must classify as Discrete")
            }
        }
    }
}
