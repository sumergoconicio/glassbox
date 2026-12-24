//! Module: glassbox-cli Linux hwmon, powercap, and battery sensor acquisition.
//! File: hardware/linux/sensors.rs.
//! Responsibility: Collect Linux temperature, fan, scoped power/energy, and battery facts while enforcing PCI/DRM anti-wake guards before opening any hwmon attribute.

#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use crate::hardware::FamilyMask;
use crate::hardware::classify::normalize_pci_slot;
use crate::hardware::facts::{
    BatteryFact, FanSensorFact, PowerMeterFact, Provenance, Reading, Reason, TempSensorFact,
};
use crate::hardware::linux::gpu::{SysfsReader, is_device_sleeping};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Instant;

/// Reports whether an hwmon chip name belongs to an AMD SMU / GPU sensor subject to backoff.
///
/// Accepts `chip_name: &str`. Returns `true` for `"amdgpu"` or `"k10temp"` SMU-backed drivers.
/// Performs no I/O and cannot fail.
#[allow(dead_code)]
pub fn is_amd_smu_chip(chip_name: &str) -> bool {
    let lower = chip_name.trim().to_ascii_lowercase();
    lower == "amdgpu" || lower == "amd_energy"
}

/// Classifies an unparsed or sentinel hwmon temperature attribute into [`Reason::NotPresent`]
/// (empty attribute or unpopulated ACPI absolute-zero sentinel `<= -273_000` m°C) vs
/// [`Reason::InvalidData`] (malformed or out-of-range reading).
fn hwmon_temp_unavailable_reason(raw: &str) -> Reason {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed
            .parse::<i64>()
            .is_ok_and(|millic| millic <= -273_000)
    {
        Reason::NotPresent
    } else {
        Reason::InvalidData
    }
}

/// Classifies an empty sysfs numeric attribute as [`Reason::NotPresent`] vs [`Reason::InvalidData`]
/// for malformed non-empty strings.
fn empty_or_invalid_reason(raw: &str) -> Reason {
    if raw.trim().is_empty() {
        Reason::NotPresent
    } else {
        Reason::InvalidData
    }
}

/// Parses a Linux hwmon millidegree Celsius reading into degrees Celsius.
///
/// Accepts `raw`. Validates finite range `-100.0..=250.0` °C and returns `Some(celsius)` or `None`
/// on malformed or out-of-range input. Performs no I/O and cannot fail.
pub fn parse_hwmon_temp_millic(raw: &str) -> Option<f64> {
    let millic = raw.trim().parse::<i64>().ok()?;
    let celsius = (millic as f64) / 1000.0;
    if celsius.is_finite() && (-100.0..=250.0).contains(&celsius) {
        Some(celsius)
    } else {
        None
    }
}

/// Parses a Linux hwmon fan speed reading in RPM, preserving genuine zero (`0.0`).
///
/// Accepts `raw`. Returns `Some(rpm)` for valid non-negative finite RPM values (including `0.0`),
/// or `None` for negative or malformed input. Performs no I/O and cannot fail.
pub fn parse_hwmon_fan_rpm(raw: &str) -> Option<f64> {
    let rpm_u = raw.trim().parse::<u64>().ok()?;
    let rpm = rpm_u as f64;
    if rpm.is_finite() { Some(rpm) } else { None }
}

/// Parses a Linux hwmon power reading in microwatts into watts, preserving genuine zero (`0.0`).
///
/// Accepts `raw`. Returns `Some(watts)` for valid non-negative finite microwatt inputs,
/// or `None` on malformed input. Performs no I/O and cannot fail.
pub fn parse_hwmon_power_microwatts(raw: &str) -> Option<f64> {
    let uw = raw.trim().parse::<u64>().ok()?;
    let watts = (uw as f64) / 1_000_000.0;
    if watts.is_finite() { Some(watts) } else { None }
}

/// Checks whether a `hwmonN` chip is bound to a sleeping PCI/DRM GPU BEFORE reading any sensor file.
///
/// Accepts `reader`, `hwmon_dir`, and `sleeping_pci_slots`. Resolves `hwmonN/device` symlink and
/// canonical path, checks membership in `sleeping_pci_slots`, and inspects
/// `device/power/runtime_status` and `device/power_state`. Returns `true` if the backing device is
/// sleeping so callers skip opening `temp*_input`, `fan*_input`, and `power*` attributes.
pub fn is_hwmon_backing_device_sleeping(
    reader: &dyn SysfsReader,
    hwmon_dir: &Path,
    sleeping_pci_slots: &BTreeSet<String>,
) -> bool {
    let dev_link = hwmon_dir.join("device");
    let linked_target = reader.read_link(&dev_link);
    let canonical = reader.canonicalize(&dev_link);

    // Check symlink basename and any PCI slot component in canonical ancestry against sleeping slots.
    if let Some(target) = &linked_target
        && let Some(name) = target.file_name().and_then(|n| n.to_str())
    {
        let norm = normalize_pci_slot(name);
        if sleeping_pci_slots.contains(&norm) {
            return true;
        }
    }
    if let Some(canon) = &canonical {
        for comp in canon.iter().filter_map(|c| c.to_str()) {
            if comp.matches(':').count() == 2 && comp.contains('.') {
                let norm = normalize_pci_slot(comp);
                if sleeping_pci_slots.contains(&norm) {
                    return true;
                }
            }
        }
    }

    // Directly inspect runtime_status / power_state on the backing device if readable.
    let check_dir = canonical.as_deref().unwrap_or(&dev_link);
    let runtime_status = reader.read_text(&check_dir.join("power/runtime_status"));
    let power_state = reader.read_text(&check_dir.join("power_state"));
    is_device_sleeping(runtime_status.as_deref(), power_state.as_deref())
}

/// Result returned by [`collect_linux_sensors_with_reader`].
#[derive(Debug, Clone, Default)]
pub struct LinuxSensorCollection {
    /// Collected temperature sensors.
    pub temps: Vec<TempSensorFact>,
    /// Collected fan tachometer sensors.
    pub fans: Vec<FanSensorFact>,
    /// Collected scoped power and energy meters.
    pub power_meters: Vec<PowerMeterFact>,
    /// Collected battery facts.
    pub batteries: Vec<BatteryFact>,
    /// Truncated sensor families (`"temp"`, `"fan"`, `"power"`, `"battery"`).
    pub truncated_families: Vec<String>,
}

/// Collects Linux hwmon, powercap, and battery sensor telemetry using an injectable [`SysfsReader`].
///
/// Accepts `reader`, `sleeping_pci_slots`, `families`, `at_unix_ms`, and `deadline`.
/// Pre-checks every `hwmon` backing device against `sleeping_pci_slots` and sysfs power state
/// BEFORE opening any sensor attribute file; marks sleeping chips with [`Reason::GpuSleeping`]
/// with zero sensor file opens. Marks nested powercap subdomains (`nested = true`) so callers
/// never double-sum package and subdomain power. Returns [`LinuxSensorCollection`].
pub fn collect_linux_sensors_with_reader(
    reader: &dyn SysfsReader,
    sleeping_pci_slots: &BTreeSet<String>,
    families: &FamilyMask,
    at_unix_ms: u64,
    deadline: Instant,
) -> LinuxSensorCollection {
    let mut out = LinuxSensorCollection::default();

    let need_hwmon = families.temp || families.fan || families.power;
    if need_hwmon && Instant::now() < deadline {
        collect_hwmon_sensors(
            reader,
            sleeping_pci_slots,
            families,
            at_unix_ms,
            deadline,
            &mut out,
        );
    }

    if families.power && Instant::now() < deadline {
        collect_powercap_meters(reader, at_unix_ms, deadline, &mut out);
    }

    if families.battery && Instant::now() < deadline {
        collect_batteries(reader, at_unix_ms, deadline, &mut out);
    }

    out
}

/// Builds [`Reason::GpuSleeping`] sensor placeholders for a sleeping hwmon chip with ZERO file I/O.
///
/// Accepts `chip_dir_name`, `families`, and `at_unix_ms`. Returns [`LinuxSensorCollection`].
/// Performs no I/O and cannot fail.
pub fn make_sleeping_hwmon_facts(
    chip_dir_name: &str,
    families: &FamilyMask,
    at_unix_ms: u64,
) -> LinuxSensorCollection {
    let mut out = LinuxSensorCollection::default();
    let prov = Provenance::observed("sysfs:hwmon", at_unix_ms);
    if families.temp {
        out.temps.push(TempSensorFact {
            entity_id: format!("temp:{chip_dir_name}"),
            label: format!("{chip_dir_name} (sleeping GPU)"),
            chip: chip_dir_name.to_string(),
            temp_c: Reading::unavailable(Reason::GpuSleeping, prov.clone()),
        });
    }
    if families.fan {
        out.fans.push(FanSensorFact {
            entity_id: format!("fan:{chip_dir_name}"),
            label: format!("{chip_dir_name} (sleeping GPU)"),
            chip: chip_dir_name.to_string(),
            rpm: Reading::unavailable(Reason::GpuSleeping, prov.clone()),
        });
    }
    if families.power {
        out.power_meters.push(PowerMeterFact {
            entity_id: format!("power:{chip_dir_name}"),
            label: format!("{chip_dir_name} (sleeping GPU)"),
            scope: "gpu".to_string(),
            nested: true,
            watts: Reading::unavailable(Reason::GpuSleeping, prov.clone()),
            energy_uj: Reading::unavailable(Reason::GpuSleeping, prov),
            max_energy_range_uj: None,
        });
    }
    out
}

/// Constant POSIX `/bin/sh` out-of-process hwmon reader script invoked strictly via
/// `HelperSupervisor::run_helper` (isolated `setpgid(0, 0)` child, `<= 2s` deadline, `SIGKILL` +
/// `waitpid` reap, `<= 64 KiB` stdout cap). Uses shell builtins only and re-checks PCI/DRM sleep
/// state BEFORE opening any `temp*`/`fan*`/`power*` attribute.
pub const HWMON_CHIP_HELPER_SCRIPT: &str = r#"set -u
CHIP_DIR="$1"
WANT_T="$2"
WANT_F="$3"
WANT_P="$4"
[ -d "$CHIP_DIR" ] || exit 0
if [ -r "$CHIP_DIR/device/power/runtime_status" ]; then
  RS=""
  read -r RS < "$CHIP_DIR/device/power/runtime_status" 2>/dev/null || true
  case "$RS" in suspended|suspending) printf 'SLEEPING\n'; exit 0 ;; esac
fi
if [ -r "$CHIP_DIR/device/power_state" ]; then
  PS=""
  read -r PS < "$CHIP_DIR/device/power_state" 2>/dev/null || true
  case "$PS" in D3*|D2|D1|unknown) printf 'SLEEPING\n'; exit 0 ;; esac
fi
if [ -r "$CHIP_DIR/name" ]; then
  CN=""
  read -r CN < "$CHIP_DIR/name" 2>/dev/null || true
  [ -n "$CN" ] && printf 'NAME %s\n' "$CN"
fi
if [ "$WANT_T" = "1" ]; then
  for f in "$CHIP_DIR"/temp*_input; do
    [ -e "$f" ] || continue
    base=${f##*/}
    pfx=${base%_input}
    val=""
    if read -r val < "$f" 2>/dev/null || [ -n "$val" ]; then
      printf 'TEMP %s %s\n' "$pfx" "$val"
    fi
    if [ -r "$CHIP_DIR/${pfx}_label" ]; then
      lbl=""
      read -r lbl < "$CHIP_DIR/${pfx}_label" 2>/dev/null || true
      [ -n "$lbl" ] && printf 'TEMPL %s %s\n' "$pfx" "$lbl"
    fi
  done
fi
if [ "$WANT_F" = "1" ]; then
  for f in "$CHIP_DIR"/fan*_input; do
    [ -e "$f" ] || continue
    base=${f##*/}
    pfx=${base%_input}
    val=""
    if read -r val < "$f" 2>/dev/null || [ -n "$val" ]; then
      printf 'FAN %s %s\n' "$pfx" "$val"
    fi
    if [ -r "$CHIP_DIR/${pfx}_label" ]; then
      lbl=""
      read -r lbl < "$CHIP_DIR/${pfx}_label" 2>/dev/null || true
      [ -n "$lbl" ] && printf 'FANL %s %s\n' "$pfx" "$lbl"
    fi
  done
fi
if [ "$WANT_P" = "1" ]; then
  for f in "$CHIP_DIR"/power*_average "$CHIP_DIR"/power*_input; do
    [ -e "$f" ] || continue
    base=${f##*/}
    pfx=${base%_average}
    pfx=${pfx%_input}
    val=""
    if read -r val < "$f" 2>/dev/null || [ -n "$val" ]; then
      printf 'PWR %s %s\n' "$pfx" "$val"
    fi
    if [ -r "$CHIP_DIR/${pfx}_label" ]; then
      lbl=""
      read -r lbl < "$CHIP_DIR/${pfx}_label" 2>/dev/null || true
      [ -n "$lbl" ] && printf 'PWRL %s %s\n' "$pfx" "$lbl"
    fi
  done
fi
"#;

/// Parses bounded stdout produced by [`HWMON_CHIP_HELPER_SCRIPT`] into [`LinuxSensorCollection`].
///
/// Accepts `chip_dir_name`, `stdout`, `families`, and `at_unix_ms`. Handles `SLEEPING` markers
/// cleanly and validates every temperature, fan RPM, and microwatt power reading with the same
/// pure parsers as [`collect_linux_hwmon_chip_with_reader`]. Performs no I/O and cannot panic.
pub fn parse_hwmon_helper_output(
    chip_dir_name: &str,
    stdout: &[u8],
    families: &FamilyMask,
    at_unix_ms: u64,
) -> LinuxSensorCollection {
    let text = String::from_utf8_lossy(stdout);
    let mut chip_name = chip_dir_name.to_string();
    let mut temp_vals: BTreeMap<String, String> = BTreeMap::new();
    let mut temp_labels: BTreeMap<String, String> = BTreeMap::new();
    let mut fan_vals: BTreeMap<String, String> = BTreeMap::new();
    let mut fan_labels: BTreeMap<String, String> = BTreeMap::new();
    let mut pwr_vals: BTreeMap<String, String> = BTreeMap::new();
    let mut pwr_labels: BTreeMap<String, String> = BTreeMap::new();

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line == "SLEEPING" {
            return make_sleeping_hwmon_facts(chip_dir_name, families, at_unix_ms);
        }
        if let Some(name) = line.strip_prefix("NAME ") {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                chip_name = trimmed.to_string();
            }
            continue;
        }
        let Some((tag, rest)) = line.split_once(' ') else {
            continue;
        };
        let Some((pfx, val)) = rest.split_once(' ') else {
            continue;
        };
        let pfx = pfx.trim().to_string();
        let val = val.trim().to_string();
        if pfx.is_empty() || val.is_empty() {
            continue;
        }
        match tag {
            "TEMP" => {
                temp_vals.entry(pfx).or_insert(val);
            }
            "TEMPL" => {
                temp_labels.entry(pfx).or_insert(val);
            }
            "FAN" => {
                fan_vals.entry(pfx).or_insert(val);
            }
            "FANL" => {
                fan_labels.entry(pfx).or_insert(val);
            }
            "PWR" => {
                pwr_vals.entry(pfx).or_insert(val);
            }
            "PWRL" => {
                pwr_labels.entry(pfx).or_insert(val);
            }
            _ => {}
        }
    }

    let mut out = LinuxSensorCollection::default();
    let prov = Provenance::observed("sysfs:hwmon:supervised", at_unix_ms);

    if families.temp {
        for (pfx, raw) in temp_vals {
            let label = temp_labels
                .get(&pfx)
                .cloned()
                .unwrap_or_else(|| format!("{chip_name}:{pfx}"));
            let reading = match parse_hwmon_temp_millic(&raw) {
                Some(val) => Reading::available(val, prov.clone()),
                None => Reading::unavailable(hwmon_temp_unavailable_reason(&raw), prov.clone()),
            };
            out.temps.push(TempSensorFact {
                entity_id: format!("temp:{chip_dir_name}:{pfx}"),
                label,
                chip: chip_name.clone(),
                temp_c: reading,
            });
        }
    }

    if families.fan {
        for (pfx, raw) in fan_vals {
            let label = fan_labels
                .get(&pfx)
                .cloned()
                .unwrap_or_else(|| format!("{chip_name}:{pfx}"));
            let reading = match parse_hwmon_fan_rpm(&raw) {
                Some(val) => Reading::available(val, prov.clone()),
                None => Reading::unavailable(empty_or_invalid_reason(&raw), prov.clone()),
            };
            out.fans.push(FanSensorFact {
                entity_id: format!("fan:{chip_dir_name}:{pfx}"),
                label,
                chip: chip_name.clone(),
                rpm: reading,
            });
        }
    }

    if families.power {
        for (pfx, raw) in pwr_vals {
            let label = pwr_labels
                .get(&pfx)
                .cloned()
                .unwrap_or_else(|| format!("{chip_name}:{pfx}"));
            let watts = match parse_hwmon_power_microwatts(&raw) {
                Some(val) => Reading::available(val, prov.clone()),
                None => Reading::unavailable(empty_or_invalid_reason(&raw), prov.clone()),
            };
            out.power_meters.push(PowerMeterFact {
                entity_id: format!("power:{chip_dir_name}:{pfx}"),
                label,
                scope: "device".to_string(),
                nested: true,
                watts,
                energy_uj: Reading::unavailable(Reason::NotPresent, prov.clone()),
                max_energy_range_uj: None,
            });
        }
    }

    out
}

/// Collects sensor readings from ONE `/sys/class/hwmon/<chip_dir_name>` directory, honoring the
/// anti-wake sleep gate before opening any attribute.
pub fn collect_linux_hwmon_chip_with_reader(
    reader: &dyn SysfsReader,
    chip_dir_name: &str,
    sleeping_pci_slots: &BTreeSet<String>,
    families: &FamilyMask,
    at_unix_ms: u64,
    deadline: Instant,
) -> LinuxSensorCollection {
    let mut out = LinuxSensorCollection::default();
    let prov = Provenance::observed("sysfs:hwmon", at_unix_ms);
    let chip_path = Path::new("/sys/class/hwmon").join(chip_dir_name);

    // ANTI-WAKE GATE: check backing PCI/DRM sleep state BEFORE listing or opening any hwmon files.
    if is_hwmon_backing_device_sleeping(reader, &chip_path, sleeping_pci_slots) {
        return make_sleeping_hwmon_facts(chip_dir_name, families, at_unix_ms);
    }

    let chip_name = reader
        .read_text(&chip_path.join("name"))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| chip_dir_name.to_string());

    let (attrs, _) = reader.read_dir_names(&chip_path);

    for attr in &attrs {
        if Instant::now() >= deadline {
            break;
        }
        if families.temp
            && let Some(prefix) = attr.strip_suffix("_input")
            && prefix.starts_with("temp")
        {
            let label = reader
                .read_text(&chip_path.join(format!("{prefix}_label")))
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("{chip_name}:{prefix}"));
            let reading = match reader.read_text(&chip_path.join(attr)) {
                Some(raw) => match parse_hwmon_temp_millic(&raw) {
                    Some(val) => Reading::available(val, prov.clone()),
                    None => Reading::unavailable(hwmon_temp_unavailable_reason(&raw), prov.clone()),
                },
                None => Reading::unavailable(Reason::NotPresent, prov.clone()),
            };
            out.temps.push(TempSensorFact {
                entity_id: format!("temp:{chip_dir_name}:{prefix}"),
                label,
                chip: chip_name.clone(),
                temp_c: reading,
            });
        } else if families.fan
            && let Some(prefix) = attr.strip_suffix("_input")
            && prefix.starts_with("fan")
        {
            let label = reader
                .read_text(&chip_path.join(format!("{prefix}_label")))
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("{chip_name}:{prefix}"));
            let reading = match reader.read_text(&chip_path.join(attr)) {
                Some(raw) => match parse_hwmon_fan_rpm(&raw) {
                    Some(val) => Reading::available(val, prov.clone()),
                    None => Reading::unavailable(empty_or_invalid_reason(&raw), prov.clone()),
                },
                None => Reading::unavailable(Reason::NotPresent, prov.clone()),
            };
            out.fans.push(FanSensorFact {
                entity_id: format!("fan:{chip_dir_name}:{prefix}"),
                label,
                chip: chip_name.clone(),
                rpm: reading,
            });
        } else if families.power
            && let Some(prefix) = attr
                .strip_suffix("_average")
                .or_else(|| attr.strip_suffix("_input"))
            && prefix.starts_with("power")
        {
            // Avoid emitting duplicate entries when both powerN_average and powerN_input exist.
            let entity_id = format!("power:{chip_dir_name}:{prefix}");
            if out.power_meters.iter().any(|m| m.entity_id == entity_id) {
                continue;
            }
            let label = reader
                .read_text(&chip_path.join(format!("{prefix}_label")))
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("{chip_name}:{prefix}"));
            let watts = match reader.read_text(&chip_path.join(attr)) {
                Some(raw) => match parse_hwmon_power_microwatts(&raw) {
                    Some(val) => Reading::available(val, prov.clone()),
                    None => Reading::unavailable(empty_or_invalid_reason(&raw), prov.clone()),
                },
                None => Reading::unavailable(Reason::NotPresent, prov.clone()),
            };
            out.power_meters.push(PowerMeterFact {
                entity_id,
                label,
                scope: "device".to_string(),
                nested: true,
                watts,
                energy_uj: Reading::unavailable(Reason::NotPresent, prov.clone()),
                max_energy_range_uj: None,
            });
        }
    }

    out
}

/// Scans `/sys/class/hwmon` with pre-open sleep gating for temperature, fan, and power attributes.
///
/// Accepts `reader`, `sleeping_pci_slots`, `families`, `at_unix_ms`, `deadline`, and mutable `out`.
/// Populates `out.temps`, `out.fans`, and `out.power_meters`. Never opens sensor files belonging
/// to a sleeping PCI/DRM GPU.
fn collect_hwmon_sensors(
    reader: &dyn SysfsReader,
    sleeping_pci_slots: &BTreeSet<String>,
    families: &FamilyMask,
    at_unix_ms: u64,
    deadline: Instant,
    out: &mut LinuxSensorCollection,
) {
    let (chips, trunc) = reader.read_dir_names(Path::new("/sys/class/hwmon"));
    if trunc {
        out.truncated_families.push("hwmon".to_string());
    }

    for chip_dir_name in chips {
        if Instant::now() >= deadline {
            break;
        }
        let chip_col = collect_linux_hwmon_chip_with_reader(
            reader,
            &chip_dir_name,
            sleeping_pci_slots,
            families,
            at_unix_ms,
            deadline,
        );
        out.temps.extend(chip_col.temps);
        out.fans.extend(chip_col.fans);
        out.power_meters.extend(chip_col.power_meters);
    }
}

/// Scans `/sys/class/powercap` for RAPL/domain energy counters and marks nested subdomains.
///
/// Accepts `reader`, `at_unix_ms`, `deadline`, and mutable `out`.
/// Marks subdomains (`intel-rapl:N:M`) as `nested = true` and marks package meters as `nested = true`
/// whenever a whole-system `psys` meter is present so top-level power sums never double-count.
pub fn collect_powercap_meters(
    reader: &dyn SysfsReader,
    at_unix_ms: u64,
    deadline: Instant,
    out: &mut LinuxSensorCollection,
) {
    let (zones, trunc) = reader.read_dir_names(Path::new("/sys/class/powercap"));
    if trunc {
        out.truncated_families.push("power".to_string());
    }

    let prov = Provenance::observed("sysfs:powercap", at_unix_ms);
    let mut cap_meters: Vec<PowerMeterFact> = Vec::new();
    let mut has_system_psys = false;

    for zone in zones {
        if Instant::now() >= deadline {
            break;
        }
        // Skip controller root directories that have no `energy_uj` (for example `intel-rapl`).
        if !zone.contains(':') {
            continue;
        }
        let zone_dir = Path::new("/sys/class/powercap").join(&zone);
        let label = reader
            .read_text(&zone_dir.join("name"))
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| zone.clone());

        let is_psys = label.eq_ignore_ascii_case("psys");
        let colon_count = zone.matches(':').count();
        let (scope, nested) = if is_psys {
            has_system_psys = true;
            ("system".to_string(), false)
        } else if colon_count >= 2 {
            ("subdomain".to_string(), true)
        } else {
            ("package".to_string(), false)
        };

        let energy_uj = match reader.read_text(&zone_dir.join("energy_uj")) {
            Some(raw) => match raw.trim().parse::<u64>() {
                Ok(val) => Reading::available(val, prov.clone().with_scope(scope.clone())),
                Err(_) => Reading::unavailable(empty_or_invalid_reason(&raw), prov.clone()),
            },
            None => Reading::unavailable(Reason::PermissionDenied, prov.clone()),
        };

        let max_energy_range_uj = reader
            .read_text(&zone_dir.join("max_energy_range_uj"))
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&v| v > 0);

        cap_meters.push(PowerMeterFact {
            entity_id: format!("powercap:{zone}"),
            label,
            scope,
            nested,
            watts: Reading::unavailable(Reason::InsufficientSamples, prov.clone()),
            energy_uj,
            max_energy_range_uj,
        });
    }

    if has_system_psys {
        for meter in &mut cap_meters {
            if meter.scope == "package" {
                meter.nested = true;
            }
        }
    }

    out.power_meters.extend(cap_meters);
}

/// Scans `/sys/class/power_supply` for Linux battery devices, preserving genuine zeros and signed flow.
///
/// Accepts `reader`, `at_unix_ms`, `deadline`, and mutable `out`.
/// Reads `capacity`, `status`, `cycle_count`, energy/charge health ratios, and signed `power_now`
/// (falling back to computed `voltage_now * current_now` labeled [`crate::hardware::MetricClass::Derived`]).
fn collect_batteries(
    reader: &dyn SysfsReader,
    at_unix_ms: u64,
    deadline: Instant,
    out: &mut LinuxSensorCollection,
) {
    let (entries, trunc) = reader.read_dir_names(Path::new("/sys/class/power_supply"));
    if trunc {
        out.truncated_families.push("battery".to_string());
    }

    let prov = Provenance::observed("sysfs:power_supply", at_unix_ms);

    for name in entries {
        if Instant::now() >= deadline {
            break;
        }
        let dir = Path::new("/sys/class/power_supply").join(&name);
        let supply_type = reader
            .read_text(&dir.join("type"))
            .map(|s| s.trim().to_string());
        if !supply_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("battery"))
        {
            continue;
        }

        let capacity_pct = match reader.read_text(&dir.join("capacity")) {
            Some(raw) => match raw.trim().parse::<u64>() {
                Ok(pct) if pct <= 100 => Reading::available(pct as f64, prov.clone()),
                _ => Reading::unavailable(empty_or_invalid_reason(&raw), prov.clone()),
            },
            None => Reading::unavailable(Reason::NotPresent, prov.clone()),
        };

        let status_str = reader
            .read_text(&dir.join("status"))
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let is_discharging = status_str
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case("discharging"));
        let status = match status_str {
            Some(s) => Reading::available(s, prov.clone()),
            None => Reading::unavailable(Reason::NotPresent, prov.clone()),
        };

        let cycle_count = match reader.read_text(&dir.join("cycle_count")) {
            Some(raw) => match raw.trim().parse::<u64>() {
                Ok(cycles) => Reading::available(cycles, prov.clone()),
                Err(_) => Reading::unavailable(empty_or_invalid_reason(&raw), prov.clone()),
            },
            None => Reading::unavailable(Reason::NotPresent, prov.clone()),
        };

        // Health from matched energy_full/energy_full_design or charge_full/charge_full_design.
        let health_pct = {
            let energy_pair = (
                reader
                    .read_text(&dir.join("energy_full"))
                    .and_then(|s| s.trim().parse::<u64>().ok()),
                reader
                    .read_text(&dir.join("energy_full_design"))
                    .and_then(|s| s.trim().parse::<u64>().ok()),
            );
            let charge_pair = (
                reader
                    .read_text(&dir.join("charge_full"))
                    .and_then(|s| s.trim().parse::<u64>().ok()),
                reader
                    .read_text(&dir.join("charge_full_design"))
                    .and_then(|s| s.trim().parse::<u64>().ok()),
            );
            let ratio = match energy_pair {
                (Some(full), Some(design)) if design > 0 => {
                    Some((full as f64 / design as f64) * 100.0)
                }
                _ => match charge_pair {
                    (Some(full), Some(design)) if design > 0 => {
                        Some((full as f64 / design as f64) * 100.0)
                    }
                    _ => None,
                },
            };
            match ratio {
                Some(pct) if pct.is_finite() => {
                    Reading::available(pct, Provenance::derived("sysfs:power_supply", at_unix_ms))
                }
                _ => Reading::unavailable(Reason::NotPresent, prov.clone()),
            }
        };

        // Signed power flow: direct power_now (uW) or computed voltage_now (uV) * current_now (uA).
        let power_w = if let Some(raw_pw) = reader.read_text(&dir.join("power_now")) {
            match raw_pw.trim().parse::<i64>() {
                Ok(uw) => {
                    let mut watts = (uw as f64) / 1_000_000.0;
                    if is_discharging && watts > 0.0 {
                        watts = -watts;
                    }
                    if watts.is_finite() {
                        Reading::available(watts, prov.clone())
                    } else {
                        Reading::unavailable(Reason::InvalidData, prov.clone())
                    }
                }
                Err(_) => Reading::unavailable(empty_or_invalid_reason(&raw_pw), prov.clone()),
            }
        } else if let (Some(raw_v), Some(raw_i)) = (
            reader.read_text(&dir.join("voltage_now")),
            reader.read_text(&dir.join("current_now")),
        ) {
            if raw_v.trim().is_empty() || raw_i.trim().is_empty() {
                Reading::unavailable(Reason::NotPresent, prov.clone())
            } else {
                match (raw_v.trim().parse::<i64>(), raw_i.trim().parse::<i64>()) {
                    (Ok(uv), Ok(ua)) => {
                        let mut watts = ((uv as f64) * (ua as f64)) / 1_000_000_000_000.0;
                        if is_discharging && watts > 0.0 {
                            watts = -watts;
                        }
                        if watts.is_finite() {
                            Reading::available(
                                watts,
                                Provenance::derived("sysfs:power_supply:computed", at_unix_ms),
                            )
                        } else {
                            Reading::unavailable(Reason::InvalidData, prov.clone())
                        }
                    }
                    _ => Reading::unavailable(Reason::InvalidData, prov.clone()),
                }
            }
        } else {
            Reading::unavailable(Reason::NotPresent, prov.clone())
        };

        out.batteries.push(BatteryFact {
            entity_id: format!("battery:{name}"),
            name,
            capacity_pct,
            status,
            power_w,
            health_pct,
            cycle_count,
        });
    }
}
