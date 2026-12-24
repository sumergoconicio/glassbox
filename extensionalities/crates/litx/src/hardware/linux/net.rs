//! Module: glassbox-cli Linux network interface and RDMA acquisition.
//! File: hardware/linux/net.rs.
//! Responsibility: Parse local routes, interface addresses, sysfs link speeds, traffic counters, and RoCE/InfiniBand RDMA ports passively with zero network egress.

#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use crate::hardware::classify::{classify_net_interface, validate_link_speed_mbps};
use crate::hardware::facts::{NetInterfaceFact, Provenance, RdmaPortFact, Reading, Reason};
use crate::hardware::linux::gpu::SysfsReader;
use std::collections::BTreeMap;
use std::net::Ipv6Addr;
use std::path::Path;
use std::time::Instant;

/// Parses Linux `/proc/net/route` to find the lowest-metric default IPv4 gateway `(iface, ip)`.
///
/// Accepts raw `/proc/net/route` text. Selects rows with destination `00000000`, mask `00000000`,
/// `RTF_UP | RTF_GATEWAY` (`0x3`) flags, and a non-zero gateway, decoding the little-endian hex
/// address into dotted-quad notation. Returns `Some((iface, gateway_v4))` or `None`.
/// Performs no I/O and cannot fail.
pub fn parse_proc_net_route_default_gw(content: &str) -> Option<(String, String)> {
    let mut best: Option<(u64, String, String)> = None;

    for line in content.lines().skip(1) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 8 {
            continue;
        }
        let iface = fields[0];
        let dest = fields[1];
        let gw_hex = fields[2];
        let flags_hex = fields[3];
        let metric_str = fields[6];
        let mask = fields[7];

        if dest != "00000000" || mask != "00000000" || gw_hex == "00000000" {
            continue;
        }
        let Ok(flags) = u32::from_str_radix(flags_hex, 16) else {
            continue;
        };
        if (flags & 0x3) != 0x3 {
            continue;
        }
        let Ok(gw_u32) = u32::from_str_radix(gw_hex, 16) else {
            continue;
        };
        let metric = metric_str.parse::<u64>().unwrap_or(u64::MAX);
        let octets = gw_u32.to_le_bytes();
        let gw_ip = format!("{}.{}.{}.{}", octets[0], octets[1], octets[2], octets[3]);

        if best.as_ref().is_none_or(|(m, _, _)| metric < *m) {
            best = Some((metric, iface.to_string(), gw_ip));
        }
    }

    best.map(|(_, iface, gw)| (iface, gw))
}

/// Decodes a 32-character hexadecimal Linux `/proc/net/ipv6_route` address into canonical IPv6 text.
///
/// Accepts `hex` (32 ASCII hex digits). Returns `Some(canonical_ipv6)` or `None` if malformed.
/// Performs no I/O and cannot fail.
fn parse_hex_ipv6(hex: &str) -> Option<String> {
    if hex.len() != 32 {
        return None;
    }
    let mut bytes = [0u8; 16];
    for (idx, slot) in bytes.iter_mut().enumerate() {
        let start = idx * 2;
        *slot = u8::from_str_radix(&hex[start..start + 2], 16).ok()?;
    }
    Some(Ipv6Addr::from(bytes).to_string())
}

/// Parses Linux `/proc/net/ipv6_route` to find the lowest-metric default IPv6 gateway `(iface, ip)`.
///
/// Accepts raw `/proc/net/ipv6_route` text. Selects rows with destination all-zeros, prefix `00`,
/// `RTF_UP` (`0x1`) flag, and a non-zero next hop. Returns `Some((iface, gateway_v6))` or `None`.
/// Performs no I/O and cannot fail.
pub fn parse_proc_net_ipv6_route_default_gw(content: &str) -> Option<(String, String)> {
    const ZERO_V6: &str = "00000000000000000000000000000000";
    let mut best: Option<(u64, String, String)> = None;

    for line in content.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 10 {
            continue;
        }
        let dest = fields[0];
        let dest_prefix = fields[1];
        let next_hop = fields[4];
        let metric_hex = fields[5];
        let flags_hex = fields[8];
        let iface = fields[9];

        if dest != ZERO_V6 || dest_prefix != "00" || next_hop == ZERO_V6 {
            continue;
        }
        let Ok(flags) = u32::from_str_radix(flags_hex, 16) else {
            continue;
        };
        if (flags & 0x1) == 0 {
            continue;
        }
        let Some(gw_ip) = parse_hex_ipv6(next_hop) else {
            continue;
        };
        let metric = u64::from_str_radix(metric_hex, 16).unwrap_or(u64::MAX);
        if best.as_ref().is_none_or(|(m, _, _)| metric < *m) {
            best = Some((metric, iface.to_string(), gw_ip));
        }
    }

    best.map(|(_, iface, gw)| (iface, gw))
}

/// Parses Linux `/proc/net/dev` cumulative `(rx_bytes, tx_bytes)` counters per interface.
///
/// Accepts raw `/proc/net/dev` text. Returns `BTreeMap<iface, (rx_bytes, tx_bytes)>`, preserving
/// genuine zero counters. Performs no I/O and cannot fail.
pub fn parse_proc_net_dev(content: &str) -> BTreeMap<String, (u64, u64)> {
    let mut out = BTreeMap::new();
    for line in content.lines().skip(2) {
        let Some((raw_iface, rest)) = line.split_once(':') else {
            continue;
        };
        let iface = raw_iface.trim();
        if iface.is_empty() {
            continue;
        }
        let cols: Vec<&str> = rest.split_whitespace().collect();
        if cols.len() < 9 {
            continue;
        }
        if let (Ok(rx_bytes), Ok(tx_bytes)) = (cols[0].parse::<u64>(), cols[8].parse::<u64>()) {
            out.insert(iface.to_string(), (rx_bytes, tx_bytes));
        }
    }
    out
}

/// Parses a Linux RDMA port `state` file (such as `"4: ACTIVE"`) into `(state_name, active)`.
///
/// Accepts `raw`. Extracts the textual token after `':'` (or the whole trimmed string) and sets
/// `active = true` only when it equals `"ACTIVE"` (case-insensitive). Returns `(String, bool)`.
/// Performs no I/O and cannot fail.
pub fn parse_rdma_port_state(raw: &str) -> (String, bool) {
    let trimmed = raw.trim();
    let label = trimmed
        .split_once(':')
        .map(|(_, rhs)| rhs.trim())
        .unwrap_or(trimmed);
    let normalized = if label.is_empty() {
        "UNKNOWN".to_string()
    } else {
        label.to_ascii_uppercase()
    };
    let active = normalized == "ACTIVE";
    (normalized, active)
}

/// Parses a Linux RDMA port `rate` file (such as `"200 Gb/sec (2X NDR)"`) into Gb/s.
///
/// Accepts `raw`. Parses the leading finite positive floating-point number and converts Mb/sec
/// when present. Returns `Some(gbps)` or `None` when malformed or non-positive.
/// Performs no I/O and cannot fail.
pub fn parse_rdma_port_rate_gbps(raw: &str) -> Option<f64> {
    let mut parts = raw.split_whitespace();
    let val = parts.next()?.parse::<f64>().ok()?;
    if !val.is_finite() || val <= 0.0 {
        return None;
    }
    let unit = parts.next().unwrap_or("Gb/sec").to_ascii_lowercase();
    if unit.starts_with("mb") {
        Some(val / 1000.0)
    } else if unit.starts_with("tb") {
        Some(val * 1000.0)
    } else {
        Some(val)
    }
}

/// Collects RDMA (RoCE and InfiniBand) HCA ports from `/sys/class/infiniband` using `reader`.
///
/// Accepts `reader`, `at_unix_ms`, and `deadline`. Scans up to 256 devices and parses each port's
/// `state`, `link_layer`, and `rate`, preserving `"Ethernet"` (RoCE) vs `"InfiniBand"` link
/// layers. Returns `(Vec<RdmaPortFact>, truncated)`.
pub fn collect_linux_rdma_with_reader(
    reader: &dyn SysfsReader,
    at_unix_ms: u64,
    deadline: Instant,
) -> (Vec<RdmaPortFact>, bool) {
    let mut ports = Vec::new();
    let (devices, mut truncated) = reader.read_dir_names(Path::new("/sys/class/infiniband"));
    let prov = Provenance::observed("sysfs:infiniband", at_unix_ms);

    for dev in devices {
        if Instant::now() >= deadline {
            break;
        }
        let ports_dir = Path::new("/sys/class/infiniband").join(&dev).join("ports");
        let (port_names, p_trunc) = reader.read_dir_names(&ports_dir);
        truncated |= p_trunc;

        for port_name in port_names {
            let Ok(port_num) = port_name.parse::<u32>() else {
                continue;
            };
            let port_dir = ports_dir.join(&port_name);
            let (state, active) = reader
                .read_text(&port_dir.join("state"))
                .map(|s| parse_rdma_port_state(&s))
                .unwrap_or_else(|| ("UNKNOWN".to_string(), false));
            let link_layer = reader
                .read_text(&port_dir.join("link_layer"))
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "Unknown".to_string());
            let rate_gbps = match reader.read_text(&port_dir.join("rate")) {
                Some(raw) => match parse_rdma_port_rate_gbps(&raw) {
                    Some(gbps) => Reading::available(gbps, prov.clone()),
                    None => Reading::unavailable(Reason::InvalidData, prov.clone()),
                },
                None => Reading::unavailable(Reason::NotPresent, prov.clone()),
            };

            ports.push(RdmaPortFact {
                entity_id: format!("rdma:{dev}:{port_num}"),
                device: dev.clone(),
                port: port_num,
                state,
                active,
                link_layer,
                rate_gbps,
            });
        }
    }

    (ports, truncated)
}

/// Result returned by [`collect_linux_net_with_reader`].
#[derive(Debug, Clone)]
pub struct LinuxNetCollection {
    /// Collected local network interface facts.
    pub interfaces: Vec<NetInterfaceFact>,
    /// Host default IPv4 gateway reading.
    pub default_gateway_v4: Reading<String>,
    /// Host default IPv6 gateway reading.
    pub default_gateway_v6: Reading<String>,
    /// True when `/sys/class/net` hit the 256-entry bound.
    pub truncated: bool,
}

/// Collects Linux network interfaces passively from sysfs, procfs, and pre-queried local addresses.
///
/// Accepts `reader`, `addrs_by_iface` (`iface -> (ipv4s, ipv6s)`), `at_unix_ms`, and `deadline`.
/// Parses `/proc/net/route`, `/proc/net/ipv6_route`, `/proc/net/dev`, and `/sys/class/net/*`.
/// Rejects down or negative link speeds, corroborates Tailscale/WireGuard classification without
/// inferring trust from IP ranges alone, and never opens outbound sockets or activates D-Bus.
/// Returns [`LinuxNetCollection`].
pub fn collect_linux_net_with_reader(
    reader: &dyn SysfsReader,
    addrs_by_iface: &BTreeMap<String, (Vec<String>, Vec<String>)>,
    at_unix_ms: u64,
    deadline: Instant,
) -> LinuxNetCollection {
    let route_prov = Provenance::observed("procfs:/proc/net/route", at_unix_ms);
    let route6_prov = Provenance::observed("procfs:/proc/net/ipv6_route", at_unix_ms);
    let dev_prov = Provenance::observed("procfs:/proc/net/dev", at_unix_ms);
    let sysfs_prov = Provenance::observed("sysfs:net", at_unix_ms);

    let default_v4 = reader
        .read_text(Path::new("/proc/net/route"))
        .and_then(|s| parse_proc_net_route_default_gw(&s));
    let default_v6 = reader
        .read_text(Path::new("/proc/net/ipv6_route"))
        .and_then(|s| parse_proc_net_ipv6_route_default_gw(&s));
    let dev_counters = reader
        .read_text(Path::new("/proc/net/dev"))
        .map(|s| parse_proc_net_dev(&s))
        .unwrap_or_default();

    let default_gateway_v4 = match &default_v4 {
        Some((_, ip)) => Reading::available(ip.clone(), route_prov.clone()),
        None => Reading::unavailable(Reason::NotPresent, route_prov.clone()),
    };
    let default_gateway_v6 = match &default_v6 {
        Some((_, ip)) => Reading::available(ip.clone(), route6_prov.clone()),
        None => Reading::unavailable(Reason::NotPresent, route6_prov.clone()),
    };

    let (ifaces, truncated) = reader.read_dir_names(Path::new("/sys/class/net"));
    let mut interfaces = Vec::new();

    for name in ifaces {
        if Instant::now() >= deadline {
            break;
        }
        let iface_dir = Path::new("/sys/class/net").join(&name);

        let operstate_str = reader
            .read_text(&iface_dir.join("operstate"))
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let operstate = match &operstate_str {
            Some(s) => Reading::available(s.clone(), sysfs_prov.clone()),
            None => Reading::unavailable(Reason::NotPresent, sysfs_prov.clone()),
        };

        let carrier_val =
            reader
                .read_text(&iface_dir.join("carrier"))
                .and_then(|s| match s.trim() {
                    "1" => Some(true),
                    "0" => Some(false),
                    _ => None,
                });
        let carrier = match carrier_val {
            Some(c) => Reading::available(c, sysfs_prov.clone()),
            None => Reading::unavailable(Reason::NotPresent, sysfs_prov.clone()),
        };

        let is_wireless = reader.path_exists(&iface_dir.join("wireless"))
            || reader.path_exists(&iface_dir.join("phy80211"));
        let is_bridge = reader.path_exists(&iface_dir.join("bridge"));
        let arp_type = reader
            .read_text(&iface_dir.join("type"))
            .and_then(|s| s.trim().parse::<u32>().ok());
        let is_loopback = arp_type == Some(772);
        let kind_hint = match arp_type {
            Some(32) => Some("infiniband"),
            Some(772) => Some("loopback"),
            Some(1) => Some("ethernet"),
            _ => None,
        };

        let (ipv4, ipv6) = addrs_by_iface
            .get(&name)
            .cloned()
            .unwrap_or_else(|| (Vec::new(), Vec::new()));

        let kind = classify_net_interface(
            &name,
            is_wireless,
            is_bridge,
            is_loopback,
            kind_hint,
            &ipv4,
            &ipv6,
        );

        let gateway_v4 = match &default_v4 {
            Some((gw_if, ip)) if gw_if == &name => {
                Reading::available(ip.clone(), route_prov.clone())
            }
            _ => Reading::unavailable(Reason::NotPresent, route_prov.clone()),
        };
        let gateway_v6 = match &default_v6 {
            Some((gw_if, ip)) if gw_if == &name => {
                Reading::available(ip.clone(), route6_prov.clone())
            }
            _ => Reading::unavailable(Reason::NotPresent, route6_prov.clone()),
        };

        // Skip kernel ethtool `speed`/`duplex` queries on loopback or link-down interfaces.
        let link_is_up =
            !is_loopback && operstate_str.as_deref() != Some("down") && carrier_val != Some(false);

        let link_speed_mbps = if link_is_up {
            match reader.read_text(&iface_dir.join("speed")) {
                Some(raw) => match raw.trim().parse::<i64>() {
                    Ok(raw_mbps) => match validate_link_speed_mbps(
                        raw_mbps,
                        operstate_str.as_deref(),
                        carrier_val,
                    ) {
                        Some(mbps) => Reading::available(mbps, sysfs_prov.clone()),
                        None => Reading::unavailable(Reason::NotPresent, sysfs_prov.clone()),
                    },
                    Err(_) => Reading::unavailable(Reason::InvalidData, sysfs_prov.clone()),
                },
                None => Reading::unavailable(Reason::NotPresent, sysfs_prov.clone()),
            }
        } else {
            Reading::unavailable(Reason::NotPresent, sysfs_prov.clone())
        };

        let duplex = if link_is_up {
            reader
                .read_text(&iface_dir.join("duplex"))
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| matches!(s.as_str(), "full" | "half"))
                .map_or_else(
                    || Reading::unavailable(Reason::NotPresent, sysfs_prov.clone()),
                    |d| Reading::available(d, sysfs_prov.clone()),
                )
        } else {
            Reading::unavailable(Reason::NotPresent, sysfs_prov.clone())
        };

        let (rx_bytes_total, tx_bytes_total) = match dev_counters.get(&name) {
            Some(&(rx, tx)) => (
                Reading::available(rx, dev_prov.clone()),
                Reading::available(tx, dev_prov.clone()),
            ),
            None => (
                Reading::unavailable(Reason::NotPresent, dev_prov.clone()),
                Reading::unavailable(Reason::NotPresent, dev_prov.clone()),
            ),
        };

        interfaces.push(NetInterfaceFact {
            entity_id: format!("net:{name}"),
            name,
            kind,
            operstate,
            carrier,
            ipv4,
            ipv6,
            gateway_v4,
            gateway_v6,
            link_speed_mbps,
            duplex,
            wifi_security: Reading::unavailable(Reason::NotPresent, sysfs_prov.clone()),
            network_trust: Reading::unavailable(Reason::NotPresent, sysfs_prov.clone()),
            rx_bytes_total,
            tx_bytes_total,
            rx_bytes_per_sec: Reading::unavailable(Reason::InsufficientSamples, dev_prov.clone()),
            tx_bytes_per_sec: Reading::unavailable(Reason::InsufficientSamples, dev_prov.clone()),
        });
    }

    LinuxNetCollection {
        interfaces,
        default_gateway_v4,
        default_gateway_v6,
        truncated,
    }
}

/// Queries local IPv4 and IPv6 addresses per interface using passive `libc::getifaddrs` (zero egress).
///
/// Accepts no arguments. Wraps the returned linked list in an RAII guard calling `freeifaddrs` on
/// drop. Returns `BTreeMap<iface_name, (Vec<ipv4>, Vec<ipv6>)>`. Never fails; returns an empty map
/// if `getifaddrs` returns an error.
#[cfg(unix)]
pub fn query_local_interface_addrs() -> BTreeMap<String, (Vec<String>, Vec<String>)> {
    use std::ffi::CStr;
    use std::net::{Ipv4Addr, Ipv6Addr};

    struct IfAddrsGuard(*mut libc::ifaddrs);
    impl Drop for IfAddrsGuard {
        /// Frees the `ifaddrs` linked list allocated by `libc::getifaddrs`.
        ///
        /// Accepts `&mut self`. Returns `()`. Never panics.
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was returned by `libc::getifaddrs` and is freed once here.
                unsafe { libc::freeifaddrs(self.0) };
                self.0 = std::ptr::null_mut();
            }
        }
    }

    let mut head: *mut libc::ifaddrs = std::ptr::null_mut();
    // SAFETY: `getifaddrs` populates `head` with local interface addresses without network I/O.
    if unsafe { libc::getifaddrs(&mut head) } != 0 || head.is_null() {
        return BTreeMap::new();
    }
    let _guard = IfAddrsGuard(head);

    let mut result: BTreeMap<String, (Vec<String>, Vec<String>)> = BTreeMap::new();
    let mut cursor = head;
    let mut visited = 0usize;

    while !cursor.is_null() && visited < 4096 {
        visited += 1;
        // SAFETY: `cursor` points to a valid node in the `getifaddrs` linked list.
        let ifa = unsafe { &*cursor };
        cursor = ifa.ifa_next;

        if ifa.ifa_name.is_null() || ifa.ifa_addr.is_null() {
            continue;
        }
        // SAFETY: `ifa_name` is a kernel-provided NUL-terminated C string.
        let Ok(name) = unsafe { CStr::from_ptr(ifa.ifa_name) }.to_str() else {
            continue;
        };
        // SAFETY: `ifa_addr` is non-null and holds a `sockaddr` header with `sa_family`.
        let family = i32::from(unsafe { (*ifa.ifa_addr).sa_family });

        let entry = result.entry(name.to_string()).or_default();
        if family == libc::AF_INET {
            // SAFETY: `sa_family == AF_INET` guarantees `ifa_addr` points to `libc::sockaddr_in`.
            let sin = unsafe { &*(ifa.ifa_addr.cast::<libc::sockaddr_in>()) };
            let ip = Ipv4Addr::from(u32::from_be(sin.sin_addr.s_addr)).to_string();
            if !entry.0.contains(&ip) {
                entry.0.push(ip);
            }
        } else if family == libc::AF_INET6 {
            // SAFETY: `sa_family == AF_INET6` guarantees `ifa_addr` points to `libc::sockaddr_in6`.
            let sin6 = unsafe { &*(ifa.ifa_addr.cast::<libc::sockaddr_in6>()) };
            let ip = Ipv6Addr::from(sin6.sin6_addr.s6_addr).to_string();
            if !entry.1.contains(&ip) {
                entry.1.push(ip);
            }
        }
    }

    result
}
