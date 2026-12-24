//! Module: glassbox-cli Linux network interface and RDMA acquisition.
//! File: hardware/linux/net.rs.
//! Responsibility: Parse local routes, interface addresses, sysfs link speeds, traffic counters, and RoCE/InfiniBand RDMA ports passively with zero network egress.

#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use crate::hardware::classify::{classify_net_interface, validate_link_speed_mbps};
use crate::hardware::facts::{
    FirewallFacts, ListeningPortFact, NetInterfaceFact, NetKind, Provenance, RdmaPortFact, Reading,
    Reason,
};
use crate::hardware::linux::gpu::SysfsReader;
use std::collections::{BTreeMap, BTreeSet};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::path::Path;
use std::time::{Duration, Instant};

/// Hard cap on walked socket entries across `/proc/net/{tcp,tcp6,udp,udp6}` per host (`SI-V-06`).
pub const MAX_SOCKET_WALK: usize = 4096;

/// Hard cap on stdout bytes read from a single read-only firewall inspection helper (`64 KiB`).
const MAX_FIREWALL_OUTPUT_BYTES: usize = 64 * 1024;

/// Maximum per-command timeout for read-only firewall inspection (`1500 ms`).
const FIREWALL_CMD_TIMEOUT: Duration = Duration::from_millis(1500);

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
                Some(raw) => {
                    let trimmed = raw.trim();
                    let first_token = trimmed.split_whitespace().next().unwrap_or("");
                    let is_absent_or_unnegotiated = !active
                        || trimmed.is_empty()
                        || first_token == "0"
                        || first_token.parse::<f64>().is_ok_and(|v| v == 0.0)
                        || first_token.eq_ignore_ascii_case("unknown")
                        || trimmed.eq_ignore_ascii_case("unknown");
                    match parse_rdma_port_rate_gbps(&raw) {
                        Some(gbps) => Reading::available(gbps, prov.clone()),
                        None if is_absent_or_unnegotiated => {
                            Reading::unavailable(Reason::NotPresent, prov.clone())
                        }
                        None => Reading::unavailable(Reason::InvalidData, prov.clone()),
                    }
                }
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
                Some(raw) => {
                    let trimmed = raw.trim();
                    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("unknown") {
                        Reading::unavailable(Reason::NotPresent, sysfs_prov.clone())
                    } else {
                        match trimmed.parse::<i64>() {
                            Ok(raw_mbps) => match validate_link_speed_mbps(
                                raw_mbps,
                                operstate_str.as_deref(),
                                carrier_val,
                            ) {
                                Some(mbps) => Reading::available(mbps, sysfs_prov.clone()),
                                None => {
                                    Reading::unavailable(Reason::NotPresent, sysfs_prov.clone())
                                }
                            },
                            Err(_) => Reading::unavailable(Reason::InvalidData, sysfs_prov.clone()),
                        }
                    }
                }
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

/// Raw listening/bound socket entry parsed from Linux `/proc/net/{tcp,tcp6,udp,udp6}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawProcSocket {
    /// Transport protocol (`"tcp"`, `"tcp6"`, `"udp"`, `"udp6"`).
    pub proto: String,
    /// Socket state (`"listen"` for TCP LISTEN, `"bound_unconnected"` for UDP unconnected).
    pub state: String,
    /// Parsed local bound IP address.
    pub local_ip: IpAddr,
    /// Parsed local bound port number.
    pub local_port: u16,
    /// Kernel socket inode used for optional accessible PID join.
    pub inode: u64,
}

/// Decodes a Linux `/proc/net/tcp` or `/proc/net/udp` little-endian hex IPv4 address.
///
/// Accepts `hex: &str` (8 hex digits). Returns `Some(Ipv4Addr)` or `None` if malformed.
/// Performs no I/O and cannot fail.
fn parse_proc_net_hex_ipv4(hex: &str) -> Option<Ipv4Addr> {
    if hex.len() != 8 {
        return None;
    }
    let raw = u32::from_str_radix(hex, 16).ok()?;
    Some(Ipv4Addr::from(raw.to_le_bytes()))
}

/// Decodes a Linux `/proc/net/tcp6` or `/proc/net/udp6` 32-char hex IPv6 address (four LE u32 words).
///
/// Accepts `hex: &str` (32 hex digits). Returns `Some(Ipv6Addr)` or `None` if malformed.
/// Performs no I/O and cannot fail.
fn parse_proc_net_hex_ipv6(hex: &str) -> Option<Ipv6Addr> {
    if hex.len() != 32 {
        return None;
    }
    let mut bytes = [0u8; 16];
    for word_idx in 0..4 {
        let start = word_idx * 8;
        let word = u32::from_str_radix(&hex[start..start + 8], 16).ok()?;
        let le = word.to_le_bytes();
        bytes[word_idx * 4..word_idx * 4 + 4].copy_from_slice(&le);
    }
    Some(Ipv6Addr::from(bytes))
}

/// Parses Linux `/proc/net/{tcp,tcp6,udp,udp6}` for TCP LISTEN and bound unconnected UDP sockets.
///
/// Accepts `content: &str`, `proto: &str` (`"tcp"`, `"tcp6"`, `"udp"`, `"udp6"`), `is_v6: bool`,
/// and remaining socket walk budget `max_remaining: usize`. Keeps only TCP state `0A` (`listen`)
/// and UDP state `07` (`bound_unconnected` with non-zero local port and unspecified remote
/// address/port). Returns `(entries, entries_walked, truncated)`. Performs no I/O.
pub fn parse_proc_net_sockets(
    content: &str,
    proto: &str,
    is_v6: bool,
    max_remaining: usize,
) -> (Vec<RawProcSocket>, usize, bool) {
    let is_tcp = proto.starts_with("tcp");
    let mut out = Vec::new();
    let mut walked = 0usize;
    let mut truncated = false;

    for line in content.lines().skip(1) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if walked >= max_remaining {
            truncated = true;
            break;
        }
        walked += 1;

        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() < 10 {
            continue;
        }
        let local_pair = cols[1];
        let remote_pair = cols[2];
        let state_hex = cols[3];
        let inode = cols[9].parse::<u64>().unwrap_or(0);

        let state_label = if is_tcp {
            if !state_hex.eq_ignore_ascii_case("0A") {
                continue;
            }
            "listen"
        } else {
            // Unconnected bound UDP socket: state 07 (TCP_CLOSE) and zero remote endpoint.
            if !state_hex.eq_ignore_ascii_case("07") {
                continue;
            }
            let Some((rem_ip_hex, rem_port_hex)) = remote_pair.split_once(':') else {
                continue;
            };
            let rem_port = u16::from_str_radix(rem_port_hex, 16).unwrap_or(1);
            let rem_zero = rem_port == 0 && rem_ip_hex.bytes().all(|b| b == b'0');
            if !rem_zero {
                continue;
            }
            "bound_unconnected"
        };

        let Some((loc_ip_hex, loc_port_hex)) = local_pair.split_once(':') else {
            continue;
        };
        let Ok(local_port) = u16::from_str_radix(loc_port_hex, 16) else {
            continue;
        };
        if local_port == 0 {
            continue;
        }

        let local_ip = if is_v6 {
            let Some(v6) = parse_proc_net_hex_ipv6(loc_ip_hex) else {
                continue;
            };
            match v6.to_ipv4_mapped() {
                Some(v4) => IpAddr::V4(v4),
                None => IpAddr::V6(v6),
            }
        } else {
            let Some(v4) = parse_proc_net_hex_ipv4(loc_ip_hex) else {
                continue;
            };
            IpAddr::V4(v4)
        };

        out.push(RawProcSocket {
            proto: proto.to_string(),
            state: state_label.to_string(),
            local_ip,
            local_port,
            inode,
        });
    }

    (out, walked, truncated)
}

/// Classifies a bound listening address into `"all"`, `"loopback"`, `"tailnet"`, or `"lan"`,
/// marking ambiguous scopes [`Reason::InvalidData`] rather than guessing.
///
/// Accepts `ip: IpAddr`, local `interfaces: &[NetInterfaceFact]`, and `prov: &Provenance`.
/// Normalizes IPv4-mapped IPv6 addresses. Requires corroboration with a local [`NetKind::Tailscale`]
/// interface before labeling `"tailnet"`. Returns [`Reading<String>`]. Performs no I/O.
pub fn classify_bind_scope(
    ip: IpAddr,
    interfaces: &[NetInterfaceFact],
    prov: &Provenance,
) -> Reading<String> {
    let norm = crate::calc::net_policy::normalize_ip(ip);
    if norm.is_unspecified() {
        return Reading::available("all".to_string(), prov.clone());
    }
    if norm.is_loopback() {
        return Reading::available("loopback".to_string(), prov.clone());
    }

    let ip_str = norm.to_string();
    let on_tailscale_iface = interfaces.iter().any(|iface| {
        iface.kind == NetKind::Tailscale
            && (iface.ipv4.iter().any(|a| a == &ip_str) || iface.ipv6.iter().any(|a| a == &ip_str))
    });
    if on_tailscale_iface && crate::calc::net_policy::is_tailnet_range_ip(norm) {
        return Reading::available("tailnet".to_string(), prov.clone());
    }

    let is_private_lan = match norm {
        IpAddr::V4(v4) => v4.is_private() || v4.is_link_local(),
        IpAddr::V6(v6) => {
            let segs = v6.segments();
            let is_ula = (segs[0] & 0xfe00) == 0xfc00;
            let is_ll = (segs[0] & 0xffc0) == 0xfe80;
            (is_ula && !crate::calc::net_policy::is_tailnet_range_ip(norm)) || is_ll
        }
    };
    let on_lan_iface = interfaces.iter().any(|iface| {
        matches!(
            iface.kind,
            NetKind::Ethernet | NetKind::Wifi | NetKind::Bridge
        ) && (iface.ipv4.iter().any(|a| a == &ip_str) || iface.ipv6.iter().any(|a| a == &ip_str))
    });
    if is_private_lan || on_lan_iface {
        return Reading::available("lan".to_string(), prov.clone());
    }

    Reading::unavailable(Reason::InvalidData, prov.clone())
}

/// Joins parsed [`RawProcSocket`] rows with optional `(pid, short_comm)` inode owners into [`ListeningPortFact`] entries.
///
/// Accepts `sockets: &[RawProcSocket]`, `inode_owners: &BTreeMap<u64, (u32, String)>`,
/// `interfaces: &[NetInterfaceFact]`, and `at_unix_ms: u64`. Produces deterministic sorted
/// [`ListeningPortFact`] entries with inaccessible owners marked [`Reason::PermissionDenied`].
/// Performs no I/O.
pub fn build_listening_ports(
    sockets: &[RawProcSocket],
    inode_owners: &BTreeMap<u64, (u32, String)>,
    interfaces: &[NetInterfaceFact],
    at_unix_ms: u64,
) -> Vec<ListeningPortFact> {
    let prov = Provenance::observed("procfs:/proc/net", at_unix_ms);
    let mut ports = Vec::with_capacity(sockets.len());

    for sock in sockets {
        let local_addr = sock.local_ip.to_string();
        let bind_scope = classify_bind_scope(sock.local_ip, interfaces, &prov);
        let (pid, owner) = if sock.inode > 0 {
            match inode_owners.get(&sock.inode) {
                Some((p, comm)) => (
                    Reading::available(*p, prov.clone()),
                    Reading::available(comm.clone(), prov.clone()),
                ),
                None => (
                    Reading::unavailable(Reason::PermissionDenied, prov.clone()),
                    Reading::unavailable(Reason::PermissionDenied, prov.clone()),
                ),
            }
        } else {
            (
                Reading::unavailable(Reason::PermissionDenied, prov.clone()),
                Reading::unavailable(Reason::PermissionDenied, prov.clone()),
            )
        };

        ports.push(ListeningPortFact {
            entity_id: format!("port:{}:{}:{}", sock.proto, local_addr, sock.local_port),
            proto: sock.proto.clone(),
            state: sock.state.clone(),
            local_addr,
            local_port: sock.local_port,
            bind_scope,
            pid,
            owner,
        });
    }

    ports.sort_by(|a, b| {
        a.proto
            .cmp(&b.proto)
            .then_with(|| a.local_port.cmp(&b.local_port))
            .then_with(|| a.local_addr.cmp(&b.local_addr))
    });
    ports
}

/// Checks whether command error output indicates missing privileges (never treated as firewall off).
///
/// Accepts `stderr: &str` and `stdout: &str`. Returns `true` if permission/root denial text appears.
/// Performs no I/O and cannot fail.
fn looks_like_permission_denied(stdout: &str, stderr: &str) -> bool {
    let combined = format!("{stdout}\n{stderr}").to_ascii_lowercase();
    combined.contains("permission denied")
        || combined.contains("operation not permitted")
        || combined.contains("need to be root")
        || combined.contains("must be root")
        || combined.contains("root privileges")
        || combined.contains("eperm")
        || combined.contains("eacces")
}

/// Parses read-only `ufw status` output into honest [`FirewallFacts`].
///
/// Accepts `stdout`, `stderr`, `exit_code`, and `at_unix_ms`. Never invents `enabled=false` or
/// `rule_count=0` when privileges are denied. Returns [`FirewallFacts`]. Performs no I/O.
pub fn parse_ufw_status(
    stdout: &str,
    stderr: &str,
    exit_code: i32,
    at_unix_ms: u64,
) -> FirewallFacts {
    let prov = Provenance::observed("firewall:ufw", at_unix_ms);
    if exit_code != 0 || looks_like_permission_denied(stdout, stderr) {
        let reason = if looks_like_permission_denied(stdout, stderr) {
            Reason::PermissionDenied
        } else {
            Reason::InvalidData
        };
        let mut fw = FirewallFacts::unavailable(reason, &prov);
        fw.backend = Reading::available("ufw".to_string(), prov);
        return fw;
    }

    let mut enabled: Option<bool> = None;
    let mut rule_count = 0u64;
    let mut allowed = BTreeSet::new();
    let mut denied = BTreeSet::new();
    let mut in_rules = false;

    for line in stdout.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Status:") {
            let val = rest.trim().to_ascii_lowercase();
            if val == "active" {
                enabled = Some(true);
            } else if val == "inactive" {
                enabled = Some(false);
            }
        } else if trimmed.starts_with("--") {
            in_rules = true;
        } else if in_rules && !trimmed.is_empty() {
            rule_count = rule_count.saturating_add(1);
            let cols: Vec<&str> = trimmed.split_whitespace().collect();
            if cols.len() >= 2 {
                let target = cols[0];
                let action = cols[1].to_ascii_uppercase();
                if action == "ALLOW" || action == "LIMIT" {
                    allowed.insert(target.to_string());
                } else if action == "DENY" || action == "REJECT" {
                    denied.insert(target.to_string());
                }
            }
        }
    }

    let Some(is_enabled) = enabled else {
        let mut fw = FirewallFacts::unavailable(Reason::InvalidData, &prov);
        fw.backend = Reading::available("ufw".to_string(), prov);
        return fw;
    };

    FirewallFacts {
        enabled: Reading::available(is_enabled, prov.clone()),
        backend: Reading::available("ufw".to_string(), prov.clone()),
        rule_count: Reading::available(rule_count, prov.clone()),
        allowed_ports: if is_enabled {
            Reading::available(
                allowed.into_iter().collect::<Vec<_>>().join(","),
                prov.clone(),
            )
        } else {
            Reading::unavailable(Reason::NotPresent, prov.clone())
        },
        denied_ports: if is_enabled {
            Reading::available(denied.into_iter().collect::<Vec<_>>().join(","), prov)
        } else {
            Reading::unavailable(Reason::NotPresent, prov)
        },
    }
}

/// Detects a non-accept nftables base-chain default policy (`policy drop` or `policy reject`).
///
/// Accepts a trimmed ruleset line `line: &str` (such as `type filter hook input priority 0; policy drop;`
/// or standalone `policy reject;`). Returns `true` when `policy drop` or `policy reject` appears.
/// Performs no I/O and cannot fail.
fn line_has_non_accept_nft_policy(line: &str) -> bool {
    let tokens: Vec<&str> = line
        .split(|c: char| c.is_ascii_whitespace() || matches!(c, ';' | '{' | '}'))
        .filter(|s| !s.is_empty())
        .collect();
    tokens.windows(2).any(|w| {
        w[0].eq_ignore_ascii_case("policy")
            && (w[1].eq_ignore_ascii_case("drop") || w[1].eq_ignore_ascii_case("reject"))
    })
}

/// Parses read-only `nft list ruleset` output into honest [`FirewallFacts`].
///
/// Accepts `stdout`, `stderr`, `exit_code`, and `at_unix_ms`. Preserves [`Reason::PermissionDenied`]
/// on non-root permission errors, detects non-accept base-chain default policies (`policy drop` /
/// `policy reject`) even with zero explicit rule lines, and marks port lists `partial` when opaque
/// rules exist so complex chains never masquerade as an empty policy. Returns [`FirewallFacts`].
/// Performs no I/O.
pub fn parse_nft_ruleset(
    stdout: &str,
    stderr: &str,
    exit_code: i32,
    at_unix_ms: u64,
) -> FirewallFacts {
    let prov = Provenance::observed("firewall:nftables", at_unix_ms);
    if exit_code != 0 || looks_like_permission_denied(stdout, stderr) {
        let reason = if looks_like_permission_denied(stdout, stderr) {
            Reason::PermissionDenied
        } else {
            Reason::InvalidData
        };
        let mut fw = FirewallFacts::unavailable(reason, &prov);
        fw.backend = Reading::available("nftables".to_string(), prov);
        return fw;
    }

    let mut has_table_or_chain = false;
    let mut has_non_accept_policy = false;
    let mut rule_count = 0u64;
    let mut allowed = BTreeSet::new();
    let mut denied = BTreeSet::new();
    let mut complex_rules = false;

    for line in stdout.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') || t == "}" {
            continue;
        }
        if t.starts_with("table ") || t.starts_with("chain ") {
            has_table_or_chain = true;
            if line_has_non_accept_nft_policy(t) {
                has_non_accept_policy = true;
            }
            continue;
        }
        if t.starts_with("type ") || t.starts_with("policy ") {
            if line_has_non_accept_nft_policy(t) {
                has_non_accept_policy = true;
            }
            continue;
        }
        if t.starts_with("set ") {
            continue;
        }
        // Statement inside a chain body.
        rule_count = rule_count.saturating_add(1);
        let tokens: Vec<&str> = t.split_whitespace().collect();
        let mut extracted_port = false;
        for (i, tok) in tokens.iter().enumerate() {
            if *tok == "dport"
                && let Some(port_tok) = tokens.get(i + 1)
            {
                let clean = port_tok.trim_matches(|c| c == '{' || c == '}' || c == ',');
                if !clean.is_empty() && clean.bytes().all(|b| b.is_ascii_digit() || b == b'-') {
                    if tokens.contains(&"accept") {
                        allowed.insert(clean.to_string());
                        extracted_port = true;
                    } else if tokens.contains(&"drop") || tokens.contains(&"reject") {
                        denied.insert(clean.to_string());
                        extracted_port = true;
                    }
                }
            }
        }
        if !extracted_port {
            complex_rules = true;
        }
    }

    let port_prov = if complex_rules {
        prov.clone().with_partial(true)
    } else {
        prov.clone()
    };

    FirewallFacts {
        enabled: Reading::available(
            has_table_or_chain && (rule_count > 0 || has_non_accept_policy),
            prov.clone(),
        ),
        backend: Reading::available("nftables".to_string(), prov.clone()),
        rule_count: Reading::available(rule_count, prov.clone()),
        allowed_ports: if complex_rules && allowed.is_empty() {
            Reading::unavailable(Reason::InvalidData, port_prov.clone())
        } else {
            Reading::available(
                allowed.into_iter().collect::<Vec<_>>().join(","),
                port_prov.clone(),
            )
        },
        denied_ports: if complex_rules && denied.is_empty() {
            Reading::unavailable(Reason::InvalidData, port_prov)
        } else {
            Reading::available(denied.into_iter().collect::<Vec<_>>().join(","), port_prov)
        },
    }
}

/// Parses read-only `iptables-save` output into honest [`FirewallFacts`].
///
/// Accepts `stdout`, `stderr`, `exit_code`, and `at_unix_ms`. Never implies an empty policy on
/// permission denial or complex jump chains. Returns [`FirewallFacts`]. Performs no I/O.
pub fn parse_iptables_save(
    stdout: &str,
    stderr: &str,
    exit_code: i32,
    at_unix_ms: u64,
) -> FirewallFacts {
    let prov = Provenance::observed("firewall:iptables", at_unix_ms);
    if exit_code != 0 || looks_like_permission_denied(stdout, stderr) {
        let reason = if looks_like_permission_denied(stdout, stderr) {
            Reason::PermissionDenied
        } else {
            Reason::InvalidData
        };
        let mut fw = FirewallFacts::unavailable(reason, &prov);
        fw.backend = Reading::available("iptables".to_string(), prov);
        return fw;
    }

    let mut rule_count = 0u64;
    let mut non_accept_policy = false;
    let mut allowed = BTreeSet::new();
    let mut denied = BTreeSet::new();
    let mut complex_rules = false;

    for line in stdout.lines() {
        let t = line.trim();
        if t.starts_with(':') {
            let cols: Vec<&str> = t.split_whitespace().collect();
            if cols.get(1).is_some_and(|p| *p == "DROP" || *p == "REJECT") {
                non_accept_policy = true;
            }
            continue;
        }
        if !t.starts_with("-A ") {
            continue;
        }
        rule_count = rule_count.saturating_add(1);
        let tokens: Vec<&str> = t.split_whitespace().collect();
        let dport = tokens
            .windows(2)
            .find(|w| w[0] == "--dport")
            .map(|w| w[1].to_string());
        let jump = tokens
            .windows(2)
            .find(|w| w[0] == "-j")
            .map(|w| w[1].to_string());
        match (dport, jump.as_deref()) {
            (Some(p), Some("ACCEPT")) => {
                allowed.insert(p);
            }
            (Some(p), Some("DROP" | "REJECT")) => {
                denied.insert(p);
            }
            _ => {
                complex_rules = true;
            }
        }
    }

    let enabled = rule_count > 0 || non_accept_policy;
    let port_prov = if complex_rules {
        prov.clone().with_partial(true)
    } else {
        prov.clone()
    };

    FirewallFacts {
        enabled: Reading::available(enabled, prov.clone()),
        backend: Reading::available("iptables".to_string(), prov.clone()),
        rule_count: Reading::available(rule_count, prov.clone()),
        allowed_ports: if complex_rules && allowed.is_empty() {
            Reading::unavailable(Reason::InvalidData, port_prov.clone())
        } else {
            Reading::available(
                allowed.into_iter().collect::<Vec<_>>().join(","),
                port_prov.clone(),
            )
        },
        denied_ports: if complex_rules && denied.is_empty() {
            Reading::unavailable(Reason::InvalidData, port_prov)
        } else {
            Reading::available(denied.into_iter().collect::<Vec<_>>().join(","), port_prov)
        },
    }
}

/// Runs a fixed read-only command directly (no shell, no `sudo`) with bounded output and timeout.
///
/// Accepts `program`, `args`, `max_bytes`, and `timeout`. Kills and reaps the child if `timeout`
/// elapses. Returns `Ok((exit_code, stdout, stderr))`, `Err(NotFound)` if absent, or other I/O error.
#[cfg(target_os = "linux")]
fn run_readonly_firewall_cmd(
    program: &str,
    args: &[&str],
    max_bytes: usize,
    timeout: Duration,
) -> std::io::Result<(i32, String, String)> {
    use std::io::Read;
    use std::os::unix::process::CommandExt;
    use std::process::{Command, Stdio};

    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // SAFETY: `setpgid(0, 0)` is async-signal-safe and ensures clean group kill on timeout.
    unsafe {
        cmd.pre_exec(|| {
            if libc::setpgid(0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let mut child = cmd.spawn()?;

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let out_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(pipe) = stdout_pipe {
            let _ = pipe.take(max_bytes as u64).read_to_end(&mut buf);
        }
        buf
    });
    let err_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(pipe) = stderr_pipe {
            let _ = pipe.take(8192).read_to_end(&mut buf);
        }
        buf
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        if let Some(st) = child.try_wait()? {
            break st;
        }
        if Instant::now() >= deadline {
            let pid = child.id() as libc::pid_t;
            if pid > 0 {
                // SAFETY: `pid` is the leader of our isolated child process group.
                unsafe {
                    libc::kill(-pid, libc::SIGKILL);
                }
            }
            let _ = child.kill();
            let _ = child.wait();
            let _ = out_handle.join();
            let _ = err_handle.join();
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "firewall query timed out",
            ));
        }
        std::thread::sleep(Duration::from_millis(10));
    };

    let out_bytes = out_handle.join().unwrap_or_default();
    let err_bytes = err_handle.join().unwrap_or_default();
    let code = status.code().unwrap_or(1);
    Ok((
        code,
        String::from_utf8_lossy(&out_bytes).into_owned(),
        String::from_utf8_lossy(&err_bytes).into_owned(),
    ))
}

/// Collects opt-in Linux listening ports (`--ports`) with a 4096-entry socket walk cap and accessible PID join.
///
/// Accepts `interfaces: &[NetInterfaceFact]`, `at_unix_ms: u64`, and `deadline: Instant`.
/// Never reads process `cmdline` or `environ` (short `/proc/<pid>/comm` only).
/// Returns `(Vec<ListeningPortFact>, truncated)`.
#[cfg(target_os = "linux")]
pub fn collect_linux_ports(
    interfaces: &[NetInterfaceFact],
    at_unix_ms: u64,
    deadline: Instant,
) -> (Vec<ListeningPortFact>, bool) {
    let sources = [
        ("/proc/net/tcp", "tcp", false),
        ("/proc/net/tcp6", "tcp6", true),
        ("/proc/net/udp", "udp", false),
        ("/proc/net/udp6", "udp6", true),
    ];

    let mut raw_sockets = Vec::new();
    let mut total_walked = 0usize;
    let mut truncated = false;

    for (path, proto, is_v6) in sources {
        if Instant::now() >= deadline {
            break;
        }
        let remaining = MAX_SOCKET_WALK.saturating_sub(total_walked);
        if remaining == 0 {
            truncated = true;
            break;
        }
        // Read up to 1 MiB to cover 4096 proc/net rows (~150 bytes/row).
        let Ok(content) = crate::hardware::linux::read_bounded_text(Path::new(path), 1024 * 1024)
        else {
            continue;
        };
        let (rows, walked, file_trunc) = parse_proc_net_sockets(&content, proto, is_v6, remaining);
        total_walked = total_walked.saturating_add(walked);
        truncated |= file_trunc;
        raw_sockets.extend(rows);
    }

    // Collect needed inodes and scan accessible `/proc/<pid>/fd` (capped at 4096 PIDs).
    let needed_inodes: BTreeSet<u64> = raw_sockets
        .iter()
        .map(|s| s.inode)
        .filter(|&i| i > 0)
        .collect();
    let mut inode_owners: BTreeMap<u64, (u32, String)> = BTreeMap::new();

    if !needed_inodes.is_empty()
        && Instant::now() < deadline
        && let Ok(proc_entries) = std::fs::read_dir("/proc")
    {
        let mut pids_walked = 0usize;
        for entry in proc_entries.flatten() {
            if Instant::now() >= deadline || pids_walked >= 4096 {
                break;
            }
            let Some(name_str) = entry.file_name().to_str().map(str::to_string) else {
                continue;
            };
            let Ok(pid) = name_str.parse::<u32>() else {
                continue;
            };
            pids_walked += 1;
            let pid_dir = entry.path();
            let Ok(fd_entries) = std::fs::read_dir(pid_dir.join("fd")) else {
                continue;
            };
            let mut matched_inodes = Vec::new();
            for fd_entry in fd_entries.flatten().take(256) {
                if let Ok(target) = std::fs::read_link(fd_entry.path())
                    && let Some(t) = target.to_str()
                    && let Some(rest) = t.strip_prefix("socket:[")
                    && let Some(num_str) = rest.strip_suffix(']')
                    && let Ok(inode) = num_str.parse::<u64>()
                    && needed_inodes.contains(&inode)
                {
                    matched_inodes.push(inode);
                }
            }
            if !matched_inodes.is_empty() {
                let comm = crate::hardware::linux::read_bounded_text(&pid_dir.join("comm"), 256)
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default();
                for inode in matched_inodes {
                    inode_owners
                        .entry(inode)
                        .or_insert_with(|| (pid, comm.clone()));
                }
            }
        }
    }

    (
        build_listening_ports(&raw_sockets, &inode_owners, interfaces, at_unix_ms),
        truncated,
    )
}

/// Collects opt-in Linux read-only firewall posture (`--firewall`) strictly without `sudo`.
///
/// Accepts `at_unix_ms: u64` and `deadline: Instant`. Queries fixed read-only binaries (`nft`,
/// `ufw`, `iptables-save`) in order without ever invoking privilege escalation. Preserves honest
/// `PermissionDenied` or `ToolMissing` unavailability rather than fabricating `"off"` or `0`.
/// Returns [`FirewallFacts`].
#[cfg(target_os = "linux")]
pub fn collect_linux_firewall(at_unix_ms: u64, deadline: Instant) -> FirewallFacts {
    let base_prov = Provenance::observed("firewall:linux", at_unix_ms);
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return FirewallFacts::unavailable(Reason::InstantBudgetSkipped, &base_prov);
    }

    let per_cmd = remaining.min(FIREWALL_CMD_TIMEOUT);
    let mut denied_fallback: Option<FirewallFacts> = None;

    // 1. nft list ruleset (fixed argv, no shell, no sudo)
    for prog in ["/usr/sbin/nft", "/sbin/nft", "nft"] {
        match run_readonly_firewall_cmd(
            prog,
            &["list", "ruleset"],
            MAX_FIREWALL_OUTPUT_BYTES,
            per_cmd,
        ) {
            Ok((code, stdout, stderr)) => {
                let fw = parse_nft_ruleset(&stdout, &stderr, code, at_unix_ms);
                if fw.enabled.is_available() {
                    return fw;
                }
                if fw.enabled.reason() == Some(Reason::PermissionDenied)
                    && denied_fallback.is_none()
                {
                    denied_fallback = Some(fw);
                }
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) if e.kind() == std::io::ErrorKind::TimedOut => {
                return FirewallFacts::unavailable(Reason::SensorTimeout, &base_prov);
            }
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                let mut fw = FirewallFacts::unavailable(Reason::PermissionDenied, &base_prov);
                fw.backend = Reading::available("nftables".to_string(), base_prov.clone());
                denied_fallback = Some(fw);
                break;
            }
            Err(_) => break,
        }
    }

    // 2. ufw status (fixed argv, no shell, no sudo)
    for prog in ["/usr/sbin/ufw", "/sbin/ufw", "ufw"] {
        match run_readonly_firewall_cmd(prog, &["status"], MAX_FIREWALL_OUTPUT_BYTES, per_cmd) {
            Ok((code, stdout, stderr)) => {
                let fw = parse_ufw_status(&stdout, &stderr, code, at_unix_ms);
                if fw.enabled.is_available() {
                    return fw;
                }
                if fw.enabled.reason() == Some(Reason::PermissionDenied)
                    && denied_fallback.is_none()
                {
                    denied_fallback = Some(fw);
                }
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) if e.kind() == std::io::ErrorKind::TimedOut => {
                return FirewallFacts::unavailable(Reason::SensorTimeout, &base_prov);
            }
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                let mut fw = FirewallFacts::unavailable(Reason::PermissionDenied, &base_prov);
                fw.backend = Reading::available("ufw".to_string(), base_prov.clone());
                if denied_fallback.is_none() {
                    denied_fallback = Some(fw);
                }
                break;
            }
            Err(_) => break,
        }
    }

    // 3. iptables-save (fixed argv, no shell, no sudo)
    for prog in [
        "/usr/sbin/iptables-save",
        "/sbin/iptables-save",
        "iptables-save",
    ] {
        match run_readonly_firewall_cmd(prog, &[], MAX_FIREWALL_OUTPUT_BYTES, per_cmd) {
            Ok((code, stdout, stderr)) => {
                let fw = parse_iptables_save(&stdout, &stderr, code, at_unix_ms);
                if fw.enabled.is_available() {
                    return fw;
                }
                if fw.enabled.reason() == Some(Reason::PermissionDenied)
                    && denied_fallback.is_none()
                {
                    denied_fallback = Some(fw);
                }
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) if e.kind() == std::io::ErrorKind::TimedOut => {
                return FirewallFacts::unavailable(Reason::SensorTimeout, &base_prov);
            }
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                let mut fw = FirewallFacts::unavailable(Reason::PermissionDenied, &base_prov);
                fw.backend = Reading::available("iptables".to_string(), base_prov.clone());
                if denied_fallback.is_none() {
                    denied_fallback = Some(fw);
                }
                break;
            }
            Err(_) => break,
        }
    }

    if let Some(denied) = denied_fallback {
        denied
    } else {
        FirewallFacts::unavailable(Reason::ToolMissing, &base_prov)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies that an nftables base chain with `policy drop` / `policy reject` and zero explicit
    /// rule lines reports `enabled == Some(true)` rather than falsely reporting disabled.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn parse_nft_ruleset_detects_default_drop_and_reject_policies_with_zero_rules() {
        let default_drop = concat!(
            "table inet filter {\n",
            "    chain input {\n",
            "        type filter hook input priority 0; policy drop;\n",
            "    }\n",
            "}\n",
        );
        let fw_drop = parse_nft_ruleset(default_drop, "", 0, 1_798_118_400_000);
        assert_eq!(fw_drop.enabled.value(), Some(&true));
        assert_eq!(fw_drop.rule_count.value(), Some(&0));
        assert_eq!(
            fw_drop.backend.value().map(String::as_str),
            Some("nftables")
        );

        let standalone_reject = concat!(
            "table inet filter {\n",
            "    chain input {\n",
            "        type filter hook input priority filter;\n",
            "        policy reject;\n",
            "    }\n",
            "}\n",
        );
        let fw_reject = parse_nft_ruleset(standalone_reject, "", 0, 1_798_118_400_000);
        assert_eq!(fw_reject.enabled.value(), Some(&true));
        assert_eq!(fw_reject.rule_count.value(), Some(&0));

        // Empty base chain with policy accept and zero rules stays disabled.
        let default_accept = concat!(
            "table inet filter {\n",
            "    chain input {\n",
            "        type filter hook input priority 0; policy accept;\n",
            "    }\n",
            "}\n",
        );
        let fw_accept = parse_nft_ruleset(default_accept, "", 0, 1_798_118_400_000);
        assert_eq!(fw_accept.enabled.value(), Some(&false));
        assert_eq!(fw_accept.rule_count.value(), Some(&0));
    }
}
