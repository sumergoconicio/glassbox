//! Module: glassbox-cli `sysinfo` deterministic JSON and human-readable text renderer.
//! File: sysinfo/render.rs.
//! Responsibility: Serialize `glassbox.sysinfo/v1` frames into single-object compact or pretty JSON with trailing LF and render deterministic human-readable text summaries with headers, units, unavailable reasons, and sampling hints.

use crate::hardware::{Facts, Reading};
use crate::sysinfo::frame::{
    FitFrameEnvelope, Frame, FrameError, FrameKind, HostFrame, InitFrameEnvelope, MetricEntry,
    MetricValue, sanitize_message,
};
use std::io::{self, Write};

/// Binary unit divisor for KiB (`2^10`).
const KIB: f64 = 1024.0;
/// Binary unit divisor for MiB (`2^20`).
const MIB: f64 = 1024.0 * 1024.0;
/// Binary unit divisor for GiB (`2^30`).
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
/// Binary unit divisor for TiB (`2^40`).
const TIB: f64 = 1024.0 * 1024.0 * 1024.0 * 1024.0;

/// Encodes a [`Frame`] as compact or pretty-printed JSON terminated by a single LF (`\n`).
///
/// Accepts `frame: &Frame` and `pretty: bool`.
/// Returns `Ok(Vec<u8>)` containing valid UTF-8 JSON ending with `\n`.
/// Returns [`serde_json::Error`] if serialization fails.
pub fn encode_json(frame: &Frame, pretty: bool) -> Result<Vec<u8>, serde_json::Error> {
    let mut bytes = if pretty {
        serde_json::to_vec_pretty(frame)?
    } else {
        serde_json::to_vec(frame)?
    };
    bytes.push(b'\n');
    Ok(bytes)
}

/// Encodes any serializable `glassbox.sysinfo/v1` envelope as compact or pretty JSON + LF.
///
/// Accepts `value: &T` and `pretty: bool`.
/// Returns `Ok(Vec<u8>)` ending with `\n` or [`serde_json::Error`].
pub fn encode_envelope_json<T: serde::Serialize>(
    value: &T,
    pretty: bool,
) -> Result<Vec<u8>, serde_json::Error> {
    let mut bytes = if pretty {
        serde_json::to_vec_pretty(value)?
    } else {
        serde_json::to_vec(value)?
    };
    bytes.push(b'\n');
    Ok(bytes)
}

/// Renders an [`InitFrameEnvelope`] as human-readable plain text.
///
/// Accepts `env: &InitFrameEnvelope` and `out: &mut dyn Write`. Returns `io::Result<()>`.
pub fn render_init_text(env: &InitFrameEnvelope, out: &mut dyn Write) -> io::Result<()> {
    writeln!(out, "Fleet Init: {}", env.frame.schema)?;
    writeln!(
        out,
        "Time: {}  Saved: {}",
        env.frame.at,
        if env.init.saved {
            "yes"
        } else {
            "no (preview)"
        }
    )?;
    if let Some(path) = &env.init.path {
        writeln!(out, "File: {path}")?;
    }
    if !env.frame.warnings.is_empty() {
        writeln!(out, "Warnings ({}):", env.frame.warnings.len())?;
        for w in &env.frame.warnings {
            writeln!(out, "  - [{}] {}", w.code, w.message)?;
        }
    }
    if env.init.candidates.is_empty() {
        writeln!(out, "\nNo literal SSH host aliases found in ~/.ssh/config.")?;
    } else {
        writeln!(out, "\nCandidates ({}):", env.init.candidates.len())?;
        for (idx, alias) in env.init.candidates.iter().enumerate() {
            writeln!(out, "  {}. {alias}", idx + 1)?;
        }
    }
    Ok(())
}

/// Renders a [`FitFrameEnvelope`] as human-readable plain text showing paired static vs live verdicts and rankings.
///
/// Accepts `env: &FitFrameEnvelope` and `out: &mut dyn Write`. Returns `io::Result<()>`.
pub fn render_fit_text(env: &FitFrameEnvelope, out: &mut dyn Write) -> io::Result<()> {
    writeln!(out, "Fleet Fit: {}", env.fit.target)?;
    writeln!(
        out,
        "Time: {}  Health: {}  Engine: {}  Ctx: {}  Chats: {}  KV: {}",
        env.frame.at,
        env.frame.health.as_str(),
        env.fit.engine,
        env.fit.ctx,
        env.fit.chats,
        env.fit.kv_quant.as_deref().unwrap_or("default")
    )?;
    render_alerts_and_warnings(&env.frame, out)?;

    for host in &env.fit.hosts {
        writeln!(
            out,
            "\n[Host: {}] (at {}  kv={})",
            host.id,
            host.at,
            host.kv_quant.as_deref().unwrap_or("n/a")
        )?;
        if let Some(err) = &host.error {
            writeln!(out, "  error[{}]: {}", err.code, err.message)?;
            continue;
        }
        for pool in &host.pools {
            let live_s = pool.live_usable_bytes.map(format_bytes).unwrap_or_else(|| {
                format!(
                    "unavailable ({})",
                    pool.unavailable.as_deref().unwrap_or("unknown")
                )
            });
            writeln!(
                out,
                "  Pool {}: total {}  static_usable {}  live_usable {}",
                pool.pool_id,
                format_bytes(pool.total_bytes),
                format_bytes(pool.static_usable_bytes),
                live_s
            )?;
        }
        for row in &host.rows {
            let static_min_hr = row
                .static_capacity
                .pools
                .iter()
                .map(|p| p.headroom_bytes)
                .min()
                .unwrap_or(0);
            let live_desc = match &row.live_headroom {
                Some(live) => {
                    let live_min_hr = live
                        .pools
                        .iter()
                        .map(|p| p.headroom_bytes)
                        .min()
                        .unwrap_or(0);
                    format!("{} (headroom {} B)", live.verdict, live_min_hr)
                }
                None => format!(
                    "unknown ({})",
                    row.live_reason.as_deref().unwrap_or("unavailable")
                ),
            };
            writeln!(
                out,
                "  {} ({}): static={} (headroom {} B)  live={}",
                row.row_id, row.quant_id, row.static_capacity.verdict, static_min_hr, live_desc
            )?;
        }
    }

    if !env.fit.rankings.is_empty() {
        writeln!(out, "\n[Rankings]")?;
        for r in &env.fit.rankings {
            writeln!(
                out,
                "  {}: static=[{}]  live=[{}]",
                r.row_id,
                r.static_capacity.join(", "),
                r.live_headroom.join(", ")
            )?;
        }
    }
    Ok(())
}

/// Renders a [`Frame`] as compact single-line JSONL plus trailing LF to `out`.
///
/// Accepts `frame: &Frame` and `out: &mut dyn Write`.
/// Returns `Ok(())` after writing exactly one compact JSON line ending in `\n`.
/// Propagates serialization or writer I/O errors.
pub fn render_jsonl(frame: &Frame, out: &mut dyn Write) -> io::Result<()> {
    render_json(frame, false, out)
}

/// Renders a [`Frame`] as compact or pretty-printed JSON plus trailing LF to `out`.
///
/// Accepts `frame: &Frame`, `pretty: bool`, and a mutable writer `out: &mut dyn Write`.
/// Returns `Ok(())` after all encoded bytes are written.
/// Returns [`io::Error`] with [`io::ErrorKind::InvalidData`] if JSON serialization fails,
/// or propagates any underlying write error from `out`.
pub fn render_json(frame: &Frame, pretty: bool, out: &mut dyn Write) -> io::Result<()> {
    let bytes = encode_json(frame, pretty)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
    out.write_all(&bytes)
}

/// Renders a [`Frame`] as deterministic human-readable plain text to `out`.
///
/// Shows host identity, uptime, overall health, active alerts, and warnings before grouped
/// metrics. When `filtered` is `true` or `facts` is `None`, renders strictly the projected
/// metrics in `frame` so hidden dependencies never appear. Shows units, unavailable reasons,
/// genuine zeros, and a `--sample 200ms` hint when any metric requires paired samples.
/// Accepts `frame: &Frame`, optional `facts: Option<&Facts>`, `filtered: bool`, and `out: &mut dyn Write`.
/// Returns `Ok(())` on success.
/// Propagates any [`io::Error`] returned by `out`.
pub fn render_text(
    frame: &Frame,
    facts: Option<&Facts>,
    filtered: bool,
    out: &mut dyn Write,
) -> io::Result<()> {
    if !frame.ok {
        if let Some(err) = &frame.error {
            return render_error_text(err, out);
        }
        return writeln!(out, "error[unknown]: operation failed");
    }

    if frame.kind == FrameKind::Report {
        return render_report_text(frame, out);
    }
    if frame.kind == FrameKind::Alert {
        writeln!(out, "Alert Event: {}", frame.schema)?;
        writeln!(out, "Time: {}  Health: {}", frame.at, frame.health.as_str())?;
        return render_alerts_and_warnings(frame, out);
    }
    if frame.kind == FrameKind::Fleet {
        return render_fleet_text(frame, out);
    }

    let primary_host = frame.hosts.first();
    render_header(frame, primary_host, facts, out)?;
    render_alerts_and_warnings(frame, out)?;

    if filtered || facts.is_none() {
        if let Some(host) = primary_host {
            render_projected_metrics(host, out)?;
        }
    } else if let Some(facts) = facts {
        render_full_facts_sections(facts, out)?;
    }

    if needs_sample_hint(frame, facts, filtered) {
        writeln!(
            out,
            "\nHint: rate metrics require two samples; use --sample 200ms when supported."
        )?;
    }

    Ok(())
}

/// Renders a multi-host `FrameKind::Fleet` observation round in deterministic plain text.
///
/// Accepts `frame: &Frame` and `out: &mut dyn Write`. Returns `io::Result<()>`.
fn render_fleet_text(frame: &Frame, out: &mut dyn Write) -> io::Result<()> {
    writeln!(
        out,
        "Fleet: {} hosts  Time: {}  Health: {}",
        frame.hosts.len(),
        frame.at,
        frame.health.as_str()
    )?;
    render_alerts_and_warnings(frame, out)?;
    for host in &frame.hosts {
        let collector = match host.collector {
            crate::sysinfo::frame::CollectorKind::Local => "local",
            crate::sysinfo::frame::CollectorKind::Glassbox => "glassbox",
            crate::sysinfo::frame::CollectorKind::Posix => "posix",
            crate::sysinfo::frame::CollectorKind::Http => "http",
        };
        let status = match host.status {
            crate::sysinfo::frame::HostStatus::Ok => "ok",
            crate::sysinfo::frame::HostStatus::Degraded => "degraded",
            crate::sysinfo::frame::HostStatus::Offline => "offline",
            crate::sysinfo::frame::HostStatus::Skipped => "skipped",
            crate::sysinfo::frame::HostStatus::Error => "error",
        };
        writeln!(
            out,
            "\n=== Host: {} (collector={collector} status={status} at={} elapsed={}ms) ===",
            host.id, host.at, host.elapsed_ms
        )?;
        if let Some(err) = &host.error {
            writeln!(out, "  error[{}]: {}", err.code, err.message)?;
        } else {
            render_projected_metrics(host, out)?;
        }
    }
    Ok(())
}

/// Renders a `FrameKind::Report` offline history rollup in deterministic plain text.
///
/// Displays report metadata, non-fatal warnings, timeline gaps/continuity counters, trapezoidal
/// power energy estimates, and bounded per-series statistics with nearest-rank p95 bin bounds.
/// Accepts `frame: &Frame` and `out: &mut dyn Write`.
/// Returns `Ok(())` on success or propagates any [`io::Error`] from `out`.
fn render_report_text(frame: &Frame, out: &mut dyn Write) -> io::Result<()> {
    writeln!(out, "Report: {}", frame.schema)?;
    writeln!(out, "Time: {}  Health: {}", frame.at, frame.health.as_str())?;

    if !frame.warnings.is_empty() {
        writeln!(out, "Warnings ({}):", frame.warnings.len())?;
        for warn in &frame.warnings {
            writeln!(out, "  - [{}] {}", warn.code, warn.message)?;
        }
    }

    let Some(rep) = &frame.report else {
        return writeln!(out, "\n(no report payload)");
    };

    writeln!(
        out,
        "Since: {}  Window: {:.1}s  Records: {}/{}",
        rep.since, rep.requested_seconds, rep.records_matched, rep.records_read
    )?;

    writeln!(out, "\n[Gaps]")?;
    writeln!(
        out,
        "  Failed Collections: {}  Reversals: {}  Boot Changes: {}  Gaps (>2x cadence): {}",
        rep.gaps.failed_collections,
        rep.gaps.timestamp_reversals,
        rep.gaps.boot_changes,
        rep.gaps.gap_count
    )?;
    writeln!(
        out,
        "  Truncated Tail: {}  Provisional Cadence: {}  Series Truncated: {}",
        rep.gaps.truncated_tail, rep.gaps.provisional_cadence, rep.series_truncated
    )?;

    if !rep.energy.is_empty() {
        writeln!(out, "\n[Energy]")?;
        for e in &rep.energy {
            let prov_tag = if e.provisional_cadence {
                ", provisional_cadence"
            } else {
                ""
            };
            writeln!(
                out,
                "  {} {} {} (scope {}): {:.6} kWh [estimated{prov_tag}]  covered {:.1}s / {:.1}s  skipped_spans {}  samples {}",
                e.host,
                e.address,
                e.field,
                e.scope,
                e.kwh,
                e.covered_seconds,
                e.requested_seconds,
                e.skipped_spans,
                e.sample_count
            )?;
        }
    }

    writeln!(out, "\n[Series ({})]", rep.series.len())?;
    if rep.series.is_empty() {
        writeln!(out, "  (no numeric series in window)")?;
    } else {
        for s in &rep.series {
            let ovf_tag = if s.p95_overflow { ", overflow" } else { "" };
            writeln!(
                out,
                "  {} {} {} ({}): count={} min={:.3} avg={:.3} max={:.3} p95=[{:.3}, {:.3}] [estimated{ovf_tag}]",
                s.host,
                s.address,
                s.field,
                s.unit,
                s.count,
                s.min,
                s.avg,
                s.max,
                s.p95_lower,
                s.p95_upper
            )?;
        }
    }

    Ok(())
}

/// Renders a structured [`FrameError`] in plain-text format.
///
/// Accepts `err: &FrameError` and `out: &mut dyn Write`.
/// Returns `Ok(())` on success.
/// Propagates any [`io::Error`] from `out`.
fn render_error_text(err: &FrameError, out: &mut dyn Write) -> io::Result<()> {
    writeln!(out, "error[{}]: {}", err.code, err.message)?;
    if let Some(suggestion) = &err.did_you_mean {
        writeln!(out, "did you mean: {suggestion}")?;
    }
    if let Some(hint) = &err.hint {
        writeln!(out, "hint: {hint}")?;
    }
    Ok(())
}

/// Renders the mandatory top-of-report Host, Time/Health/Elapsed, and Uptime header lines.
///
/// Accepts `frame`, optional `primary_host`, optional `facts`, and `out`.
/// Returns `Ok(())` on success.
/// Propagates any [`io::Error`] from `out`.
fn render_header(
    frame: &Frame,
    primary_host: Option<&HostFrame>,
    facts: Option<&Facts>,
    out: &mut dyn Write,
) -> io::Result<()> {
    let host_name = resolve_hostname(primary_host, facts);
    let os_summary = resolve_os_summary(facts);
    let elapsed_ms = primary_host.map(|h| h.elapsed_ms).unwrap_or(0);
    let uptime_display = resolve_uptime_display(primary_host, facts);

    if let Some(summary) = os_summary {
        writeln!(out, "Host: {host_name} ({summary})")?;
    } else {
        writeln!(out, "Host: {host_name}")?;
    }
    writeln!(
        out,
        "Time: {}  Health: {}  Elapsed: {}ms",
        frame.at,
        frame.health.as_str(),
        elapsed_ms
    )?;
    writeln!(out, "Uptime: {uptime_display}")?;
    Ok(())
}

/// Renders current alerts and non-fatal warnings immediately after the header block.
///
/// Accepts `frame: &Frame` and `out: &mut dyn Write`.
/// Returns `Ok(())` on success.
/// Propagates any [`io::Error`] from `out`.
fn render_alerts_and_warnings(frame: &Frame, out: &mut dyn Write) -> io::Result<()> {
    if frame.alerts.is_empty() {
        writeln!(out, "Alerts: none")?;
    } else {
        writeln!(out, "Alerts ({}):", frame.alerts.len())?;
        for alert in &frame.alerts {
            let obs = alert
                .observed
                .as_ref()
                .map(|val| format_metric_value(val, &alert.unit))
                .unwrap_or_else(|| "unknown".to_string());
            let thresh = alert
                .threshold
                .as_ref()
                .map(|val| format_metric_value(val, &alert.unit))
                .unwrap_or_else(|| "n/a".to_string());
            let stale_tag = if alert.stale { " (stale)" } else { "" };
            writeln!(
                out,
                "  - [{}] {} ({} {}): {} vs {}{}",
                alert.state, alert.name, alert.host, alert.address, obs, thresh, stale_tag
            )?;
        }
    }

    if !frame.warnings.is_empty() {
        writeln!(out, "Warnings ({}):", frame.warnings.len())?;
        for warn in &frame.warnings {
            if let Some(host) = &warn.host {
                writeln!(out, "  - [{}] ({host}) {}", warn.code, warn.message)?;
            } else {
                writeln!(out, "  - [{}] {}", warn.code, warn.message)?;
            }
        }
    }

    Ok(())
}

/// Renders projected metrics strictly from `host.metrics`, grouped by HwRAM noun.
///
/// Accepts `host: &HostFrame` and `out: &mut dyn Write`.
/// Returns `Ok(())` on success.
/// Propagates any [`io::Error`] from `out`.
fn render_projected_metrics(host: &HostFrame, out: &mut dyn Write) -> io::Result<()> {
    if host.metrics.is_empty() {
        writeln!(out, "\n(no matching metrics)")?;
        return Ok(());
    }

    let mut current_group: Option<&str> = None;
    for entry in &host.metrics {
        let noun = extract_address_noun(&entry.address);
        if current_group != Some(noun) {
            current_group = Some(noun);
            writeln!(out, "\n[{}]", noun_heading(noun))?;
        }
        render_metric_line(entry, out)?;
    }

    Ok(())
}

/// Renders a single [`MetricEntry`] line with explicit value/unit or unavailable reason and tags.
///
/// Accepts `entry: &MetricEntry` and `out: &mut dyn Write`.
/// Returns `Ok(())` on success.
/// Propagates any [`io::Error`] from `out`.
fn render_metric_line(entry: &MetricEntry, out: &mut dyn Write) -> io::Result<()> {
    let value_str = match (&entry.value, &entry.unavailable) {
        (Some(val), _) => format_metric_value(val, &entry.unit),
        (None, Some(reason)) => format!("unavailable ({reason})"),
        (None, None) => "unavailable (unknown)".to_string(),
    };

    let mut flags = Vec::new();
    if entry.source.class != "observed" {
        flags.push(entry.source.class.as_str());
    }
    if entry.source.estimated {
        flags.push("estimated");
    }
    if entry.source.partial {
        flags.push("partial");
    }

    if flags.is_empty() {
        writeln!(out, "  {} {} = {}", entry.address, entry.field, value_str)
    } else {
        writeln!(
            out,
            "  {} {} = {} [{}]",
            entry.address,
            entry.field,
            value_str,
            flags.join(", ")
        )
    }
}

/// Renders full unfiltered local hardware facts grouped into readable hardware sections.
///
/// Accepts `facts: &Facts` and `out: &mut dyn Write`.
/// Returns `Ok(())` on success.
/// Propagates any [`io::Error`] from `out`.
fn render_full_facts_sections(facts: &Facts, out: &mut dyn Write) -> io::Result<()> {
    // CPU
    writeln!(out, "\n[CPU]")?;
    writeln!(out, "  Model: {}", format_reading_str(&facts.cpu.model))?;
    writeln!(
        out,
        "  Topology: {} physical cores / {} logical threads ({})",
        format_reading_u32(&facts.cpu.physical_cores),
        format_reading_u32(&facts.cpu.logical_threads),
        facts.cpu.arch
    )?;
    writeln!(
        out,
        "  Frequency: {}",
        format_reading_f64(&facts.cpu.frequency_mhz, "MHz", 1)
    )?;
    writeln!(
        out,
        "  Busy: {}  Load (1m): {}",
        format_reading_f64(&facts.cpu.busy_pct, "%", 1),
        format_reading_f64(&facts.cpu.load_avg_1m, "", 2)
    )?;

    // Memory
    writeln!(out, "\n[Memory]")?;
    writeln!(
        out,
        "  Effective Total: {}  OS Visible: {}  Installed: {}",
        format_reading_bytes(&facts.memory.effective_total_bytes),
        format_reading_bytes(&facts.memory.os_visible_total_bytes),
        format_reading_bytes(&facts.memory.installed_bytes)
    )?;
    writeln!(
        out,
        "  Available: {}  Used: {}",
        format_reading_bytes(&facts.memory.available_bytes),
        format_reading_bytes(&facts.memory.used_bytes)
    )?;
    if facts.memory.cgroup_limit_bytes.is_available() {
        writeln!(
            out,
            "  Cgroup Limit: {}  Cgroup Usage: {}",
            format_reading_bytes(&facts.memory.cgroup_limit_bytes),
            format_reading_bytes(&facts.memory.cgroup_usage_bytes)
        )?;
    }
    writeln!(
        out,
        "  Swap: {} used / {} total (free: {})",
        format_reading_bytes(&facts.memory.swap_used_bytes),
        format_reading_bytes(&facts.memory.swap_total_bytes),
        format_reading_bytes(&facts.memory.swap_free_bytes)
    )?;
    if facts.memory.zfs_arc_bytes.is_available() {
        writeln!(
            out,
            "  ZFS ARC: {}",
            format_reading_bytes(&facts.memory.zfs_arc_bytes)
        )?;
    }
    if facts.memory.psi_some_avg10.is_available() || facts.memory.psi_full_avg10.is_available() {
        writeln!(
            out,
            "  Memory PSI (10s): some {}  full {}",
            format_reading_f64(&facts.memory.psi_some_avg10, "%", 2),
            format_reading_f64(&facts.memory.psi_full_avg10, "%", 2)
        )?;
    }
    if !facts.pools.is_empty() {
        for pool in &facts.pools {
            writeln!(
                out,
                "  Pool {} ({}): effective {}  available {}  used {}",
                pool.pool_id.0,
                pool.kind.as_str(),
                format_reading_bytes(&pool.effective_limit_bytes),
                format_reading_bytes(&pool.available_bytes),
                format_reading_bytes(&pool.used_bytes)
            )?;
        }
    }

    // GPUs
    if !facts.gpus.is_empty() {
        writeln!(out, "\n[GPU]")?;
        for gpu in &facts.gpus {
            let sleep_tag = if gpu.sleeping { " [sleeping]" } else { "" };
            writeln!(
                out,
                "  {} ({} / {} / pool {}){sleep_tag}: {}",
                gpu.entity_id,
                gpu.vendor_name,
                gpu.class.as_str(),
                gpu.pool_id.0,
                format_reading_str(&gpu.name)
            )?;
            writeln!(
                out,
                "    Driver: {}  VRAM: {} used / {} total (free: {})",
                format_reading_str(&gpu.driver),
                format_reading_bytes(&gpu.vram_used_bytes),
                format_reading_bytes(&gpu.vram_total_bytes),
                format_reading_bytes(&gpu.vram_free_bytes)
            )?;
            writeln!(
                out,
                "    Util: {}  Temp: {}  Fan: {}  Power: {}",
                format_reading_f64(&gpu.utilization_pct, "%", 1),
                format_reading_f64(&gpu.temp_c, "°C", 1),
                format_reading_f64(&gpu.fan_rpm, "RPM", 0),
                format_reading_f64(&gpu.power_w, "W", 1)
            )?;
            if let Reading::Available(link, _) = &gpu.pcie_link {
                let gen_s = link
                    .current_gen
                    .map(|g| format!("Gen{g}"))
                    .unwrap_or_else(|| "Gen?".to_string());
                let width_s = link
                    .current_width
                    .map(|w| format!("x{w}"))
                    .unwrap_or_else(|| "x?".to_string());
                let bw_s = link
                    .bandwidth_gb_s
                    .filter(|bw| bw.is_finite())
                    .map(|bw| format!("{bw:.2} GB/s"))
                    .unwrap_or_else(|| "unavailable".to_string());
                let narrowed_s = if link.narrowed { " (narrowed)" } else { "" };
                writeln!(out, "    PCIe: {gen_s} {width_s} ({bw_s}){narrowed_s}")?;
            }
        }
    }

    // Disks
    if !facts.disks.is_empty() {
        writeln!(out, "\n[Disk]")?;
        for disk in &facts.disks {
            writeln!(
                out,
                "  {} ({}, {}): {} available / {} total (used: {})",
                sanitize_message(&disk.mount_point),
                sanitize_message(&disk.fs_type),
                sanitize_message(&disk.device),
                format_reading_bytes(&disk.available_bytes),
                format_reading_bytes(&disk.total_bytes),
                format_reading_bytes(&disk.used_bytes)
            )?;
        }
    }

    // Network
    if !facts.interfaces.is_empty() || !facts.rdma_ports.is_empty() {
        writeln!(out, "\n[Network]")?;
        if facts.default_gateway_v4.is_available() || facts.default_gateway_v6.is_available() {
            writeln!(
                out,
                "  Gateways: v4 {}  v6 {}",
                format_reading_str(&facts.default_gateway_v4),
                format_reading_str(&facts.default_gateway_v6)
            )?;
        }
        for iface in &facts.interfaces {
            let ips = if iface.ipv4.is_empty() && iface.ipv6.is_empty() {
                "none".to_string()
            } else {
                let mut combined = Vec::with_capacity(iface.ipv4.len() + iface.ipv6.len());
                combined.extend(iface.ipv4.iter().cloned());
                combined.extend(iface.ipv6.iter().cloned());
                combined.join(", ")
            };
            writeln!(
                out,
                "  {} ({}): state {}  speed {}  ips [{}]",
                sanitize_message(&iface.name),
                iface.kind.as_str(),
                format_reading_str(&iface.operstate),
                format_reading_f64(&iface.link_speed_mbps, "Mbps", 0),
                sanitize_message(&ips)
            )?;
        }
        for port in &facts.rdma_ports {
            writeln!(
                out,
                "  RDMA {}:{} ({}): state {}  rate {}",
                sanitize_message(&port.device),
                port.port,
                sanitize_message(&port.link_layer),
                sanitize_message(&port.state),
                format_reading_f64(&port.rate_gbps, "Gb/s", 1)
            )?;
        }
    }

    // Temperatures
    if !facts.temps.is_empty() {
        writeln!(out, "\n[Temperature]")?;
        for temp in &facts.temps {
            writeln!(
                out,
                "  {} ({}): {}",
                sanitize_message(&temp.label),
                sanitize_message(&temp.chip),
                format_reading_f64(&temp.temp_c, "°C", 1)
            )?;
        }
    }

    // Fans
    if !facts.fans.is_empty() {
        writeln!(out, "\n[Fan]")?;
        for fan in &facts.fans {
            writeln!(
                out,
                "  {} ({}): {}",
                sanitize_message(&fan.label),
                sanitize_message(&fan.chip),
                format_reading_f64(&fan.rpm, "RPM", 0)
            )?;
        }
    }

    // Power
    if !facts.power_meters.is_empty() {
        writeln!(out, "\n[Power]")?;
        for meter in &facts.power_meters {
            let nested_tag = if meter.nested { " [nested]" } else { "" };
            writeln!(
                out,
                "  {} (scope {}){nested_tag}: {}  energy {}",
                sanitize_message(&meter.label),
                sanitize_message(&meter.scope),
                format_reading_f64(&meter.watts, "W", 2),
                format_reading_u64(&meter.energy_uj, "uJ")
            )?;
        }
    }

    // Batteries
    if !facts.batteries.is_empty() {
        writeln!(out, "\n[Battery]")?;
        for bat in &facts.batteries {
            writeln!(
                out,
                "  {}: {} ({})  power {}  health {}  cycles {}",
                sanitize_message(&bat.name),
                format_reading_f64(&bat.capacity_pct, "%", 1),
                format_reading_str(&bat.status),
                format_reading_f64(&bat.power_w, "W", 2),
                format_reading_f64(&bat.health_pct, "%", 1),
                format_reading_u64(&bat.cycle_count, "")
            )?;
        }
    }

    // Opt-in Top Processes
    if !facts.processes.is_empty() {
        writeln!(out, "\n[Processes]")?;
        let cap = facts.top_limit.unwrap_or(facts.processes.len());
        for proc_entry in facts.processes.iter().take(cap) {
            writeln!(
                out,
                "  PID {} ({}): rss {}  gpu {}  cpu {}",
                proc_entry.pid,
                sanitize_message(&proc_entry.name),
                format_reading_bytes(&proc_entry.rss_bytes),
                format_reading_bytes(&proc_entry.gpu_mem_bytes),
                format_reading_f64(&proc_entry.cpu_pct, "%", 1)
            )?;
        }
    }

    // Opt-in Listening Ports
    if !facts.ports.is_empty() {
        writeln!(out, "\n[Listening Ports]")?;
        for port in &facts.ports {
            writeln!(
                out,
                "  {} {} {}:{}  scope {}  owner {} (pid {})",
                sanitize_message(&port.proto),
                sanitize_message(&port.state),
                sanitize_message(&port.local_addr),
                port.local_port,
                format_reading_str(&port.bind_scope),
                format_reading_str(&port.owner),
                format_reading_u32(&port.pid)
            )?;
        }
    }

    // Opt-in Firewall Posture
    if let Some(fw) = &facts.firewall {
        writeln!(out, "\n[Firewall]")?;
        writeln!(
            out,
            "  Backend: {}  Enabled: {}  Rules: {}",
            format_reading_str(&fw.backend),
            match &fw.enabled {
                Reading::Available(b, _) => b.to_string(),
                Reading::Unavailable(r, _) => format!("unavailable ({})", r.as_str()),
            },
            format_reading_u64(&fw.rule_count, "")
        )?;
        writeln!(
            out,
            "  Allowed Ports: {}  Denied Ports: {}",
            format_reading_str(&fw.allowed_ports),
            format_reading_str(&fw.denied_ports)
        )?;
    }

    // Opt-in External IP
    if let Some(ext_ip) = &facts.external_ip {
        writeln!(out, "\n[External IP]")?;
        writeln!(out, "  Address: {}", format_reading_str(ext_ip))?;
    }

    // L4 Memory Slope (watch mode)
    if let Some(slope) = &facts.oom_slope {
        writeln!(out, "\n[Memory Slope]")?;
        writeln!(
            out,
            "  OOM Slope: {}  Samples: {}  Span: {:.1}s  Provider: {}",
            format_reading_f64(&slope.slope_gib_per_min, "GiB/min", 3),
            slope.sample_count,
            slope.span_secs,
            sanitize_message(&slope.provider)
        )?;
    }

    Ok(())
}

/// Resolves the best display hostname from `facts`, projected `frame` metrics, or host ID.
///
/// Accepts optional `primary_host` and optional `facts`.
/// Returns a sanitized display hostname string.
/// Performs no I/O and cannot fail.
fn resolve_hostname(primary_host: Option<&HostFrame>, facts: Option<&Facts>) -> String {
    if let Some(name) = facts.and_then(|f| f.host.hostname.value()) {
        let cleaned = sanitize_message(name);
        if !cleaned.is_empty() {
            return cleaned;
        }
    }
    if let Some(host) = primary_host {
        if let Some(entry) = host
            .metrics
            .iter()
            .find(|m| m.field == "hostname" && extract_address_noun(&m.address) == "host")
            && let Some(MetricValue::Text(name)) = &entry.value
            && !name.is_empty()
        {
            return name.clone();
        }
        return host.id.clone();
    }
    "local".to_string()
}

/// Resolves a concise OS/kernel/architecture string from `facts` when available.
///
/// Accepts optional `facts: Option<&Facts>`.
/// Returns `Some(String)` containing OS, optional kernel release, and architecture, or `None`.
/// Performs no I/O and cannot fail.
fn resolve_os_summary(facts: Option<&Facts>) -> Option<String> {
    let facts = facts?;
    let os_label = facts
        .host
        .os_pretty
        .value()
        .map(|s| sanitize_message(s))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| sanitize_message(&facts.host.os));
    let kernel = facts
        .host
        .kernel_release
        .value()
        .map(|s| sanitize_message(s))
        .filter(|s| !s.is_empty());

    let summary = match kernel {
        Some(k) => format!("{os_label}; kernel {k}; {}", facts.host.arch),
        None => format!("{os_label}; {}", facts.host.arch),
    };
    Some(summary)
}

/// Resolves a human-readable uptime string from `facts` or `primary_host` metrics.
///
/// Accepts optional `primary_host` and optional `facts`.
/// Returns a formatted duration string (for example `"1d 02h 03m 04s"`) or `"unavailable (<reason>)"`.
/// Performs no I/O and cannot fail.
fn resolve_uptime_display(primary_host: Option<&HostFrame>, facts: Option<&Facts>) -> String {
    if let Some(facts) = facts {
        return match &facts.host.uptime_secs {
            Reading::Available(secs, _) if secs.is_finite() && *secs >= 0.0 => {
                format_uptime_seconds(*secs)
            }
            Reading::Available(_, _) => "unavailable (invalid_data)".to_string(),
            Reading::Unavailable(reason, _) => format!("unavailable ({})", reason.as_str()),
        };
    }

    if let Some(host) = primary_host
        && let Some(entry) = host
            .metrics
            .iter()
            .find(|m| m.field == "uptime_secs" && extract_address_noun(&m.address) == "host")
    {
        return match (&entry.value, &entry.unavailable) {
            (Some(MetricValue::Float(secs)), _) if secs.is_finite() && *secs >= 0.0 => {
                format_uptime_seconds(*secs)
            }
            (None, Some(reason)) => format!("unavailable ({reason})"),
            _ => "unavailable (unknown)".to_string(),
        };
    }

    "unavailable (not_present)".to_string()
}

/// Formats a non-negative uptime in seconds into a compact human-readable duration.
///
/// Accepts `secs: f64` (assumed finite and non-negative).
/// Returns a deterministic string such as `"45s"`, `"12m 05s"`, `"3h 04m 05s"`, or `"2d 04h 15m 10s"`.
/// Performs no I/O and cannot fail.
fn format_uptime_seconds(secs: f64) -> String {
    let total = secs.floor() as u64;
    let days = total / 86_400;
    let hours = (total % 86_400) / 3_600;
    let minutes = (total % 3_600) / 60;
    let seconds = total % 60;

    if days > 0 {
        format!("{days}d {hours:02}h {minutes:02}m {seconds:02}s")
    } else if hours > 0 {
        format!("{hours}h {minutes:02}m {seconds:02}s")
    } else if minutes > 0 {
        format!("{minutes}m {seconds:02}s")
    } else {
        format!("{seconds}s")
    }
}

/// Checks whether the rendered view contains any `insufficient_samples` readings that benefit
/// from a `--sample 200ms` hint.
///
/// Accepts `frame`, optional `facts`, and `filtered`.
/// Returns `true` if any visible metric in `frame` has `unavailable == Some("insufficient_samples")`,
/// or in unfiltered mode if CPU busy percentage is `insufficient_samples`.
/// Cannot fail.
fn needs_sample_hint(frame: &Frame, facts: Option<&Facts>, filtered: bool) -> bool {
    if frame.hosts.iter().any(|h| {
        h.metrics
            .iter()
            .any(|m| m.unavailable.as_deref() == Some("insufficient_samples"))
    }) {
        return true;
    }
    if !filtered
        && let Some(facts) = facts
        && facts
            .cpu
            .busy_pct
            .reason()
            .is_some_and(|r| r.as_str() == "insufficient_samples")
    {
        return true;
    }
    false
}

/// Extracts the `<noun>` segment (index 3) from a canonical 7-segment `hw:` address.
///
/// Accepts `address: &str`.
/// Returns the noun slice or `"other"` if the address has fewer than 4 colon-separated segments.
/// Cannot fail.
fn extract_address_noun(address: &str) -> &str {
    address.split(':').nth(3).unwrap_or("other")
}

/// Maps a canonical HwRAM noun into a human-readable section heading.
///
/// Accepts `noun: &str`.
/// Returns a static title-cased section heading string.
/// Cannot fail.
fn noun_heading(noun: &str) -> &'static str {
    match noun {
        "host" => "Host",
        "cpu" => "CPU",
        "gpu" => "GPU",
        "mem" => "Memory",
        "disk" => "Disk",
        "net" => "Network",
        "temp" => "Temperature",
        "fan" => "Fan",
        "power" => "Power",
        "battery" => "Battery",
        "proc" => "Process",
        "health" => "Health",
        "alert" => "Alert",
        "poll" => "Poll",
        _ => "Other",
    }
}

/// Formats a [`MetricValue`] alongside its explicit wire unit for human-readable display.
///
/// Accepts `value: &MetricValue` and `unit: &str`.
/// Returns a deterministic display string.
/// Performs no I/O and cannot fail.
fn format_metric_value(value: &MetricValue, unit: &str) -> String {
    match value {
        MetricValue::Bool(b) => b.to_string(),
        MetricValue::Uint(v) => match unit {
            "bytes" => format_bytes(*v),
            "count" | "text" | "bool" | "" => v.to_string(),
            other => format!("{v} {}", display_unit(other)),
        },
        MetricValue::Int(v) => match unit {
            "count" | "text" | "bool" | "" => v.to_string(),
            other => format!("{v} {}", display_unit(other)),
        },
        MetricValue::Float(v) => {
            if !v.is_finite() {
                return "unavailable (invalid_data)".to_string();
            }
            let normalized = if *v == 0.0 { 0.0 } else { *v };
            match unit {
                "percent" => format!("{normalized:.1}%"),
                "celsius" => format!("{normalized:.1} °C"),
                "rpm" => format!("{normalized:.0} RPM"),
                "watts" => format!("{normalized:.2} W"),
                "mhz" => format!("{normalized:.1} MHz"),
                "mbps" => format!("{normalized:.0} Mbps"),
                "gbps" => format!("{normalized:.1} Gb/s"),
                "gb_s" => format!("{normalized:.2} GB/s"),
                "seconds" => format!("{normalized:.1} s"),
                "ratio" | "" => format!("{normalized:.2}"),
                other => format!("{normalized:.2} {}", display_unit(other)),
            }
        }
        MetricValue::Text(s) => s.clone(),
    }
}

/// Maps wire unit identifiers into concise display symbols.
///
/// Accepts `unit: &str`.
/// Returns a display unit string slice.
/// Cannot fail.
fn display_unit(unit: &str) -> &str {
    match unit {
        "bytes" => "B",
        "percent" => "%",
        "celsius" => "°C",
        "rpm" => "RPM",
        "watts" => "W",
        "microjoules" => "uJ",
        "mhz" => "MHz",
        "mts" => "MT/s",
        "mbps" => "Mbps",
        "gbps" => "Gb/s",
        "gb_s" => "GB/s",
        "bytes_per_sec" => "B/s",
        "gib_per_min" => "GiB/min",
        "seconds" => "s",
        other => other,
    }
}

/// Formats an integer byte count into deterministic binary units (`B`, `KiB`, `MiB`, `GiB`, `TiB`).
///
/// Accepts `bytes: u64`.
/// Returns a formatted string preserving exact `0 B` for zero.
/// Cannot fail.
fn format_bytes(bytes: u64) -> String {
    let val = bytes as f64;
    if val >= TIB {
        format!("{:.2} TiB", val / TIB)
    } else if val >= GIB {
        format!("{:.2} GiB", val / GIB)
    } else if val >= MIB {
        format!("{:.1} MiB", val / MIB)
    } else if val >= KIB {
        format!("{:.1} KiB", val / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Formats a [`Reading<String>`] into sanitized text or `unavailable (<reason>)`.
///
/// Accepts `reading: &Reading<String>`.
/// Returns a display string.
/// Cannot fail.
fn format_reading_str(reading: &Reading<String>) -> String {
    match reading {
        Reading::Available(s, _) => sanitize_message(s),
        Reading::Unavailable(reason, _) => format!("unavailable ({})", reason.as_str()),
    }
}

/// Formats a [`Reading<u32>`] into a count or `unavailable (<reason>)`.
///
/// Accepts `reading: &Reading<u32>`.
/// Returns a display string.
/// Cannot fail.
fn format_reading_u32(reading: &Reading<u32>) -> String {
    match reading {
        Reading::Available(v, _) => v.to_string(),
        Reading::Unavailable(reason, _) => format!("unavailable ({})", reason.as_str()),
    }
}

/// Formats a [`Reading<u64>`] with an optional unit suffix or `unavailable (<reason>)`.
///
/// Accepts `reading: &Reading<u64>` and `unit: &str`.
/// Returns a display string preserving genuine `0`.
/// Cannot fail.
fn format_reading_u64(reading: &Reading<u64>, unit: &str) -> String {
    match reading {
        Reading::Available(v, _) => {
            if unit.is_empty() {
                v.to_string()
            } else {
                format!("{v} {unit}")
            }
        }
        Reading::Unavailable(reason, _) => format!("unavailable ({})", reason.as_str()),
    }
}

/// Formats a [`Reading<u64>`] byte quantity in binary units or `unavailable (<reason>)`.
///
/// Accepts `reading: &Reading<u64>`.
/// Returns a display string.
/// Cannot fail.
fn format_reading_bytes(reading: &Reading<u64>) -> String {
    match reading {
        Reading::Available(v, _) => format_bytes(*v),
        Reading::Unavailable(reason, _) => format!("unavailable ({})", reason.as_str()),
    }
}

/// Formats a [`Reading<f64>`] with fixed decimal precision and unit, guarding non-finite floats.
///
/// Accepts `reading: &Reading<f64>`, `unit: &str`, and `decimals: usize`.
/// Returns a deterministic display string or `unavailable (<reason>)`.
/// Cannot fail.
fn format_reading_f64(reading: &Reading<f64>, unit: &str, decimals: usize) -> String {
    match reading {
        Reading::Available(v, _) => {
            if !v.is_finite() {
                return "unavailable (invalid_data)".to_string();
            }
            let normalized = if *v == 0.0 { 0.0 } else { *v };
            if unit.is_empty() {
                format!("{normalized:.decimals$}")
            } else if unit == "%" {
                format!("{normalized:.decimals$}%")
            } else {
                format!("{normalized:.decimals$} {unit}")
            }
        }
        Reading::Unavailable(reason, _) => format!("unavailable ({})", reason.as_str()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{
        BatteryFact, FanSensorFact, PowerMeterFact, Provenance, Reason, TempSensorFact,
    };
    use crate::sysinfo::args::{ResolvedFormat, RunMode, ValidatedArgs};
    use crate::sysinfo::frame::{ERR_INVALID_SELECTOR, FrameKind, HealthStatus, SCHEMA_NAME};
    use crate::sysinfo::plan::compile_local;

    /// Constructs a synthetic local [`Facts`] fixture with host, CPU, memory, temp, fan, power, and battery readings.
    ///
    /// Accepts no arguments.
    /// Returns a populated [`Facts`] fixture with genuine zeros and an `insufficient_samples` CPU busy reading.
    /// Cannot fail.
    fn sample_facts() -> Facts {
        let prov = Provenance::observed("fixture", 1_798_118_400_000);
        let mut facts = Facts::empty(
            1_798_118_400_000,
            "linux",
            "x86_64",
            Reason::NotPresent,
            &prov,
        );
        facts.monotonic_elapsed_ms = 7;
        facts.host.hostname = Reading::available("gb1-test".to_string(), prov.clone());
        facts.host.os_pretty = Reading::available("Ubuntu 24.04 LTS".to_string(), prov.clone());
        facts.host.kernel_release = Reading::available("6.8.0-generic".to_string(), prov.clone());
        facts.host.uptime_secs = Reading::available(93_784.0, prov.clone());

        facts.cpu.model = Reading::available("Test CPU 16-Core".to_string(), prov.clone());
        facts.cpu.physical_cores = Reading::available(16, prov.clone());
        facts.cpu.logical_threads = Reading::available(32, prov.clone());
        facts.cpu.frequency_mhz = Reading::available(3600.0, prov.clone());
        facts.cpu.busy_pct = Reading::unavailable(Reason::InsufficientSamples, prov.clone());
        facts.cpu.load_avg_1m = Reading::available(0.42, prov.clone());

        facts.memory.effective_total_bytes =
            Reading::available(64 * 1024 * 1024 * 1024, prov.clone());
        facts.memory.os_visible_total_bytes =
            Reading::available(64 * 1024 * 1024 * 1024, prov.clone());
        facts.memory.available_bytes = Reading::available(48 * 1024 * 1024 * 1024, prov.clone());
        facts.memory.used_bytes = Reading::available(16 * 1024 * 1024 * 1024, prov.clone());

        facts.temps.push(TempSensorFact {
            entity_id: "temp:pkg0".to_string(),
            label: "Package 0".to_string(),
            chip: "coretemp".to_string(),
            temp_c: Reading::available(42.5, prov.clone()),
        });
        facts.fans.push(FanSensorFact {
            entity_id: "fan:0".to_string(),
            label: "Chassis Fan".to_string(),
            chip: "nct6775".to_string(),
            rpm: Reading::available(0.0, prov.clone()),
        });
        facts.power_meters.push(PowerMeterFact {
            entity_id: "rapl0".to_string(),
            label: "Package Power".to_string(),
            scope: "package".to_string(),
            nested: false,
            watts: Reading::available(35.25, prov.clone()),
            energy_uj: Reading::available(123_456, prov.clone()),
            max_energy_range_uj: None,
        });
        facts.batteries.push(BatteryFact {
            entity_id: "battery:BAT0".to_string(),
            name: "BAT0".to_string(),
            capacity_pct: Reading::available(100.0, prov.clone()),
            status: Reading::available("Full".to_string(), prov.clone()),
            power_w: Reading::available(0.0, prov.clone()),
            health_pct: Reading::available(99.0, prov.clone()),
            cycle_count: Reading::available(0, prov),
        });

        facts
    }

    /// Verifies compact and pretty JSON encoding include a single trailing LF and round-trip cleanly.
    ///
    /// Accepts no arguments.
    /// Returns nothing; panics if any assertion fails.
    /// Cannot fail outside assertion failures.
    #[test]
    fn encode_and_render_json_compact_and_pretty() {
        let facts = sample_facts();
        let plan = compile_local(&ValidatedArgs {
            mode: RunMode::Snapshot,
            format: ResolvedFormat::Json,
            pretty: false,
            select: Some("hw:local:L2:power:*".to_string()),
            output_dir: None,
            sample: None,
            top: None,
            ports: false,
            firewall: false,
            external_ip: false,
            watch: None,
        })
        .expect("selector valid");
        let frame = Frame::from_local_facts(&facts, &plan);

        let compact = encode_json(&frame, false).expect("compact encode");
        assert!(compact.ends_with(b"\n"));
        assert_eq!(compact.iter().filter(|&&b| b == b'\n').count(), 1);
        let parsed: Frame = serde_json::from_slice(&compact).expect("compact round-trip");
        assert_eq!(parsed, frame);

        let mut pretty_buf = Vec::new();
        render_json(&frame, true, &mut pretty_buf).expect("pretty render");
        assert!(pretty_buf.ends_with(b"\n"));
        assert!(pretty_buf.iter().filter(|&&b| b == b'\n').count() > 5);
        let parsed_pretty: Frame = serde_json::from_slice(&pretty_buf).expect("pretty round-trip");
        assert_eq!(parsed_pretty, frame);
    }

    /// Verifies SI-V-04 machine error envelopes render as exactly one sanitized JSON object plus LF.
    ///
    /// Accepts no arguments.
    /// Returns nothing; panics if any assertion fails.
    /// Cannot fail outside assertion failures.
    #[test]
    fn render_json_error_frame_single_line() {
        let frame = Frame::error(
            ERR_INVALID_SELECTOR,
            "Layer L3 holds credentials and is permanently excluded from telemetry.",
            Some("Use L0, L1, L2, L4, L5, or *."),
            Some((9, 11)),
            None,
        );
        let mut buf = Vec::new();
        render_json(&frame, false, &mut buf).expect("render error json");
        assert!(buf.ends_with(b"\n"));
        assert_eq!(buf.iter().filter(|&&b| b == b'\n').count(), 1);

        let parsed: serde_json::Value = serde_json::from_slice(&buf).expect("valid json");
        assert_eq!(parsed["schema"], SCHEMA_NAME);
        assert_eq!(parsed["schema_version"], 1);
        assert_eq!(parsed["kind"], "error");
        assert_eq!(parsed["ok"], false);
        assert_eq!(parsed["health"], "unknown");
        assert_eq!(parsed["error"]["code"], ERR_INVALID_SELECTOR);
        assert_eq!(parsed["error"]["span"], serde_json::json!([9, 11]));
    }

    /// Verifies unfiltered text output puts Host, Health, Uptime, and Alerts before grouped metrics,
    /// renders units, genuine zeros, unavailable reasons, and includes the `--sample 200ms` hint.
    ///
    /// Accepts no arguments.
    /// Returns nothing; panics if any assertion fails.
    /// Cannot fail outside assertion failures.
    #[test]
    fn render_text_header_order_units_zeros_and_sample_hint() {
        let facts = sample_facts();
        let plan = compile_local(&ValidatedArgs {
            mode: RunMode::Snapshot,
            format: ResolvedFormat::Text,
            pretty: false,
            select: None,
            output_dir: None,
            sample: None,
            top: None,
            ports: false,
            firewall: false,
            external_ip: false,
            watch: None,
        })
        .expect("unfiltered plan");
        let frame = Frame::from_local_facts(&facts, &plan);
        assert_eq!(frame.kind, FrameKind::Snapshot);
        assert_eq!(frame.health, HealthStatus::Ok);

        let mut buf = Vec::new();
        render_text(&frame, Some(&facts), false, &mut buf).expect("render text");
        let text = String::from_utf8(buf).expect("valid utf-8");

        let host_pos = text.find("Host: gb1-test").expect("host header");
        let health_pos = text.find("Health: ok").expect("health header");
        let uptime_pos = text.find("Uptime: 1d 02h 03m 04s").expect("uptime header");
        let alerts_pos = text.find("Alerts: none").expect("alerts header");
        let cpu_pos = text.find("[CPU]").expect("cpu section");

        assert!(host_pos < health_pos);
        assert!(health_pos < uptime_pos);
        assert!(uptime_pos < alerts_pos);
        assert!(alerts_pos < cpu_pos);

        assert!(text.contains("unavailable (insufficient_samples)"));
        assert!(text.contains("64.00 GiB"));
        assert!(text.contains("42.5 °C"));
        assert!(text.contains("0 RPM"));
        assert!(text.contains("35.25 W"));
        assert!(text.contains("cycles 0"));
        assert!(text.contains("--sample 200ms"));
    }

    /// Verifies filtered text output for Frank's `hw:local:L2:power:*` shows only power metrics
    /// and does not leak CPU, memory, GPU, or process sections.
    ///
    /// Accepts no arguments.
    /// Returns nothing; panics if any assertion fails.
    /// Cannot fail outside assertion failures.
    #[test]
    fn render_text_filtered_hides_unselected_families() {
        let facts = sample_facts();
        let plan = compile_local(&ValidatedArgs {
            mode: RunMode::Snapshot,
            format: ResolvedFormat::Text,
            pretty: false,
            select: Some("hw:local:L2:power:*".to_string()),
            output_dir: None,
            sample: None,
            top: None,
            ports: false,
            firewall: false,
            external_ip: false,
            watch: None,
        })
        .expect("power plan");
        let frame = Frame::from_local_facts(&facts, &plan);

        let mut buf = Vec::new();
        render_text(&frame, Some(&facts), true, &mut buf).expect("render filtered text");
        let text = String::from_utf8(buf).expect("valid utf-8");

        assert!(text.contains("Host: gb1-test"));
        assert!(text.contains("[Power]"));
        assert!(text.contains("hw:local:L2:power:local:rapl0:val watts = 35.25 W"));
        assert!(!text.contains("[CPU]"));
        assert!(!text.contains("[Memory]"));
        assert!(!text.contains("[Process]"));
        assert!(!text.contains("--sample 200ms"));
    }

    /// Verifies error frames render cleanly in text mode and rendering is byte-deterministic.
    ///
    /// Accepts no arguments.
    /// Returns nothing; panics if any assertion fails.
    /// Cannot fail outside assertion failures.
    #[test]
    fn render_text_error_and_determinism() {
        let err_frame = Frame::error(
            ERR_INVALID_SELECTOR,
            "Unknown telemetry noun.",
            Some("Check ADR-005 noun registry."),
            Some((12, 18)),
            Some("mem"),
        );

        let mut first = Vec::new();
        let mut second = Vec::new();
        render_text(&err_frame, None, false, &mut first).expect("first render");
        render_text(&err_frame, None, false, &mut second).expect("second render");
        assert_eq!(first, second);

        let text = String::from_utf8(first).expect("utf-8");
        assert!(text.contains("error[invalid_selector]: Unknown telemetry noun."));
        assert!(text.contains("did you mean: mem"));
        assert!(text.contains("hint: Check ADR-005 noun registry."));
    }
}
