//! Module: glassbox-cli `sysinfo` paired delta engine, supervised helper isolation, and AMD SMU backoff.
//! File: sysinfo/sample.rs.
//! Responsibility: Derive monotonic rate telemetry across paired hardware snapshots (`derive`), enforce counter-reset and single-wrap rules, isolate slow device reads in bounded reaped child helpers (`<= 4` total, `1` per device, `64 KiB`, `<= 2s`), and apply exponential SMU failure backoff (`2s..120s`).

#[cfg(test)]
use crate::hardware::facts::ProcessSampleFact;
use crate::hardware::facts::{Facts, LeaseSummaryFact, Provenance, Reading, Reason};
use crate::hardware::linux::rank_top_processes;
use crate::sysinfo::args::ValidatedArgs;
use crate::sysinfo::frame::Frame;
use crate::sysinfo::plan::{Plan, compile};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Minimum accepted `--sample` interval (`100ms`).
pub const MIN_SAMPLE_DURATION: Duration = Duration::from_millis(100);

/// Maximum accepted `--sample` interval (`60s`).
pub const MAX_SAMPLE_DURATION: Duration = Duration::from_secs(60);

/// Maximum concurrent supervised device helper children across a host (`ADR-002`).
pub const MAX_SUPERVISED_HELPERS: usize = 4;

/// Maximum reply payload accepted from one supervised helper (`64 KiB`).
pub const MAX_HELPER_REPLY_BYTES: usize = 64 * 1024;

/// Maximum per-helper execution wall-clock timeout (`2s`).
pub const MAX_HELPER_TIMEOUT: Duration = Duration::from_secs(2);

/// Bounded synchronous reap window after `SIGKILL` (`20ms`) before handing an un-reaped child
/// (e.g., stuck in uninterruptible kernel `D`-state I/O) to a detached background reaper thread.
const HELPER_SYNC_REAP_WINDOW: Duration = Duration::from_millis(20);

/// Initial AMD SMU failure backoff duration (`2s`).
pub const SMU_BACKOFF_INITIAL: Duration = Duration::from_secs(2);

/// Maximum AMD SMU exponential backoff cap (`120s`).
pub const SMU_BACKOFF_MAX: Duration = Duration::from_secs(120);

/// Sanity ceiling in watts for validating a single `powercap` energy counter wrap (`10 kW`).
const MAX_PLAUSIBLE_WRAP_WATTS: f64 = 10_000.0;

/// Per-collection budget for paired sampled reads (`2s`).
const SAMPLED_COLLECT_BUDGET: Duration = Duration::from_secs(2);

/// Computes a non-decreasing `u64` counter delta, returning [`Reason::CounterReset`] on decrease.
///
/// Accepts `prev: u64` and `now: u64`. Returns `Ok(now - prev)` when `now >= prev` or
/// `Err(Reason::CounterReset)` when `now < prev`. Performs no I/O and cannot fail.
fn checked_counter_delta(prev: u64, now: u64) -> Result<u64, Reason> {
    if now < prev {
        Err(Reason::CounterReset)
    } else {
        Ok(now - prev)
    }
}

/// Computes derived watts from two cumulative `energy_uj` readings, allowing at most one plausible wrap.
///
/// Accepts `prev_uj`, `now_uj`, optional `max_energy_range_uj`, and positive `elapsed_secs`.
/// Rejects unexplained decreases (missing `max_energy_range_uj`, `prev_uj >= max_uj`, `now_uj >= max_uj`,
/// or wrapped rate exceeding [`MAX_PLAUSIBLE_WRAP_WATTS`]) with [`Reason::CounterReset`].
/// Returns `Ok(watts)` or `Err(Reason)`. Performs no I/O.
pub fn derive_powercap_watts(
    prev_uj: u64,
    now_uj: u64,
    max_energy_range_uj: Option<u64>,
    elapsed_secs: f64,
) -> Result<f64, Reason> {
    if !elapsed_secs.is_finite() || elapsed_secs <= 0.0 {
        return Err(Reason::InvalidData);
    }

    let delta_uj = if now_uj >= prev_uj {
        now_uj - prev_uj
    } else {
        let Some(max_uj) = max_energy_range_uj else {
            return Err(Reason::CounterReset);
        };
        if max_uj == 0 || prev_uj > max_uj || now_uj >= max_uj {
            return Err(Reason::CounterReset);
        }
        let wrapped = (max_uj - prev_uj).saturating_add(now_uj);
        if wrapped > max_uj {
            return Err(Reason::CounterReset);
        }
        let candidate_w = (wrapped as f64 / 1_000_000.0) / elapsed_secs;
        if !candidate_w.is_finite() || candidate_w > MAX_PLAUSIBLE_WRAP_WATTS {
            return Err(Reason::CounterReset);
        }
        wrapped
    };

    let watts = (delta_uj as f64 / 1_000_000.0) / elapsed_secs;
    if watts.is_finite() && watts >= 0.0 {
        Ok(watts)
    } else {
        Err(Reason::InvalidData)
    }
}

/// Derives paired rate [`Facts`] from an optional `previous` snapshot, `now`, and monotonic `elapsed`.
///
/// Computes CPU aggregate/per-core utilization without guest duplication, disk and network
/// bytes/sec, `powercap` watts with single-wrap tolerance, and `(pid, start_time)`-matched
/// process CPU percentages. Rejects boot ID changes, non-positive elapsed intervals, and
/// unexplained counter decreases with explicit [`Reason::CounterReset`] / [`Reason::InvalidData`].
/// Accepts `previous: Option<&Facts>`, `now: &Facts`, and `elapsed: Duration`.
/// Returns updated [`Facts`]. Performs no I/O and cannot panic.
pub fn derive_facts(previous: Option<&Facts>, now: &Facts, elapsed: Duration) -> Facts {
    let mut out = now.clone();
    let Some(prev) = previous else {
        return out;
    };

    let elapsed_secs = elapsed.as_secs_f64();
    let elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
    let at_ms = now.collected_at_unix_ms;
    out.sampled_elapsed_ms = Some(elapsed_ms);

    // Reject boot ID changes across samples.
    let boot_changed = match (prev.host.boot_id.value(), now.host.boot_id.value()) {
        (Some(a), Some(b)) => a != b,
        _ => false,
    };
    if boot_changed {
        let reset_prov = Provenance::derived("delta:boot_check", at_ms).with_elapsed_ms(elapsed_ms);
        out.warnings.push((
            "counter_reset".to_string(),
            "Host boot ID changed between samples; rate deltas rejected.".to_string(),
        ));
        mark_all_deltas_unavailable(&mut out, Reason::CounterReset, &reset_prov);
        return out;
    }

    // Reject zero / non-positive / non-finite elapsed intervals.
    if elapsed.is_zero() || !elapsed_secs.is_finite() || elapsed_secs <= 0.0 {
        let bad_prov = Provenance::derived("delta:clock", at_ms).with_elapsed_ms(0);
        out.warnings.push((
            "invalid_elapsed".to_string(),
            "Non-positive elapsed interval between samples; rate deltas rejected.".to_string(),
        ));
        mark_all_deltas_unavailable(&mut out, Reason::InvalidData, &bad_prov);
        return out;
    }

    let make_prov = |provider: &str| {
        let mut p = Provenance::derived(provider, at_ms).with_elapsed_ms(elapsed_ms);
        p.sample_count = 2;
        p
    };

    // 1. Aggregate CPU busy percentage (busy / total ticks, no guest duplication).
    let mut cpu_delta_total: Option<u64> = None;
    let cpu_prov = make_prov("delta:cpu_ticks");
    if let (Some(&p_tot), Some(&p_busy), Some(&n_tot), Some(&n_busy)) = (
        prev.cpu.total_ticks.value(),
        prev.cpu.busy_ticks.value(),
        now.cpu.total_ticks.value(),
        now.cpu.busy_ticks.value(),
    ) {
        match (
            checked_counter_delta(p_tot, n_tot),
            checked_counter_delta(p_busy, n_busy),
        ) {
            (Ok(d_tot), Ok(d_busy)) => {
                if d_tot == 0 {
                    out.cpu.busy_pct =
                        Reading::unavailable(Reason::InsufficientSamples, cpu_prov.clone());
                } else if d_busy > d_tot {
                    out.cpu.busy_pct = Reading::unavailable(Reason::InvalidData, cpu_prov.clone());
                } else {
                    cpu_delta_total = Some(d_tot);
                    let pct = ((d_busy as f64) / (d_tot as f64) * 100.0).clamp(0.0, 100.0);
                    out.cpu.busy_pct = Reading::available(pct, cpu_prov.clone());
                }
            }
            (Err(reason), _) | (_, Err(reason)) => {
                out.cpu.busy_pct = Reading::unavailable(reason, cpu_prov.clone());
            }
        }
    }

    // Per-core CPU busy percentage.
    if !prev.cpu.per_core_ticks.is_empty() && !now.cpu.per_core_ticks.is_empty() {
        let prev_cores: BTreeMap<u32, (u64, u64)> = prev
            .cpu
            .per_core_ticks
            .iter()
            .map(|&(id, tot, busy)| (id, (tot, busy)))
            .collect();
        let mut per_core_busy = Vec::with_capacity(now.cpu.per_core_ticks.len());
        for &(core_id, n_tot, n_busy) in &now.cpu.per_core_ticks {
            let reading = match prev_cores.get(&core_id) {
                Some(&(p_tot, p_busy)) => match (
                    checked_counter_delta(p_tot, n_tot),
                    checked_counter_delta(p_busy, n_busy),
                ) {
                    (Ok(0), Ok(_)) => {
                        Reading::unavailable(Reason::InsufficientSamples, cpu_prov.clone())
                    }
                    (Ok(d_tot), Ok(d_busy)) if d_busy <= d_tot => {
                        let pct = ((d_busy as f64) / (d_tot as f64) * 100.0).clamp(0.0, 100.0);
                        Reading::available(pct, cpu_prov.clone())
                    }
                    (Ok(_), Ok(_)) => Reading::unavailable(Reason::InvalidData, cpu_prov.clone()),
                    (Err(r), _) | (_, Err(r)) => Reading::unavailable(r, cpu_prov.clone()),
                },
                None => Reading::unavailable(Reason::InsufficientSamples, cpu_prov.clone()),
            };
            per_core_busy.push((core_id, reading));
        }
        out.cpu.per_core_busy_pct = per_core_busy;
    }

    // 2. Disk byte deltas / second.
    let disk_prov = make_prov("delta:disk_io");
    type CounterPair = (Option<u64>, Option<u64>);
    let prev_disks: BTreeMap<(&str, &str), CounterPair> = prev
        .disks
        .iter()
        .map(|d| {
            (
                (d.device.as_str(), d.mount_point.as_str()),
                (
                    d.read_bytes_total.value().copied(),
                    d.write_bytes_total.value().copied(),
                ),
            )
        })
        .collect();
    for disk in &mut out.disks {
        if let Some(&(p_read, p_write)) =
            prev_disks.get(&(disk.device.as_str(), disk.mount_point.as_str()))
        {
            if let (Some(pr), Some(&nr)) = (p_read, disk.read_bytes_total.value()) {
                disk.read_bytes_per_sec = match checked_counter_delta(pr, nr) {
                    Ok(delta) => {
                        Reading::available((delta as f64) / elapsed_secs, disk_prov.clone())
                    }
                    Err(reason) => Reading::unavailable(reason, disk_prov.clone()),
                };
            }
            if let (Some(pw), Some(&nw)) = (p_write, disk.write_bytes_total.value()) {
                disk.write_bytes_per_sec = match checked_counter_delta(pw, nw) {
                    Ok(delta) => {
                        Reading::available((delta as f64) / elapsed_secs, disk_prov.clone())
                    }
                    Err(reason) => Reading::unavailable(reason, disk_prov.clone()),
                };
            }
        }
    }

    // 3. Network interface byte deltas / second.
    let net_prov = make_prov("delta:net_io");
    let prev_ifaces: BTreeMap<&str, (Option<u64>, Option<u64>)> = prev
        .interfaces
        .iter()
        .map(|i| {
            (
                i.name.as_str(),
                (
                    i.rx_bytes_total.value().copied(),
                    i.tx_bytes_total.value().copied(),
                ),
            )
        })
        .collect();
    for iface in &mut out.interfaces {
        if let Some(&(p_rx, p_tx)) = prev_ifaces.get(iface.name.as_str()) {
            if let (Some(prx), Some(&nrx)) = (p_rx, iface.rx_bytes_total.value()) {
                iface.rx_bytes_per_sec = match checked_counter_delta(prx, nrx) {
                    Ok(delta) => {
                        Reading::available((delta as f64) / elapsed_secs, net_prov.clone())
                    }
                    Err(reason) => Reading::unavailable(reason, net_prov.clone()),
                };
            }
            if let (Some(ptx), Some(&ntx)) = (p_tx, iface.tx_bytes_total.value()) {
                iface.tx_bytes_per_sec = match checked_counter_delta(ptx, ntx) {
                    Ok(delta) => {
                        Reading::available((delta as f64) / elapsed_secs, net_prov.clone())
                    }
                    Err(reason) => Reading::unavailable(reason, net_prov.clone()),
                };
            }
        }
    }

    // 4. Powercap joules / second with single plausible wrap tolerance.
    let pwr_prov = make_prov("delta:powercap_energy_uj");
    let prev_meters: BTreeMap<&str, (Option<u64>, Option<u64>)> = prev
        .power_meters
        .iter()
        .map(|m| {
            (
                m.entity_id.as_str(),
                (m.energy_uj.value().copied(), m.max_energy_range_uj),
            )
        })
        .collect();
    for meter in &mut out.power_meters {
        if meter.watts.is_available() {
            continue;
        }
        if let Some(&(Some(prev_uj), prev_max)) = prev_meters.get(meter.entity_id.as_str())
            && let Some(&now_uj) = meter.energy_uj.value()
        {
            let max_range = meter.max_energy_range_uj.or(prev_max);
            let prov = pwr_prov.clone().with_scope(meter.scope.clone());
            meter.watts = match derive_powercap_watts(prev_uj, now_uj, max_range, elapsed_secs) {
                Ok(w) => Reading::available(w, prov),
                Err(reason) => Reading::unavailable(reason, prov),
            };
        }
    }

    // 5. Process CPU utilization matched strictly by `(pid, start_time)` to prevent PID reuse aliasing.
    if !out.processes.is_empty() {
        let proc_prov = make_prov("delta:proc_cpu");
        let prev_procs: BTreeMap<(u32, u64), u64> = prev
            .processes
            .iter()
            .filter_map(|p| {
                p.cpu_ticks
                    .value()
                    .copied()
                    .map(|t| ((p.pid, p.start_time), t))
            })
            .collect();

        for proc_entry in &mut out.processes {
            match (
                prev_procs.get(&(proc_entry.pid, proc_entry.start_time)),
                proc_entry.cpu_ticks.value(),
                cpu_delta_total,
            ) {
                (Some(&p_ticks), Some(&n_ticks), Some(d_sys_total)) if d_sys_total > 0 => {
                    proc_entry.cpu_pct = match checked_counter_delta(p_ticks, n_ticks) {
                        Ok(d_proc) => {
                            let pct =
                                ((d_proc as f64) / (d_sys_total as f64) * 100.0).clamp(0.0, 100.0);
                            Reading::available(pct, proc_prov.clone())
                        }
                        Err(reason) => Reading::unavailable(reason, proc_prov.clone()),
                    };
                }
                _ => {
                    proc_entry.cpu_pct =
                        Reading::unavailable(Reason::InsufficientSamples, proc_prov.clone());
                }
            }
        }

        if let Some(limit) = out.top_limit {
            let taken = std::mem::take(&mut out.processes);
            out.processes = rank_top_processes(taken, limit, true);
        }
    }

    out
}

/// Marks all rate fields in `facts` unavailable with `reason` when boot ID or clock checks fail.
///
/// Accepts `facts: &mut Facts`, `reason: Reason`, and `prov: &Provenance`.
/// Returns `()`. Performs no I/O and cannot fail.
fn mark_all_deltas_unavailable(facts: &mut Facts, reason: Reason, prov: &Provenance) {
    facts.cpu.busy_pct = Reading::unavailable(reason, prov.clone());
    for (_, reading) in &mut facts.cpu.per_core_busy_pct {
        *reading = Reading::unavailable(reason, prov.clone());
    }
    for disk in &mut facts.disks {
        disk.read_bytes_per_sec = Reading::unavailable(reason, prov.clone());
        disk.write_bytes_per_sec = Reading::unavailable(reason, prov.clone());
    }
    for iface in &mut facts.interfaces {
        iface.rx_bytes_per_sec = Reading::unavailable(reason, prov.clone());
        iface.tx_bytes_per_sec = Reading::unavailable(reason, prov.clone());
    }
    for meter in &mut facts.power_meters {
        if !meter.watts.is_available() {
            meter.watts = Reading::unavailable(reason, prov.clone());
        }
    }
    for p in &mut facts.processes {
        p.cpu_pct = Reading::unavailable(reason, prov.clone());
    }
}

/// Projects paired telemetry from `previous`, `now`, and monotonic `elapsed` into a [`Frame`] using an explicit [`Plan`].
///
/// Accepts `previous: Option<&Facts>`, `now: &Facts`, `elapsed: Duration`, and `plan: &Plan`.
/// Returns `(derived_facts, Frame)`. Performs no I/O and cannot panic.
pub fn derive_with_plan(
    previous: Option<&Facts>,
    now: &Facts,
    elapsed: Duration,
    plan: &Plan,
) -> (Facts, Frame) {
    let derived = derive_facts(previous, now, elapsed);
    let frame = Frame::from_local_facts(&derived, plan);
    (derived, frame)
}

/// Public Slice 1B contract entrypoint deriving a [`Frame`] from an optional prior snapshot, current snapshot, and elapsed interval.
///
/// Uses an unfiltered local plan matching any opt-in capabilities present in `now`.
/// Accepts `previous: Option<&Facts>`, `now: &Facts`, and `elapsed: Duration`.
/// Returns a complete [`Frame`]. Performs no I/O and cannot panic.
#[allow(dead_code)]
pub fn derive(previous: Option<&Facts>, now: &Facts, elapsed: Duration) -> Frame {
    let args = ValidatedArgs {
        mode: crate::sysinfo::args::RunMode::Sample,
        format: crate::sysinfo::args::ResolvedFormat::Json,
        pretty: false,
        select: None,
        output_dir: None,
        sample: Some(elapsed.clamp(MIN_SAMPLE_DURATION, MAX_SAMPLE_DURATION)),
        top: now
            .top_limit
            .or((!now.processes.is_empty()).then_some(now.processes.len())),
        ports: !now.ports.is_empty(),
        firewall: now.firewall.is_some(),
        external_ip: now.external_ip.is_some(),
        watch: None,
    };
    let plan = compile(&args, &[]).expect("default unfiltered plan is valid");
    let (_, frame) = derive_with_plan(previous, now, elapsed, &plan);
    frame
}

/// Executes a local `--sample <DUR>` paired hardware capture using monotonic elapsed intervals.
///
/// Takes an initial baseline snapshot, sleeps monotonically for `sample_duration`, collects the
/// second snapshot, and derives rates using the exact measured `Instant` delta.
/// Accepts `plan: &Plan` and `sample_duration: Duration` (`100ms..=60s`).
/// Returns `(derived_facts, Frame)`.
pub fn collect_sample_pair(plan: &Plan, sample_duration: Duration) -> (Facts, Frame) {
    let mut base_req = plan.hardware_request_sampled();
    // Skip redundant firewall / external-ip egress on the first baseline capture; collect on final capture.
    base_req.families.firewall = false;
    base_req.families.external_ip = false;

    let t0 = Instant::now();
    #[cfg(target_os = "macos")]
    let (ior_session, ior_prev) = {
        let need_ior = base_req.families.power || base_req.families.cpu || base_req.families.gpu;
        if need_ior {
            let sess = crate::hardware::macos::MacosIoReportSession::open();
            let prev = sess.as_ref().and_then(|s| s.capture_sample());
            (sess, prev)
        } else {
            (None, None)
        }
    };
    let facts_prev = crate::hardware::collect(&base_req, t0 + SAMPLED_COLLECT_BUDGET);

    let target_second = t0 + sample_duration;
    let now_after_first = Instant::now();
    if target_second > now_after_first {
        std::thread::sleep(target_second - now_after_first);
    }

    let final_req = plan.hardware_request_sampled();
    let t1 = Instant::now();
    let facts_now = crate::hardware::collect(&final_req, t1 + SAMPLED_COLLECT_BUDGET);
    let actual_elapsed = t1.saturating_duration_since(t0);

    #[cfg(target_os = "macos")]
    let mut facts_now = facts_now;
    #[cfg(target_os = "macos")]
    if let (Some(sess), Some(prev_s)) = (ior_session.as_ref(), ior_prev.as_ref())
        && let Some(now_s) = sess.capture_sample()
    {
        let at_ms = facts_now.collected_at_unix_ms;
        sess.apply_paired_delta(&mut facts_now, prev_s, &now_s, at_ms);
    }

    derive_with_plan(Some(&facts_prev), &facts_now, actual_elapsed, plan)
}

/// Per-device exponential backoff tracker for stuck or failing AMD SMU / sensor reads (`2s` doubling to `120s`).
#[derive(Debug, Clone, Default)]
pub struct SmuBackoffTracker {
    entries: BTreeMap<String, SmuBackoffEntry>,
}

/// Backoff state for one device identifier.
#[derive(Debug, Clone, Copy)]
struct SmuBackoffEntry {
    consecutive_failures: u32,
    current_backoff: Duration,
    next_allowed_at: Instant,
}

impl SmuBackoffTracker {
    /// Creates an empty [`SmuBackoffTracker`].
    ///
    /// Accepts no arguments. Returns [`SmuBackoffTracker`]. Cannot fail.
    #[allow(dead_code)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Reports whether `device_key` is currently permitted to be probed at monotonic instant `now`.
    ///
    /// Accepts `device_key: &str` and `now: Instant`. Returns `true` when no backoff is active or
    /// the backoff deadline has passed; `false` while backed off. Performs no I/O.
    pub fn can_probe(&self, device_key: &str, now: Instant) -> bool {
        match self.entries.get(device_key) {
            Some(entry) => now >= entry.next_allowed_at,
            None => true,
        }
    }

    /// Records a timeout or failure for `device_key`, doubling backoff from `2s` up to `120s`.
    ///
    /// Accepts `device_key: &str` and monotonic `now: Instant`. Returns the newly scheduled backoff
    /// [`Duration`]. Performs no I/O.
    pub fn record_failure(&mut self, device_key: &str, now: Instant) -> Duration {
        let entry = self
            .entries
            .entry(device_key.to_string())
            .and_modify(|e| {
                e.consecutive_failures = e.consecutive_failures.saturating_add(1);
                e.current_backoff = e.current_backoff.saturating_mul(2).min(SMU_BACKOFF_MAX);
                e.next_allowed_at = now + e.current_backoff;
            })
            .or_insert(SmuBackoffEntry {
                consecutive_failures: 1,
                current_backoff: SMU_BACKOFF_INITIAL,
                next_allowed_at: now + SMU_BACKOFF_INITIAL,
            });
        entry.current_backoff
    }

    /// Clears backoff state for `device_key` immediately upon a successful probe.
    ///
    /// Accepts `device_key: &str`. Returns `()`. Performs no I/O.
    pub fn record_success(&mut self, device_key: &str) {
        self.entries.remove(device_key);
    }

    /// Counts how many devices are currently suppressed by an active SMU backoff window at `now`.
    ///
    /// Accepts `now: Instant`. Returns the active suppressed device count. Performs no I/O.
    pub fn active_backoff_count(&self, now: Instant) -> usize {
        self.entries
            .values()
            .filter(|e| now < e.next_allowed_at)
            .count()
    }
}

/// Error returned by [`HelperSupervisor`] when a bounded supervised device probe cannot complete.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HelperError {
    /// Maximum concurrent helpers (`4`) or per-device lease (`1`) is already saturated.
    LeaseSaturated,
    /// Device is currently suppressed by exponential SMU backoff.
    BackedOff,
    /// Supervised helper exceeded `min(remaining_deadline, 2s)` and was terminated and reaped.
    TimedOut,
    /// Supervised helper reply exceeded [`MAX_HELPER_REPLY_BYTES`] (`64 KiB`).
    ReplyTooLarge,
    /// Supervised helper failed to spawn or exited with a non-zero status.
    ExecutionFailed,
}

/// Bounded supervisor isolating risky device reads (`<= 4` total, `1` per device, `64 KiB`, `<= 2s`).
#[derive(Debug, Default)]
pub struct HelperSupervisor {
    active_devices: Arc<Mutex<BTreeSet<String>>>,
    timed_out_total: u64,
    smu_backoff: SmuBackoffTracker,
    cancel: Option<Arc<AtomicBool>>,
}

/// Sends `SIGKILL` to the child's isolated process group and polls `child.try_wait()` for up to
/// `sync_reap_window` (`20ms`). Returns `None` if reaped synchronously, or `Some(child)` if the
/// child is still un-reaped (for example stuck in uninterruptible kernel `D`-state I/O) so the
/// caller can transfer ownership + device lease to a detached background reaper thread.
#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
fn kill_and_try_reap_bounded(mut child: Child, sync_reap_window: Duration) -> Option<Child> {
    #[cfg(unix)]
    {
        let pid = child.id() as libc::pid_t;
        if pid > 0 {
            // SAFETY: `pid` is the leader of our isolated child process group.
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
            }
        }
    }
    let _ = child.kill();

    let reap_deadline = Instant::now() + sync_reap_window;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return None,
            Ok(None) => {
                if Instant::now() >= reap_deadline {
                    return Some(child);
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(_) => return None,
        }
    }
}

impl HelperSupervisor {
    /// Creates a new [`HelperSupervisor`] with zero active leases.
    ///
    /// Accepts no arguments. Returns [`HelperSupervisor`]. Cannot fail.
    #[allow(dead_code)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a [`HelperSupervisor`] cooperatively wired to watch cancellation.
    ///
    /// Accepts `cancel: Arc<AtomicBool>`. Returns [`HelperSupervisor`]. Cannot fail.
    pub fn with_cancel(cancel: Arc<AtomicBool>) -> Self {
        Self {
            cancel: Some(cancel),
            ..Self::default()
        }
    }

    /// Reports whether cooperative cancellation has been requested for this supervisor.
    ///
    /// Accepts `&self`. Returns `bool`. Performs no blocking I/O.
    pub fn is_cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|c| crate::sysinfo::watch::is_cancelled(c, false))
    }

    /// Returns a bounded L5 [`LeaseSummaryFact`] reflecting active leases, timeouts, and SMU backoff.
    ///
    /// Accepts monotonic `now: Instant`. Returns [`LeaseSummaryFact`]. Never exposes raw handles.
    pub fn lease_summary(&self, now: Instant) -> LeaseSummaryFact {
        let active_leases = self
            .active_devices
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len() as u64;
        LeaseSummaryFact {
            active_leases,
            timed_out_total: self.timed_out_total,
            smu_backoff_active: self.smu_backoff.active_backoff_count(now) > 0,
        }
    }

    /// Acquires a bounded device lease enforcing `<= 4` total helpers and `<= 1` per device.
    ///
    /// Accepts `device_key: &str` and `now: Instant`. Returns `Ok(())` on lease grant or
    /// `Err(HelperError::BackedOff | HelperError::LeaseSaturated)`. Performs no I/O.
    pub fn try_acquire_lease(&mut self, device_key: &str, now: Instant) -> Result<(), HelperError> {
        if !self.smu_backoff.can_probe(device_key, now) {
            return Err(HelperError::BackedOff);
        }
        let mut active = self
            .active_devices
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if active.contains(device_key) || active.len() >= MAX_SUPERVISED_HELPERS {
            return Err(HelperError::LeaseSaturated);
        }
        active.insert(device_key.to_string());
        Ok(())
    }

    /// Releases a device lease ONLY after the associated child process or worker has finished.
    ///
    /// Accepts `device_key: &str`. Returns `()`. Performs no I/O.
    pub fn release_reaped_lease(&mut self, device_key: &str) {
        self.active_devices
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(device_key);
    }

    /// Executes one isolated child helper command under strict lease, `64 KiB` cap, and `<= 2s` deadline.
    ///
    /// Accepts `device_key`, `program`, `args`, `deadline`, and `is_smu_device`.
    /// On timeout or cancellation, sends `SIGKILL` to the isolated child process group (`-pid`) and
    /// polls `try_wait()` briefly (`<= 20ms`). If the child is still un-reaped (e.g., stuck in
    /// uninterruptible kernel `D`-state I/O), transfers `Child`, reader thread, device lease, and
    /// 4-helper slot ownership to a detached background reaper thread that calls `child.wait()` and
    /// releases the lease ONLY when the OS actually reaps the child — returning control immediately
    /// at the deadline without stalling watch ticks or shutdown. Returns `Ok(Vec<u8>)` or `Err(HelperError)`.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn run_helper(
        &mut self,
        device_key: &str,
        program: &str,
        args: &[&str],
        deadline: Instant,
        is_smu_device: bool,
    ) -> Result<Vec<u8>, HelperError> {
        self.run_helper_with_timeout_handler(
            device_key,
            program,
            args,
            deadline,
            is_smu_device,
            |child| kill_and_try_reap_bounded(child, HELPER_SYNC_REAP_WINDOW),
        )
    }

    /// Internal implementation of [`Self::run_helper`] accepting an injectable timeout reap policy
    /// so tests can deterministically exercise the detached background reaper handoff path.
    #[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
    fn run_helper_with_timeout_handler<F>(
        &mut self,
        device_key: &str,
        program: &str,
        args: &[&str],
        deadline: Instant,
        is_smu_device: bool,
        on_timeout: F,
    ) -> Result<Vec<u8>, HelperError>
    where
        F: FnOnce(Child) -> Option<Child>,
    {
        if self.is_cancelled() {
            return Err(HelperError::TimedOut);
        }
        let now = Instant::now();
        self.try_acquire_lease(device_key, now)?;

        let remaining = deadline.saturating_duration_since(now);
        let budget = remaining.min(MAX_HELPER_TIMEOUT);
        if budget.is_zero() {
            self.release_reaped_lease(device_key);
            return Err(HelperError::TimedOut);
        }

        let mut cmd = Command::new(program);
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            // SAFETY: `setpgid(0, 0)` is async-signal-safe and isolates the helper in its own process group.
            unsafe {
                cmd.pre_exec(|| {
                    if libc::setpgid(0, 0) != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(_) => {
                self.release_reaped_lease(device_key);
                if is_smu_device {
                    self.smu_backoff.record_failure(device_key, Instant::now());
                }
                return Err(HelperError::ExecutionFailed);
            }
        };

        let stdout_pipe = child.stdout.take();
        // Read up to MAX_HELPER_REPLY_BYTES + 1 to detect oversize replies cleanly.
        let reader = std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(pipe) = stdout_pipe {
                let _ = pipe
                    .take((MAX_HELPER_REPLY_BYTES + 1) as u64)
                    .read_to_end(&mut buf);
            }
            buf
        });

        let wait_deadline = Instant::now() + budget;
        let exit_status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break Some(status),
                Ok(None) => {
                    if Instant::now() >= wait_deadline || self.is_cancelled() {
                        break None;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break None,
            }
        };

        let Some(status) = exit_status else {
            self.timed_out_total = self.timed_out_total.saturating_add(1);
            if is_smu_device {
                self.smu_backoff.record_failure(device_key, Instant::now());
            }
            if let Some(mut un_reaped_child) = on_timeout(child) {
                // Child is still un-reaped (e.g., kernel D-state I/O): move Child, reader thread,
                // device lease, and active-helper slot ownership to a detached background reaper
                // thread releasing the lease ONLY after OS `wait()` completes!
                let active_devices = Arc::clone(&self.active_devices);
                let owned_key = device_key.to_string();
                std::thread::spawn(move || {
                    let _ = un_reaped_child.wait();
                    active_devices
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&owned_key);
                    let _ = reader.join();
                });
            } else {
                // Child was reaped synchronously; release lease and discard late output without blocking.
                self.release_reaped_lease(device_key);
                drop(reader);
            }
            return Err(HelperError::TimedOut);
        };

        // Child is guaranteed reaped synchronously before releasing the lease!
        self.release_reaped_lease(device_key);
        let output = reader.join().unwrap_or_default();

        if !status.success() {
            if is_smu_device {
                self.smu_backoff.record_failure(device_key, Instant::now());
            }
            return Err(HelperError::ExecutionFailed);
        }

        if output.len() > MAX_HELPER_REPLY_BYTES {
            return Err(HelperError::ReplyTooLarge);
        }

        if is_smu_device {
            self.smu_backoff.record_success(device_key);
        }
        Ok(output)
    }

    /// Returns a mutable reference to the embedded [`SmuBackoffTracker`] for diagnostics and testing.
    ///
    /// Accepts `&mut self`. Returns `&mut SmuBackoffTracker`. Cannot fail.
    #[allow(dead_code)]
    pub fn smu_backoff_mut(&mut self) -> &mut SmuBackoffTracker {
        &mut self.smu_backoff
    }
}

/// Builds a synthetic [`ProcessSampleFact`] for deterministic testing (short `comm` name only).
///
/// Accepts `pid`, `start_time`, `name`, `rss_bytes`, `cpu_ticks`, and `prov`.
/// Returns [`ProcessSampleFact`]. Performs no I/O.
#[cfg(test)]
fn make_proc_sample(
    pid: u32,
    start_time: u64,
    name: &str,
    rss_bytes: u64,
    cpu_ticks: u64,
    prov: &Provenance,
) -> ProcessSampleFact {
    ProcessSampleFact {
        entity_id: format!("proc:{pid}"),
        pid,
        start_time,
        name: name.to_string(),
        rss_bytes: Reading::available(rss_bytes, prov.clone()),
        gpu_mem_bytes: Reading::unavailable(Reason::NotPresent, prov.clone()),
        cpu_ticks: Reading::available(cpu_ticks, prov.clone()),
        cpu_pct: Reading::unavailable(Reason::InsufficientSamples, prov.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::facts::{DiskMountFact, NetInterfaceFact, NetKind, PowerMeterFact};
    use crate::hardware::linux::net::{
        MAX_SOCKET_WALK, build_listening_ports, classify_bind_scope, parse_nft_ruleset,
        parse_proc_net_sockets, parse_ufw_status,
    };
    use crate::hardware::linux::{MAX_PROCESS_WALK, parse_proc_pid_stat, parse_proc_stat};
    use crate::hardware::macos::{
        MacosIoReportChannel, parse_macos_alf_globalstate, parse_macos_ioreport_delta,
    };

    /// Helper creating a baseline [`Facts`] fixture with counters for delta tests.
    #[allow(clippy::too_many_arguments)]
    fn fixture_facts(
        unix_ms: u64,
        boot_id: &str,
        total_ticks: u64,
        busy_ticks: u64,
        disk_read: u64,
        net_rx: u64,
        energy_uj: u64,
        max_energy_uj: Option<u64>,
    ) -> Facts {
        let prov = Provenance::observed("fixture", unix_ms);
        let mut f = Facts::empty(unix_ms, "linux", "x86_64", Reason::NotPresent, &prov);
        f.host.boot_id = Reading::available(boot_id.to_string(), prov.clone());
        f.cpu.total_ticks = Reading::available(total_ticks, prov.clone());
        f.cpu.busy_ticks = Reading::available(busy_ticks, prov.clone());
        f.cpu.per_core_ticks = vec![(0, total_ticks / 2, busy_ticks / 2)];
        f.disks.push(DiskMountFact {
            entity_id: "disk:0".to_string(),
            mount_point: "/".to_string(),
            device: "/dev/nvme0n1p1".to_string(),
            fs_type: "ext4".to_string(),
            total_bytes: Reading::available(100_000, prov.clone()),
            available_bytes: Reading::available(50_000, prov.clone()),
            used_bytes: Reading::available(50_000, prov.clone()),
            read_bytes_total: Reading::available(disk_read, prov.clone()),
            write_bytes_total: Reading::available(0, prov.clone()),
            read_bytes_per_sec: Reading::unavailable(Reason::InsufficientSamples, prov.clone()),
            write_bytes_per_sec: Reading::unavailable(Reason::InsufficientSamples, prov.clone()),
        });
        f.interfaces.push(NetInterfaceFact {
            entity_id: "net:eth0".to_string(),
            name: "eth0".to_string(),
            kind: NetKind::Ethernet,
            operstate: Reading::available("up".to_string(), prov.clone()),
            carrier: Reading::available(true, prov.clone()),
            ipv4: vec!["192.168.1.10".to_string()],
            ipv6: Vec::new(),
            gateway_v4: Reading::unavailable(Reason::NotPresent, prov.clone()),
            gateway_v6: Reading::unavailable(Reason::NotPresent, prov.clone()),
            link_speed_mbps: Reading::available(1000.0, prov.clone()),
            duplex: Reading::available("full".to_string(), prov.clone()),
            wifi_security: Reading::unavailable(Reason::NotPresent, prov.clone()),
            network_trust: Reading::unavailable(Reason::NotPresent, prov.clone()),
            rx_bytes_total: Reading::available(net_rx, prov.clone()),
            tx_bytes_total: Reading::available(0, prov.clone()),
            rx_bytes_per_sec: Reading::unavailable(Reason::InsufficientSamples, prov.clone()),
            tx_bytes_per_sec: Reading::unavailable(Reason::InsufficientSamples, prov.clone()),
        });
        f.power_meters.push(PowerMeterFact {
            entity_id: "powercap:intel-rapl:0".to_string(),
            label: "package-0".to_string(),
            scope: "package".to_string(),
            nested: false,
            watts: Reading::unavailable(Reason::InsufficientSamples, prov.clone()),
            energy_uj: Reading::available(energy_uj, prov.clone()),
            max_energy_range_uj: max_energy_uj,
        });
        f
    }

    /// Verifies `SI-V-06`: CPU tick deltas without guest duplication, byte/sec rates, powercap single wrap, counter reset, boot change, and PID reuse protection.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn si_v06_derive_deltas_wraps_resets_boot_change_and_pid_reuse() {
        // Confirm guest/guest_nice columns 9-10 are not double-counted in parse_proc_stat.
        let stat_a = parse_proc_stat("cpu  100 0 50 850 0 0 0 0 40 10\n").expect("stat a");
        assert_eq!(stat_a.total_ticks, 1000);
        assert_eq!(stat_a.busy_ticks, 150);

        let prev = fixture_facts(
            1_798_118_400_000,
            "boot-1",
            1000,
            200,
            10_000,
            5_000,
            9_900_000,
            Some(10_000_000),
        );
        let now = fixture_facts(
            1_798_118_400_500,
            "boot-1",
            1500,
            450,
            15_000,
            7_500,
            100_000, // single plausible wrap across max=10_000_000 -> delta = 200_000 uJ over 0.5s = 0.4 W
            Some(10_000_000),
        );

        let derived = derive_facts(Some(&prev), &now, Duration::from_millis(500));
        let busy = *derived.cpu.busy_pct.value().expect("busy_pct");
        assert!((busy - 50.0).abs() < 1e-6);
        let disk_bps = *derived.disks[0]
            .read_bytes_per_sec
            .value()
            .expect("disk bps");
        assert!((disk_bps - 10_000.0).abs() < 1e-6);
        let net_bps = *derived.interfaces[0]
            .rx_bytes_per_sec
            .value()
            .expect("net bps");
        assert!((net_bps - 5_000.0).abs() < 1e-6);
        let watts = *derived.power_meters[0]
            .watts
            .value()
            .expect("wrapped watts");
        assert!((watts - 0.4).abs() < 1e-6);

        // Unexplained decrease without max_energy_range_uj must yield CounterReset.
        assert_eq!(
            derive_powercap_watts(5_000_000, 1_000_000, None, 1.0),
            Err(Reason::CounterReset)
        );
        // Implausible wrap (huge remaining range) must yield CounterReset.
        assert_eq!(
            derive_powercap_watts(5_000_000, 1_000_000, Some(100_000_000_000_000), 1.0),
            Err(Reason::CounterReset)
        );

        // Boot change must reject all deltas with CounterReset.
        let rebooted = fixture_facts(
            1_798_118_401_000,
            "boot-2",
            1600,
            500,
            16_000,
            8_000,
            200_000,
            Some(10_000_000),
        );
        let reset_facts = derive_facts(Some(&now), &rebooted, Duration::from_millis(500));
        assert_eq!(
            reset_facts.cpu.busy_pct.reason(),
            Some(Reason::CounterReset)
        );
        assert_eq!(
            reset_facts.disks[0].read_bytes_per_sec.reason(),
            Some(Reason::CounterReset)
        );

        // Zero elapsed duration must reject with InvalidData.
        let zero_dt = derive_facts(Some(&prev), &now, Duration::ZERO);
        assert_eq!(zero_dt.cpu.busy_pct.reason(), Some(Reason::InvalidData));

        // PID reuse: same PID with different start_time MUST NOT compute a fake CPU delta.
        let prov = Provenance::observed("procfs", 1_798_118_400_000);
        let mut p1 = prev.clone();
        p1.top_limit = Some(5);
        p1.processes = vec![
            make_proc_sample(42, 1000, "worker-a", 1024, 100, &prov),
            make_proc_sample(99, 2000, "reused-old", 2048, 500, &prov),
        ];
        let mut p2 = now.clone();
        p2.top_limit = Some(5);
        p2.processes = vec![
            make_proc_sample(42, 1000, "worker-a", 1024, 200, &prov), // +100 of 500 total = 20%
            make_proc_sample(99, 9999, "reused-new", 4096, 600, &prov), // different start_time!
        ];
        let proc_derived = derive_facts(Some(&p1), &p2, Duration::from_millis(500));
        let matched = proc_derived
            .processes
            .iter()
            .find(|p| p.pid == 42)
            .expect("pid 42");
        assert!((*matched.cpu_pct.value().expect("cpu pct") - 20.0).abs() < 1e-6);
        let reused = proc_derived
            .processes
            .iter()
            .find(|p| p.pid == 99)
            .expect("pid 99");
        assert_eq!(
            reused.cpu_pct.reason(),
            Some(Reason::InsufficientSamples),
            "reused PID with different start_time must not inherit old CPU ticks"
        );

        // Confirm top-level derive() emits a valid Frame with derived rates.
        let frame = derive(Some(&p1), &p2, Duration::from_millis(500));
        assert!(frame.ok);
        assert_eq!(frame.hosts[0].elapsed_ms, 500);
    }

    /// Verifies `SI-V-06`: AMD SMU exponential backoff (`2s -> 4s -> 8s -> 16s -> 32s -> 64s -> 120s -> 120s`) and reset on success.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn si_v06_smu_exponential_backoff_and_reset() {
        let mut tracker = SmuBackoffTracker::new();
        let t0 = Instant::now();
        assert!(tracker.can_probe("amdgpu:0", t0));

        let expected_secs = [2u64, 4, 8, 16, 32, 64, 120, 120];
        let mut cursor = t0;
        for secs in expected_secs {
            let d = tracker.record_failure("amdgpu:0", cursor);
            assert_eq!(d, Duration::from_secs(secs));
            assert!(!tracker.can_probe("amdgpu:0", cursor + Duration::from_secs(secs - 1)));
            assert!(tracker.can_probe("amdgpu:0", cursor + Duration::from_secs(secs)));
            cursor += Duration::from_secs(secs);
        }

        tracker.record_success("amdgpu:0");
        assert!(tracker.can_probe("amdgpu:0", cursor));
        assert_eq!(
            tracker.record_failure("amdgpu:0", cursor),
            Duration::from_secs(2)
        );
    }

    /// Verifies `SI-V-06`: supervised helper enforces 4-helper cap, 1-per-device cap, 64 KiB reply limit, and kills/reaps hung children with lease release.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn si_v06_supervised_helper_caps_and_reap_on_timeout() {
        let mut sup = HelperSupervisor::new();
        let now = Instant::now();

        // Enforce 1 per device and 4 total cap.
        assert!(sup.try_acquire_lease("dev:0", now).is_ok());
        assert_eq!(
            sup.try_acquire_lease("dev:0", now),
            Err(HelperError::LeaseSaturated)
        );
        assert!(sup.try_acquire_lease("dev:1", now).is_ok());
        assert!(sup.try_acquire_lease("dev:2", now).is_ok());
        assert!(sup.try_acquire_lease("dev:3", now).is_ok());
        assert_eq!(
            sup.try_acquire_lease("dev:4", now),
            Err(HelperError::LeaseSaturated)
        );
        for d in ["dev:0", "dev:1", "dev:2", "dev:3"] {
            sup.release_reaped_lease(d);
        }

        // Real hung child helper is terminated & reaped within bounded deadline and triggers SMU backoff.
        #[cfg(unix)]
        {
            let err = sup
                .run_helper(
                    "amdgpu:smu0",
                    "/bin/sh",
                    &["-c", "sleep 30"],
                    Instant::now() + Duration::from_millis(120),
                    true,
                )
                .unwrap_err();
            assert_eq!(err, HelperError::TimedOut);
            let summary = sup.lease_summary(Instant::now());
            assert_eq!(
                summary.active_leases, 0,
                "lease must be released after child is reaped"
            );
            assert_eq!(summary.timed_out_total, 1);
            assert!(summary.smu_backoff_active);

            // Second probe immediately after failure must be suppressed by SMU backoff.
            let backed = sup
                .run_helper(
                    "amdgpu:smu0",
                    "/bin/sh",
                    &["-c", "echo ok"],
                    Instant::now() + Duration::from_millis(500),
                    true,
                )
                .unwrap_err();
            assert_eq!(backed, HelperError::BackedOff);

            // Oversize (> 64 KiB) helper reply must be rejected cleanly.
            let over = sup
                .run_helper(
                    "sensor:big",
                    "/bin/sh",
                    &["-c", "head -c 70000 /dev/zero"],
                    Instant::now() + Duration::from_secs(1),
                    false,
                )
                .unwrap_err();
            assert_eq!(over, HelperError::ReplyTooLarge);
        }
    }

    /// Verifies `SI-V-06`: 4097 socket walk clamping, firewall permission denial honesty, process parser safety (comm with parens, no secrets), and macOS IOReport/ALF guards.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn si_v06_posture_caps_firewall_honesty_and_macos_ioreport() {
        // 1. 4097 TCP listeners -> clamped at 4096 with truncated=true.
        let mut tcp_table = String::from(
            "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n",
        );
        for idx in 0..4097u32 {
            let port = ((idx % 60000) + 1024) as u16;
            tcp_table.push_str(&format!(
                "  {idx}: 0100007F:{port:04X} 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 99999\n"
            ));
        }
        let (rows, walked, truncated) =
            parse_proc_net_sockets(&tcp_table, "tcp", false, MAX_SOCKET_WALK);
        assert!(truncated);
        assert_eq!(walked, MAX_SOCKET_WALK);
        assert_eq!(rows.len(), MAX_SOCKET_WALK);

        // Distinguish TCP listen vs UDP bound unconnected vs connected UDP (ignored).
        let udp_table = concat!(
            "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n",
            "   0: 00000000:0035 00000000:0000 07 00000000:00000000 00:00000000 00000000     0        0 12345\n",
            "   1: 0100007F:1F90 01010101:0035 01 00000000:00000000 00:00000000 00000000  1000        0 12346\n",
        );
        let (udp_rows, _, _) = parse_proc_net_sockets(udp_table, "udp", false, MAX_SOCKET_WALK);
        assert_eq!(udp_rows.len(), 1);
        assert_eq!(udp_rows[0].state, "bound_unconnected");
        assert_eq!(udp_rows[0].local_port, 53);

        // Bind scope classification + inaccessible inode -> PermissionDenied.
        let prov = Provenance::observed("test", 1_798_118_400_000);
        assert_eq!(
            classify_bind_scope("127.0.0.1".parse().unwrap(), &[], &prov)
                .value()
                .map(String::as_str),
            Some("loopback")
        );
        assert_eq!(
            classify_bind_scope("0.0.0.0".parse().unwrap(), &[], &prov)
                .value()
                .map(String::as_str),
            Some("all")
        );
        let ports = build_listening_ports(&udp_rows, &BTreeMap::new(), &[], 1_798_118_400_000);
        assert_eq!(ports[0].owner.reason(), Some(Reason::PermissionDenied));

        // 2. Denied firewall MUST NEVER report enabled=false or rule_count=0!
        let denied_nft = parse_nft_ruleset("", "Operation not permitted (you must be root)", 1, 1);
        assert_eq!(denied_nft.enabled.reason(), Some(Reason::PermissionDenied));
        assert_eq!(
            denied_nft.rule_count.reason(),
            Some(Reason::PermissionDenied)
        );
        assert_eq!(
            denied_nft.backend.value().map(String::as_str),
            Some("nftables")
        );

        let denied_ufw =
            parse_ufw_status("", "ERROR: You need to be root to run this script", 1, 1);
        assert_eq!(denied_ufw.enabled.reason(), Some(Reason::PermissionDenied));
        assert_eq!(
            denied_ufw.rule_count.reason(),
            Some(Reason::PermissionDenied)
        );

        // 3. Process parser handles spaces & parens in short comm, never touches cmdline.
        let stat_line = "1234 (my (weird) proc) S 1 1234 1234 0 -1 4194304 10 0 0 0 150 50 0 0 20 0 1 0 98765 1048576 256 18446744073709551615";
        let parsed = parse_proc_pid_stat(stat_line).expect("proc stat");
        assert_eq!(parsed.pid, 1234);
        assert_eq!(parsed.comm, "my (weird) proc");
        assert_eq!(parsed.cpu_ticks, 200);
        assert_eq!(parsed.start_time, 98765);
        assert_eq!(parsed.rss_pages, 256);
        assert_eq!(MAX_PROCESS_WALK, 4096);

        // 4. macOS IOReport validation (< 100ms, mismatched bins, valid uJ delta) and ALF honesty.
        let ch_a = MacosIoReportChannel {
            name: "CPU Energy".to_string(),
            unit: "uJ".to_string(),
            energy_value: 1_000_000,
            residency_bins: vec![10, 20, 30],
        };
        let ch_b = MacosIoReportChannel {
            name: "CPU Energy".to_string(),
            unit: "uJ".to_string(),
            energy_value: 2_500_000,
            residency_bins: vec![15, 25, 35],
        };
        assert_eq!(
            parse_macos_ioreport_delta(&ch_a, &ch_b, Duration::from_millis(99), 1).reason(),
            Some(Reason::InsufficientSamples)
        );
        let ok_w = parse_macos_ioreport_delta(&ch_a, &ch_b, Duration::from_millis(500), 1);
        assert!((*ok_w.value().expect("ioreport watts") - 3.0).abs() < 1e-6);

        let mut bad_bins = ch_b.clone();
        bad_bins.residency_bins.pop();
        assert_eq!(
            parse_macos_ioreport_delta(&ch_a, &bad_bins, Duration::from_millis(500), 1).reason(),
            Some(Reason::InvalidData)
        );

        let alf_denied = parse_macos_alf_globalstate(None, 1);
        assert_eq!(alf_denied.enabled.reason(), Some(Reason::PermissionDenied));
    }

    /// Regression test for `final-smu-supervision-unwired`: when a timed-out child helper cannot
    /// be reaped synchronously (simulating uninterruptible kernel `D`-state I/O), `run_helper`
    /// transfers `Child` + device lease + active-helper slot ownership to a detached background
    /// reaper thread, returns promptly at the deadline, strictly holds the device lease and
    /// 4-helper cap until the child actually exits, and releases both once reaped.
    #[cfg(unix)]
    #[test]
    fn final_helper_timeout_unreaped_child_hands_off_to_detached_reaper_and_holds_lease() {
        let mut sup = HelperSupervisor::new();
        let started = Instant::now();

        // Simulate a child that stays un-reapable for ~350ms past a 60ms deadline (passing
        // `Some(child)` from the timeout handler to model a D-state child still un-reaped after
        // SIGKILL + 20ms try_wait poll).
        let err = sup
            .run_helper_with_timeout_handler(
                "hwmon:dstate0",
                "/bin/sh",
                &["-c", "sleep 0.35"],
                Instant::now() + Duration::from_millis(60),
                false,
                Some,
            )
            .unwrap_err();
        let returned_after = started.elapsed();
        assert_eq!(err, HelperError::TimedOut);
        assert!(
            returned_after < Duration::from_millis(220),
            "run_helper must return promptly at the deadline instead of blocking on D-state wait(); took {returned_after:?}"
        );

        // Immediately on return (while the child is still alive!), the detached reaper MUST still
        // hold BOTH the per-device lease AND 1 slot against the 4-helper cap!
        let now = Instant::now();
        let summary = sup.lease_summary(now);
        assert_eq!(
            summary.active_leases, 1,
            "un-reaped child must continue holding its active lease"
        );
        assert_eq!(summary.timed_out_total, 1);
        assert_eq!(
            sup.try_acquire_lease("hwmon:dstate0", now),
            Err(HelperError::LeaseSaturated),
            "same device key must remain saturated while child is un-reaped"
        );

        // Acquire 3 additional helper slots -> total = 4 (at cap), so a 4th new device MUST fail!
        assert!(sup.try_acquire_lease("hwmon:other1", now).is_ok());
        assert!(sup.try_acquire_lease("hwmon:other2", now).is_ok());
        assert!(sup.try_acquire_lease("hwmon:other3", now).is_ok());
        assert_eq!(
            sup.try_acquire_lease("hwmon:other4", now),
            Err(HelperError::LeaseSaturated),
            "un-reaped child must count against the 4-helper global cap"
        );
        for other in ["hwmon:other1", "hwmon:other2", "hwmon:other3"] {
            sup.release_reaped_lease(other);
        }

        // Once the child exits (~350ms), the detached reaper finishes `child.wait()` and releases
        // both the per-device lease and the active-helper slot!
        let reap_wait_deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < reap_wait_deadline {
            if sup.lease_summary(Instant::now()).active_leases == 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert_eq!(
            sup.lease_summary(Instant::now()).active_leases,
            0,
            "detached reaper must release active lease once child exits"
        );
        assert!(
            sup.try_acquire_lease("hwmon:dstate0", Instant::now())
                .is_ok(),
            "device lease must be acquirable again once detached reaper finishes wait()"
        );
        sup.release_reaped_lease("hwmon:dstate0");
    }
}
