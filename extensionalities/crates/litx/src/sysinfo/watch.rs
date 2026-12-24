//! Module: glassbox-cli `sysinfo` bounded `--watch` loop, fixed-arena `Ring`, and L4 `oom_slope`.
//! File: sysinfo/watch.rs.
//! Responsibility: Schedule absolute non-accumulating watch ticks, retain fixed-size numeric observations strictly below `--max-ring-mb * 2^20`, compute OLS memory depletion slope (`oom_slope`), enforce a 1-slot bounded render queue with visible backpressure, and perform clean `q`/`SIGINT`/`SIGTERM` teardown.

use crate::hardware::facts::{Facts, OomSlopeFact, Provenance, Reading, Reason, RingSummaryFact};
use crate::sysinfo::args::{RecordConfig, ResolvedFormat, ValidatedArgs, WatchConfig};
use crate::sysinfo::frame::{ERR_HISTORY_INVALID, Frame, FrameWarning, sanitize_message};
use crate::sysinfo::history::HistoryRecorder;
use crate::sysinfo::plan::Plan;
use crate::sysinfo::render::{encode_json, render_text};
use crate::sysinfo::rules::{Rule, RuleState, evaluate_and_apply};
use crate::sysinfo::sample::{HelperError, HelperSupervisor, derive_facts};
use crate::sysinfo::sinks::{AlertSinks, DeliveryWorker, deliver_transition};
use std::collections::VecDeque;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// One gibibyte in bytes as `f64` (`2^30`).
const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;

/// Per-tick hardware collection cap inside `--watch` (`2s`).
const WATCH_COLLECT_CAP: Duration = Duration::from_secs(2);

/// Fixed-size numeric observation retained inside [`Ring`] (no heap strings or JSON trees).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Point {
    /// Host slot index (`0` for local host).
    pub host_idx: u16,
    /// Stable 64-bit hash of the host's observed `boot_id` (`0` when unobserved).
    pub boot_hash: u64,
    /// Monotonic elapsed timestamp in milliseconds since watch start.
    pub monotonic_ms: u64,
    /// Wall-clock Unix epoch timestamp in milliseconds.
    pub unix_ms: u64,
    /// Effective available memory bytes (`0` when `has_available_bytes` is `false`).
    pub effective_available_bytes: u64,
    /// True when `effective_available_bytes` came from a valid available observation.
    pub has_available_bytes: bool,
}

/// Fixed-size slot bookkeeping metadata precharged alongside every [`Point`] in [`Ring`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct SlotMeta {
    occupied: bool,
    host_idx: u16,
    monotonic_ms: u64,
}

/// Fixed-arena circular buffer whose total precharged allocation plus bookkeeping stays strictly below `max_ring_mb * 2^20`.
#[derive(Debug)]
pub struct Ring {
    slots: Vec<Point>,
    meta: Vec<SlotMeta>,
    head: usize,
    len: usize,
    capacity: usize,
    window_ms: u64,
    #[allow(dead_code)]
    cap_bytes: usize,
    allocated_bytes: usize,
    evicted_expired: u64,
    evicted_due_to_cap: u64,
    retention_shortened: bool,
}

impl Ring {
    /// Allocates the largest fixed-size arena whose slots plus metadata and struct bookkeeping fit strictly below `max_ring_mb * 2^20`.
    ///
    /// Accepts `max_ring_mb: usize` (clamped to `1..=1024`) and retention `window: Duration`.
    /// Pre-allocates the full fixed buffer once; subsequent [`Ring::push`] calls never reallocate.
    /// Returns [`Ring`]. Cannot fail.
    pub fn new(max_ring_mb: usize, window: Duration) -> Self {
        let clamped_mb = max_ring_mb.clamp(1, 1024);
        let cap_bytes = clamped_mb * 1024 * 1024;
        Self::with_byte_cap(cap_bytes, window)
    }

    /// Internal constructor accepting an exact byte ceiling `cap_bytes` (useful for tight cap tests).
    ///
    /// Computes the largest whole slot count `n` satisfying `size_of::<Ring>() + n * (size_of::<Point>() + size_of::<SlotMeta>()) < cap_bytes`.
    /// Accepts `cap_bytes: usize` and `window: Duration`.
    /// Returns [`Ring`]. Cannot fail.
    pub fn with_byte_cap(cap_bytes: usize, window: Duration) -> Self {
        let base_overhead = std::mem::size_of::<Self>();
        let slot_stride = std::mem::size_of::<Point>() + std::mem::size_of::<SlotMeta>();
        let usable = cap_bytes.saturating_sub(base_overhead.saturating_add(1));
        let capacity = (usable / slot_stride).max(1);
        let allocated_bytes = base_overhead + capacity * slot_stride;
        let window_ms = u64::try_from(window.as_millis()).unwrap_or(u64::MAX);

        Self {
            slots: vec![Point::default(); capacity],
            meta: vec![SlotMeta::default(); capacity],
            head: 0,
            len: 0,
            capacity,
            window_ms,
            cap_bytes,
            allocated_bytes,
            evicted_expired: 0,
            evicted_due_to_cap: 0,
            retention_shortened: false,
        }
    }

    /// Pushes one [`Point`] into the fixed arena: evicts expired points first, then oldest globally.
    ///
    /// Sets `retention_shortened = true` whenever an unexpired point must be evicted due to the
    /// memory cap. Never allocates or grows heap memory.
    /// Accepts `&mut self` and `point: Point`. Returns `()`. Cannot fail.
    pub fn push(&mut self, point: Point) {
        // 1. Evict expired points older than `window_ms` relative to incoming monotonic timestamp.
        while self.len > 0 {
            let oldest_ms = self.meta[self.head].monotonic_ms;
            if point.monotonic_ms.saturating_sub(oldest_ms) > self.window_ms {
                self.meta[self.head].occupied = false;
                self.head = (self.head + 1) % self.capacity;
                self.len -= 1;
                self.evicted_expired = self.evicted_expired.saturating_add(1);
            } else {
                break;
            }
        }

        // 2. If still at capacity, evict oldest unexpired point globally and flag shortened retention.
        if self.len == self.capacity {
            self.meta[self.head].occupied = false;
            self.head = (self.head + 1) % self.capacity;
            self.len -= 1;
            self.evicted_due_to_cap = self.evicted_due_to_cap.saturating_add(1);
            self.retention_shortened = true;
        }

        // 3. Insert into the next circular slot with zero allocation.
        let tail = (self.head + self.len) % self.capacity;
        self.slots[tail] = point;
        self.meta[tail] = SlotMeta {
            occupied: true,
            host_idx: point.host_idx,
            monotonic_ms: point.monotonic_ms,
        };
        self.len += 1;
    }

    /// Returns the number of currently occupied slots in the arena.
    ///
    /// Accepts `&self`. Returns `usize`. Cannot fail.
    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Reports whether the arena contains zero points.
    ///
    /// Accepts `&self`. Returns `bool`. Cannot fail.
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the fixed maximum slot capacity strictly below `cap_bytes`.
    ///
    /// Accepts `&self`. Returns `usize`. Cannot fail.
    #[allow(dead_code)]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the total precharged bytes (struct + fixed arena + slot metadata).
    ///
    /// Accepts `&self`. Returns `usize`. Strictly less than [`Self::cap_bytes`] whenever `cap_bytes` allows >= 1 slot.
    #[allow(dead_code)]
    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }

    /// Returns the configured hard memory ceiling in bytes (`max_ring_mb * 2^20`).
    ///
    /// Accepts `&self`. Returns `usize`. Cannot fail.
    #[allow(dead_code)]
    pub fn cap_bytes(&self) -> usize {
        self.cap_bytes
    }

    /// Reports whether cap-driven eviction shortened retention below `--window`.
    ///
    /// Accepts `&self`. Returns `bool`. Cannot fail.
    pub fn retention_shortened(&self) -> bool {
        self.retention_shortened
    }

    /// Returns the total count of unexpired points evicted due to the arena memory cap.
    ///
    /// Accepts `&self`. Returns `u64`. Cannot fail.
    #[allow(dead_code)]
    pub fn evicted_due_to_cap(&self) -> u64 {
        self.evicted_due_to_cap
    }

    /// Returns a bounded L5 [`RingSummaryFact`] describing current arena occupancy without raw data.
    ///
    /// Accepts `&self`. Returns [`RingSummaryFact`]. Cannot fail.
    pub fn summary(&self) -> RingSummaryFact {
        RingSummaryFact {
            slots_used: self.len as u64,
            slots_capacity: self.capacity as u64,
            memory_bytes: self.allocated_bytes as u64,
            evicted_total: self.evicted_due_to_cap,
            retention_shortened: self.retention_shortened,
        }
    }

    /// Collects chronological [`Point`] records currently retained for `host_idx`.
    ///
    /// Accepts `&self` and `host_idx: u16`. Returns `Vec<Point>` ordered oldest-to-newest.
    pub fn host_points(&self, host_idx: u16) -> Vec<Point> {
        let mut out = Vec::new();
        for offset in 0..self.len {
            let idx = (self.head + offset) % self.capacity;
            if self.meta[idx].occupied && self.meta[idx].host_idx == host_idx {
                out.push(self.slots[idx]);
            }
        }
        out
    }

    /// Computes the L4 OLS memory depletion slope (`oom_slope`, GiB/min, positive for depletion) for `host_idx`.
    ///
    /// Requires the latest retained point for `host_idx` to carry a fresh valid `available_bytes`
    /// reading matching `current_mono_ms` and `current_boot_hash`. If the current round had
    /// unavailable memory or crossed a boot change without fresh memory, returns
    /// `Unavailable(Reason::InsufficientSamples)` instead of replaying an earlier run.
    /// Accepts `&self`, `host_idx`, `current_mono_ms`, `current_boot_hash`, nominal `interval`, `at_unix_ms`, and `provider`.
    /// Returns [`OomSlopeFact`]. Performs no I/O.
    pub fn oom_slope_for_host(
        &self,
        host_idx: u16,
        current_mono_ms: u64,
        current_boot_hash: u64,
        interval: Duration,
        at_unix_ms: u64,
        provider: &str,
    ) -> OomSlopeFact {
        let pts = self.host_points(host_idx);
        let Some(latest) = pts.last() else {
            return OomSlopeFact {
                slope_gib_per_min: Reading::unavailable(
                    Reason::InsufficientSamples,
                    Provenance::derived(provider, at_unix_ms),
                ),
                sample_count: 0,
                span_secs: 0.0,
                provider: provider.to_string(),
            };
        };
        if !latest.has_available_bytes
            || latest.monotonic_ms != current_mono_ms
            || latest.boot_hash != current_boot_hash
        {
            return OomSlopeFact {
                slope_gib_per_min: Reading::unavailable(
                    Reason::InsufficientSamples,
                    Provenance::derived(provider, at_unix_ms),
                ),
                sample_count: 0,
                span_secs: 0.0,
                provider: provider.to_string(),
            };
        }
        compute_oom_slope(&pts, interval, at_unix_ms, provider)
    }
}

/// Computes `L4 oom_slope` = negative OLS slope of effective available GiB over actual elapsed minutes.
///
/// Requires the latest point to carry valid `available_bytes` and at least 3 contiguous same-boot
/// points with adjacent spacing `0 < dt <= 2 * interval`. Any unavailable memory observation,
/// boot change, or gap exceeding `2 * interval` resets continuity so stale runs are never replayed.
/// Positive values indicate depletion (`3 -> 2 -> 1 GiB` over `2 min` = `+1.0 GiB/min`).
/// Accepts chronological `points: &[Point]`, nominal `interval: Duration`, `at_unix_ms: u64`, and `provider: &str`.
/// Returns [`OomSlopeFact`]. Performs no I/O and cannot panic.
pub fn compute_oom_slope(
    points: &[Point],
    interval: Duration,
    at_unix_ms: u64,
    provider: &str,
) -> OomSlopeFact {
    let base_prov = Provenance::derived(provider, at_unix_ms);
    let max_gap_ms = u64::try_from(interval.as_millis())
        .unwrap_or(u64::MAX)
        .saturating_mul(2);

    // Require the latest pushed observation itself to have valid available memory.
    let Some(last) = points.last() else {
        return OomSlopeFact {
            slope_gib_per_min: Reading::unavailable(Reason::InsufficientSamples, base_prov),
            sample_count: 0,
            span_secs: 0.0,
            provider: provider.to_string(),
        };
    };
    if !last.has_available_bytes {
        return OomSlopeFact {
            slope_gib_per_min: Reading::unavailable(Reason::InsufficientSamples, base_prov),
            sample_count: 0,
            span_secs: 0.0,
            provider: provider.to_string(),
        };
    }

    // Walk backwards from newest point to isolate the trailing contiguous same-boot valid run.
    let mut start_idx = points.len() - 1;
    while start_idx > 0 {
        let prev = &points[start_idx - 1];
        let curr = &points[start_idx];
        if !prev.has_available_bytes {
            break;
        }
        if prev.boot_hash != last.boot_hash {
            break;
        }
        if curr.monotonic_ms <= prev.monotonic_ms {
            break;
        }
        let dt_ms = curr.monotonic_ms - prev.monotonic_ms;
        if dt_ms > max_gap_ms {
            break;
        }
        start_idx -= 1;
    }

    let run = &points[start_idx..];
    let n = run.len();
    let span_ms = run
        .last()
        .map(|p| p.monotonic_ms)
        .unwrap_or(0)
        .saturating_sub(run.first().map(|p| p.monotonic_ms).unwrap_or(0));
    let span_secs = (span_ms as f64) / 1000.0;

    if n < 3 {
        let mut prov = base_prov;
        prov.sample_count = n as u32;
        return OomSlopeFact {
            slope_gib_per_min: Reading::unavailable(Reason::InsufficientSamples, prov),
            sample_count: n as u32,
            span_secs,
            provider: provider.to_string(),
        };
    }

    let t0_ms = run[0].monotonic_ms;
    let nf = n as f64;
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;

    for p in run {
        let x_min = (p.monotonic_ms - t0_ms) as f64 / 60_000.0;
        let y_gib = (p.effective_available_bytes as f64) / GIB_F64;
        sum_x += x_min;
        sum_y += y_gib;
    }
    let mean_x = sum_x / nf;
    let mean_y = sum_y / nf;

    let mut sxx = 0.0_f64;
    let mut sxy = 0.0_f64;
    for p in run {
        let dx = ((p.monotonic_ms - t0_ms) as f64 / 60_000.0) - mean_x;
        let dy = ((p.effective_available_bytes as f64) / GIB_F64) - mean_y;
        sxx += dx * dx;
        sxy += dx * dy;
    }

    let mut prov = base_prov.with_elapsed_ms(span_ms);
    prov.sample_count = n as u32;

    if !sxx.is_finite() || sxx <= 0.0 || !sxy.is_finite() {
        return OomSlopeFact {
            slope_gib_per_min: Reading::unavailable(Reason::InvalidData, prov),
            sample_count: n as u32,
            span_secs,
            provider: provider.to_string(),
        };
    }

    let slope = sxy / sxx;
    let oom_slope = if slope == 0.0 { 0.0 } else { -slope };
    if !oom_slope.is_finite() {
        return OomSlopeFact {
            slope_gib_per_min: Reading::unavailable(Reason::InvalidData, prov),
            sample_count: n as u32,
            span_secs,
            provider: provider.to_string(),
        };
    }

    OomSlopeFact {
        slope_gib_per_min: Reading::available(oom_slope, prov),
        sample_count: n as u32,
        span_secs,
        provider: provider.to_string(),
    }
}

/// Computes a deterministic 64-bit hash of a host's `boot_id` reading (`0` if unavailable).
///
/// Accepts `facts: &Facts`. Returns `u64`. Performs no I/O and cannot fail.
pub fn boot_id_hash(facts: &Facts) -> u64 {
    let Some(id) = facts.host.boot_id.value() else {
        return 0;
    };
    let mut hasher = DefaultHasher::new();
    id.hash(&mut hasher);
    hasher.finish()
}

/// Builds a [`Point`] from collected [`Facts`] at monotonic offset `monotonic_ms`.
///
/// Accepts `host_idx: u16`, `facts: &Facts`, and `monotonic_ms: u64`.
/// Returns [`Point`]. Performs no I/O and cannot fail.
pub fn point_from_facts(host_idx: u16, facts: &Facts, monotonic_ms: u64) -> Point {
    match facts.memory.available_bytes.value() {
        Some(&avail) => Point {
            host_idx,
            boot_hash: boot_id_hash(facts),
            monotonic_ms,
            unix_ms: facts.collected_at_unix_ms,
            effective_available_bytes: avail,
            has_available_bytes: true,
        },
        None => Point {
            host_idx,
            boot_hash: boot_id_hash(facts),
            monotonic_ms,
            unix_ms: facts.collected_at_unix_ms,
            effective_available_bytes: 0,
            has_available_bytes: false,
        },
    }
}

/// Advances an absolute watch tick deadline strictly past `now`, skipping any missed periods without queueing catch-up.
///
/// Accepts `next_tick: Instant`, `now: Instant`, and positive `interval: Duration`.
/// Returns `(updated_next_tick, skipped_tick_count)` where `updated_next_tick > now`.
/// Performs no I/O and cannot fail.
pub fn advance_absolute_deadline(
    next_tick: Instant,
    now: Instant,
    interval: Duration,
) -> (Instant, u64) {
    let safe_interval = interval.max(Duration::from_millis(1));
    if next_tick > now {
        return (next_tick, 0);
    }
    let behind_nanos = now.duration_since(next_tick).as_nanos();
    let step_nanos = safe_interval.as_nanos().max(1);
    let steps = (behind_nanos / step_nanos) + 1;
    let skipped = u64::try_from(steps.saturating_sub(1)).unwrap_or(u64::MAX);
    let advance_nanos = steps.saturating_mul(step_nanos);
    let advance_dur = Duration::from_nanos(u64::try_from(advance_nanos).unwrap_or(u64::MAX));
    (next_tick + advance_dur, skipped)
}

/// Error surfaced by [`BoundedRenderSlot::try_submit`] when writer backpressure or fatal I/O occurs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderSubmitError {
    /// The single pending render slot is still occupied by an undrained frame.
    Backpressure,
    /// The output writer encountered a fatal I/O error.
    FatalIo,
}

/// Maximum queued diagnostic lines buffered inside [`BoundedRenderSlot`] for the unmasked main writer.
const MAX_PENDING_STDERR_MESSAGES: usize = 16;

/// Diagnostic line queued by the signal-masked producer for the unmasked main writer thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PendingStderr {
    /// Diagnostic text (newline appended when written to `stderr`).
    pub(crate) msg: String,
    /// When `true`, drops cleanly if `stderr` remains full past one bounded poll slice.
    pub(crate) best_effort: bool,
}

/// Output item drained exclusively by the unmasked main writer thread from [`BoundedRenderSlot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RenderSlotItem {
    /// Encoded watch frame destined for `stdout`.
    Stdout(Vec<u8>),
    /// Diagnostic line destined for `stderr`.
    Stderr(PendingStderr),
}

/// Internal state of the 1-slot bounded render handoff queue.
struct RenderSlotState {
    pending: Option<Vec<u8>>,
    pending_stderr: VecDeque<PendingStderr>,
    closed: bool,
    fatal_io: bool,
    backpressure_drops: u64,
}

/// Bounded 1-slot render queue guaranteeing at most one pending encoded frame and visible backpressure.
pub struct BoundedRenderSlot {
    state: Mutex<RenderSlotState>,
    cv: Condvar,
}

impl BoundedRenderSlot {
    /// Creates an empty [`BoundedRenderSlot`] with capacity strictly equal to `1`.
    ///
    /// Accepts no arguments. Returns [`BoundedRenderSlot`]. Cannot fail.
    pub fn new() -> Self {
        Self {
            state: Mutex::new(RenderSlotState {
                pending: None,
                pending_stderr: VecDeque::new(),
                closed: false,
                fatal_io: false,
                backpressure_drops: 0,
            }),
            cv: Condvar::new(),
        }
    }

    /// Enqueues a bounded diagnostic line for the unmasked main writer thread to drain to `stderr`.
    ///
    /// Never blocks or writes to `stderr` from a signal-masked producer or delivery thread.
    /// Drops oldest best-effort diagnostics when the bounded queue (`16`) is full.
    pub(crate) fn submit_stderr(&self, msg: impl Into<String>, best_effort: bool) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.fatal_io {
            return;
        }
        if guard.pending_stderr.len() >= MAX_PENDING_STDERR_MESSAGES {
            if best_effort {
                return;
            }
            guard.pending_stderr.pop_front();
        }
        guard.pending_stderr.push_back(PendingStderr {
            msg: msg.into(),
            best_effort,
        });
        self.cv.notify_one();
    }

    /// Attempts to enqueue one rendered frame without blocking or exceeding 1 pending item.
    ///
    /// Accepts `bytes: Vec<u8>`. Returns `Ok(())` when placed into the empty slot,
    /// `Err(RenderSubmitError::Backpressure)` when the previous render has not yet been drained,
    /// or `Err(RenderSubmitError::FatalIo)` when the writer failed fatally.
    pub fn try_submit(&self, bytes: Vec<u8>) -> Result<(), RenderSubmitError> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.fatal_io {
            return Err(RenderSubmitError::FatalIo);
        }
        if guard.pending.is_some() {
            guard.backpressure_drops = guard.backpressure_drops.saturating_add(1);
            return Err(RenderSubmitError::Backpressure);
        }
        guard.pending = Some(bytes);
        self.cv.notify_one();
        Ok(())
    }

    /// Marks the slot closed so the consumer drains any final pending frame and exits cleanly.
    ///
    /// Accepts `&self`. Returns `()`. Cannot fail.
    pub fn close(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.closed = true;
        self.cv.notify_all();
    }

    /// Records a fatal writer I/O error and wakes the producer.
    ///
    /// Accepts `&self`. Returns `()`. Cannot fail.
    pub fn mark_fatal_io(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.fatal_io = true;
        guard.closed = true;
        guard.pending = None;
        guard.pending_stderr.clear();
        self.cv.notify_all();
    }

    /// Waits for the next pending frame or stderr diagnostic, waking promptly on cancellation or closure.
    ///
    /// Accepts `&self` and `cancel: &AtomicBool`. Returns `Some(RenderSlotItem)` for each queued
    /// stderr diagnostic or stdout frame, or `None` when closed and empty (or cancelled while idle).
    pub(crate) fn take_next_item_cancellable(&self, cancel: &AtomicBool) -> Option<RenderSlotItem> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(diag) = guard.pending_stderr.pop_front() {
                return Some(RenderSlotItem::Stderr(diag));
            }
            if let Some(buf) = guard.pending.take() {
                return Some(RenderSlotItem::Stdout(buf));
            }
            if guard.closed || is_cancelled(cancel, false) {
                return None;
            }
            let (next_guard, _) = self
                .cv
                .wait_timeout(guard, Duration::from_millis(25))
                .unwrap_or_else(|e| e.into_inner());
            guard = next_guard;
        }
    }

    /// Waits for the next pending frame, waking promptly on cancellation or slot closure.
    ///
    /// Accepts `&self` and `cancel: &AtomicBool`. Returns `Some(Vec<u8>)` for each submitted frame
    /// or `None` when closed and empty (or when cancelled while waiting for new frames).
    #[allow(dead_code)]
    pub fn take_next_cancellable(&self, cancel: &AtomicBool) -> Option<Vec<u8>> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(buf) = guard.pending.take() {
                return Some(buf);
            }
            if guard.closed || is_cancelled(cancel, false) {
                return None;
            }
            let (next_guard, _) = self
                .cv
                .wait_timeout(guard, Duration::from_millis(25))
                .unwrap_or_else(|e| e.into_inner());
            guard = next_guard;
        }
    }

    /// Waits for the next pending frame (or closes cleanly when empty and closed).
    ///
    /// Accepts `&self`. Returns `Some(Vec<u8>)` for each submitted frame or `None` when closed and empty.
    #[allow(dead_code)]
    pub fn take_next(&self) -> Option<Vec<u8>> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(buf) = guard.pending.take() {
                return Some(buf);
            }
            if guard.closed {
                return None;
            }
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Returns the total number of frames rejected due to writer backpressure.
    ///
    /// Accepts `&self`. Returns `u64`. Cannot fail.
    #[allow(dead_code)]
    pub fn backpressure_drops(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .backpressure_drops
    }

    /// Reports whether a fatal writer I/O error was recorded.
    ///
    /// Accepts `&self`. Returns `bool`. Cannot fail.
    pub fn has_fatal_io(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .fatal_io
    }
}

/// Process-wide atomic flag toggled by Unix `SIGINT` / `SIGTERM` handlers during `--watch`.
#[cfg(unix)]
static SIGNAL_CANCELLED: AtomicBool = AtomicBool::new(false);

/// Async-signal-safe handler setting [`SIGNAL_CANCELLED`] on `SIGINT` or `SIGTERM`.
#[cfg(unix)]
extern "C" fn watch_signal_handler(_sig: libc::c_int) {
    SIGNAL_CANCELLED.store(true, Ordering::SeqCst);
}

/// RAII guard installing `SIGINT`/`SIGTERM` handlers for `--watch` and restoring prior actions on drop.
#[cfg(unix)]
pub(crate) struct SignalGuard {
    prev_int: libc::sigaction,
    prev_term: libc::sigaction,
    installed: bool,
}

#[cfg(unix)]
impl SignalGuard {
    /// Installs `SIGINT` and `SIGTERM` cancellation handlers without `SA_RESTART`.
    ///
    /// Accepts no arguments. Returns [`SignalGuard`] restoring previous signal handlers on drop.
    pub(crate) fn install() -> Self {
        SIGNAL_CANCELLED.store(false, Ordering::SeqCst);
        let mut prev_int: libc::sigaction = unsafe { std::mem::zeroed() };
        let mut prev_term: libc::sigaction = unsafe { std::mem::zeroed() };
        let mut new_action: libc::sigaction = unsafe { std::mem::zeroed() };
        new_action.sa_sigaction = watch_signal_handler as *const () as usize;
        // Explicitly clear SA_RESTART so blocking write()/poll() calls return EINTR immediately on signal.
        new_action.sa_flags = 0;
        // SAFETY: zero-initialized sigset and async-signal-safe AtomicBool handler.
        unsafe {
            libc::sigemptyset(&mut new_action.sa_mask);
            let r1 = libc::sigaction(libc::SIGINT, &new_action, &mut prev_int);
            let r2 = libc::sigaction(libc::SIGTERM, &new_action, &mut prev_term);
            Self {
                prev_int,
                prev_term,
                installed: r1 == 0 && r2 == 0,
            }
        }
    }
}

#[cfg(unix)]
impl Drop for SignalGuard {
    /// Restores previous `SIGINT` and `SIGTERM` dispositions on watch exit.
    ///
    /// Accepts `&mut self`. Returns `()`. Never panics.
    fn drop(&mut self) {
        if self.installed {
            // SAFETY: restores the exact prior `sigaction` structs captured at install.
            unsafe {
                libc::sigaction(libc::SIGINT, &self.prev_int, std::ptr::null_mut());
                libc::sigaction(libc::SIGTERM, &self.prev_term, std::ptr::null_mut());
            }
        }
    }
}

/// RAII guard placing an interactive TTY `stdin` into non-canonical no-echo mode for `q` quit,
/// and unconditionally restoring original `termios` on drop.
#[cfg(unix)]
pub(crate) struct TerminalGuard {
    saved: Option<libc::termios>,
}

#[cfg(unix)]
impl TerminalGuard {
    /// Enables non-canonical raw-ish key polling only when `STDIN_FILENO` is an interactive TTY.
    ///
    /// Accepts no arguments. Returns [`TerminalGuard`] that restores `termios` on drop.
    pub(crate) fn acquire_if_tty() -> Self {
        // SAFETY: `isatty` and `tcgetattr`/`tcsetattr` operate on standard input FD 0.
        unsafe {
            if libc::isatty(libc::STDIN_FILENO) != 1 {
                return Self { saved: None };
            }
            let mut orig: libc::termios = std::mem::zeroed();
            if libc::tcgetattr(libc::STDIN_FILENO, &mut orig) != 0 {
                return Self { saved: None };
            }
            let mut raw = orig;
            raw.c_lflag &= !(libc::ICANON | libc::ECHO);
            raw.c_cc[libc::VMIN] = 0;
            raw.c_cc[libc::VTIME] = 0;
            if libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &raw) != 0 {
                return Self { saved: None };
            }
            Self { saved: Some(orig) }
        }
    }

    /// Non-blockingly polls interactive TTY `stdin` for `'q'`, `'Q'`, or Ctrl-C (`0x03`).
    ///
    /// Accepts `&self`. Returns `true` if the user requested quit, `false` otherwise.
    pub(crate) fn poll_quit_key(&self) -> bool {
        if self.saved.is_none() {
            return false;
        }
        let mut pfd = libc::pollfd {
            fd: libc::STDIN_FILENO,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: zero-timeout `poll` followed by bounded 16-byte read on non-canonical stdin.
        unsafe {
            if libc::poll(&mut pfd, 1, 0) > 0 && (pfd.revents & libc::POLLIN) != 0 {
                let mut buf = [0u8; 16];
                let n = libc::read(libc::STDIN_FILENO, buf.as_mut_ptr().cast(), buf.len());
                if n > 0 {
                    return buf[..n as usize]
                        .iter()
                        .any(|&b| matches!(b, b'q' | b'Q' | 0x03));
                }
            }
        }
        false
    }
}

#[cfg(unix)]
impl Drop for TerminalGuard {
    /// Restores the original TTY `termios` settings unconditionally on exit or panic.
    ///
    /// Accepts `&mut self`. Returns `()`. Never panics.
    fn drop(&mut self) {
        if let Some(orig) = &self.saved {
            // SAFETY: restores the exact `termios` captured before watch started.
            unsafe {
                libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, orig);
            }
        }
    }
}

/// Checks whether watch cancellation has been requested by signal, external flag, or interactive `q`.
///
/// Accepts `cancel: &AtomicBool` and optional terminal guard check `tty_quit: bool`.
/// Returns `true` if cancellation is active. Performs no blocking I/O.
pub(crate) fn is_cancelled(cancel: &AtomicBool, tty_quit: bool) -> bool {
    if cancel.load(Ordering::SeqCst) || tty_quit {
        cancel.store(true, Ordering::SeqCst);
        return true;
    }
    #[cfg(unix)]
    if SIGNAL_CANCELLED.load(Ordering::SeqCst) {
        cancel.store(true, Ordering::SeqCst);
        return true;
    }
    false
}

/// Encodes a watch round into UTF-8 bytes (`jsonl` compact single line or plain text).
///
/// Accepts `frame: &Frame`, `facts: &Facts`, `format: ResolvedFormat`, `filtered: bool`, and `round_idx: u64`.
/// Returns `Ok(Vec<u8>)` on success or `Err(())` on encoding failure.
fn encode_watch_round(
    frame: &Frame,
    facts: &Facts,
    format: ResolvedFormat,
    filtered: bool,
    round_idx: u64,
) -> Result<Vec<u8>, ()> {
    match format {
        ResolvedFormat::Jsonl | ResolvedFormat::Json => encode_json(frame, false).map_err(|_| ()),
        ResolvedFormat::Text => {
            let mut buf = Vec::with_capacity(2048);
            if round_idx > 0 {
                let _ = writeln!(buf, "\n---");
            }
            render_text(frame, Some(facts), filtered, &mut buf).map_err(|_| ())?;
            Ok(buf)
        }
    }
}

/// Chunk size (`4096` bytes, matching POSIX `PIPE_BUF`) used for cancellable watch output writes.
const WATCH_WRITE_CHUNK_BYTES: usize = 4096;

/// Outcome of one cancellable chunked watch frame write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WriteOutcome {
    /// Complete frame written and flushed cleanly.
    Completed,
    /// Aborted cleanly because cancellation (`SIGINT`/`SIGTERM`/`q`) became active.
    Cancelled,
    /// Underlying output writer failed with a fatal non-interrupted I/O error.
    FatalIo,
}

/// Readiness result before issuing a bounded chunk write on Unix stdout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WritableWait {
    /// Output descriptor is ready (or errored/hangup so `write` will return immediately).
    Ready,
    /// Cancellation became active before the descriptor became writable.
    Cancelled,
}

/// Unbuffered Unix file-descriptor writer exposing raw `EINTR` directly on `SIGTERM`/`SIGINT`
/// (with `sa_flags = 0`) so `LineWriter`/`write_all` never swallow interrupted syscalls or buffer
/// leftover bytes across a merged pipe stall.
#[cfg(unix)]
pub(crate) struct RawFdWriter(pub(crate) libc::c_int);

#[cfg(unix)]
impl Write for RawFdWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        // SAFETY: `buf` is a valid readable slice of `buf.len()` bytes.
        let n = unsafe { libc::write(self.0, buf.as_ptr().cast(), buf.len()) };
        if n < 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(n as usize)
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Waits on Unix descriptor `fd` for `POLLOUT` in short 25 ms cancellable slices, returning
/// [`WritableWait::Cancelled`] immediately when cancellation is active or (for bounded best-effort
/// stderr diagnostics) when `max_slices` elapses on a full pipe.
#[cfg(unix)]
fn wait_fd_writable(fd: libc::c_int, cancel: &AtomicBool, max_slices: Option<u32>) -> WritableWait {
    if is_cancelled(cancel, false) {
        return WritableWait::Cancelled;
    }
    let mut pfd = libc::pollfd {
        fd,
        events: libc::POLLOUT,
        revents: 0,
    };
    // Fast non-blocking check when the descriptor is immediately writable.
    // SAFETY: zero-timeout poll on caller-owned descriptor `fd`.
    if unsafe { libc::poll(&mut pfd, 1, 0) } > 0 {
        if max_slices.is_some()
            && (pfd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0
        {
            return WritableWait::Cancelled;
        }
        return WritableWait::Ready;
    }

    let mut slices = 0u32;
    loop {
        if is_cancelled(cancel, false) {
            return WritableWait::Cancelled;
        }
        if let Some(limit) = max_slices
            && slices >= limit
        {
            return WritableWait::Cancelled;
        }
        slices = slices.saturating_add(1);
        pfd.revents = 0;
        // SAFETY: polling descriptor `fd` with a bounded 25ms timeout.
        let rc = unsafe { libc::poll(&mut pfd, 1, 25) };
        if is_cancelled(cancel, false) {
            return WritableWait::Cancelled;
        }
        if rc > 0 {
            if max_slices.is_some()
                && (pfd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0
            {
                return WritableWait::Cancelled;
            }
            return WritableWait::Ready;
        }
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            if max_slices.is_some() {
                return WritableWait::Cancelled;
            }
            // Fall through to `write()` on non-EINTR poll errors so fatal stdout I/O is surfaced.
            return WritableWait::Ready;
        }
    }
}

/// Waits on Unix `STDOUT_FILENO` for `POLLOUT` in short cancellable slices so a full 64 KiB pipe
/// never traps output writes on shutdown.
///
/// Accepts `cancel: &AtomicBool`. Returns [`WritableWait`].
#[cfg(unix)]
pub(crate) fn wait_stdout_writable(cancel: &AtomicBool) -> WritableWait {
    wait_fd_writable(libc::STDOUT_FILENO, cancel, None)
}

/// Writes `bytes` in bounded `<= 4096`-byte (`PIPE_BUF`) chunks, checking readiness and `cancel`
/// before and after every `write()` and on every `ErrorKind::Interrupted` (`EINTR`), instead of
/// retrying indefinitely inside `Write::write_all`.
///
/// Accepts `out: &mut dyn Write`, `bytes: &[u8]`, `cancel: &AtomicBool`, and `wait_ready`.
/// Flushes `out` cleanly when all bytes were written and cancellation did not interrupt the flush.
/// Returns [`WriteOutcome`]. Never panics.
pub(crate) fn write_cancellable<W>(
    out: &mut dyn Write,
    bytes: &[u8],
    cancel: &AtomicBool,
    mut wait_ready: W,
) -> WriteOutcome
where
    W: FnMut(&AtomicBool) -> WritableWait,
{
    let mut offset = 0usize;
    while offset < bytes.len() {
        if wait_ready(cancel) == WritableWait::Cancelled {
            return WriteOutcome::Cancelled;
        }
        let end = (offset + WATCH_WRITE_CHUNK_BYTES).min(bytes.len());
        match out.write(&bytes[offset..end]) {
            Ok(0) => return WriteOutcome::FatalIo,
            Ok(n) => {
                offset += n;
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {
                if is_cancelled(cancel, false) {
                    return WriteOutcome::Cancelled;
                }
            }
            Err(_) => return WriteOutcome::FatalIo,
        }
    }

    loop {
        if wait_ready(cancel) == WritableWait::Cancelled {
            return WriteOutcome::Cancelled;
        }
        match out.flush() {
            Ok(()) => return WriteOutcome::Completed,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {
                if is_cancelled(cancel, false) {
                    return WriteOutcome::Cancelled;
                }
            }
            Err(_) => return WriteOutcome::FatalIo,
        }
    }
}

/// Writes a diagnostic message line to `stderr` EXCLUSIVELY from the unmasked main writer thread
/// using chunked `<= 4096 B` [`write_cancellable`] over raw `STDERR_FILENO`.
///
/// Because `SIGINT`/`SIGTERM` are unmasked with `sa_flags = 0` on the main writer thread, even if
/// a merged stdout+stderr pipe transitions from writable to full right between `poll()` and
/// `write()`, a signal immediately interrupts `write()` with `EINTR` and returns
/// [`WriteOutcome::Cancelled`].
pub(crate) fn write_cancellable_stderr(
    msg: &str,
    cancel: &AtomicBool,
    best_effort: bool,
) -> WriteOutcome {
    #[cfg(unix)]
    {
        let mut line = Vec::with_capacity(msg.len() + 1);
        line.extend_from_slice(msg.as_bytes());
        line.push(b'\n');
        let max_slices = Some(if best_effort { 1 } else { 8 });
        let mut stderr_raw = RawFdWriter(libc::STDERR_FILENO);
        write_cancellable(&mut stderr_raw, &line, cancel, |c| {
            wait_fd_writable(libc::STDERR_FILENO, c, max_slices)
        })
    }
    #[cfg(not(unix))]
    {
        let _ = best_effort;
        if is_cancelled(cancel, false) {
            return WriteOutcome::Cancelled;
        }
        eprintln!("{msg}");
        WriteOutcome::Completed
    }
}

/// Executes the live `--watch` loop for `glassbox sysinfo`, handling `q`, `SIGINT`, and `SIGTERM`.
///
/// Schedules absolute ticks, skips missed periods without catch-up, maintains a fixed-arena [`Ring`]
/// strictly below `max_ring_mb * 2^20`, computes `L4 oom_slope`, enforces a 1-slot bounded render
/// queue, restores terminal state on exit, and returns the last completed round's exit code (`0`
/// before the first round, `0`/`2` after completed rounds, or `1` on fatal I/O).
/// Accepts `validated: &ValidatedArgs`, `plan: &Plan`, `cfg: WatchConfig`, and `out: &mut dyn Write`.
/// Returns process exit code `i32`.
#[allow(dead_code)]
pub fn run_watch(
    validated: &ValidatedArgs,
    plan: &Plan,
    cfg: WatchConfig,
    out: &mut dyn Write,
) -> i32 {
    run_watch_with_record(validated, plan, cfg, None, out)
}

/// Executes the live `--watch` loop with optional opt-in JSONL `--record <PATH>` persistence.
///
/// Accepts `validated`, `plan`, `cfg`, optional `record: Option<RecordConfig>`, and `out`.
/// Returns the last completed round's exit code (`0` or `2`), or `1` on fatal I/O or recording error.
#[allow(dead_code)]
pub fn run_watch_with_record(
    validated: &ValidatedArgs,
    plan: &Plan,
    cfg: WatchConfig,
    record: Option<RecordConfig>,
    out: &mut dyn Write,
) -> i32 {
    run_watch_with_options(
        validated,
        plan,
        cfg,
        record,
        Vec::new(),
        AlertSinks::default(),
        out,
    )
}

/// Collects Linux hwmon chips from `hwmon_root` strictly via out-of-process supervised helpers
/// (`HelperSupervisor::run_helper` with `setpgid(0, 0)`, `<= 2s` deadline, `SIGKILL` + `waitpid`
/// reap, and `2s..120s` SMU exponential backoff) while emitting zero-I/O [`Reason::GpuSleeping`]
/// placeholders for chips backed by `sleeping_pci_slots` without ever falling back to synchronous
/// sensor reads.
#[cfg(target_os = "linux")]
pub(crate) fn collect_supervised_hwmon_from_root(
    reader: &dyn crate::hardware::linux::gpu::SysfsReader,
    hwmon_root: &std::path::Path,
    sleeping_pci_slots: &std::collections::BTreeSet<String>,
    families: &crate::hardware::FamilyMask,
    at_unix_ms: u64,
    deadline: Instant,
    supervisor: &mut HelperSupervisor,
) -> (
    crate::hardware::linux::sensors::LinuxSensorCollection,
    Vec<(String, String)>,
) {
    use crate::hardware::facts::{FanSensorFact, PowerMeterFact, TempSensorFact};
    use crate::hardware::linux::sensors::{
        HWMON_CHIP_HELPER_SCRIPT, LinuxSensorCollection, is_hwmon_backing_device_sleeping,
        make_sleeping_hwmon_facts, parse_hwmon_helper_output,
    };

    let mut out = LinuxSensorCollection::default();
    let mut warnings = Vec::new();
    let (chips, trunc) = reader.read_dir_names(hwmon_root);
    if trunc {
        out.truncated_families.push("hwmon".to_string());
    }

    let prov = Provenance::observed("sysfs:hwmon:supervised", at_unix_ms);
    let want_t = if families.temp { "1" } else { "0" };
    let want_f = if families.fan { "1" } else { "0" };
    let want_p = if families.power { "1" } else { "0" };

    for chip_dir_name in chips {
        if Instant::now() >= deadline || supervisor.is_cancelled() {
            break;
        }
        // Reject any malformed path component before passing to out-of-process helper.
        if chip_dir_name.is_empty()
            || chip_dir_name.contains('/')
            || chip_dir_name == "."
            || chip_dir_name == ".."
        {
            continue;
        }
        let chip_path = hwmon_root.join(&chip_dir_name);
        // ANTI-WAKE GATE: if sleeping, emit zero-I/O placeholders directly (NEVER fall back to
        // synchronous hwmon collection that could race with a runtime power transition!).
        if is_hwmon_backing_device_sleeping(reader, &chip_path, sleeping_pci_slots) {
            let sleeping_col = make_sleeping_hwmon_facts(&chip_dir_name, families, at_unix_ms);
            out.temps.extend(sleeping_col.temps);
            out.fans.extend(sleeping_col.fans);
            out.power_meters.extend(sleeping_col.power_meters);
            continue;
        }

        let Some(chip_path_str) = chip_path.to_str() else {
            continue;
        };
        let device_key = format!("hwmon:{chip_dir_name}");
        let args = [
            "-c",
            HWMON_CHIP_HELPER_SCRIPT,
            "gb-hwmon",
            chip_path_str,
            want_t,
            want_f,
            want_p,
        ];
        match supervisor.run_helper(&device_key, "/bin/sh", &args, deadline, true) {
            Ok(stdout) => {
                let chip_col =
                    parse_hwmon_helper_output(&chip_dir_name, &stdout, families, at_unix_ms);
                out.temps.extend(chip_col.temps);
                out.fans.extend(chip_col.fans);
                out.power_meters.extend(chip_col.power_meters);
            }
            Err(err) => {
                let (warn_code, warn_msg) = match err {
                    HelperError::BackedOff => (
                        "smu_backoff_active",
                        format!(
                            "Skipped hwmon/SMU device '{chip_dir_name}' during active exponential backoff."
                        ),
                    ),
                    HelperError::TimedOut => (
                        "sensor_timeout",
                        format!(
                            "Supervised hwmon/SMU child for '{chip_dir_name}' timed out, was reaped, and entered backoff."
                        ),
                    ),
                    _ => (
                        "sensor_timeout",
                        format!(
                            "Supervised hwmon/SMU child for '{chip_dir_name}' could not complete."
                        ),
                    ),
                };
                warnings.push((warn_code.to_string(), warn_msg));
                if families.temp {
                    out.temps.push(TempSensorFact {
                        entity_id: format!("temp:{chip_dir_name}"),
                        label: chip_dir_name.clone(),
                        chip: chip_dir_name.clone(),
                        temp_c: Reading::unavailable(Reason::SensorTimeout, prov.clone()),
                    });
                }
                if families.fan {
                    out.fans.push(FanSensorFact {
                        entity_id: format!("fan:{chip_dir_name}"),
                        label: chip_dir_name.clone(),
                        chip: chip_dir_name.clone(),
                        rpm: Reading::unavailable(Reason::SensorTimeout, prov.clone()),
                    });
                }
                if families.power {
                    out.power_meters.push(PowerMeterFact {
                        entity_id: format!("power:{chip_dir_name}"),
                        label: chip_dir_name.clone(),
                        scope: "device".to_string(),
                        nested: true,
                        watts: Reading::unavailable(Reason::SensorTimeout, prov.clone()),
                        energy_uj: Reading::unavailable(Reason::SensorTimeout, prov.clone()),
                        max_energy_range_uj: None,
                    });
                }
            }
        }
    }

    (out, warnings)
}

/// Collects one local `--watch` hardware snapshot while supervising Linux hwmon/SMU sensor chips
/// through out-of-process [`HelperSupervisor::run_helper`] (`<= 2s` per device, `SIGKILL` +
/// `waitpid` reap, exponential `2s..120s` backoff on stalled or timed-out SMU/hwmon chips) so a
/// wedged kernel driver cannot stall watch ticks or keep the process alive on shutdown.
fn collect_watch_supervised(
    req: &crate::hardware::Request,
    deadline: Instant,
    supervisor: &mut HelperSupervisor,
) -> Facts {
    #[cfg(target_os = "linux")]
    {
        use crate::hardware::linux::gpu::RealSysfsReader;
        use crate::hardware::linux::sensors::{LinuxSensorCollection, collect_powercap_meters};
        use std::collections::BTreeSet;
        use std::path::Path;

        let need_hwmon = req.families.temp || req.families.fan || req.families.power;
        if !need_hwmon {
            return crate::hardware::collect(req, deadline);
        }

        let mut base_req = req.clone();
        base_req.families.temp = false;
        base_req.families.fan = false;
        base_req.families.power = false;
        base_req.families.gpu_sleep_check = true;
        let mut facts = crate::hardware::collect(&base_req, deadline);

        if Instant::now() >= deadline || supervisor.is_cancelled() {
            return facts;
        }

        // Build per-device sleeping slots STRICTLY from `gpu.pci_sleeping` so global NVML
        // suppression caused by one sleeping NVIDIA peer never suppresses an awake NVIDIA peer's
        // readable hwmon temperature, fan, or power attributes.
        let mut sleeping_pci_slots = BTreeSet::new();
        for gpu in &facts.gpus {
            if gpu.pci_sleeping
                && let Some(slot) = &gpu.pci_slot
            {
                sleeping_pci_slots.insert(slot.clone());
            }
        }

        let reader = RealSysfsReader;
        let at_unix_ms = facts.collected_at_unix_ms;
        let (hwmon_col, hwmon_warnings) = collect_supervised_hwmon_from_root(
            &reader,
            Path::new("/sys/class/hwmon"),
            &sleeping_pci_slots,
            &req.families,
            at_unix_ms,
            deadline,
            supervisor,
        );
        facts.temps.extend(hwmon_col.temps);
        facts.fans.extend(hwmon_col.fans);
        facts.power_meters.extend(hwmon_col.power_meters);
        facts
            .truncated_families
            .extend(hwmon_col.truncated_families);
        facts.warnings.extend(hwmon_warnings);

        if req.families.power && Instant::now() < deadline {
            let mut pc_out = LinuxSensorCollection::default();
            collect_powercap_meters(&reader, at_unix_ms, deadline, &mut pc_out);
            facts.power_meters.extend(pc_out.power_meters);
            facts.truncated_families.extend(pc_out.truncated_families);
        }

        facts
    }

    #[cfg(not(target_os = "linux"))]
    {
        let _ = supervisor;
        crate::hardware::collect(req, deadline)
    }
}

/// Executes the live `--watch` loop with optional `--record`, explicit `--rules`, and `--alert-dir` sinks.
///
/// Retains monotonic [`RuleState`] in memory across ticks without writing state to disk. Active
/// alerts degrade `frame.health` without terminating `--watch`, and transitions are published to
/// configured sinks.
/// Accepts `validated`, `plan`, `cfg`, `record`, `rules`, `sinks`, and `out`.
/// Returns the last completed round's exit code (`0` or `2`), or `1` on fatal I/O, recording, or
/// sink publication failure.
pub fn run_watch_with_options(
    validated: &ValidatedArgs,
    plan: &Plan,
    cfg: WatchConfig,
    record: Option<RecordConfig>,
    rules: Vec<Rule>,
    sinks: AlertSinks,
    out: &mut dyn Write,
) -> i32 {
    #[cfg(unix)]
    let _signal_guard = SignalGuard::install();
    #[cfg(unix)]
    let term_guard = TerminalGuard::acquire_if_tty();

    let cancel = Arc::new(AtomicBool::new(false));
    let req = plan.hardware_request_sampled();

    let poll_quit = || {
        #[cfg(unix)]
        {
            term_guard.poll_quit_key()
        }
        #[cfg(not(unix))]
        {
            false
        }
    };

    let wait_ready = |c: &AtomicBool| {
        #[cfg(unix)]
        {
            wait_stdout_writable(c)
        }
        #[cfg(not(unix))]
        {
            if is_cancelled(c, false) {
                WritableWait::Cancelled
            } else {
                WritableWait::Ready
            }
        }
    };

    run_watch_internal(
        validated.format,
        plan,
        cfg,
        record,
        rules,
        sinks,
        Arc::clone(&cancel),
        out,
        None,
        poll_quit,
        wait_ready,
        move |deadline, supervisor| collect_watch_supervised(&req, deadline, supervisor),
    )
}

/// Core testable `--watch` engine with injectable collector, optional round cap, and quit poller.
///
/// Runs the collector/scheduler on a scoped background thread pushing into a 1-slot
/// [`BoundedRenderSlot`] while the caller thread drains writes to `out: &mut dyn Write`.
/// Guarantees zero surviving threads on return via [`std::thread::scope`].
/// Accepts `format`, `plan`, `cfg`, `cancel`, `out`, optional `max_rounds`, `poll_quit`, and `collector`.
/// Returns final exit status (`0`, `1` for fatal I/O, or `2` if last completed round was degraded).
#[allow(clippy::too_many_arguments, dead_code)]
pub fn run_watch_with_collector<F, Q>(
    format: ResolvedFormat,
    plan: &Plan,
    cfg: WatchConfig,
    cancel: Arc<AtomicBool>,
    out: &mut dyn Write,
    max_rounds: Option<u64>,
    poll_quit: Q,
    mut collector: F,
) -> i32
where
    F: FnMut(Instant) -> Facts + Send,
    Q: Fn() -> bool + Send + Sync,
{
    run_watch_internal(
        format,
        plan,
        cfg,
        None,
        Vec::new(),
        AlertSinks::default(),
        cancel,
        out,
        max_rounds,
        poll_quit,
        |_| WritableWait::Ready,
        move |deadline, _supervisor| collector(deadline),
    )
}

/// Internal watch driver combining bounded chunked writes, in-process rule state, signal routing, and 1-slot backpressure.
#[allow(clippy::too_many_arguments)]
fn run_watch_internal<F, Q, W>(
    format: ResolvedFormat,
    plan: &Plan,
    cfg: WatchConfig,
    record: Option<RecordConfig>,
    rules: Vec<Rule>,
    sinks: AlertSinks,
    cancel: Arc<AtomicBool>,
    out: &mut dyn Write,
    max_rounds: Option<u64>,
    poll_quit: Q,
    mut wait_ready: W,
    mut collector: F,
) -> i32
where
    F: FnMut(Instant, &mut HelperSupervisor) -> Facts + Send,
    Q: Fn() -> bool + Send + Sync,
    W: FnMut(&AtomicBool) -> WritableWait,
{
    let slot = Arc::new(BoundedRenderSlot::new());
    let slot_prod = Arc::clone(&slot);
    let cancel_prod = Arc::clone(&cancel);
    let subsecond_warn = cfg.interval < Duration::from_secs(1);

    let last_completed_status = std::thread::scope(|scope| {
        let producer = scope.spawn(move || -> i32 {
            // Mask SIGINT/SIGTERM on the producer thread so POSIX delivers process signals
            // directly to the main/writer thread, interrupting blocking stdout writes with EINTR.
            #[cfg(unix)]
            unsafe {
                let mut set: libc::sigset_t = std::mem::zeroed();
                libc::sigemptyset(&mut set);
                libc::sigaddset(&mut set, libc::SIGINT);
                libc::sigaddset(&mut set, libc::SIGTERM);
                libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut());
            }

            let mut ring = Ring::new(cfg.max_ring_mb, cfg.window);
            let mut supervisor = HelperSupervisor::with_cancel(Arc::clone(&cancel_prod));
            let interval_ms = u64::try_from(cfg.interval.as_millis()).ok();
            let mut rule_state = RuleState::watch(interval_ms.unwrap_or(5_000));
            let eval_plan = plan.for_rule_evaluation();
            let mut recorder = record.map(|rc| {
                HistoryRecorder::new(rc.path, rc.max_file_bytes, interval_ms)
            });
            let delivery_worker = if sinks.on_alert.is_some() || sinks.webhook_url.is_some() {
                Some(DeliveryWorker::start_with_stderr_slot(
                    sinks.clone(),
                    Arc::clone(&slot_prod),
                ))
            } else {
                None
            };
            let mut delivery_failed = false;
            let start = Instant::now();
            let mut next_tick = start;
            let mut prev_sample: Option<(Instant, Facts)> = None;
            #[cfg(target_os = "macos")]
            let ioreport_session = crate::hardware::macos::MacosIoReportSession::open();
            #[cfg(target_os = "macos")]
            let mut prev_ioreport: Option<crate::hardware::macos::MacosIoReportSample> = None;
            let mut round_idx: u64 = 0;
            let mut last_status: i32 = 0;
            let mut pending_backpressure_notice = false;
            let mut skipped_since_last: u64 = 0;

            loop {
                if is_cancelled(&cancel_prod, poll_quit()) || slot_prod.has_fatal_io() {
                    break;
                }
                if let Some(limit) = max_rounds
                    && round_idx >= limit
                {
                    break;
                }

                // Wait in short cancellable slices until the absolute `next_tick` deadline.
                let mut now = Instant::now();
                while now < next_tick {
                    if is_cancelled(&cancel_prod, poll_quit()) || slot_prod.has_fatal_io() {
                        slot_prod.close();
                        return last_status;
                    }
                    let sleep_slice = (next_tick - now).min(Duration::from_millis(20));
                    std::thread::sleep(sleep_slice);
                    now = Instant::now();
                }

                if is_cancelled(&cancel_prod, poll_quit()) || slot_prod.has_fatal_io() {
                    break;
                }

                let tick_start = Instant::now();
                let collect_budget = cfg.interval.min(WATCH_COLLECT_CAP).max(Duration::from_millis(40));
                let raw_facts = collector(tick_start + collect_budget, &mut supervisor);
                let mono_ms = u64::try_from(tick_start.saturating_duration_since(start).as_millis())
                    .unwrap_or(u64::MAX);

                // Derive rates against the previous tick when available.
                let mut facts = match &prev_sample {
                    Some((prev_inst, prev_facts)) => {
                        let actual_elapsed = tick_start.saturating_duration_since(*prev_inst);
                        derive_facts(Some(prev_facts), &raw_facts, actual_elapsed)
                    }
                    None => raw_facts.clone(),
                };

                // On macOS, apply paired native IOReport delta across consecutive watch ticks using
                // the exact measured `IOReportCreateSamples` capture interval (never the outer tick interval).
                #[cfg(target_os = "macos")]
                if let Some(sess) = ioreport_session.as_ref()
                    && let Some(curr_io) = sess.capture_sample()
                {
                    if let Some(prev_io) = prev_ioreport.as_ref() {
                        let at_ms = facts.collected_at_unix_ms;
                        sess.apply_paired_delta(&mut facts, prev_io, &curr_io, at_ms);
                    }
                    prev_ioreport = Some(curr_io);
                }

                // Push into bounded fixed arena and compute L4 oom_slope + L5 summaries.
                let point = point_from_facts(0, &facts, mono_ms);
                ring.push(point);
                let oom_slope = ring.oom_slope_for_host(
                    0,
                    mono_ms,
                    point.boot_hash,
                    cfg.interval,
                    facts.collected_at_unix_ms,
                    "ring:ols",
                );
                facts.oom_slope = Some(oom_slope);
                facts.ring_summary = Some(ring.summary());
                facts.lease_summary = Some(supervisor.lease_summary(Instant::now()));

                let mut frame = Frame::from_local_facts(&facts, plan);

                // Evaluate presets and explicit rules with monotonic in-process continuity.
                rule_state.set_monotonic_ms(mono_ms);
                let transitions = if plan.is_filtered() && !rules.is_empty() {
                    let eval_frame = Frame::from_local_facts(&facts, &eval_plan);
                    evaluate_and_apply(&eval_frame, &mut frame, &rules, &mut rule_state)
                } else {
                    let eval_snapshot = frame.clone();
                    evaluate_and_apply(&eval_snapshot, &mut frame, &rules, &mut rule_state)
                };

                // Deliver non-cooldown-suppressed transitions to configured sinks.
                if let Some(worker) = delivery_worker.as_ref() {
                    for tr in transitions {
                        if tr.suppressed_by_cooldown {
                            continue;
                        }
                        if let Err(err) = worker.try_enqueue(tr) {
                            delivery_failed = true;
                            frame.warnings.push(FrameWarning {
                                code: err.code().to_string(),
                                message: sanitize_message(err.message()),
                                host: None,
                            });
                        }
                    }
                    if worker.has_failures() {
                        delivery_failed = true;
                    }
                } else if sinks.has_any() {
                    for tr in &transitions {
                        if tr.suppressed_by_cooldown {
                            continue;
                        }
                        if let Err(sink_err) = deliver_transition(&sinks, tr) {
                            let code = sink_err.code();
                            let msg = sanitize_message(sink_err.message());
                            if matches!(format, ResolvedFormat::Jsonl | ResolvedFormat::Json) {
                                let err_frame = Frame::error(code, &msg, None, None, None);
                                if let Ok(err_bytes) = encode_json(&err_frame, false) {
                                    let _ = slot_prod.try_submit(err_bytes);
                                }
                            } else {
                                slot_prod.submit_stderr(format!("error[{code}]: {msg}"), false);
                            }
                            slot_prod.close();
                            return 1;
                        }
                    }
                }

                // Attach watch-level warnings (subsecond interval, shortened retention, skipped ticks, backpressure).
                if subsecond_warn {
                    frame.warnings.push(FrameWarning {
                        code: "subsecond_interval".to_string(),
                        message: "Watch interval is below 1s; high-frequency polling may increase CPU usage."
                            .to_string(),
                        host: Some("local".to_string()),
                    });
                }
                if ring.retention_shortened() {
                    frame.warnings.push(FrameWarning {
                        code: "ring_retention_shortened".to_string(),
                        message: "Ring memory cap evicted unexpired points and shortened retention below --window."
                            .to_string(),
                        host: Some("local".to_string()),
                    });
                }
                if skipped_since_last > 0 {
                    frame.warnings.push(FrameWarning {
                        code: "ticks_skipped".to_string(),
                        message: format!(
                            "Skipped {skipped_since_last} missed watch tick(s) without queueing catch-up."
                        ),
                        host: Some("local".to_string()),
                    });
                    skipped_since_last = 0;
                }
                if pending_backpressure_notice {
                    frame.warnings.push(FrameWarning {
                        code: "render_backpressure".to_string(),
                        message: "Output writer backpressure dropped an earlier pending watch frame."
                            .to_string(),
                        host: Some("local".to_string()),
                    });
                    pending_backpressure_notice = false;
                }

                if let Some(rec) = recorder.as_mut() {
                    match rec.record_frame(&frame) {
                        Ok(rep) => {
                            frame.warnings.extend(rep.warnings);
                        }
                        Err(err) => {
                            let msg = sanitize_message(&err.to_string());
                            if matches!(format, ResolvedFormat::Jsonl | ResolvedFormat::Json) {
                                let err_frame =
                                    Frame::error(ERR_HISTORY_INVALID, &msg, None, None, None);
                                if let Ok(err_bytes) = encode_json(&err_frame, false) {
                                    let _ = slot_prod.try_submit(err_bytes);
                                }
                            } else {
                                slot_prod.submit_stderr(
                                    format!("error[{ERR_HISTORY_INVALID}]: {msg}"),
                                    false,
                                );
                            }
                            slot_prod.close();
                            return 1;
                        }
                    }
                }

                if let Ok(bytes) = encode_watch_round(
                    &frame,
                    &facts,
                    format,
                    plan.is_filtered(),
                    round_idx,
                ) {
                    match slot_prod.try_submit(bytes) {
                        Ok(()) => {
                            last_status = i32::from(frame.exit_code());
                        }
                        Err(RenderSubmitError::Backpressure) => {
                            pending_backpressure_notice = true;
                            slot_prod.submit_stderr(
                                "warning[render_backpressure]: output writer stalled; dropped watch frame to enforce 1-frame bound",
                                true,
                            );
                        }
                        Err(RenderSubmitError::FatalIo) => {
                            slot_prod.close();
                            return 1;
                        }
                    }
                }

                prev_sample = Some((tick_start, raw_facts));
                round_idx = round_idx.saturating_add(1);

                // Schedule next absolute tick, skipping any missed periods cleanly.
                let after_round = Instant::now();
                let (next_deadline, skipped) =
                    advance_absolute_deadline(next_tick, after_round, cfg.interval);
                next_tick = next_deadline;
                skipped_since_last = skipped_since_last.saturating_add(skipped);
            }

            slot_prod.close();
            if let Some(worker) = delivery_worker
                && worker.shutdown()
            {
                delivery_failed = true;
            }
            if delivery_failed { 1 } else { last_status }
        });

        // Unmasked main writer thread drains BOTH stdout frames and producer stderr diagnostics
        // so the signal-masked producer thread NEVER performs blocking pipe writes.
        while let Some(item) = slot.take_next_item_cancellable(&cancel) {
            match item {
                RenderSlotItem::Stderr(diag) => {
                    if write_cancellable_stderr(&diag.msg, &cancel, diag.best_effort)
                        == WriteOutcome::Cancelled
                        && is_cancelled(&cancel, false)
                    {
                        cancel.store(true, Ordering::SeqCst);
                        slot.close();
                        break;
                    }
                }
                RenderSlotItem::Stdout(bytes) => {
                    match write_cancellable(out, &bytes, &cancel, &mut wait_ready) {
                        WriteOutcome::Completed => {}
                        WriteOutcome::Cancelled => {
                            cancel.store(true, Ordering::SeqCst);
                            slot.close();
                            break;
                        }
                        WriteOutcome::FatalIo => {
                            slot.mark_fatal_io();
                            cancel.store(true, Ordering::SeqCst);
                            break;
                        }
                    }
                }
            }
        }

        producer.join().unwrap_or(1)
    });

    if slot.has_fatal_io() {
        1
    } else {
        last_completed_status
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sysinfo::args::{RunMode, ValidatedArgs};
    use crate::sysinfo::plan::compile;

    /// Verifies `SI-V-07`: Ring strictly stays below `cap_bytes`, evicts expired then oldest, and flags shortened retention.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn si_v07_ring_strict_cap_and_eviction_order() {
        let ring_1mb = Ring::new(1, Duration::from_secs(300));
        assert!(
            ring_1mb.allocated_bytes() < 1024 * 1024,
            "allocated bytes {} must be strictly < 1 MiB",
            ring_1mb.allocated_bytes()
        );
        // Confirm largest whole slot count: adding 1 more slot would reach or exceed 1 MiB.
        let stride = std::mem::size_of::<Point>() + std::mem::size_of::<SlotMeta>();
        assert!(ring_1mb.allocated_bytes() + stride >= 1024 * 1024);

        // Tiny byte cap allowing ~3 slots to exercise expiration vs cap eviction deterministically.
        let cap_bytes = std::mem::size_of::<Ring>() + 3 * stride + 1;
        let mut tiny = Ring::with_byte_cap(cap_bytes, Duration::from_secs(10));
        assert_eq!(tiny.capacity(), 3);
        assert!(tiny.allocated_bytes() < cap_bytes);

        let mk = |ms: u64, avail_gib: u64| Point {
            host_idx: 0,
            boot_hash: 1,
            monotonic_ms: ms,
            unix_ms: 1_798_118_400_000 + ms,
            effective_available_bytes: avail_gib * 1024 * 1024 * 1024,
            has_available_bytes: true,
        };

        // Push 3 points inside window -> no cap eviction.
        tiny.push(mk(0, 8));
        tiny.push(mk(1_000, 7));
        tiny.push(mk(2_000, 6));
        assert_eq!(tiny.len(), 3);
        assert!(!tiny.retention_shortened());
        assert_eq!(tiny.evicted_due_to_cap(), 0);

        // Push 4th point within window -> evicts oldest (t=0) and flags retention_shortened!
        tiny.push(mk(3_000, 5));
        assert_eq!(tiny.len(), 3);
        assert!(tiny.retention_shortened());
        assert_eq!(tiny.evicted_due_to_cap(), 1);
        let retained: Vec<u64> = tiny.host_points(0).iter().map(|p| p.monotonic_ms).collect();
        assert_eq!(retained, vec![1_000, 2_000, 3_000]);

        // Push point after window expiry (>10s after t=1s,2s,3s) -> expires old points first.
        tiny.push(mk(20_000, 4));
        assert_eq!(tiny.len(), 1);
        assert_eq!(tiny.host_points(0)[0].monotonic_ms, 20_000);
    }

    /// Verifies `SI-V-07`: L4 OLS `oom_slope` gives `+1.0 GiB/min` for `3 -> 2 -> 1 GiB` over 2 minutes, and resets on gap > 2*interval or boot change.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn si_v07_oom_slope_ols_gap_and_boot_reset() {
        let gib = 1024u64 * 1024 * 1024;
        let mk = |min: u64, avail_gib: u64, boot: u64| Point {
            host_idx: 0,
            boot_hash: boot,
            monotonic_ms: min * 60_000,
            unix_ms: 1_798_118_400_000 + min * 60_000,
            effective_available_bytes: avail_gib * gib,
            has_available_bytes: true,
        };

        // 3 -> 2 -> 1 GiB over 2 minutes => +1.0 GiB/min depletion!
        let pts = vec![mk(0, 3, 10), mk(1, 2, 10), mk(2, 1, 10)];
        let res = compute_oom_slope(&pts, Duration::from_secs(60), 1_798_118_520_000, "ring:ols");
        let slope = *res.slope_gib_per_min.value().expect("valid slope");
        assert!(
            (slope - 1.0).abs() < 1e-9,
            "expected +1.0 GiB/min, got {slope}"
        );
        assert_eq!(res.sample_count, 3);
        assert!((res.span_secs - 120.0).abs() < 1e-6);
        assert_eq!(res.provider, "ring:ols");

        // Gap > 2 * interval breaks continuity -> only 2 trailing points remain -> InsufficientSamples.
        let gapped = vec![mk(0, 5, 10), mk(1, 4, 10), mk(5, 2, 10), mk(6, 1, 10)];
        let gap_res = compute_oom_slope(
            &gapped,
            Duration::from_secs(60),
            1_798_118_760_000,
            "ring:ols",
        );
        assert_eq!(
            gap_res.slope_gib_per_min.reason(),
            Some(Reason::InsufficientSamples)
        );
        assert_eq!(gap_res.sample_count, 2);

        // Boot change breaks continuity -> only 2 post-reboot points -> InsufficientSamples.
        let rebooted = vec![mk(0, 5, 10), mk(1, 4, 10), mk(2, 3, 99), mk(3, 2, 99)];
        let boot_res = compute_oom_slope(
            &rebooted,
            Duration::from_secs(60),
            1_798_118_580_000,
            "ring:ols",
        );
        assert_eq!(
            boot_res.slope_gib_per_min.reason(),
            Some(Reason::InsufficientSamples)
        );
        assert_eq!(boot_res.sample_count, 2);

        // Regression (`r2-fleet-watch-replays-old-slope-on-missing-memory`): a warm ring followed
        // by an unavailable-memory point (same boot OR reboot) must NOT replay the earlier slope!
        let mut ring = Ring::new(1, Duration::from_secs(600));
        ring.push(mk(0, 5, 10));
        ring.push(mk(1, 4, 10));
        ring.push(mk(2, 3, 10));
        let warm = ring.oom_slope_for_host(
            0,
            2 * 60_000,
            10,
            Duration::from_secs(60),
            1_798_118_520_000,
            "ring:ols",
        );
        assert!((*warm.slope_gib_per_min.value().expect("warm slope") - 1.0).abs() < 1e-9);

        let missing_same_boot = Point {
            host_idx: 0,
            boot_hash: 10,
            monotonic_ms: 3 * 60_000,
            unix_ms: 1_798_118_580_000,
            effective_available_bytes: 0,
            has_available_bytes: false,
        };
        ring.push(missing_same_boot);
        let after_missing = ring.oom_slope_for_host(
            0,
            3 * 60_000,
            10,
            Duration::from_secs(60),
            1_798_118_580_000,
            "ring:ols",
        );
        assert_eq!(
            after_missing.slope_gib_per_min.reason(),
            Some(Reason::InsufficientSamples)
        );

        let missing_reboot = Point {
            host_idx: 0,
            boot_hash: 99,
            monotonic_ms: 4 * 60_000,
            unix_ms: 1_798_118_640_000,
            effective_available_bytes: 0,
            has_available_bytes: false,
        };
        ring.push(missing_reboot);
        let after_reboot_missing = ring.oom_slope_for_host(
            0,
            4 * 60_000,
            99,
            Duration::from_secs(60),
            1_798_118_640_000,
            "ring:ols",
        );
        assert_eq!(
            after_reboot_missing.slope_gib_per_min.reason(),
            Some(Reason::InsufficientSamples)
        );
    }

    /// Verifies `SI-V-07`: absolute deadline skips missed ticks without catch-up and bounded 1-slot queue surfaces backpressure.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn si_v07_absolute_deadline_skip_and_bounded_backpressure() {
        let t0 = Instant::now();
        let interval = Duration::from_millis(200);
        // Simulate stall of 650ms (missed ticks at 200ms, 400ms, 600ms -> skip 3, next at 800ms).
        let (next, skipped) =
            advance_absolute_deadline(t0, t0 + Duration::from_millis(650), interval);
        assert_eq!(skipped, 3);
        assert_eq!(next, t0 + Duration::from_millis(800));

        // 1-slot bounded render queue rejects 2nd pending frame with Backpressure.
        let slot = BoundedRenderSlot::new();
        assert_eq!(slot.try_submit(b"frame1\n".to_vec()), Ok(()));
        assert_eq!(
            slot.try_submit(b"frame2\n".to_vec()),
            Err(RenderSubmitError::Backpressure)
        );
        assert_eq!(slot.backpressure_drops(), 1);
        assert_eq!(slot.take_next(), Some(b"frame1\n".to_vec()));
        assert_eq!(slot.try_submit(b"frame3\n".to_vec()), Ok(()));
        slot.close();
        assert_eq!(slot.take_next(), Some(b"frame3\n".to_vec()));
        assert_eq!(slot.take_next(), None);
    }

    /// Verifies `SI-V-07`: `run_watch_with_collector` emits valid JSONL with subsecond warning and exits cleanly on interactive `q`.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn si_v07_watch_loop_emits_jsonl_subsecond_warn_and_cancels_on_q() {
        let cfg = WatchConfig {
            interval: Duration::from_millis(50),
            window: Duration::from_secs(60),
            max_ring_mb: 1,
        };
        let vargs = ValidatedArgs {
            mode: RunMode::Watch,
            format: ResolvedFormat::Jsonl,
            pretty: false,
            select: None,
            output_dir: None,
            sample: None,
            top: None,
            ports: false,
            firewall: false,
            external_ip: false,
            watch: Some(cfg),
        };
        let plan = compile(&vargs, &[]).expect("plan");
        let cancel = Arc::new(AtomicBool::new(false));
        let quit_flag = Arc::new(AtomicBool::new(false));
        let quit_clone = Arc::clone(&quit_flag);
        let mut out = Vec::new();
        let mut seq = 0u64;

        let exit_code = run_watch_with_collector(
            ResolvedFormat::Jsonl,
            &plan,
            cfg,
            cancel,
            &mut out,
            None,
            move || quit_clone.load(Ordering::SeqCst),
            move |_deadline| {
                seq += 1;
                if seq >= 3 {
                    quit_flag.store(true, Ordering::SeqCst);
                }
                let prov = Provenance::observed("fixture", 1_798_118_400_000 + seq * 50);
                let mut f = Facts::empty(
                    1_798_118_400_000 + seq * 50,
                    "linux",
                    "x86_64",
                    Reason::NotPresent,
                    &prov,
                );
                f.host.boot_id = Reading::available("boot-watch".to_string(), prov.clone());
                f.memory.available_bytes =
                    Reading::available((10 - seq) * 1024 * 1024 * 1024, prov);
                f
            },
        );
        assert_eq!(exit_code, 0);
        let text = String::from_utf8(out).expect("utf8");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3);
        let last: serde_json::Value = serde_json::from_str(lines[2]).expect("json");
        assert_eq!(last["schema"], "glassbox.sysinfo/v1");
        assert!(
            last["warnings"]
                .as_array()
                .expect("warnings")
                .iter()
                .any(|w| w["code"] == "subsecond_interval")
        );
    }

    /// Verifies that `write_cancellable` aborts immediately on `ErrorKind::Interrupted` (`EINTR`)
    /// when cancellation is set rather than looping forever like `Write::write_all`.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn write_cancellable_aborts_immediately_on_eintr_when_cancelled() {
        struct EintrAfterFirstChunkWriter {
            cancel: Arc<AtomicBool>,
            calls: usize,
        }

        impl Write for EintrAfterFirstChunkWriter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.calls += 1;
                if self.calls == 1 {
                    Ok(buf.len())
                } else {
                    self.cancel.store(true, Ordering::SeqCst);
                    Err(std::io::Error::new(
                        std::io::ErrorKind::Interrupted,
                        "simulated EINTR",
                    ))
                }
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let cancel = Arc::new(AtomicBool::new(false));
        let mut writer = EintrAfterFirstChunkWriter {
            cancel: Arc::clone(&cancel),
            calls: 0,
        };
        let payload = vec![b'x'; WATCH_WRITE_CHUNK_BYTES * 3];
        let outcome = write_cancellable(&mut writer, &payload, &cancel, |_| WritableWait::Ready);
        assert_eq!(outcome, WriteOutcome::Cancelled);
        assert_eq!(
            writer.calls, 2,
            "write_cancellable must stop immediately after EINTR with cancel set"
        );
    }

    /// Regression test for `final-smu-supervision-unwired`: exercises the production out-of-process
    /// `collect_supervised_hwmon_from_root` collector against a real FIFO-backed wedged hwmon sensor
    /// and a healthy hwmon chip, proving the wedged helper child is killed (`SIGKILL`) & reaped
    /// within the tick deadline (`active_leases == 0`), enters `2s..120s` exponential backoff, and
    /// subsequent watch ticks + shutdown stay bounded while still reading healthy chips.
    #[cfg(target_os = "linux")]
    #[test]
    fn final_watch_wedged_smu_sensor_triggers_backoff_and_keeps_ticks_moving() {
        use crate::hardware::FamilyMask;
        use crate::hardware::linux::gpu::RealSysfsReader;
        use std::collections::BTreeSet;
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        use std::path::PathBuf;

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../sandbox")
            .join(format!("watch-smu-fifo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let hwmon_ok = dir.join("hwmon0");
        let hwmon_wedged = dir.join("hwmon1");
        std::fs::create_dir_all(&hwmon_ok).expect("mkdir hwmon0");
        std::fs::create_dir_all(&hwmon_wedged).expect("mkdir hwmon1");
        std::fs::write(hwmon_ok.join("name"), "coretemp\n").expect("write ok name");
        std::fs::write(hwmon_ok.join("temp1_input"), "45000\n").expect("write ok temp");
        std::fs::write(hwmon_ok.join("temp1_label"), "Package id 0\n").expect("write ok label");
        std::fs::write(hwmon_wedged.join("name"), "amdgpu\n").expect("write wedged name");

        // Create a real blocking FIFO at `hwmon1/temp1_input` with no writer so opening/reading it
        // wedges indefinitely in kernel open() — simulating a hung AMD SMU sysfs read!
        let fifo_path = hwmon_wedged.join("temp1_input");
        let c_fifo = CString::new(fifo_path.as_os_str().as_bytes()).expect("cstr fifo");
        let mk_rc = unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) };
        assert_eq!(mk_rc, 0, "mkfifo failed for simulated wedged hwmon sensor");

        let args = ValidatedArgs {
            mode: RunMode::Watch,
            format: ResolvedFormat::Jsonl,
            pretty: false,
            select: None,
            output_dir: None,
            sample: None,
            top: None,
            ports: false,
            firewall: false,
            external_ip: false,
            watch: Some(WatchConfig {
                interval: Duration::from_millis(80),
                window: Duration::from_secs(10),
                max_ring_mb: 1,
            }),
        };
        let plan = compile(&args, &[]).expect("compile plan");
        let cfg = args.watch.unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        let mut out = Vec::new();
        let hwmon_root = dir.clone();
        let started = Instant::now();

        let exit_code = run_watch_internal(
            ResolvedFormat::Jsonl,
            &plan,
            cfg,
            None,
            Vec::new(),
            AlertSinks::default(),
            cancel,
            &mut out,
            Some(3),
            || false,
            |_| WritableWait::Ready,
            move |deadline, supervisor| {
                let at_ms = 1_798_118_400_000;
                let prov = Provenance::observed("test:smu", at_ms);
                let mut f = Facts::empty(at_ms, "linux", "x86_64", Reason::NotPresent, &prov);
                f.memory.available_bytes = Reading::available(8 * 1024 * 1024 * 1024, prov);

                let reader = RealSysfsReader;
                let sleeping = BTreeSet::new();
                let mut fam = FamilyMask::empty();
                fam.temp = true;
                let (col, warns) = collect_supervised_hwmon_from_root(
                    &reader,
                    &hwmon_root,
                    &sleeping,
                    &fam,
                    at_ms,
                    deadline,
                    supervisor,
                );
                f.temps = col.temps;
                f.warnings.extend(warns);
                let lease = supervisor.lease_summary(Instant::now());
                assert_eq!(
                    lease.active_leases, 0,
                    "reaped out-of-process helper must leave zero active leases"
                );
                f
            },
        );

        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            matches!(exit_code, 0 | 2),
            "watch loop must finish cleanly (0 or degraded 2), got {exit_code}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "watch loop + out-of-process kill/reap must complete promptly; took {:?}",
            started.elapsed()
        );
        let text = String::from_utf8(out).expect("utf8");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3);
        let r1: serde_json::Value = serde_json::from_str(lines[0]).expect("r1 json");
        let r2: serde_json::Value = serde_json::from_str(lines[1]).expect("r2 json");
        let r3: serde_json::Value = serde_json::from_str(lines[2]).expect("r3 json");
        assert!(
            r1["warnings"]
                .as_array()
                .expect("r1 warnings")
                .iter()
                .any(|w| w["code"] == "sensor_timeout"),
            "round 1 must timeout & reap wedged FIFO helper: {r1}"
        );
        assert!(
            r2["warnings"]
                .as_array()
                .expect("r2 warnings")
                .iter()
                .any(|w| w["code"] == "smu_backoff_active"),
            "round 2 must immediately back off wedged chip: {r2}"
        );
        assert!(
            r3["warnings"]
                .as_array()
                .expect("r3 warnings")
                .iter()
                .any(|w| w["code"] == "smu_backoff_active"),
            "round 3 must stay backed off: {r3}"
        );
        // Healthy hwmon0 must still be read on every round!
        for (i, r) in [&r1, &r2, &r3].iter().enumerate() {
            let has_ok_temp = r["hosts"][0]["metrics"]
                .as_array()
                .expect("metrics")
                .iter()
                .any(|m| {
                    m["address"] == "hw:local:L2:temp:local:temp.hwmon0.temp1:val"
                        && m["field"] == "temp_c"
                        && (m["value"].as_f64().unwrap_or(0.0) - 45.0).abs() < 1e-6
                });
            assert!(has_ok_temp, "round {i} must still read healthy hwmon0: {r}");
        }
    }

    /// Regression test for `r2-watch-suppresses-awake-nvidia-hwmon`: 1 sleeping NVIDIA peer +
    /// 1 awake NVIDIA GPU MUST suppress global NVML init (`init_calls == 0`) WITHOUT suppressing
    /// the awake GPU's readable hwmon temperature, fan, and power attributes.
    #[cfg(target_os = "linux")]
    #[test]
    fn r2_watch_asleep_nvidia_peer_suppresses_nvml_but_reads_awake_nvidia_hwmon() {
        use crate::hardware::FamilyMask;
        use crate::hardware::facts::HostIdentityFacts;
        use crate::hardware::linux::gpu::{
            NvmlBackend, NvmlDeviceTelemetry, RealSysfsReader, SysfsReader,
            collect_linux_gpus_with_reader,
        };
        use std::collections::{BTreeMap, BTreeSet};
        use std::path::{Path, PathBuf};
        use std::sync::atomic::AtomicUsize;

        struct MockTwoNvidiaSysfs {
            files: BTreeMap<PathBuf, String>,
            dirs: BTreeMap<PathBuf, Vec<String>>,
        }
        impl SysfsReader for MockTwoNvidiaSysfs {
            fn read_text(&self, path: &Path) -> Option<String> {
                self.files.get(path).cloned()
            }
            fn read_dir_names(&self, dir: &Path) -> (Vec<String>, bool) {
                (self.dirs.get(dir).cloned().unwrap_or_default(), false)
            }
            fn read_link(&self, _path: &Path) -> Option<PathBuf> {
                None
            }
            fn canonicalize(&self, path: &Path) -> Option<PathBuf> {
                Some(path.to_path_buf())
            }
            fn path_exists(&self, path: &Path) -> bool {
                self.files.contains_key(path) || self.dirs.contains_key(path)
            }
        }
        struct CountingNvml {
            init_calls: AtomicUsize,
        }
        impl NvmlBackend for CountingNvml {
            fn query_devices(
                &self,
                _allow_wsl_dxg: bool,
                _at_unix_ms: u64,
                _deadline: Instant,
            ) -> Result<Vec<NvmlDeviceTelemetry>, Reason> {
                self.init_calls.fetch_add(1, Ordering::SeqCst);
                Ok(Vec::new())
            }
        }

        let mut files = BTreeMap::new();
        let mut dirs = BTreeMap::new();
        dirs.insert(
            PathBuf::from("/sys/bus/pci/devices"),
            vec!["0000:01:00.0".to_string(), "0000:02:00.0".to_string()],
        );
        // Sleeping NVIDIA peer at 0000:01:00.0
        let sleep_dev = PathBuf::from("/sys/bus/pci/devices/0000:01:00.0");
        files.insert(sleep_dev.join("class"), "0x030000\n".to_string());
        files.insert(sleep_dev.join("vendor"), "0x10de\n".to_string());
        files.insert(sleep_dev.join("device"), "0x2684\n".to_string());
        files.insert(
            sleep_dev.join("power/runtime_status"),
            "suspended\n".to_string(),
        );
        files.insert(sleep_dev.join("power_state"), "D3cold\n".to_string());

        // Awake NVIDIA peer at 0000:02:00.0
        let awake_dev = PathBuf::from("/sys/bus/pci/devices/0000:02:00.0");
        files.insert(awake_dev.join("class"), "0x030000\n".to_string());
        files.insert(awake_dev.join("vendor"), "0x10de\n".to_string());
        files.insert(awake_dev.join("device"), "0x2684\n".to_string());
        files.insert(
            awake_dev.join("power/runtime_status"),
            "active\n".to_string(),
        );
        files.insert(awake_dev.join("power_state"), "D0\n".to_string());

        let sysfs = MockTwoNvidiaSysfs { files, dirs };
        let nvml = CountingNvml {
            init_calls: AtomicUsize::new(0),
        };
        let at_ms = 1_798_118_400_000;
        let prov = Provenance::observed("test", at_ms);
        let host = HostIdentityFacts::unavailable("linux", "x86_64", Reason::NotPresent, &prov);
        let col = collect_linux_gpus_with_reader(
            &sysfs,
            Some(&nvml),
            false,
            &host,
            at_ms,
            Instant::now() + Duration::from_secs(2),
        );

        // 1. Global NVML MUST be skipped because GPU 0 is sleeping.
        assert_eq!(nvml.init_calls.load(Ordering::SeqCst), 0);
        assert_eq!(col.gpus.len(), 2);

        let g_sleep = col
            .gpus
            .iter()
            .find(|g| g.pci_slot.as_deref() == Some("0:01:00.0"))
            .expect("sleeping gpu");
        let g_awake = col
            .gpus
            .iter()
            .find(|g| g.pci_slot.as_deref() == Some("0:02:00.0"))
            .expect("awake gpu");

        assert!(
            g_sleep.pci_sleeping,
            "sleeping GPU must have pci_sleeping=true"
        );
        assert!(
            !g_awake.pci_sleeping,
            "awake GPU must have pci_sleeping=false even when global NVML sets temp_c=GpuSleeping"
        );
        assert_eq!(g_awake.temp_c.reason(), Some(Reason::GpuSleeping));

        // 2. Build sleeping_pci_slots strictly from `gpu.pci_sleeping` (matching watch.rs).
        let mut sleeping_pci_slots = BTreeSet::new();
        for gpu in &col.gpus {
            if gpu.pci_sleeping
                && let Some(slot) = &gpu.pci_slot
            {
                sleeping_pci_slots.insert(slot.clone());
            }
        }
        assert!(sleeping_pci_slots.contains("0:01:00.0"));
        assert!(!sleeping_pci_slots.contains("0:02:00.0"));

        // 3. Create realistic temp hwmon directories for both GPUs and run supervised hwmon collector.
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../sandbox")
            .join(format!("watch-awake-nv-hwmon-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let dev_sleep_dir = dir.join("pci/0000:01:00.0");
        let dev_awake_dir = dir.join("pci/0000:02:00.0");
        std::fs::create_dir_all(dev_sleep_dir.join("power")).expect("mkdir sleep dev");
        std::fs::create_dir_all(dev_awake_dir.join("power")).expect("mkdir awake dev");
        std::fs::write(dev_sleep_dir.join("power/runtime_status"), "suspended\n").unwrap();
        std::fs::write(dev_sleep_dir.join("power_state"), "D3cold\n").unwrap();
        std::fs::write(dev_awake_dir.join("power/runtime_status"), "active\n").unwrap();
        std::fs::write(dev_awake_dir.join("power_state"), "D0\n").unwrap();

        let hwmon_root = dir.join("hwmon");
        let h_sleep = hwmon_root.join("hwmon0");
        let h_awake = hwmon_root.join("hwmon1");
        std::fs::create_dir_all(&h_sleep).unwrap();
        std::fs::create_dir_all(&h_awake).unwrap();
        std::os::unix::fs::symlink(&dev_sleep_dir, h_sleep.join("device")).unwrap();
        std::os::unix::fs::symlink(&dev_awake_dir, h_awake.join("device")).unwrap();

        // Populate attributes on awake GPU's hwmon1.
        std::fs::write(h_awake.join("name"), "nvidia\n").unwrap();
        std::fs::write(h_awake.join("temp1_input"), "62000\n").unwrap();
        std::fs::write(h_awake.join("fan1_input"), "1850\n").unwrap();
        std::fs::write(h_awake.join("power1_average"), "145000000\n").unwrap();

        let mut fam = FamilyMask::empty();
        fam.temp = true;
        fam.fan = true;
        fam.power = true;
        let mut sup = HelperSupervisor::new();
        let (sensors, _warns) = collect_supervised_hwmon_from_root(
            &RealSysfsReader,
            &hwmon_root,
            &sleeping_pci_slots,
            &fam,
            at_ms,
            Instant::now() + Duration::from_secs(2),
            &mut sup,
        );
        let _ = std::fs::remove_dir_all(&dir);

        // Sleeping hwmon0 must emit GpuSleeping.
        let t_sleep = sensors
            .temps
            .iter()
            .find(|t| t.entity_id == "temp:hwmon0")
            .expect("sleeping hwmon0 placeholder");
        assert_eq!(t_sleep.temp_c.reason(), Some(Reason::GpuSleeping));

        // Awake hwmon1 MUST still read temp, fan, and power!
        let t_awake = sensors
            .temps
            .iter()
            .find(|t| t.entity_id == "temp:hwmon1:temp1")
            .expect("awake hwmon1 temp");
        assert!((*t_awake.temp_c.value().expect("awake temp") - 62.0).abs() < 1e-6);

        let f_awake = sensors
            .fans
            .iter()
            .find(|f| f.entity_id == "fan:hwmon1:fan1")
            .expect("awake hwmon1 fan");
        assert!((*f_awake.rpm.value().expect("awake fan") - 1850.0).abs() < 1e-6);

        let p_awake = sensors
            .power_meters
            .iter()
            .find(|p| p.entity_id == "power:hwmon1:power1")
            .expect("awake hwmon1 power");
        assert!((*p_awake.watts.value().expect("awake power") - 145.0).abs() < 1e-6);
    }
}
