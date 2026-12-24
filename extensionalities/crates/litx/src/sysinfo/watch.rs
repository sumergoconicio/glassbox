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
    /// Accepts `&self`, `host_idx`, nominal `interval`, `at_unix_ms`, and `provider`.
    /// Returns [`OomSlopeFact`]. Performs no I/O.
    pub fn oom_slope_for_host(
        &self,
        host_idx: u16,
        interval: Duration,
        at_unix_ms: u64,
        provider: &str,
    ) -> OomSlopeFact {
        let pts = self.host_points(host_idx);
        compute_oom_slope(&pts, interval, at_unix_ms, provider)
    }
}

/// Computes `L4 oom_slope` = negative OLS slope of effective available GiB over actual elapsed minutes.
///
/// Requires at least 3 contiguous same-boot points with adjacent spacing `0 < dt <= 2 * interval`.
/// Any boot change or gap exceeding `2 * interval` resets continuity so only the trailing
/// contiguous run is fit. Positive values indicate depletion (`3 -> 2 -> 1 GiB` over `2 min` = `+1.0 GiB/min`).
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

    // Filter to valid available-memory observations.
    let valid: Vec<&Point> = points.iter().filter(|p| p.has_available_bytes).collect();
    let Some(last) = valid.last().copied() else {
        return OomSlopeFact {
            slope_gib_per_min: Reading::unavailable(Reason::InsufficientSamples, base_prov),
            sample_count: 0,
            span_secs: 0.0,
            provider: provider.to_string(),
        };
    };

    // Walk backwards from newest point to isolate the trailing contiguous same-boot run.
    let mut start_idx = valid.len() - 1;
    while start_idx > 0 {
        let prev = valid[start_idx - 1];
        let curr = valid[start_idx];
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

    let run = &valid[start_idx..];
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

/// Internal state of the 1-slot bounded render handoff queue.
struct RenderSlotState {
    pending: Option<Vec<u8>>,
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
                closed: false,
                fatal_io: false,
                backpressure_drops: 0,
            }),
            cv: Condvar::new(),
        }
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
        self.cv.notify_all();
    }

    /// Waits for the next pending frame, waking promptly on cancellation or slot closure.
    ///
    /// Accepts `&self` and `cancel: &AtomicBool`. Returns `Some(Vec<u8>)` for each submitted frame
    /// or `None` when closed and empty (or when cancelled while waiting for new frames).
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

/// Waits on Unix `STDOUT_FILENO` for `POLLOUT` in short cancellable slices so a full 64 KiB pipe
/// never traps `LineWriter` inside an uninterruptible internal `write_all` / `flush` retry loop.
///
/// Performs a non-blocking readiness check first so a final completed frame can drain cleanly when
/// stdout is not backpressured; if the pipe is full and cancellation is active (or arrives via
/// `SIGINT`/`SIGTERM`), returns [`WritableWait::Cancelled`] immediately without blocking.
/// Accepts `cancel: &AtomicBool`. Returns [`WritableWait`].
#[cfg(unix)]
pub(crate) fn wait_stdout_writable(cancel: &AtomicBool) -> WritableWait {
    let mut pfd = libc::pollfd {
        fd: libc::STDOUT_FILENO,
        events: libc::POLLOUT,
        revents: 0,
    };
    // Fast non-blocking check: if stdout is already writable (or closed/errored), drain without blocking.
    // SAFETY: zero-timeout poll on standard output FD 1.
    if unsafe { libc::poll(&mut pfd, 1, 0) } > 0 {
        return WritableWait::Ready;
    }

    loop {
        if is_cancelled(cancel, false) {
            return WritableWait::Cancelled;
        }
        pfd.revents = 0;
        // SAFETY: polling standard output FD 1 with a bounded 25ms timeout.
        let rc = unsafe { libc::poll(&mut pfd, 1, 25) };
        if is_cancelled(cancel, false) {
            return WritableWait::Cancelled;
        }
        if rc > 0 {
            return WritableWait::Ready;
        }
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            // Fall through to `write()` on non-EINTR poll errors so fatal I/O is surfaced.
            return WritableWait::Ready;
        }
    }
}

/// Writes `bytes` in bounded `<= 4096`-byte chunks, checking readiness before each chunk and
/// aborting immediately on `ErrorKind::Interrupted` (`EINTR`) or full-pipe backpressure when
/// cancelled, instead of retrying indefinitely inside `Write::write_all`.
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

/// Collects one local `--watch` hardware snapshot while supervising Linux hwmon/SMU sensor chips
/// through [`HelperSupervisor`] (`<= 2s` per device, exponential `2s..120s` backoff on stalled or
/// timed-out SMU/hwmon chips) so a wedged sensor device cannot stall watch ticks or shutdown.
fn collect_watch_supervised(
    req: &crate::hardware::Request,
    deadline: Instant,
    supervisor: &mut HelperSupervisor,
) -> Facts {
    #[cfg(target_os = "linux")]
    {
        use crate::hardware::facts::{FanSensorFact, PowerMeterFact, TempSensorFact};
        use crate::hardware::linux::gpu::{RealSysfsReader, SysfsReader};
        use crate::hardware::linux::sensors::{
            LinuxSensorCollection, collect_linux_hwmon_chip_with_reader, collect_powercap_meters,
            is_hwmon_backing_device_sleeping,
        };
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

        if Instant::now() >= deadline {
            return facts;
        }

        let mut sleeping_pci_slots = BTreeSet::new();
        for gpu in &facts.gpus {
            if (gpu.sleeping || gpu.temp_c.reason() == Some(Reason::GpuSleeping))
                && let Some(slot) = &gpu.pci_slot
            {
                sleeping_pci_slots.insert(slot.clone());
            }
        }

        let reader = RealSysfsReader;
        let at_unix_ms = facts.collected_at_unix_ms;
        let (chips, trunc) = reader.read_dir_names(Path::new("/sys/class/hwmon"));
        if trunc {
            facts.truncated_families.push("hwmon".to_string());
        }

        let prov = Provenance::observed("sysfs:hwmon:supervised", at_unix_ms);
        for chip_dir_name in chips {
            if Instant::now() >= deadline {
                break;
            }
            let chip_path = Path::new("/sys/class/hwmon").join(&chip_dir_name);
            if is_hwmon_backing_device_sleeping(&reader, &chip_path, &sleeping_pci_slots) {
                let sleeping_col = collect_linux_hwmon_chip_with_reader(
                    &reader,
                    &chip_dir_name,
                    &sleeping_pci_slots,
                    &req.families,
                    at_unix_ms,
                    deadline,
                );
                facts.temps.extend(sleeping_col.temps);
                facts.fans.extend(sleeping_col.fans);
                facts.power_meters.extend(sleeping_col.power_meters);
                continue;
            }

            let device_key = format!("hwmon:{chip_dir_name}");
            let chip_owned = chip_dir_name.clone();
            let sleeping_owned = sleeping_pci_slots.clone();
            let families_copy = req.families;
            match supervisor.run_supervised_read(&device_key, deadline, true, move || {
                let local_reader = RealSysfsReader;
                collect_linux_hwmon_chip_with_reader(
                    &local_reader,
                    &chip_owned,
                    &sleeping_owned,
                    &families_copy,
                    at_unix_ms,
                    deadline,
                )
            }) {
                Ok(chip_col) => {
                    facts.temps.extend(chip_col.temps);
                    facts.fans.extend(chip_col.fans);
                    facts.power_meters.extend(chip_col.power_meters);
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
                                "Supervised hwmon/SMU read for '{chip_dir_name}' timed out and entered backoff."
                            ),
                        ),
                        _ => (
                            "sensor_timeout",
                            format!(
                                "Supervised hwmon/SMU read for '{chip_dir_name}' was skipped due to lease saturation."
                            ),
                        ),
                    };
                    facts.warnings.push((warn_code.to_string(), warn_msg));
                    if req.families.temp {
                        facts.temps.push(TempSensorFact {
                            entity_id: format!("temp:{chip_dir_name}"),
                            label: chip_dir_name.clone(),
                            chip: chip_dir_name.clone(),
                            temp_c: Reading::unavailable(Reason::SensorTimeout, prov.clone()),
                        });
                    }
                    if req.families.fan {
                        facts.fans.push(FanSensorFact {
                            entity_id: format!("fan:{chip_dir_name}"),
                            label: chip_dir_name.clone(),
                            chip: chip_dir_name.clone(),
                            rpm: Reading::unavailable(Reason::SensorTimeout, prov.clone()),
                        });
                    }
                    if req.families.power {
                        facts.power_meters.push(PowerMeterFact {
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
            let mut supervisor = HelperSupervisor::new();
            let interval_ms = u64::try_from(cfg.interval.as_millis()).ok();
            let mut rule_state = RuleState::watch(interval_ms.unwrap_or(5_000));
            let eval_plan = plan.for_rule_evaluation();
            let mut recorder = record.map(|rc| {
                HistoryRecorder::new(rc.path, rc.max_file_bytes, interval_ms)
            });
            let delivery_worker = if sinks.on_alert.is_some() || sinks.webhook_url.is_some() {
                Some(DeliveryWorker::start(sinks.clone()))
            } else {
                None
            };
            let mut delivery_failed = false;
            let start = Instant::now();
            let mut next_tick = start;
            let mut prev_sample: Option<(Instant, Facts)> = None;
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

                // Push into bounded fixed arena and compute L4 oom_slope + L5 summaries.
                let point = point_from_facts(0, &facts, mono_ms);
                ring.push(point);
                let oom_slope = ring.oom_slope_for_host(
                    0,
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
                                eprintln!("error[{code}]: {msg}");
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
                                eprintln!("error[{ERR_HISTORY_INVALID}]: {msg}");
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
                            eprintln!(
                                "warning[render_backpressure]: output writer stalled; dropped watch frame to enforce 1-frame bound"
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

        // Main thread drains the 1-slot render queue into `out: &mut dyn Write` using cancellable chunks.
        while let Some(bytes) = slot.take_next_cancellable(&cancel) {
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

    /// Regression test for `final-smu-supervision-unwired`: a simulated slow/wedged SMU sensor
    /// times out inside `run_watch_internal`'s `HelperSupervisor`, enters exponential backoff, and
    /// subsequent watch ticks skip the backed-off device immediately without stalling.
    #[test]
    fn final_watch_wedged_smu_sensor_triggers_backoff_and_keeps_ticks_moving() {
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
                interval: Duration::from_millis(50),
                window: Duration::from_secs(10),
                max_ring_mb: 1,
            }),
        };
        let plan = compile(&args, &[]).expect("compile plan");
        let cfg = args.watch.unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        let mut out = Vec::new();
        let probe_attempts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let probe_attempts_clone = Arc::clone(&probe_attempts);
        let backoff_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let backoff_hits_clone = Arc::clone(&backoff_hits);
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
                let prov = Provenance::observed("test:smu", 1_798_118_400_000);
                let mut f = Facts::empty(
                    1_798_118_400_000,
                    "linux",
                    "x86_64",
                    Reason::NotPresent,
                    &prov,
                );
                f.memory.available_bytes = Reading::available(8 * 1024 * 1024 * 1024, prov.clone());

                let attempts_ref = Arc::clone(&probe_attempts_clone);
                match supervisor.run_supervised_read("hwmon:amdgpu0", deadline, true, move || {
                    attempts_ref.fetch_add(1, Ordering::SeqCst);
                    // Simulate a wedged SMU kernel read exceeding the 50ms tick deadline.
                    std::thread::sleep(Duration::from_millis(250));
                    42.0_f64
                }) {
                    Ok(_) => {}
                    Err(HelperError::BackedOff) => {
                        backoff_hits_clone.fetch_add(1, Ordering::SeqCst);
                        f.warnings.push((
                            "smu_backoff_active".to_string(),
                            "Skipped wedged SMU device during backoff.".to_string(),
                        ));
                    }
                    Err(HelperError::TimedOut) => {
                        f.warnings.push((
                            "sensor_timeout".to_string(),
                            "SMU sensor timed out and entered backoff.".to_string(),
                        ));
                    }
                    Err(_) => {}
                }
                f
            },
        );

        assert!(
            matches!(exit_code, 0 | 2),
            "watch loop must finish cleanly (0 or degraded 2), got {exit_code}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "watch loop must finish 3 rounds cleanly without stalling on wedged SMU"
        );
        assert_eq!(
            probe_attempts.load(Ordering::SeqCst),
            1,
            "wedged SMU sensor must only be invoked once before entering 2s..120s backoff"
        );
        assert_eq!(
            backoff_hits.load(Ordering::SeqCst),
            2,
            "rounds 2 and 3 must immediately hit HelperError::BackedOff"
        );
        let text = String::from_utf8(out).expect("utf8");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3);
        let r1: serde_json::Value = serde_json::from_str(lines[0]).expect("r1 json");
        let r2: serde_json::Value = serde_json::from_str(lines[1]).expect("r2 json");
        assert!(
            r1["warnings"]
                .as_array()
                .expect("r1 warnings")
                .iter()
                .any(|w| w["code"] == "sensor_timeout")
        );
        assert!(
            r2["warnings"]
                .as_array()
                .expect("r2 warnings")
                .iter()
                .any(|w| w["code"] == "smu_backoff_active")
        );
    }
}
