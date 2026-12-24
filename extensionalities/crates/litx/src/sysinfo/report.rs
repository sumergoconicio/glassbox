//! Module: glassbox-cli `sysinfo` offline bounded-memory history rollup and energy estimator.
//! File: sysinfo/report.rs.
//! Responsibility: Stream compact `glassbox.sysinfo/v1` JSONL logs in a single pass with `<= 4096` series, compute count/min/Neumaier-compensated average/max and bounded 256-bin-per-sign logarithmic nearest-rank p95 intervals, count collection failures/reversals/boot changes/gaps (`> 2x cadence` with provisional cadence disclosure), tolerate incomplete trailing lines with a warning while rejecting malformed complete lines or unsupported schema versions, and integrate adjacent same-scope power readings (`watts`) into estimated `kWh`.

use crate::sysinfo::frame::{
    ERR_HISTORY_INVALID, Frame, FrameWarning, HostStatus, MetricValue, ReportEnergy, ReportGaps,
    ReportPayload, ReportSeries, SCHEMA_NAME, SCHEMA_VERSION, format_utc_rfc3339,
    parse_utc_rfc3339_ms, sanitize_message,
};
use crate::sysinfo::history::MAX_LINE_BYTES;
use std::collections::HashMap;
use std::fmt;
use std::io::BufRead;

/// UTC Unix epoch timestamp in milliseconds.
pub type Timestamp = u64;

/// Maximum distinct `(host, address, field, unit)` series tracked in memory during a rollup.
pub const MAX_SERIES: usize = 4096;

/// Number of fixed logarithmic magnitude bins per sign (`256` negative + `1` zero + `256` positive).
pub const HISTOGRAM_BINS_PER_SIGN: usize = 256;

/// Watt-seconds per kilowatt-hour (`1000 W * 3600 s`).
const WATT_SECONDS_PER_KWH: f64 = 3_600_000.0;

/// Structured offline report error mapped to `glassbox.sysinfo/v1` error code and exit `1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReportError {
    /// Stable error code (`"history_invalid"`).
    pub code: &'static str,
    /// Sanitized diagnostic message capped at 256 bytes.
    pub message: String,
}

impl ReportError {
    /// Constructs a sanitized [`ReportError`] with code `"history_invalid"`.
    ///
    /// Accepts `message: impl AsRef<str>`. Returns [`ReportError`]. Performs no I/O.
    pub fn history_invalid(message: impl AsRef<str>) -> Self {
        Self {
            code: ERR_HISTORY_INVALID,
            message: sanitize_message(message.as_ref()),
        }
    }
}

impl fmt::Display for ReportError {
    /// Formats this [`ReportError`] as `code: message`.
    ///
    /// Accepts `&self` and `f: &mut fmt::Formatter<'_>`. Returns `fmt::Result`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for ReportError {}

/// Completed offline rollup summary returned by [`rollup`] and [`rollup_until`].
#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    /// Serialized `report:{series,gaps,energy}` payload.
    pub payload: ReportPayload,
    /// Non-fatal warnings encountered during rollup (such as `"truncated_tail"` or `"provisional_cadence"`).
    pub warnings: Vec<FrameWarning>,
}

impl Summary {
    /// Converts this [`Summary`] into a top-level `glassbox.sysinfo/v1` [`Frame`] (`kind: "report"`).
    ///
    /// Accepts `self`. Returns [`Frame`]. Performs only a wall-clock read for `Frame::at`.
    pub fn into_frame(self) -> Frame {
        Frame::from_report(self.payload, self.warnings)
    }
}

/// Neumaier compensated floating-point accumulator minimizing cancellation and rounding drift.
#[derive(Debug, Clone, Copy, Default)]
struct CompensatedSum {
    sum: f64,
    comp: f64,
}

impl CompensatedSum {
    /// Adds one finite `f64` value with Neumaier compensation.
    ///
    /// Accepts `&mut self` and `value: f64`. Returns `()`. Cannot fail.
    fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.comp += (self.sum - t) + value;
        } else {
            self.comp += (value - t) + self.sum;
        }
        self.sum = t;
    }

    /// Returns the compensated total `sum + comp`.
    ///
    /// Accepts `&self`. Returns `f64`. Cannot fail.
    fn total(&self) -> f64 {
        self.sum + self.comp
    }
}

/// Fixed-size `513`-bin logarithmic histogram (`256` negative + `zero` + `256` positive).
///
/// Maps nonzero absolute values to clamped `floor(4 * log2(|x|)) + 128` in `0..=255`,
/// tracking whether clamped overflow (`raw > 255`) or underflow (`raw < 0`) occurred.
#[derive(Debug, Clone)]
struct LogHistogram {
    neg_bins: [u64; HISTOGRAM_BINS_PER_SIGN],
    zero_bin: u64,
    pos_bins: [u64; HISTOGRAM_BINS_PER_SIGN],
    pos_overflow: bool,
    pos_underflow: bool,
    neg_overflow: bool,
    neg_underflow: bool,
}

impl Default for LogHistogram {
    /// Initializes an all-zero [`LogHistogram`].
    ///
    /// Accepts no arguments. Returns [`LogHistogram`]. Cannot fail.
    fn default() -> Self {
        Self {
            neg_bins: [0u64; HISTOGRAM_BINS_PER_SIGN],
            zero_bin: 0,
            pos_bins: [0u64; HISTOGRAM_BINS_PER_SIGN],
            pos_overflow: false,
            pos_underflow: false,
            neg_overflow: false,
            neg_underflow: false,
        }
    }
}

impl LogHistogram {
    /// Maps a strictly positive finite magnitude `abs_val > 0` to `(clamped_bin, raw_index)`.
    ///
    /// Uses exact `floor(4 * log2(abs_val)) + 128` clamped to `0..=255`.
    /// Accepts `abs_val: f64`. Returns `(usize, i64)`. Cannot fail.
    fn bucket_index(abs_val: f64) -> (usize, i64) {
        let raw = (4.0 * abs_val.log2()).floor() as i64 + 128;
        let idx = raw.clamp(0, (HISTOGRAM_BINS_PER_SIGN - 1) as i64) as usize;
        (idx, raw)
    }

    /// Inserts one finite sample into the fixed logarithmic histogram.
    ///
    /// Accepts `&mut self` and `value: f64`. Returns `()`. Cannot fail.
    fn insert(&mut self, value: f64) {
        if value == 0.0 {
            self.zero_bin = self.zero_bin.saturating_add(1);
            return;
        }
        let (idx, raw) = Self::bucket_index(value.abs());
        if value > 0.0 {
            self.pos_bins[idx] = self.pos_bins[idx].saturating_add(1);
            if raw > (HISTOGRAM_BINS_PER_SIGN - 1) as i64 {
                self.pos_overflow = true;
            } else if raw < 0 {
                self.pos_underflow = true;
            }
        } else {
            self.neg_bins[idx] = self.neg_bins[idx].saturating_add(1);
            if raw > (HISTOGRAM_BINS_PER_SIGN - 1) as i64 {
                self.neg_overflow = true;
            } else if raw < 0 {
                self.neg_underflow = true;
            }
        }
    }

    /// Computes approximate nearest-rank 95th-percentile `(lower, upper, overflow)` bounds.
    ///
    /// Traverses bins in ascending numeric order (`neg_bins[255..=0]`, `zero_bin`, `pos_bins[0..=255]`)
    /// until cumulative count reaches `ceil(0.95 * count)`. Intersects bin boundaries with
    /// `[min, max]` so bounds remain finite and mathematically sound even on overflow bins.
    /// Accepts `count: u64`, `min: f64`, and `max: f64`. Returns `(f64, f64, bool)`.
    fn nearest_rank_p95(&self, count: u64, min: f64, max: f64) -> (f64, f64, bool) {
        if count == 0 {
            return (0.0, 0.0, false);
        }
        let rank = ((u128::from(count) * 95).div_ceil(100)).max(1) as u64;
        let mut cum: u64 = 0;

        // 1. Negative values in ascending order: index 255 (most negative) down to 0 (closest to 0-).
        for idx in (0..HISTOGRAM_BINS_PER_SIGN).rev() {
            let c = self.neg_bins[idx];
            if c == 0 {
                continue;
            }
            cum = cum.saturating_add(c);
            if cum >= rank {
                let overflow = (idx == HISTOGRAM_BINS_PER_SIGN - 1 && self.neg_overflow)
                    || (idx == 0 && self.neg_underflow);
                let mag_lo = if idx == 0 && self.neg_underflow {
                    0.0
                } else {
                    2.0_f64.powf((idx as f64 - 128.0) / 4.0)
                };
                let mag_hi = if idx == HISTOGRAM_BINS_PER_SIGN - 1 && self.neg_overflow {
                    min.abs()
                } else {
                    2.0_f64.powf((idx as f64 - 127.0) / 4.0)
                };
                let lo = (-mag_hi).max(min).min(max);
                let hi = (-mag_lo).min(max).max(lo);
                return (normalize_zero(lo), normalize_zero(hi), overflow);
            }
        }

        // 2. Exact zero bin.
        if self.zero_bin > 0 {
            cum = cum.saturating_add(self.zero_bin);
            if cum >= rank {
                return (0.0, 0.0, false);
            }
        }

        // 3. Positive values in ascending order: index 0 (smallest positive) up to 255 (largest).
        for idx in 0..HISTOGRAM_BINS_PER_SIGN {
            let c = self.pos_bins[idx];
            if c == 0 {
                continue;
            }
            cum = cum.saturating_add(c);
            if cum >= rank {
                let overflow = (idx == HISTOGRAM_BINS_PER_SIGN - 1 && self.pos_overflow)
                    || (idx == 0 && self.pos_underflow);
                let mag_lo = if idx == 0 && self.pos_underflow {
                    0.0
                } else {
                    2.0_f64.powf((idx as f64 - 128.0) / 4.0)
                };
                let mag_hi = if idx == HISTOGRAM_BINS_PER_SIGN - 1 && self.pos_overflow {
                    max
                } else {
                    2.0_f64.powf((idx as f64 - 127.0) / 4.0)
                };
                let lo = mag_lo.max(min).min(max);
                let hi = mag_hi.min(max).max(lo);
                return (normalize_zero(lo), normalize_zero(hi), overflow);
            }
        }

        (normalize_zero(min), normalize_zero(max), false)
    }
}

/// Normalizes IEEE `-0.0` to `+0.0`.
///
/// Accepts `v: f64`. Returns `f64`. Cannot fail.
fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Lookup key grouping numeric series by `(host, address, field, unit)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct SeriesKey {
    host: String,
    address: String,
    field: String,
    unit: String,
}

/// Bounded per-series streaming accumulator (`~4.2 KiB` per series).
#[derive(Debug, Clone)]
struct SeriesAccumulator {
    count: u64,
    min: f64,
    max: f64,
    sum: CompensatedSum,
    hist: LogHistogram,
}

impl SeriesAccumulator {
    /// Creates a new [`SeriesAccumulator`] seeded with its first finite value.
    ///
    /// Accepts `first: f64`. Returns [`SeriesAccumulator`]. Cannot fail.
    fn new(first: f64) -> Self {
        let mut hist = LogHistogram::default();
        hist.insert(first);
        let mut sum = CompensatedSum::default();
        sum.add(first);
        Self {
            count: 1,
            min: first,
            max: first,
            sum,
            hist,
        }
    }

    /// Incorporates one additional finite sample into this series.
    ///
    /// Accepts `&mut self` and `value: f64`. Returns `()`. Cannot fail.
    fn push(&mut self, value: f64) {
        self.count = self.count.saturating_add(1);
        if value < self.min {
            self.min = value;
        }
        if value > self.max {
            self.max = value;
        }
        self.sum.add(value);
        self.hist.insert(value);
    }
}

/// Per-host timeline state used to detect reversals, boot changes, and inter-record gaps (`> 2x cadence`).
#[derive(Debug, Clone, Default)]
struct HostTimeline {
    last_at_ms: Option<u64>,
    last_boot_id: Option<String>,
    cadence_ms: Option<u64>,
    provisional_cadence: bool,
}

/// Lookup key grouping power readings by `(host, address, field, scope)` for trapezoidal energy integration.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct EnergyKey {
    host: String,
    address: String,
    field: String,
    scope: String,
}

/// Per-meter power energy accumulator integrating adjacent same-scope watts over contiguous spans.
#[derive(Debug, Clone, Default)]
struct EnergyAccumulator {
    last_at_ms: Option<u64>,
    last_watts: f64,
    last_boot_id: Option<String>,
    cadence_ms: Option<u64>,
    provisional_cadence: bool,
    kwh_sum: CompensatedSum,
    covered_secs_sum: CompensatedSum,
    skipped_spans: u64,
    sample_count: u64,
}

impl EnergyAccumulator {
    /// Processes one finite power observation in watts at `(at_ms, boot_id, interval_ms)`.
    ///
    /// Integrates the trapezoid `0.5 * (prev_w + curr_w) * dt_secs / 3_600_000.0` only when
    /// `dt_ms > 0`, `boot_id` did not change, and `dt_ms <= 2 * cadence_ms`. Otherwise increments
    /// `skipped_spans` without extrapolating across missing samples.
    /// Accepts `&mut self`, `at_ms`, `watts`, `boot_id`, and `interval_ms`. Returns `()`.
    fn push(&mut self, at_ms: u64, watts: f64, boot_id: Option<&str>, interval_ms: Option<u64>) {
        if let Some(explicit) = interval_ms.filter(|&ms| ms > 0) {
            self.cadence_ms = Some(explicit);
            self.provisional_cadence = false;
        }
        self.sample_count = self.sample_count.saturating_add(1);

        if let Some(prev_ms) = self.last_at_ms {
            let boot_changed = match (self.last_boot_id.as_deref(), boot_id) {
                (Some(prev_b), Some(curr_b)) => prev_b != curr_b,
                _ => false,
            };

            if boot_changed || at_ms <= prev_ms {
                self.skipped_spans = self.skipped_spans.saturating_add(1);
            } else {
                let dt_ms = at_ms - prev_ms;
                let cadence = match self.cadence_ms {
                    Some(c) => c,
                    None => {
                        self.cadence_ms = Some(dt_ms);
                        self.provisional_cadence = true;
                        dt_ms
                    }
                };

                if dt_ms > cadence.saturating_mul(2) {
                    self.skipped_spans = self.skipped_spans.saturating_add(1);
                } else {
                    let dt_secs = (dt_ms as f64) / 1_000.0;
                    let avg_watts = 0.5 * (self.last_watts + watts);
                    let delta_kwh = (avg_watts * dt_secs) / WATT_SECONDS_PER_KWH;
                    if delta_kwh.is_finite() {
                        self.kwh_sum.add(delta_kwh);
                        self.covered_secs_sum.add(dt_secs);
                    }
                }
            }
        }

        self.last_at_ms = Some(at_ms);
        self.last_watts = watts;
        if let Some(b) = boot_id {
            self.last_boot_id = Some(b.to_string());
        }
    }
}

/// Outcome of reading one bounded line from a [`BufRead`] stream.
enum BoundedLine {
    /// Clean end-of-file with zero trailing bytes.
    Eof,
    /// Complete LF-terminated line (stored inside caller's reusable buffer).
    Complete,
    /// Incomplete non-empty trailing bytes without LF at EOF (torn tail).
    IncompleteTail,
    /// Single line exceeded [`MAX_LINE_BYTES`] (`1 MiB`).
    Oversize,
}

/// Reads one line into reusable `buf` without allowing unbounded allocation past `MAX_LINE_BYTES`.
///
/// Accepts `reader: &mut R` and `buf: &mut Vec<u8>`.
/// Returns `Ok(BoundedLine)` on success or [`ReportError`] on underlying stream read failure.
fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
) -> Result<BoundedLine, ReportError> {
    buf.clear();
    loop {
        let available = reader.fill_buf().map_err(|err| {
            ReportError::history_invalid(format!("Failed reading history stream: {err}"))
        })?;
        if available.is_empty() {
            return if buf.is_empty() {
                Ok(BoundedLine::Eof)
            } else {
                Ok(BoundedLine::IncompleteTail)
            };
        }

        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            let take_len = nl_pos + 1;
            if buf.len().saturating_add(take_len) > MAX_LINE_BYTES {
                reader.consume(take_len);
                return Ok(BoundedLine::Oversize);
            }
            buf.extend_from_slice(&available[..take_len]);
            reader.consume(take_len);
            return Ok(BoundedLine::Complete);
        }

        let avail_len = available.len();
        if buf.len().saturating_add(avail_len) > MAX_LINE_BYTES {
            reader.consume(avail_len);
            return Ok(BoundedLine::Oversize);
        }
        buf.extend_from_slice(available);
        reader.consume(avail_len);
    }
}

/// Converts a finite numeric [`MetricValue`] to `f64`, ignoring booleans, text, and non-finite floats.
///
/// Accepts `value: &MetricValue`. Returns `Some(f64)` for finite numeric variants, else `None`.
fn numeric_metric_value(value: &MetricValue) -> Option<f64> {
    match value {
        MetricValue::Uint(v) => Some(*v as f64),
        MetricValue::Int(v) => Some(*v as f64),
        MetricValue::Float(v) if v.is_finite() => Some(*v),
        _ => None,
    }
}

/// Rolls up a `glassbox.sysinfo/v1` JSONL stream from `since` in one bounded-memory pass.
///
/// Matches the Slice 1C public contract signature (`rollup(input, since)`).
/// Infers `requested_seconds` from the maximum matched timestamp minus `since` (or `0.0` when empty).
/// For CLI invocations with an explicit reference "now" timestamp, use [`rollup_until`].
/// Accepts `input: impl BufRead` and `since: Timestamp` (UTC Unix milliseconds).
/// Returns `Ok(Summary)` on success or `Err(ReportError)` (`history_invalid`) on corrupt complete
/// lines, unsupported schema/version, oversize lines (`> 1 MiB`), or stream I/O failure.
#[allow(dead_code)]
pub fn rollup(input: impl BufRead, since: Timestamp) -> Result<Summary, ReportError> {
    rollup_until(input, since, None)
}

/// Rolls up a `glassbox.sysinfo/v1` JSONL stream from `since` with an optional reference `until` timestamp.
///
/// Streams line-by-line using a reusable `<= 1 MiB` buffer and at most `4096` distinct series.
/// Tolerates an incomplete final line (no trailing `\n`) by recording a `"truncated_tail"` warning,
/// while strictly rejecting malformed complete lines, invalid timestamps, or unsupported schema versions.
/// Accepts `input: impl BufRead`, `since: Timestamp` (UTC ms), and optional `until: Option<Timestamp>`.
/// Returns `Ok(Summary)` or `Err(ReportError)`.
pub fn rollup_until(
    mut input: impl BufRead,
    since: Timestamp,
    until: Option<Timestamp>,
) -> Result<Summary, ReportError> {
    let mut line_buf = Vec::with_capacity(4096);
    let mut line_no: u64 = 0;
    let mut records_read: u64 = 0;
    let mut records_matched: u64 = 0;
    let mut max_matched_ms: Option<u64> = None;

    let mut series_map: HashMap<SeriesKey, SeriesAccumulator> = HashMap::new();
    let mut series_truncated = false;
    let mut host_timelines: HashMap<String, HostTimeline> = HashMap::new();
    let mut energy_map: HashMap<EnergyKey, EnergyAccumulator> = HashMap::new();
    let mut gaps = ReportGaps::default();
    let mut warnings: Vec<FrameWarning> = Vec::new();
    let mut warned_series_cap = false;

    loop {
        match read_bounded_line(&mut input, &mut line_buf)? {
            BoundedLine::Eof => break,
            BoundedLine::IncompleteTail => {
                gaps.truncated_tail = true;
                warnings.push(FrameWarning {
                    code: "truncated_tail".to_string(),
                    message: "Ignored incomplete trailing line without LF terminator at EOF."
                        .to_string(),
                    host: None,
                });
                break;
            }
            BoundedLine::Oversize => {
                line_no = line_no.saturating_add(1);
                return Err(ReportError::history_invalid(format!(
                    "History line {line_no} exceeds maximum 1 MiB record size."
                )));
            }
            BoundedLine::Complete => {
                line_no = line_no.saturating_add(1);
            }
        }

        // Strip trailing LF (and optional CRLF).
        let mut trimmed = line_buf.as_slice();
        if let Some(rest) = trimmed.strip_suffix(b"\n") {
            trimmed = rest;
        }
        if let Some(rest) = trimmed.strip_suffix(b"\r") {
            trimmed = rest;
        }
        if trimmed.is_empty() {
            return Err(ReportError::history_invalid(format!(
                "History line {line_no} is blank; expected complete glassbox.sysinfo/v1 JSON object."
            )));
        }

        let frame: Frame = serde_json::from_slice(trimmed).map_err(|_| {
            ReportError::history_invalid(format!(
                "Malformed JSON record on complete history line {line_no}."
            ))
        })?;

        if frame.schema != SCHEMA_NAME || frame.schema_version != SCHEMA_VERSION {
            return Err(ReportError::history_invalid(format!(
                "Unsupported history schema '{}' version {} on line {line_no}; expected '{}' v{}.",
                sanitize_message(&frame.schema),
                frame.schema_version,
                SCHEMA_NAME,
                SCHEMA_VERSION
            )));
        }

        let frame_at_ms = parse_utc_rfc3339_ms(&frame.at).ok_or_else(|| {
            ReportError::history_invalid(format!(
                "Invalid UTC RFC3339 timestamp on history line {line_no}."
            ))
        })?;

        records_read = records_read.saturating_add(1);

        if frame.hosts.is_empty() {
            if frame_at_ms >= since {
                records_matched = records_matched.saturating_add(1);
                max_matched_ms = Some(max_matched_ms.map_or(frame_at_ms, |m| m.max(frame_at_ms)));
                if !frame.ok || frame.error.is_some() {
                    gaps.failed_collections = gaps.failed_collections.saturating_add(1);
                }
            }
            continue;
        }

        for host in &frame.hosts {
            let host_at_ms = parse_utc_rfc3339_ms(&host.at).ok_or_else(|| {
                ReportError::history_invalid(format!(
                    "Invalid host UTC RFC3339 timestamp on history line {line_no}."
                ))
            })?;

            if host_at_ms < since {
                continue;
            }

            records_matched = records_matched.saturating_add(1);
            max_matched_ms = Some(max_matched_ms.map_or(host_at_ms, |m| m.max(host_at_ms)));

            if !frame.ok
                || host.error.is_some()
                || matches!(host.status, HostStatus::Error | HostStatus::Offline)
            {
                gaps.failed_collections = gaps.failed_collections.saturating_add(1);
            }

            // Update host timeline continuity (cadence, reversals, boot changes, gaps > 2x cadence).
            let timeline = host_timelines.entry(host.id.clone()).or_default();
            if let Some(explicit) = frame.interval_ms.filter(|&ms| ms > 0) {
                timeline.cadence_ms = Some(explicit);
                timeline.provisional_cadence = false;
            }

            if let Some(prev_ms) = timeline.last_at_ms {
                if let (Some(prev_boot), Some(curr_boot)) =
                    (timeline.last_boot_id.as_deref(), host.boot_id.as_deref())
                    && prev_boot != curr_boot
                {
                    gaps.boot_changes = gaps.boot_changes.saturating_add(1);
                }

                if host_at_ms < prev_ms {
                    gaps.timestamp_reversals = gaps.timestamp_reversals.saturating_add(1);
                } else if host_at_ms > prev_ms {
                    let dt_ms = host_at_ms - prev_ms;
                    match timeline.cadence_ms {
                        Some(cadence) => {
                            if dt_ms > cadence.saturating_mul(2) {
                                gaps.gap_count = gaps.gap_count.saturating_add(1);
                            }
                        }
                        None => {
                            timeline.cadence_ms = Some(dt_ms);
                            timeline.provisional_cadence = true;
                            gaps.provisional_cadence = true;
                        }
                    }
                }
            }
            timeline.last_at_ms = Some(host_at_ms);
            if let Some(boot) = &host.boot_id {
                timeline.last_boot_id = Some(boot.clone());
            }

            // Aggregate bounded numeric series and power energy spans.
            for metric in &host.metrics {
                let Some(val) = metric.value.as_ref().and_then(numeric_metric_value) else {
                    continue;
                };

                let key = SeriesKey {
                    host: host.id.clone(),
                    address: metric.address.clone(),
                    field: metric.field.clone(),
                    unit: metric.unit.clone(),
                };

                if let Some(acc) = series_map.get_mut(&key) {
                    acc.push(val);
                } else if series_map.len() < MAX_SERIES {
                    series_map.insert(key, SeriesAccumulator::new(val));
                } else {
                    series_truncated = true;
                    if !warned_series_cap {
                        warned_series_cap = true;
                        warnings.push(FrameWarning {
                            code: "series_cap_reached".to_string(),
                            message: format!(
                                "Reached {MAX_SERIES}-series memory bound; additional distinct series were omitted."
                            ),
                            host: None,
                        });
                    }
                }

                if metric.unit == "watts" {
                    let scope = metric
                        .source
                        .scope
                        .clone()
                        .unwrap_or_else(|| "unspecified".to_string());
                    let ekey = EnergyKey {
                        host: host.id.clone(),
                        address: metric.address.clone(),
                        field: metric.field.clone(),
                        scope,
                    };
                    let should_insert =
                        energy_map.contains_key(&ekey) || energy_map.len() < MAX_SERIES;
                    if should_insert {
                        let eacc = energy_map.entry(ekey).or_default();
                        eacc.push(host_at_ms, val, host.boot_id.as_deref(), frame.interval_ms);
                        if eacc.provisional_cadence {
                            gaps.provisional_cadence = true;
                        }
                    }
                }
            }
        }
    }

    if gaps.provisional_cadence {
        warnings.push(FrameWarning {
            code: "provisional_cadence".to_string(),
            message: "Nominal interval_ms absent on some records; gap detection used provisional first positive spacing.".to_string(),
            host: None,
        });
    }

    let requested_seconds = match until {
        Some(end_ms) => (end_ms.saturating_sub(since) as f64) / 1_000.0,
        None => max_matched_ms
            .map(|end_ms| (end_ms.saturating_sub(since) as f64) / 1_000.0)
            .unwrap_or(0.0),
    };

    let mut series_entries: Vec<(SeriesKey, SeriesAccumulator)> = series_map.into_iter().collect();
    series_entries.sort_by(|(a, _), (b, _)| a.cmp(b));
    let series: Vec<ReportSeries> = series_entries
        .into_iter()
        .map(|(key, acc)| {
            let avg = normalize_zero(acc.sum.total() / (acc.count as f64));
            let (p95_lower, p95_upper, p95_overflow) =
                acc.hist.nearest_rank_p95(acc.count, acc.min, acc.max);
            ReportSeries {
                host: key.host,
                address: key.address,
                field: key.field,
                unit: key.unit,
                count: acc.count,
                min: normalize_zero(acc.min),
                avg,
                max: normalize_zero(acc.max),
                p95_lower,
                p95_upper,
                p95_estimated: true,
                p95_overflow,
            }
        })
        .collect();

    let mut energy_entries: Vec<(EnergyKey, EnergyAccumulator)> = energy_map.into_iter().collect();
    energy_entries.sort_by(|(a, _), (b, _)| a.cmp(b));
    let energy: Vec<ReportEnergy> = energy_entries
        .into_iter()
        .map(|(key, acc)| ReportEnergy {
            host: key.host,
            address: key.address,
            field: key.field,
            scope: key.scope,
            kwh: normalize_zero(acc.kwh_sum.total()),
            covered_seconds: normalize_zero(acc.covered_secs_sum.total()),
            requested_seconds: normalize_zero(requested_seconds),
            skipped_spans: acc.skipped_spans,
            sample_count: acc.sample_count,
            estimated: true,
            provisional_cadence: acc.provisional_cadence,
        })
        .collect();

    let payload = ReportPayload {
        since: format_utc_rfc3339(since),
        requested_seconds: normalize_zero(requested_seconds),
        records_read,
        records_matched,
        series_truncated,
        series,
        gaps,
        energy,
    };

    Ok(Summary { payload, warnings })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sysinfo::frame::{
        CollectorKind, FrameKind, HealthStatus, HostFrame, MetricEntry, MetricSource,
    };
    use crate::sysinfo::render::encode_json;
    use std::io::Cursor;

    /// Builds one compact JSONL line for a host with a power metric in watts.
    ///
    /// Accepts `unix_ms`, `watts`, `boot_id`, and `interval_ms`. Returns encoded JSON line + `\n`.
    fn power_line(unix_ms: u64, watts: f64, boot_id: &str, interval_ms: Option<u64>) -> Vec<u8> {
        let at = format_utc_rfc3339(unix_ms);
        let frame = Frame {
            schema: SCHEMA_NAME.to_string(),
            schema_version: SCHEMA_VERSION,
            kind: FrameKind::Snapshot,
            at: at.clone(),
            ok: true,
            health: HealthStatus::Ok,
            warnings: Vec::new(),
            error: None,
            hosts: vec![HostFrame {
                id: "local".to_string(),
                collector: CollectorKind::Local,
                status: HostStatus::Ok,
                at: at.clone(),
                boot_id: Some(boot_id.to_string()),
                elapsed_ms: 1,
                metrics: vec![MetricEntry {
                    address: "hw:local:L2:power:local:rapl0:val".to_string(),
                    field: "watts".to_string(),
                    value: Some(MetricValue::Float(watts)),
                    unit: "watts".to_string(),
                    unavailable: None,
                    source: MetricSource {
                        provider: "fixture".to_string(),
                        class: "observed".to_string(),
                        scope: Some("package".to_string()),
                        at,
                        elapsed_ms: Some(1),
                        sample_count: 1,
                        estimated: false,
                        partial: false,
                    },
                }],
                error: None,
            }],
            alerts: Vec::new(),
            run_id: Some("run-1".to_string()),
            sequence: Some(0),
            interval_ms,
            report: None,
        };
        encode_json(&frame, false).expect("encode json")
    }

    /// Verifies `LogHistogram` bucket formula `floor(4 * log2(|x|)) + 128`, signed ordering, zero bin, and overflow labeling.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn histogram_bins_p95_bounds_and_overflow_label() {
        let mut h = LogHistogram::default();
        // Insert 100 samples: -10.0, 0.0, 1.0..=98.0.
        h.insert(-10.0);
        h.insert(0.0);
        for v in 1..=98 {
            h.insert(v as f64);
        }
        let (lo, hi, ovf) = h.nearest_rank_p95(100, -10.0, 98.0);
        // True 95th smallest out of {-10, 0, 1..98} is 93.0.
        assert!(lo <= 93.0 && 93.0 <= hi, "expected 93 in [{lo}, {hi}]");
        assert!(!ovf);

        // Overflow (> 2^32, e.g. 64 GiB) sets overflow=true with finite bounds.
        let mut big = LogHistogram::default();
        let gib64 = 64.0 * 1024.0 * 1024.0 * 1024.0;
        for _ in 0..20 {
            big.insert(gib64);
        }
        let (blo, bhi, bovf) = big.nearest_rank_p95(20, gib64, gib64);
        assert!(bovf, "64 GiB must label overflow");
        assert!(blo.is_finite() && bhi.is_finite());
        assert!(blo <= gib64 && gib64 <= bhi);
    }

    /// Verifies `SI-V-08`: `100 W` over 1 covered hour yields `0.1 kWh`, excluding gaps, reversals, and boot changes.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn energy_100w_one_hour_equals_0_1_kwh_excluding_gaps_and_resets() {
        let t0: u64 = 1_798_118_400_000;
        let mut data = Vec::new();
        // First 30 minutes at 100 W (60s cadence => 31 samples, 30 spans = 1800s).
        for m in 0..=30 {
            data.extend_from_slice(&power_line(t0 + m * 60_000, 100.0, "boot-a", Some(60_000)));
        }
        // Insert a 1-hour gap (3600s > 2 * 60s), then 30 more minutes at 100 W (31 samples, 30 spans = 1800s).
        let t_resume = t0 + 90 * 60_000;
        for m in 0..=30 {
            data.extend_from_slice(&power_line(
                t_resume + m * 60_000,
                100.0,
                "boot-a",
                Some(60_000),
            ));
        }
        // Insert a boot change right after (must skip 1 span, not extrapolate).
        data.extend_from_slice(&power_line(
            t_resume + 31 * 60_000,
            100.0,
            "boot-b",
            Some(60_000),
        ));
        // Insert a timestamp reversal (must skip 1 span).
        data.extend_from_slice(&power_line(
            t_resume + 30 * 60_000,
            100.0,
            "boot-b",
            Some(60_000),
        ));

        let summary = rollup(Cursor::new(data), t0).expect("rollup succeeds");
        assert_eq!(summary.payload.gaps.gap_count, 1);
        assert_eq!(summary.payload.gaps.boot_changes, 1);
        assert_eq!(summary.payload.gaps.timestamp_reversals, 1);
        assert!(!summary.payload.gaps.provisional_cadence);

        assert_eq!(summary.payload.energy.len(), 1);
        let e = &summary.payload.energy[0];
        assert!(
            (e.covered_seconds - 3600.0).abs() < 1e-6,
            "covered={}",
            e.covered_seconds
        );
        assert!((e.kwh - 0.1).abs() < 1e-9, "kwh={}", e.kwh);
        assert_eq!(e.skipped_spans, 3);
        assert!(e.estimated);
    }

    /// Verifies truncated EOF tail warns while malformed complete lines and bad schema versions fail.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn truncated_tail_warns_and_corrupt_complete_line_rejects() {
        let t0: u64 = 1_798_118_400_000;
        let mut with_tail = power_line(t0, 50.0, "boot-a", None);
        with_tail.extend_from_slice(b"{\"schema\":\"glassbox.sysinfo/v1\",\"partial\":true");
        let summary = rollup(Cursor::new(with_tail), t0).expect("torn tail warns, not fails");
        assert!(summary.payload.gaps.truncated_tail);
        assert!(summary.warnings.iter().any(|w| w.code == "truncated_tail"));
        assert_eq!(summary.payload.records_matched, 1);

        let mut corrupt_complete = power_line(t0, 50.0, "boot-a", None);
        corrupt_complete.extend_from_slice(b"{not-valid-json\n");
        let err =
            rollup(Cursor::new(corrupt_complete), t0).expect_err("corrupt complete must fail");
        assert_eq!(err.code, ERR_HISTORY_INVALID);

        let bad_ver = br#"{"schema":"glassbox.sysinfo/v1","schema_version":2,"kind":"snapshot","at":"2026-12-24T12:00:00Z","ok":true,"health":"ok","warnings":[],"error":null,"hosts":[],"alerts":[]}"#;
        let mut bad_ver_line = bad_ver.to_vec();
        bad_ver_line.push(b'\n');
        let err_v =
            rollup(Cursor::new(bad_ver_line), t0).expect_err("bad schema version must fail");
        assert_eq!(err_v.code, ERR_HISTORY_INVALID);
    }

    /// Verifies provisional cadence disclosure when explicit `interval_ms` is absent, and 4096-series bound.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn provisional_cadence_and_series_cap_4096() {
        let t0: u64 = 1_798_118_400_000;
        let mut data = Vec::new();
        data.extend_from_slice(&power_line(t0, 100.0, "b1", None));
        data.extend_from_slice(&power_line(t0 + 10_000, 100.0, "b1", None)); // provisional cadence = 10s
        data.extend_from_slice(&power_line(t0 + 40_000, 100.0, "b1", None)); // 30s > 2*10s => gap!
        let summary = rollup(Cursor::new(data), t0).expect("rollup");
        assert!(summary.payload.gaps.provisional_cadence);
        assert_eq!(summary.payload.gaps.gap_count, 1);
        assert!(
            summary
                .warnings
                .iter()
                .any(|w| w.code == "provisional_cadence")
        );
        assert_eq!(summary.payload.energy[0].skipped_spans, 1);
        assert!(summary.payload.energy[0].provisional_cadence);

        // Build 4097 distinct series across 10 records to stay well under 1 MiB per line.
        let mut cap_data = Vec::new();
        let at = format_utc_rfc3339(t0);
        let src = MetricSource {
            provider: "fixture".to_string(),
            class: "observed".to_string(),
            scope: None,
            at: at.clone(),
            elapsed_ms: None,
            sample_count: 1,
            estimated: false,
            partial: false,
        };
        for chunk in 0..10usize {
            let start = chunk * 420;
            let end = (start + 420).min(4100);
            let metrics: Vec<MetricEntry> = (start..end)
                .map(|i| MetricEntry {
                    address: "hw:local:L2:temp:local:s0:val".to_string(),
                    field: format!("f{i}"),
                    value: Some(MetricValue::Float(40.0)),
                    unit: "celsius".to_string(),
                    unavailable: None,
                    source: src.clone(),
                })
                .collect();
            let frame = Frame {
                schema: SCHEMA_NAME.to_string(),
                schema_version: SCHEMA_VERSION,
                kind: FrameKind::Snapshot,
                at: at.clone(),
                ok: true,
                health: HealthStatus::Ok,
                warnings: Vec::new(),
                error: None,
                hosts: vec![HostFrame {
                    id: "local".to_string(),
                    collector: CollectorKind::Local,
                    status: HostStatus::Ok,
                    at: at.clone(),
                    boot_id: Some("b1".to_string()),
                    elapsed_ms: 1,
                    metrics,
                    error: None,
                }],
                alerts: Vec::new(),
                run_id: None,
                sequence: None,
                interval_ms: Some(1_000),
                report: None,
            };
            cap_data.extend_from_slice(&encode_json(&frame, false).expect("encode"));
        }
        let capped = rollup(Cursor::new(cap_data), t0).expect("capped rollup");
        assert!(capped.payload.series_truncated);
        assert_eq!(capped.payload.series.len(), MAX_SERIES);
        assert!(
            capped
                .warnings
                .iter()
                .any(|w| w.code == "series_cap_reached")
        );
    }
}
