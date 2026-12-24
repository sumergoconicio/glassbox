//! Module: glassbox-cli `sysinfo` `glassbox.sysinfo/v1` frame envelope and projection builder.
//! File: sysinfo/frame.rs.
//! Responsibility: Define the typed `glassbox.sysinfo/v1` wire schema, UTC RFC3339 formatting, diagnostic sanitization, finite value enforcement, and deterministic `Facts` to `Frame` projection.

use crate::hardware::{Facts, MetricClass, Provenance, Reading, Reason};
use crate::sysinfo::args::{UsageError, sanitize_diagnostic};
use crate::sysinfo::plan::{AGG_ENTITY, DEFAULT_FLEET, DEFAULT_HOST, Plan, encode_segment};
use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};

/// Canonical wire schema identifier for `glassbox sysinfo` frames.
pub const SCHEMA_NAME: &str = "glassbox.sysinfo/v1";

/// Canonical wire schema major version for `glassbox sysinfo` frames.
pub const SCHEMA_VERSION: u32 = 1;

/// Exit 64 error code for invalid CLI flags, modes, or duration syntax.
#[allow(dead_code)]
pub const ERR_INVALID_USAGE: &str = "invalid_usage";
/// Exit 64 error code for invalid HwRAM `--select` grammar, namespace, or L3 reference.
#[allow(dead_code)]
pub const ERR_INVALID_SELECTOR: &str = "invalid_selector";
/// Exit 64 error code for invalid environment variable token names.
#[allow(dead_code)]
pub const ERR_INVALID_TOKEN_NAME: &str = "invalid_token_name";
/// Exit 64 error code for unsafe server bind addresses or unverified transports.
#[allow(dead_code)]
pub const ERR_UNSAFE_BIND: &str = "unsafe_bind";
/// Exit 1 error code for malformed or unsafe configuration files.
#[allow(dead_code)]
pub const ERR_INVALID_CONFIG: &str = "invalid_config";
/// Exit 1 error code for missing required credentials.
#[allow(dead_code)]
pub const ERR_MISSING_CREDENTIAL: &str = "missing_credential";
/// Exit 1 error code for unrecoverable hardware or remote collection failure.
#[allow(dead_code)]
pub const ERR_COLLECTION_FAILED: &str = "collection_failed";
/// Exit 1 error code for blocked destination or network policy violations.
#[allow(dead_code)]
pub const ERR_POLICY_DENIED: &str = "policy_denied";
/// Exit 1 error code for private output directory or file publication failure.
#[allow(dead_code)]
pub const ERR_PUBLICATION_FAILED: &str = "publication_failed";
/// Exit 1 error code for corrupt or unsupported history logs.
#[allow(dead_code)]
pub const ERR_HISTORY_INVALID: &str = "history_invalid";
/// Exit 1 error code for checkpoint lock contention or state corruption.
#[allow(dead_code)]
pub const ERR_STATE_CONFLICT: &str = "state_conflict";
/// Exit 1 error code for alert sink delivery failure.
#[allow(dead_code)]
pub const ERR_DELIVERY_FAILED: &str = "delivery_failed";

/// Discriminator identifying the payload class of a `glassbox.sysinfo/v1` envelope.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameKind {
    /// Local or served point-in-time hardware snapshot.
    Snapshot,
    /// Multi-host fleet collection round.
    Fleet,
    /// Fleet model placement comparison.
    Fit,
    /// Offline history rollup report.
    Report,
    /// Fleet alias discovery/initialization result.
    Init,
    /// Alert state transition event.
    Alert,
    /// Structured usage, selector, or operational error.
    Error,
}

/// Overall health summary for a `glassbox.sysinfo/v1` envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HealthStatus {
    /// Healthy observation (including ordinary absent optional hardware).
    Ok,
    /// Degraded observation, active alerts, or meaningful partial collection.
    Degraded,
    /// Health could not be established (for example, error envelopes).
    Unknown,
}

impl HealthStatus {
    /// Returns the stable `snake_case` wire string for this health status.
    ///
    /// Accepts `self`.
    /// Returns `"ok"`, `"degraded"`, or `"unknown"`.
    /// Performs no I/O and cannot fail.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Degraded => "degraded",
            Self::Unknown => "unknown",
        }
    }
}

/// Collector backend that produced a [`HostFrame`].
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollectorKind {
    /// In-process native hardware collector on the local host.
    Local,
    /// Remote `glassbox sysinfo --format json` over SSH.
    Glassbox,
    /// Remote read-only POSIX fallback script over SSH.
    Posix,
    /// Remote lazy `GET /v1/sysinfo` HTTP or Unix endpoint.
    Http,
}

/// Per-host collection status inside a `glassbox.sysinfo/v1` envelope.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostStatus {
    /// Host collection completed cleanly.
    Ok,
    /// Host collection succeeded with degraded readings or warnings.
    Degraded,
    /// Remote host was unreachable or timed out.
    Offline,
    /// Host was skipped (for example, in-flight during a watch tick).
    Skipped,
    /// Host collection failed with an error.
    Error,
}

/// Non-fatal structured warning carried in a [`Frame`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameWarning {
    /// Stable warning code (for example `"empty_selection"` or `"family_truncated"`).
    pub code: String,
    /// Sanitized warning text capped at 256 bytes.
    pub message: String,
    /// Optional host identifier associated with this warning.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
}

/// Sanitized structured error object carried in a [`Frame`] or [`HostFrame`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameError {
    /// Stable machine-readable error code.
    pub code: String,
    /// Sanitized diagnostic message capped at 256 bytes.
    pub message: String,
    /// Optional sanitized remediation hint capped at 256 bytes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
    /// Optional `[start, end]` byte-offset span within offending input.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub span: Option<[usize; 2]>,
    /// Optional suggested replacement literal.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub did_you_mean: Option<String>,
}

/// Typed finite scalar value stored in a [`MetricEntry`] or [`AlertEntry`].
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MetricValue {
    /// Boolean state reading.
    Bool(bool),
    /// Unsigned integer count or byte quantity.
    Uint(u64),
    /// Signed integer quantity.
    Int(i64),
    /// Guaranteed-finite floating-point measurement.
    Float(f64),
    /// Sanitized text value.
    Text(String),
}

/// Structured alert entry carried in [`Frame::alerts`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlertEntry {
    /// Unique deterministic delivery/transition identifier.
    pub id: String,
    /// Identifier of the rule that produced this alert.
    pub rule_id: String,
    /// Human-readable rule name.
    pub name: String,
    /// Host identifier associated with the alert.
    pub host: String,
    /// Canonical HwRAM address evaluated by the rule.
    pub address: String,
    /// Current alert state (for example `"firing"` or `"resolved"`).
    pub state: String,
    /// UTC RFC3339 timestamp of the transition or observation.
    pub at: String,
    /// Observed finite metric value, when available.
    pub observed: Option<MetricValue>,
    /// Rule threshold value, when applicable.
    pub threshold: Option<MetricValue>,
    /// Canonical unit string.
    pub unit: String,
    /// True when the underlying metric became unknown while the alert remained active.
    pub stale: bool,
}

/// Provenance metadata serialized alongside every [`MetricEntry`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetricSource {
    /// Provider identifier (for example `"procfs:/proc/meminfo"` or `"nvml"`).
    pub provider: String,
    /// Epistemic classification (`"observed"`, `"derived"`, or `"modeled"`).
    pub class: String,
    /// Optional measurement scope qualifier.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    /// UTC RFC3339 timestamp when this reading was acquired.
    pub at: String,
    /// Optional provider elapsed duration in milliseconds (`null` when unobserved).
    pub elapsed_ms: Option<u64>,
    /// Number of samples represented by this reading.
    pub sample_count: u32,
    /// True when the value relies on an estimation heuristic or link ceiling.
    pub estimated: bool,
    /// True when the reading reflects incomplete coverage.
    pub partial: bool,
}

/// Single projected telemetry field with mutually exclusive `value` and `unavailable`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricEntry {
    /// Canonical 7-segment HwRAM address (`hw:<fleet>:<layer>:<noun>:<host>:<entity>:<sub_plane>`).
    pub address: String,
    /// Stable field name within the addressed group.
    pub field: String,
    /// Present finite typed value (`None` iff `unavailable` is `Some`).
    pub value: Option<MetricValue>,
    /// Explicit unit string (`bytes`, `percent`, `celsius`, `watts`, `text`, etc.).
    pub unit: String,
    /// Stable unavailability reason (`None` iff `value` is `Some`).
    pub unavailable: Option<String>,
    /// Acquisition provenance metadata.
    pub source: MetricSource,
}

/// Single-host payload inside a `glassbox.sysinfo/v1` envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HostFrame {
    /// Stable host identifier (`"local"` for local snapshots).
    pub id: String,
    /// Collector backend that gathered this host's observations.
    pub collector: CollectorKind,
    /// Host collection status.
    pub status: HostStatus,
    /// UTC RFC3339 timestamp of the host snapshot.
    pub at: String,
    /// OS boot identifier when observed, otherwise `null`.
    pub boot_id: Option<String>,
    /// Monotonic elapsed collection duration in milliseconds.
    pub elapsed_ms: u64,
    /// Projected metrics sorted deterministically by `(address, field)`.
    pub metrics: Vec<MetricEntry>,
    /// Host-level operational error when collection failed.
    pub error: Option<FrameError>,
}

/// Single summarized numeric series emitted inside [`ReportPayload::series`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReportSeries {
    /// Host identifier that emitted the metric.
    pub host: String,
    /// Canonical HwRAM address (field group identity).
    pub address: String,
    /// Stable metric field name.
    pub field: String,
    /// Canonical metric unit string.
    pub unit: String,
    /// Number of finite numeric samples observed within the report window.
    pub count: u64,
    /// Minimum observed value.
    pub min: f64,
    /// Compensated arithmetic mean (Neumaier sum divided by `count`).
    pub avg: f64,
    /// Maximum observed value.
    pub max: f64,
    /// Lower bound of the approximate nearest-rank 95th-percentile magnitude bin.
    pub p95_lower: f64,
    /// Upper bound of the approximate nearest-rank 95th-percentile magnitude bin.
    pub p95_upper: f64,
    /// Always `true`, marking `p95_lower..=p95_upper` as a bounded histogram estimate.
    pub p95_estimated: bool,
    /// True when the nearest-rank p95 bin absorbed values outside the unclamped `[-2^32, 2^32]` or underflow range.
    pub p95_overflow: bool,
}

/// Collection failure and timeline continuity summary emitted inside [`ReportPayload::gaps`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReportGaps {
    /// Number of recorded host rows indicating failed or offline collection.
    pub failed_collections: u64,
    /// Number of timestamp decreases observed on consecutive host records.
    pub timestamp_reversals: u64,
    /// Number of host `boot_id` transitions observed between consecutive records.
    pub boot_changes: u64,
    /// Number of inter-sample spans exceeding twice the nominal or provisional cadence.
    pub gap_count: u64,
    /// True when an incomplete trailing line without LF was ignored with a warning.
    pub truncated_tail: bool,
    /// True when nominal cadence was inferred provisionally from the first positive spacing.
    pub provisional_cadence: bool,
}

/// Estimated energy consumption integrated across adjacent same-scope power readings (`watts`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReportEnergy {
    /// Host identifier owning the power meter.
    pub host: String,
    /// Canonical HwRAM address of the power meter.
    pub address: String,
    /// Power metric field name (`"watts"` or `"power_w"`).
    pub field: String,
    /// Measurement scope qualifier (for example `"package"` or `"board"`).
    pub scope: String,
    /// Integrated energy in kilowatt-hours (`trapezoid W * s / 3_600_000.0`).
    pub kwh: f64,
    /// Total elapsed seconds integrated across valid contiguous spans.
    pub covered_seconds: f64,
    /// Requested lookback duration in seconds.
    pub requested_seconds: f64,
    /// Number of adjacent spans excluded due to gaps (`> 2x cadence`), reversals, or boot changes.
    pub skipped_spans: u64,
    /// Number of finite power readings seen for this meter within the report window.
    pub sample_count: u64,
    /// Always `true`, disclosing trapezoidal estimation from discrete samples.
    pub estimated: bool,
    /// True when gap detection for this meter relied on a provisional first positive spacing.
    pub provisional_cadence: bool,
}

/// Offline history rollup payload carried on [`Frame::report`] when `kind == FrameKind::Report`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReportPayload {
    /// UTC RFC3339 lower cutoff applied to the report window.
    pub since: String,
    /// Requested lookback duration in seconds.
    pub requested_seconds: f64,
    /// Total complete JSONL records validated from the input stream.
    pub records_read: u64,
    /// Complete JSONL records whose timestamp was at or after `since`.
    pub records_matched: u64,
    /// True when distinct series exceeded the 4096-series memory bound.
    pub series_truncated: bool,
    /// Deterministically sorted numeric series summaries (at most 4096 entries).
    pub series: Vec<ReportSeries>,
    /// Continuity, failure, and gap counters across matched records.
    pub gaps: ReportGaps,
    /// Deterministically sorted per-meter trapezoidal energy estimates.
    pub energy: Vec<ReportEnergy>,
}

/// Payload emitted by `glassbox sysinfo fleet init` inside [`InitFrameEnvelope`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InitPayload {
    /// Ordered deduplicated literal SSH host aliases discovered from `~/.ssh/config`.
    pub candidates: Vec<String>,
    /// True when `fleet.json` was written privately (`0600`), false on preview/`--dry-run`.
    pub saved: bool,
    /// Selected aliases persisted when `saved == true`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub selected: Vec<String>,
    /// Destination `fleet.json` path when saved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

/// Top-level `glassbox.sysinfo/v1` envelope for `kind: "init"`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InitFrameEnvelope {
    /// Base `glassbox.sysinfo/v1` envelope fields.
    #[serde(flatten)]
    pub frame: Frame,
    /// Fleet alias discovery and save summary.
    pub init: InitPayload,
}

/// Per-pool memory comparison entry inside [`FitHostEntry`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitPoolEntry {
    /// Stable memory pool identifier (`"unified"`, `"host_ram"`, or `"gpu:0"`).
    pub pool_id: String,
    /// Fixed physical/effective total capacity in bytes (unchanged between static and live).
    pub total_bytes: u64,
    /// Static profile usable bytes before live free-memory clamping.
    pub static_usable_bytes: u64,
    /// Fresh observed free/available bytes (`null` when unobserved or stale).
    pub observed_free_bytes: Option<u64>,
    /// Live clamped usable bytes (`min(static_usable_bytes, observed_free_bytes)`, or `null`).
    pub live_usable_bytes: Option<u64>,
    /// Optional provider provenance for the live observation.
    pub source: Option<String>,
    /// Optional reason why live headroom could not be established for this pool.
    pub unavailable: Option<String>,
}

/// Per-pool placement peak and signed headroom summary inside [`FitProjection`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitPoolProjection {
    /// Stable memory pool identifier.
    pub pool_id: String,
    /// Usable capacity bytes evaluated by the allocator.
    pub usable_bytes: u64,
    /// Stricter of startup peak and serving peak (`max(startup_peak, serving_peak)`).
    pub binding_peak_bytes: u64,
    /// Signed remaining headroom (`usable_bytes - binding_peak_bytes`; negative means overflow).
    pub headroom_bytes: i64,
}

/// Single static or live placement projection inside [`FitRowEntry`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitProjection {
    /// Placement verdict (`fits`, `tight_fit`, `ram_offload_slow`, `does_not_fit`, or `exhausted`).
    pub verdict: String,
    /// Separate disk capacity check (`None` when free disk is unknown).
    pub disk_fits: Option<bool>,
    /// Number of layers offloaded to GPU/accelerator memory.
    pub gpu_layers_offloaded: u32,
    /// Per-pool usable, binding peak, and signed headroom breakdown.
    pub pools: Vec<FitPoolProjection>,
}

/// Paired static capacity and live headroom evaluation for one quantization row (`row_id`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitRowEntry {
    /// Stable row identifier paired strictly by `row_id` (never array index).
    pub row_id: String,
    /// Canonical quantization identifier.
    pub quant_id: String,
    /// Static capacity projection computed from the host's static export profile.
    pub static_capacity: FitProjection,
    /// Live headroom projection (`null` when live memory was missing, stale, or inconsistent).
    pub live_headroom: Option<FitProjection>,
    /// Explicit reason when `live_headroom` is `null` (or exhausted explanation).
    pub live_reason: Option<String>,
}

/// Per-host placement evaluation entry inside [`FitPayload`], preserving fleet input order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitHostEntry {
    /// Fleet host identifier.
    pub id: String,
    /// UTC RFC3339 timestamp of the host's underlying observation.
    pub at: String,
    /// Resolved KV cache quantization format used for both static and live runs on this host.
    pub kv_quant: Option<String>,
    /// Per-pool static vs live byte inputs.
    pub pools: Vec<FitPoolEntry>,
    /// Paired static + live row projections (empty when host collection or profile failed).
    pub rows: Vec<FitRowEntry>,
    /// Sanitized host error when the host could not be evaluated.
    pub error: Option<FrameError>,
}

/// Independent static and live host rankings for one comparable `row_id`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitRankingEntry {
    /// Row identifier ranked independently across hosts.
    pub row_id: String,
    /// Host IDs ordered by static capacity verdict, descending min headroom, ascending host ID.
    pub static_capacity: Vec<String>,
    /// Host IDs ordered by live headroom verdict, descending min headroom, ascending host ID (unknowns omitted).
    pub live_headroom: Vec<String>,
}

/// Fleet placement payload carried inside [`FitFrameEnvelope`] for `kind: "fit"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitPayload {
    /// Sanitized target model label (never leaking credentials).
    pub target: String,
    /// Target per-request context length in tokens.
    pub ctx: u64,
    /// Target concurrent chat count.
    pub chats: u32,
    /// Canonical engine allocator identifier (`llamacpp`, `llamacpp-partitioned`, `vllm`, `mlx`).
    pub engine: String,
    /// Explicit CLI `--kv-quant` override when provided, or `null` when allocator defaults apply.
    pub kv_quant: Option<String>,
    /// Per-host paired evaluations in fleet input order.
    pub hosts: Vec<FitHostEntry>,
    /// Independent per-row static and live rankings.
    pub rankings: Vec<FitRankingEntry>,
}

/// Top-level `glassbox.sysinfo/v1` envelope for `kind: "fit"`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitFrameEnvelope {
    /// Base `glassbox.sysinfo/v1` envelope fields.
    #[serde(flatten)]
    pub frame: Frame,
    /// Paired fleet placement comparison and per-row rankings.
    pub fit: FitPayload,
}

/// Rebases a canonical `hw:<old_fleet>:<layer>:<noun>:<old_host>:<entity>:<sub_plane>` address
/// onto `(new_fleet, new_host)`, rejecting `L3`, invalid segment counts, or non-`hw:` prefixes.
///
/// Accepts `raw_addr: &str`, `new_fleet: &str`, and `new_host: &str`.
/// Returns `Some((rebased_address, layer, noun, entity, sub_plane))` on valid input or `None`.
/// Performs no I/O and cannot panic.
pub fn rebase_hw_address<'a>(
    raw_addr: &'a str,
    new_fleet: &str,
    new_host: &str,
) -> Option<(String, &'a str, &'a str, &'a str, &'a str)> {
    let mut parts = raw_addr.split(':');
    let ns = parts.next()?;
    let _old_fleet = parts.next()?;
    let layer = parts.next()?;
    let noun = parts.next()?;
    let _old_host = parts.next()?;
    let entity = parts.next()?;
    let sub_plane = parts.next()?;
    if parts.next().is_some() || ns != "hw" || layer == "L3" {
        return None;
    }
    if layer.is_empty() || noun.is_empty() || entity.is_empty() || sub_plane.is_empty() {
        return None;
    }
    let fleet_seg = encode_segment(new_fleet);
    let host_seg = encode_segment(new_host);
    let rebased = format!("hw:{fleet_seg}:{layer}:{noun}:{host_seg}:{entity}:{sub_plane}");
    Some((rebased, layer, noun, entity, sub_plane))
}

/// Top-level `glassbox.sysinfo/v1` telemetry and error envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    /// Literal schema identifier (`"glassbox.sysinfo/v1"`).
    pub schema: String,
    /// Schema major version (`1`).
    pub schema_version: u32,
    /// Envelope payload kind.
    pub kind: FrameKind,
    /// UTC RFC3339 timestamp of frame creation.
    pub at: String,
    /// Operation success boolean (`false` on errors, `true` on snapshots including degraded).
    pub ok: bool,
    /// Aggregate health status.
    pub health: HealthStatus,
    /// Ordered non-fatal warnings.
    pub warnings: Vec<FrameWarning>,
    /// Top-level error object (`None` on successful frames).
    pub error: Option<FrameError>,
    /// Ordered per-host observation frames.
    pub hosts: Vec<HostFrame>,
    /// Ordered active or transitioning alert entries.
    pub alerts: Vec<AlertEntry>,
    /// Optional recording run identifier present on persisted JSONL history lines.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Optional monotonic sequence number within a recording run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence: Option<u64>,
    /// Optional nominal collection interval in milliseconds when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval_ms: Option<u64>,
    /// Offline history rollup payload present only when `kind == FrameKind::Report`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub report: Option<ReportPayload>,
}

/// Formats Unix epoch milliseconds as a deterministic UTC RFC3339 timestamp (`YYYY-MM-DDTHH:MM:SSZ`).
///
/// Uses Howard Hinnant's civil-from-days algorithm with zero external dependencies.
/// Accepts `unix_ms: u64`.
/// Returns an RFC3339 UTC timestamp string.
/// Performs no I/O and cannot fail.
pub fn format_utc_rfc3339(unix_ms: u64) -> String {
    let total_secs = unix_ms / 1_000;
    let days = (total_secs / 86_400) as i64;
    let secs_of_day = total_secs % 86_400;
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if month <= 2 { 1 } else { 0 };

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Returns the current wall-clock UTC time as Unix epoch milliseconds.
///
/// Accepts no arguments.
/// Returns `u64` milliseconds since `1970-01-01T00:00:00Z` (falling back to `0` before epoch).
/// Performs a single system clock read and cannot fail.
pub fn now_utc_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|dur| u64::try_from(dur.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// Returns the current wall-clock UTC time formatted as RFC3339 (`YYYY-MM-DDTHH:MM:SSZ`).
///
/// Accepts no arguments.
/// Returns a UTC RFC3339 timestamp string (falling back to Unix epoch if system time precedes 1970).
/// Performs a single system clock read and cannot fail.
pub fn now_utc_rfc3339() -> String {
    format_utc_rfc3339(now_utc_unix_ms())
}

/// Parses an RFC3339 timestamp (`YYYY-MM-DDTHH:MM:SS[.frac](Z|±HH:MM)`) into UTC Unix milliseconds.
///
/// Uses Howard Hinnant's `days_from_civil` calendar conversion and validates leap years, month
/// lengths, clock component bounds, and non-negative Unix epoch range without external crates.
/// Accepts `raw: &str`.
/// Returns `Some(u64)` milliseconds since Unix epoch on valid input, or `None` on malformed input.
/// Performs no I/O and cannot panic.
pub fn parse_utc_rfc3339_ms(raw: &str) -> Option<u64> {
    let bytes = raw.as_bytes();
    if bytes.len() < 20 {
        return None;
    }
    if bytes[4] != b'-'
        || bytes[7] != b'-'
        || !matches!(bytes[10], b'T' | b't')
        || bytes[13] != b':'
        || bytes[16] != b':'
    {
        return None;
    }

    let parse_u32 = |slice: &[u8]| -> Option<u32> {
        if slice.is_empty() || !slice.iter().all(u8::is_ascii_digit) {
            return None;
        }
        std::str::from_utf8(slice).ok()?.parse::<u32>().ok()
    };

    let year = parse_u32(&bytes[0..4])? as i64;
    let month = parse_u32(&bytes[5..7])?;
    let day = parse_u32(&bytes[8..10])?;
    let hour = parse_u32(&bytes[11..13])?;
    let minute = parse_u32(&bytes[14..16])?;
    let second = parse_u32(&bytes[17..19])?;

    if !(1..=12).contains(&month) || hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    let is_leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap {
                29
            } else {
                28
            }
        }
        _ => return None,
    };
    if day < 1 || day > max_day {
        return None;
    }

    let mut pos = 19usize;
    let mut millis: i64 = 0;
    if pos < bytes.len() && bytes[pos] == b'.' {
        pos += 1;
        let frac_start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        let frac_len = pos - frac_start;
        if frac_len == 0 || frac_len > 9 {
            return None;
        }
        let mut scale = 100i64;
        for &b in &bytes[frac_start..pos.min(frac_start + 3)] {
            millis += i64::from(b - b'0') * scale;
            scale /= 10;
        }
    }

    let tz = &bytes[pos..];
    let offset_secs: i64 = match tz {
        [b'Z'] | [b'z'] => 0,
        [sign @ (b'+' | b'-'), h1, h2, b':', m1, m2] => {
            let oh = parse_u32(&[*h1, *h2])?;
            let om = parse_u32(&[*m1, *m2])?;
            if oh > 23 || om > 59 {
                return None;
            }
            let total = i64::from(oh) * 3_600 + i64::from(om) * 60;
            if *sign == b'+' { total } else { -total }
        }
        _ => return None,
    };

    // Howard Hinnant's days_from_civil: days since 1970-01-01.
    let y = year - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = u64::from(month);
    let d = u64::from(day);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + (doe as i64) - 719_468;

    let secs_local = days
        .checked_mul(86_400)?
        .checked_add(i64::from(hour) * 3_600 + i64::from(minute) * 60 + i64::from(second))?;
    let secs_utc = secs_local.checked_sub(offset_secs)?;
    if secs_utc < 0 {
        return None;
    }
    let ms = secs_utc.checked_mul(1_000)?.checked_add(millis)?;
    u64::try_from(ms).ok()
}

/// Sanitizes diagnostic or vendor strings by removing control characters and newlines,
/// collapsing runs of spaces, and capping strictly to `<= 256` UTF-8 bytes on a char boundary.
///
/// Accepts `raw: &str`.
/// Returns a sanitized `String` guaranteed to be `<= 256` bytes.
/// Performs no I/O and cannot fail.
pub fn sanitize_message(raw: &str) -> String {
    sanitize_diagnostic(raw)
}

impl Frame {
    /// Builds a structured `glassbox.sysinfo/v1` error envelope with sanitized diagnostics.
    ///
    /// Accepts `code`, `message`, optional `hint`, optional byte-offset `span`, and optional `did_you_mean`.
    /// Returns a [`Frame`] with `kind = FrameKind::Error`, `ok = false`, and `health = HealthStatus::Unknown`.
    /// Performs only a wall-clock read for `at` and cannot fail.
    pub fn error(
        code: &str,
        message: &str,
        hint: Option<&str>,
        span: Option<(usize, usize)>,
        did_you_mean: Option<&str>,
    ) -> Self {
        Self {
            schema: SCHEMA_NAME.to_string(),
            schema_version: SCHEMA_VERSION,
            kind: FrameKind::Error,
            at: now_utc_rfc3339(),
            ok: false,
            health: HealthStatus::Unknown,
            warnings: Vec::new(),
            error: Some(FrameError {
                code: sanitize_message(code),
                message: sanitize_message(message),
                hint: hint.map(sanitize_message).filter(|s| !s.is_empty()),
                span: span.map(|(start, end)| [start, end.max(start)]),
                did_you_mean: did_you_mean.map(sanitize_message).filter(|s| !s.is_empty()),
            }),
            hosts: Vec::new(),
            alerts: Vec::new(),
            run_id: None,
            sequence: None,
            interval_ms: None,
            report: None,
        }
    }

    /// Builds a `glassbox.sysinfo/v1` offline report [`Frame`] carrying a [`ReportPayload`].
    ///
    /// Accepts `payload: ReportPayload` and non-fatal `warnings: Vec<FrameWarning>`.
    /// Returns a [`Frame`] with `kind = FrameKind::Report`, `ok = true`, and `health = HealthStatus::Ok`.
    /// Performs only a wall-clock read for `at` and cannot fail.
    pub fn from_report(payload: ReportPayload, warnings: Vec<FrameWarning>) -> Self {
        Self {
            schema: SCHEMA_NAME.to_string(),
            schema_version: SCHEMA_VERSION,
            kind: FrameKind::Report,
            at: now_utc_rfc3339(),
            ok: true,
            health: HealthStatus::Ok,
            warnings,
            error: None,
            hosts: Vec::new(),
            alerts: Vec::new(),
            run_id: None,
            sequence: None,
            interval_ms: None,
            report: Some(payload),
        }
    }

    /// Builds a deterministic `glassbox.sysinfo/v1` `kind: "alert"` [`Frame`] for one transition event.
    ///
    /// Uses `transition.at` directly (never wall-clock `now`) so replaying the same transition
    /// produces byte-identical JSON for crash-safe `--alert-dir` idempotency.
    /// Accepts `transition: &crate::sysinfo::rules::Transition`.
    /// Returns a [`Frame`] with `kind = FrameKind::Alert` and `alerts = vec![transition.to_alert_entry()]`.
    pub fn from_transition(transition: &crate::sysinfo::rules::Transition) -> Self {
        Self {
            schema: SCHEMA_NAME.to_string(),
            schema_version: SCHEMA_VERSION,
            kind: FrameKind::Alert,
            at: transition.at.clone(),
            ok: true,
            health: transition.health_status(),
            warnings: Vec::new(),
            error: None,
            hosts: Vec::new(),
            alerts: vec![transition.to_alert_entry()],
            run_id: None,
            sequence: None,
            interval_ms: None,
            report: None,
        }
    }

    /// Attaches active firing alerts to this [`Frame`] and updates aggregate health and L4 status metrics.
    ///
    /// When `active_alerts` is non-empty, sets `self.health = HealthStatus::Degraded`, upgrades
    /// affected `HostStatus::Ok` hosts to `HostStatus::Degraded`, and updates projected
    /// `L4:health:status` (`"degraded"`) and `L4:alert:status` (`active_count`) entries in place.
    /// Accepts `&mut self` and `active_alerts: Vec<AlertEntry>`. Returns `()`. Performs no I/O.
    pub fn apply_active_alerts(&mut self, active_alerts: Vec<AlertEntry>) {
        let has_alerts = !active_alerts.is_empty();
        self.alerts = active_alerts;
        if has_alerts && self.health == HealthStatus::Ok {
            self.health = HealthStatus::Degraded;
        }
        for host in &mut self.hosts {
            let host_alert_count = self.alerts.iter().filter(|a| a.host == host.id).count() as u64;
            if host_alert_count > 0 && host.status == HostStatus::Ok {
                host.status = HostStatus::Degraded;
            }
            for metric in &mut host.metrics {
                if metric.address.contains(":L4:health:") && metric.field == "status" {
                    metric.value = Some(MetricValue::Text(self.health.as_str().to_string()));
                    metric.unavailable = None;
                } else if metric.address.contains(":L4:alert:") && metric.field == "active_count" {
                    metric.value = Some(MetricValue::Uint(host_alert_count));
                    metric.unavailable = None;
                }
            }
        }
    }

    /// Converts a [`UsageError`] into a structured `glassbox.sysinfo/v1` error [`Frame`].
    ///
    /// Accepts `err: &UsageError`.
    /// Returns a [`Frame`] with `kind = FrameKind::Error` and `ok = false`.
    /// Cannot fail.
    #[allow(dead_code)]
    pub fn from_usage_error(err: &UsageError) -> Self {
        Self::error(
            err.code,
            &err.message,
            err.hint.as_deref(),
            err.span,
            err.did_you_mean.as_deref(),
        )
    }

    /// Maps this [`Frame`] to its stable CLI exit status (`0`, `1`, `2`, or `64`).
    ///
    /// Accepts `&self`.
    /// Returns `64` for usage/selector/token-name/unsafe-bind errors, `1` for operational errors,
    /// `2` for successful degraded frames or active alerts, and `0` for healthy frames.
    /// Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub fn exit_code(&self) -> u8 {
        if !self.ok {
            let is_usage = self.error.as_ref().is_some_and(|err| {
                matches!(
                    err.code.as_str(),
                    ERR_INVALID_USAGE
                        | ERR_INVALID_SELECTOR
                        | ERR_INVALID_TOKEN_NAME
                        | ERR_UNSAFE_BIND
                )
            });
            return if is_usage { 64 } else { 1 };
        }

        let degraded = self.health == HealthStatus::Degraded
            || !self.alerts.is_empty()
            || self.hosts.iter().any(|host| {
                matches!(
                    host.status,
                    HostStatus::Degraded | HostStatus::Offline | HostStatus::Error
                )
            });
        if degraded { 2 } else { 0 }
    }

    /// Builds a `glassbox.sysinfo/v1` fleet frame from ordered [`HostFrame`] entries.
    ///
    /// Sets `ok = false` (`collection_failed`) only when zero hosts yielded usable observations
    /// (`Ok` or `Degraded`) and at least one host was polled; sets `health = Degraded` when any
    /// host is degraded, offline, or errored alongside usable hosts; sets `health = Ok` otherwise.
    /// Accepts `hosts`, `warnings`, and optional `top_error`. Returns [`Frame`].
    pub fn from_fleet_hosts(
        hosts: Vec<HostFrame>,
        warnings: Vec<FrameWarning>,
        top_error: Option<FrameError>,
    ) -> Self {
        let usable_count = hosts
            .iter()
            .filter(|h| matches!(h.status, HostStatus::Ok | HostStatus::Degraded))
            .count();
        let any_skipped = hosts.iter().any(|h| h.status == HostStatus::Skipped);
        let any_problem = hosts.iter().any(|h| {
            matches!(
                h.status,
                HostStatus::Degraded | HostStatus::Offline | HostStatus::Error
            )
        });

        let (ok, health, error) = if let Some(err) = top_error {
            (false, HealthStatus::Unknown, Some(err))
        } else if !hosts.is_empty() && usable_count == 0 && !any_skipped {
            (
                false,
                HealthStatus::Unknown,
                Some(FrameError {
                    code: ERR_COLLECTION_FAILED.to_string(),
                    message: "All fleet hosts failed or were unreachable during collection."
                        .to_string(),
                    hint: None,
                    span: None,
                    did_you_mean: None,
                }),
            )
        } else if any_problem || !warnings.is_empty() {
            (true, HealthStatus::Degraded, None)
        } else {
            (true, HealthStatus::Ok, None)
        };

        Self {
            schema: SCHEMA_NAME.to_string(),
            schema_version: SCHEMA_VERSION,
            kind: FrameKind::Fleet,
            at: now_utc_rfc3339(),
            ok,
            health,
            warnings,
            error,
            hosts,
            alerts: Vec::new(),
            run_id: None,
            sequence: None,
            interval_ms: None,
            report: None,
        }
    }

    /// Builds a `glassbox.sysinfo/v1` [`InitFrameEnvelope`] for `glassbox sysinfo fleet init`.
    ///
    /// Accepts `payload: InitPayload` and `warnings: Vec<FrameWarning>`. Returns [`InitFrameEnvelope`].
    pub fn from_init(payload: InitPayload, warnings: Vec<FrameWarning>) -> InitFrameEnvelope {
        InitFrameEnvelope {
            frame: Self {
                schema: SCHEMA_NAME.to_string(),
                schema_version: SCHEMA_VERSION,
                kind: FrameKind::Init,
                at: now_utc_rfc3339(),
                ok: true,
                health: HealthStatus::Ok,
                warnings,
                error: None,
                hosts: Vec::new(),
                alerts: Vec::new(),
                run_id: None,
                sequence: None,
                interval_ms: None,
                report: None,
            },
            init: payload,
        }
    }

    /// Projects [`Facts`] for an arbitrary `(fleet, host_id, collector)` tuple through [`Plan`].
    ///
    /// Used by local snapshots (`local`/`local`/`Local`) and remote POSIX fallback collection.
    /// Accepts `fleet`, `host_id`, `collector`, `facts`, and `plan`.
    /// Returns `(HostFrame, Vec<FrameWarning>)`. Performs no I/O and cannot fail.
    pub fn host_from_facts(
        fleet: &str,
        host_id: &str,
        collector: CollectorKind,
        facts: &Facts,
        plan: &Plan,
    ) -> (HostFrame, Vec<FrameWarning>) {
        let frame_at = format_utc_rfc3339(facts.collected_at_unix_ms);
        let provider_tag = match collector {
            CollectorKind::Local => "sysinfo:local",
            CollectorKind::Glassbox => "sysinfo:ssh:glassbox",
            CollectorKind::Posix => "sysinfo:ssh:posix",
            CollectorKind::Http => "sysinfo:http",
        };
        let default_prov = Provenance::observed(provider_tag, facts.collected_at_unix_ms);

        let mut warnings = Vec::new();
        for (code, msg) in &facts.warnings {
            warnings.push(FrameWarning {
                code: sanitize_message(code),
                message: sanitize_message(msg),
                host: Some(host_id.to_string()),
            });
        }
        for family in &facts.truncated_families {
            warnings.push(FrameWarning {
                code: "family_truncated".to_string(),
                message: sanitize_message(&format!(
                    "Device discovery for family '{family}' reached the 256-entry cap."
                )),
                host: Some(host_id.to_string()),
            });
        }

        let fleet_seg = encode_segment(fleet);
        let host_seg = encode_segment(host_id);
        let mut builder = MetricBuilder {
            plan,
            fleet: &fleet_seg,
            host_id: &host_seg,
            metrics: Vec::new(),
            degraded_reading_seen: false,
        };

        let host_selected = plan.matches_host(&fleet_seg, &host_seg);
        if host_selected {
            builder.push_all_facts(facts, &default_prov, &frame_at, provider_tag, plan);
        }

        let degraded = !warnings.is_empty() || builder.degraded_reading_seen;
        let health = if degraded {
            HealthStatus::Degraded
        } else {
            HealthStatus::Ok
        };
        let host_status = if degraded {
            HostStatus::Degraded
        } else {
            HostStatus::Ok
        };

        if host_selected {
            let derived_prov = Provenance::derived(provider_tag, facts.collected_at_unix_ms);
            builder.push_value_text(
                "L4",
                "health",
                AGG_ENTITY,
                "status",
                "status",
                "text",
                health.as_str(),
                &derived_prov,
            );
            builder.push_value_u64(
                "L4",
                "alert",
                AGG_ENTITY,
                "status",
                "active_count",
                "count",
                0,
                &derived_prov,
            );
            if let Some(slope) = &facts.oom_slope {
                let mut slope_meta_prov =
                    Provenance::derived(&slope.provider, facts.collected_at_unix_ms);
                slope_meta_prov.sample_count = slope.sample_count;
                builder.push_reading_f64(
                    "L4",
                    "mem",
                    AGG_ENTITY,
                    "oom_slope",
                    "oom_slope",
                    "gib_per_min",
                    &slope.slope_gib_per_min,
                );
                builder.push_value_u64(
                    "L4",
                    "mem",
                    AGG_ENTITY,
                    "oom_slope",
                    "sample_count",
                    "count",
                    u64::from(slope.sample_count),
                    &slope_meta_prov,
                );
                builder.push_value_f64(
                    "L4",
                    "mem",
                    AGG_ENTITY,
                    "oom_slope",
                    "span_secs",
                    "seconds",
                    slope.span_secs,
                    &slope_meta_prov,
                );
            } else {
                builder.push_unavailable(
                    "L4",
                    "mem",
                    AGG_ENTITY,
                    "oom_slope",
                    "oom_slope",
                    "gib_per_min",
                    Reason::InsufficientSamples,
                    &derived_prov,
                );
            }
        }

        let mut metrics = builder.metrics;
        metrics.sort_by(|a, b| {
            a.address
                .cmp(&b.address)
                .then_with(|| a.field.cmp(&b.field))
        });

        let boot_id = facts
            .host
            .boot_id
            .value()
            .map(|id| sanitize_message(id))
            .filter(|id| !id.is_empty());

        let host_frame = HostFrame {
            id: host_id.to_string(),
            collector,
            status: host_status,
            at: frame_at,
            boot_id,
            elapsed_ms: facts
                .sampled_elapsed_ms
                .unwrap_or(facts.monotonic_elapsed_ms),
            metrics,
            error: None,
        };
        (host_frame, warnings)
    }

    /// Projects local hardware [`Facts`] through a compiled [`Plan`] into a deterministic [`Frame`].
    ///
    /// Hides dependency-only readings not selected by `plan`, sanitizes non-finite floats into
    /// `unavailable: "invalid_data"`, preserves genuine zeros (`0`, `0.0`, `false`), appends
    /// `excluded_by_select` entries for explicitly requested disabled leaves, sorts all metrics by
    /// `(address, field)`, and emits an `empty_selection` warning when a filtered plan matches no metrics.
    /// Accepts `facts: &Facts` and `plan: &Plan`.
    /// Returns a complete [`Frame`].
    /// Performs no I/O and cannot fail.
    pub fn from_local_facts(facts: &Facts, plan: &Plan) -> Self {
        let host_id = DEFAULT_HOST.to_string();
        let frame_at = format_utc_rfc3339(facts.collected_at_unix_ms);
        let default_prov = Provenance::observed("sysinfo:local", facts.collected_at_unix_ms);

        let mut warnings = Vec::new();
        for (code, msg) in &facts.warnings {
            warnings.push(FrameWarning {
                code: sanitize_message(code),
                message: sanitize_message(msg),
                host: Some(host_id.clone()),
            });
        }
        for family in &facts.truncated_families {
            warnings.push(FrameWarning {
                code: "family_truncated".to_string(),
                message: sanitize_message(&format!(
                    "Device discovery for family '{family}' reached the 256-entry cap."
                )),
                host: Some(host_id.clone()),
            });
        }

        let mut builder = MetricBuilder {
            plan,
            fleet: DEFAULT_FLEET,
            host_id: DEFAULT_HOST,
            metrics: Vec::new(),
            degraded_reading_seen: false,
        };

        if plan.matches_local_host() {
            // Host identity & uptime.
            builder.push_reading_str(
                "L1",
                "host",
                AGG_ENTITY,
                "meta",
                "hostname",
                "text",
                &facts.host.hostname,
            );
            builder.push_value_text(
                "L1",
                "host",
                AGG_ENTITY,
                "meta",
                "os",
                "text",
                &facts.host.os,
                &default_prov,
            );
            builder.push_reading_str(
                "L1",
                "host",
                AGG_ENTITY,
                "meta",
                "os_pretty",
                "text",
                &facts.host.os_pretty,
            );
            builder.push_reading_str(
                "L1",
                "host",
                AGG_ENTITY,
                "meta",
                "kernel_release",
                "text",
                &facts.host.kernel_release,
            );
            builder.push_value_text(
                "L1",
                "host",
                AGG_ENTITY,
                "meta",
                "arch",
                "text",
                &facts.host.arch,
                &default_prov,
            );
            builder.push_reading_str(
                "L1",
                "host",
                AGG_ENTITY,
                "meta",
                "boot_id",
                "text",
                &facts.host.boot_id,
            );
            builder.push_reading_str(
                "L1",
                "host",
                AGG_ENTITY,
                "meta",
                "dmi_product_name",
                "text",
                &facts.host.dmi_product_name,
            );
            builder.push_reading_u8(
                "L1",
                "host",
                AGG_ENTITY,
                "meta",
                "wsl_version",
                "count",
                &facts.host.wsl_version,
            );
            builder.push_reading_str(
                "L1",
                "host",
                AGG_ENTITY,
                "meta",
                "apple_chip_brand",
                "text",
                &facts.host.apple_chip_brand,
            );
            builder.push_reading_f64(
                "L2",
                "host",
                AGG_ENTITY,
                "val",
                "uptime_secs",
                "seconds",
                &facts.host.uptime_secs,
            );

            // CPU metadata, values, and raw tick counters.
            builder.push_reading_str(
                "L1",
                "cpu",
                AGG_ENTITY,
                "meta",
                "model",
                "text",
                &facts.cpu.model,
            );
            builder.push_value_text(
                "L1",
                "cpu",
                AGG_ENTITY,
                "meta",
                "arch",
                "text",
                &facts.cpu.arch,
                &default_prov,
            );
            builder.push_reading_u32(
                "L1",
                "cpu",
                AGG_ENTITY,
                "meta",
                "physical_cores",
                "count",
                &facts.cpu.physical_cores,
            );
            builder.push_reading_u32(
                "L1",
                "cpu",
                AGG_ENTITY,
                "meta",
                "logical_threads",
                "count",
                &facts.cpu.logical_threads,
            );
            builder.push_reading_f64(
                "L2",
                "cpu",
                AGG_ENTITY,
                "val",
                "frequency_mhz",
                "mhz",
                &facts.cpu.frequency_mhz,
            );
            builder.push_reading_f64(
                "L2",
                "cpu",
                AGG_ENTITY,
                "val",
                "busy_pct",
                "percent",
                &facts.cpu.busy_pct,
            );
            builder.push_reading_f64(
                "L2",
                "cpu",
                AGG_ENTITY,
                "val",
                "load_avg_1m",
                "ratio",
                &facts.cpu.load_avg_1m,
            );
            builder.push_reading_u64(
                "L0",
                "cpu",
                AGG_ENTITY,
                "counter",
                "total_ticks",
                "count",
                &facts.cpu.total_ticks,
            );
            builder.push_reading_u64(
                "L0",
                "cpu",
                AGG_ENTITY,
                "counter",
                "busy_ticks",
                "count",
                &facts.cpu.busy_ticks,
            );

            for (core_idx, freq) in &facts.cpu.per_core_freq_mhz {
                let entity = format!("core_{core_idx}");
                builder.push_reading_f64("L2", "cpu", &entity, "val", "frequency_mhz", "mhz", freq);
            }
            for (core_idx, busy) in &facts.cpu.per_core_busy_pct {
                let entity = format!("core_{core_idx}");
                builder.push_reading_f64("L2", "cpu", &entity, "val", "busy_pct", "percent", busy);
            }

            // Host memory & pools.
            builder.push_reading_u64(
                "L1",
                "mem",
                AGG_ENTITY,
                "meta",
                "installed_bytes",
                "bytes",
                &facts.memory.installed_bytes,
            );
            builder.push_reading_u64(
                "L1",
                "mem",
                AGG_ENTITY,
                "meta",
                "os_visible_total_bytes",
                "bytes",
                &facts.memory.os_visible_total_bytes,
            );
            builder.push_reading_u64(
                "L1",
                "mem",
                AGG_ENTITY,
                "meta",
                "cgroup_limit_bytes",
                "bytes",
                &facts.memory.cgroup_limit_bytes,
            );
            builder.push_reading_u64(
                "L1",
                "mem",
                AGG_ENTITY,
                "meta",
                "effective_total_bytes",
                "bytes",
                &facts.memory.effective_total_bytes,
            );
            builder.push_reading_u64(
                "L1",
                "mem",
                AGG_ENTITY,
                "meta",
                "swap_total_bytes",
                "bytes",
                &facts.memory.swap_total_bytes,
            );
            builder.push_reading_u32(
                "L1",
                "mem",
                AGG_ENTITY,
                "meta",
                "dimm_transfer_mts",
                "mts",
                &facts.memory.dimm_transfer_mts,
            );
            builder.push_reading_u64(
                "L1",
                "mem",
                AGG_ENTITY,
                "meta",
                "amd_apu_carveout_bytes",
                "bytes",
                &facts.memory.amd_apu_carveout_bytes,
            );
            builder.push_reading_u64(
                "L1",
                "mem",
                AGG_ENTITY,
                "meta",
                "amd_apu_recovered_ram_bytes",
                "bytes",
                &facts.memory.amd_apu_recovered_ram_bytes,
            );

            builder.push_reading_u64(
                "L2",
                "mem",
                AGG_ENTITY,
                "val",
                "cgroup_usage_bytes",
                "bytes",
                &facts.memory.cgroup_usage_bytes,
            );
            builder.push_reading_u64(
                "L2",
                "mem",
                AGG_ENTITY,
                "val",
                "available_bytes",
                "bytes",
                &facts.memory.available_bytes,
            );
            builder.push_reading_u64(
                "L2",
                "mem",
                AGG_ENTITY,
                "val",
                "used_bytes",
                "bytes",
                &facts.memory.used_bytes,
            );
            builder.push_reading_u64(
                "L2",
                "mem",
                AGG_ENTITY,
                "val",
                "swap_free_bytes",
                "bytes",
                &facts.memory.swap_free_bytes,
            );
            builder.push_reading_u64(
                "L2",
                "mem",
                AGG_ENTITY,
                "val",
                "swap_used_bytes",
                "bytes",
                &facts.memory.swap_used_bytes,
            );
            builder.push_reading_u64(
                "L2",
                "mem",
                AGG_ENTITY,
                "val",
                "zfs_arc_bytes",
                "bytes",
                &facts.memory.zfs_arc_bytes,
            );
            builder.push_reading_f64(
                "L2",
                "mem",
                AGG_ENTITY,
                "val",
                "psi_some_avg10",
                "percent",
                &facts.memory.psi_some_avg10,
            );
            builder.push_reading_f64(
                "L2",
                "mem",
                AGG_ENTITY,
                "val",
                "psi_full_avg10",
                "percent",
                &facts.memory.psi_full_avg10,
            );
            builder.push_reading_f64(
                "L2",
                "mem",
                AGG_ENTITY,
                "val",
                "cpu_psi_some_avg10",
                "percent",
                &facts.memory.cpu_psi_some_avg10,
            );
            builder.push_reading_f64(
                "L2",
                "mem",
                AGG_ENTITY,
                "val",
                "io_psi_some_avg10",
                "percent",
                &facts.memory.io_psi_some_avg10,
            );
            builder.push_reading_str(
                "L2",
                "mem",
                AGG_ENTITY,
                "val",
                "pressure_level",
                "text",
                &facts.memory.pressure_level,
            );

            for pool in &facts.pools {
                let entity = pool.pool_id.0.as_str();
                builder.push_value_text(
                    "L1",
                    "mem",
                    entity,
                    "meta",
                    "pool_kind",
                    "text",
                    pool.kind.as_str(),
                    &default_prov,
                );
                builder.push_reading_u64(
                    "L1",
                    "mem",
                    entity,
                    "meta",
                    "installed_bytes",
                    "bytes",
                    &pool.installed_bytes,
                );
                builder.push_reading_u64(
                    "L1",
                    "mem",
                    entity,
                    "meta",
                    "os_visible_total_bytes",
                    "bytes",
                    &pool.os_visible_total_bytes,
                );
                builder.push_reading_u64(
                    "L1",
                    "mem",
                    entity,
                    "meta",
                    "effective_limit_bytes",
                    "bytes",
                    &pool.effective_limit_bytes,
                );
                builder.push_reading_u64(
                    "L1",
                    "mem",
                    entity,
                    "meta",
                    "metal_recommended_max_bytes",
                    "bytes",
                    &pool.metal_recommended_max_bytes,
                );
                builder.push_reading_u64(
                    "L1",
                    "mem",
                    entity,
                    "meta",
                    "gtt_total_bytes",
                    "bytes",
                    &pool.gtt_total_bytes,
                );
                builder.push_reading_u64(
                    "L1",
                    "mem",
                    entity,
                    "meta",
                    "carveout_bytes",
                    "bytes",
                    &pool.carveout_bytes,
                );
                builder.push_reading_u64(
                    "L1",
                    "mem",
                    entity,
                    "meta",
                    "modeled_working_set_bytes",
                    "bytes",
                    &pool.modeled_working_set_bytes,
                );
                builder.push_reading_u64(
                    "L2",
                    "mem",
                    entity,
                    "val",
                    "available_bytes",
                    "bytes",
                    &pool.available_bytes,
                );
                builder.push_reading_u64(
                    "L2",
                    "mem",
                    entity,
                    "val",
                    "used_bytes",
                    "bytes",
                    &pool.used_bytes,
                );
            }

            // GPUs.
            for gpu in &facts.gpus {
                let entity = gpu.entity_id.as_str();
                builder.push_value_text(
                    "L1",
                    "gpu",
                    entity,
                    "meta",
                    "vendor",
                    "text",
                    &gpu.vendor_name,
                    &default_prov,
                );
                builder.push_reading_str("L1", "gpu", entity, "meta", "name", "text", &gpu.name);
                builder.push_value_text(
                    "L1",
                    "gpu",
                    entity,
                    "meta",
                    "class",
                    "text",
                    gpu.class.as_str(),
                    &default_prov,
                );
                builder.push_value_text(
                    "L1",
                    "gpu",
                    entity,
                    "meta",
                    "pool_id",
                    "text",
                    &gpu.pool_id.0,
                    &default_prov,
                );
                builder.push_reading_str(
                    "L1",
                    "gpu",
                    entity,
                    "meta",
                    "driver",
                    "text",
                    &gpu.driver,
                );
                builder.push_reading_str(
                    "L1",
                    "gpu",
                    entity,
                    "meta",
                    "compute_capability",
                    "text",
                    &gpu.compute_capability,
                );
                builder.push_reading_u64(
                    "L1",
                    "gpu",
                    entity,
                    "meta",
                    "vram_total_bytes",
                    "bytes",
                    &gpu.vram_total_bytes,
                );
                builder.push_reading_u64(
                    "L1",
                    "gpu",
                    entity,
                    "meta",
                    "gtt_total_bytes",
                    "bytes",
                    &gpu.gtt_total_bytes,
                );
                builder.push_reading_u64(
                    "L1",
                    "gpu",
                    entity,
                    "meta",
                    "metal_recommended_max_bytes",
                    "bytes",
                    &gpu.metal_recommended_max_bytes,
                );
                builder.push_value_bool(
                    "L1",
                    "gpu",
                    entity,
                    "meta",
                    "is_mobile",
                    "bool",
                    gpu.is_mobile,
                    &default_prov,
                );
                if let Some(slot) = &gpu.pci_slot {
                    builder.push_value_text(
                        "L1",
                        "gpu",
                        entity,
                        "meta",
                        "pci_slot",
                        "text",
                        slot,
                        &default_prov,
                    );
                }

                match &gpu.pcie_link {
                    Reading::Available(link, prov) => {
                        if let Some(pcie_gen) = link.current_gen {
                            builder.push_value_u64(
                                "L1",
                                "gpu",
                                entity,
                                "meta",
                                "pcie_current_gen",
                                "count",
                                u64::from(pcie_gen),
                                prov,
                            );
                        }
                        if let Some(pcie_gen) = link.max_gen {
                            builder.push_value_u64(
                                "L1",
                                "gpu",
                                entity,
                                "meta",
                                "pcie_max_gen",
                                "count",
                                u64::from(pcie_gen),
                                prov,
                            );
                        }
                        if let Some(width) = link.current_width {
                            builder.push_value_u64(
                                "L1",
                                "gpu",
                                entity,
                                "meta",
                                "pcie_current_width",
                                "count",
                                u64::from(width),
                                prov,
                            );
                        }
                        if let Some(width) = link.max_width {
                            builder.push_value_u64(
                                "L1",
                                "gpu",
                                entity,
                                "meta",
                                "pcie_max_width",
                                "count",
                                u64::from(width),
                                prov,
                            );
                        }
                        builder.push_value_bool(
                            "L1",
                            "gpu",
                            entity,
                            "meta",
                            "pcie_narrowed",
                            "bool",
                            link.narrowed,
                            prov,
                        );
                        if let Some(bw) = link.bandwidth_gb_s {
                            let mut bw_prov = prov.clone();
                            bw_prov.estimated = bw_prov.estimated || link.estimated;
                            builder.push_value_f64(
                                "L1",
                                "gpu",
                                entity,
                                "meta",
                                "pcie_bandwidth_gb_s",
                                "gb_s",
                                bw,
                                &bw_prov,
                            );
                        }
                    }
                    Reading::Unavailable(reason, prov) => {
                        builder.push_unavailable(
                            "L1",
                            "gpu",
                            entity,
                            "meta",
                            "pcie_bandwidth_gb_s",
                            "gb_s",
                            *reason,
                            prov,
                        );
                    }
                }

                builder.push_reading_str(
                    "L2",
                    "gpu",
                    entity,
                    "val",
                    "runtime_status",
                    "text",
                    &gpu.runtime_status,
                );
                builder.push_value_bool(
                    "L2",
                    "gpu",
                    entity,
                    "val",
                    "sleeping",
                    "bool",
                    gpu.sleeping,
                    &default_prov,
                );
                builder.push_reading_u64(
                    "L2",
                    "gpu",
                    entity,
                    "val",
                    "vram_used_bytes",
                    "bytes",
                    &gpu.vram_used_bytes,
                );
                builder.push_reading_u64(
                    "L2",
                    "gpu",
                    entity,
                    "val",
                    "vram_free_bytes",
                    "bytes",
                    &gpu.vram_free_bytes,
                );
                builder.push_reading_f64(
                    "L2",
                    "gpu",
                    entity,
                    "val",
                    "utilization_pct",
                    "percent",
                    &gpu.utilization_pct,
                );
                builder.push_reading_f64(
                    "L2",
                    "gpu",
                    entity,
                    "val",
                    "clock_mhz",
                    "mhz",
                    &gpu.clock_mhz,
                );
                builder.push_reading_f64(
                    "L2",
                    "gpu",
                    entity,
                    "val",
                    "mem_clock_mhz",
                    "mhz",
                    &gpu.mem_clock_mhz,
                );
                builder.push_reading_f64(
                    "L2",
                    "gpu",
                    entity,
                    "val",
                    "temp_c",
                    "celsius",
                    &gpu.temp_c,
                );
                builder.push_reading_f64(
                    "L2",
                    "gpu",
                    entity,
                    "val",
                    "fan_rpm",
                    "rpm",
                    &gpu.fan_rpm,
                );
                builder.push_reading_f64(
                    "L2",
                    "gpu",
                    entity,
                    "val",
                    "power_w",
                    "watts",
                    &gpu.power_w,
                );
            }

            // Local disks.
            for disk in &facts.disks {
                let entity = disk.entity_id.as_str();
                builder.push_value_text(
                    "L1",
                    "disk",
                    entity,
                    "meta",
                    "mount_point",
                    "text",
                    &disk.mount_point,
                    &default_prov,
                );
                builder.push_value_text(
                    "L1",
                    "disk",
                    entity,
                    "meta",
                    "device",
                    "text",
                    &disk.device,
                    &default_prov,
                );
                builder.push_value_text(
                    "L1",
                    "disk",
                    entity,
                    "meta",
                    "fs_type",
                    "text",
                    &disk.fs_type,
                    &default_prov,
                );
                builder.push_reading_u64(
                    "L1",
                    "disk",
                    entity,
                    "meta",
                    "total_bytes",
                    "bytes",
                    &disk.total_bytes,
                );
                builder.push_reading_u64(
                    "L2",
                    "disk",
                    entity,
                    "val",
                    "available_bytes",
                    "bytes",
                    &disk.available_bytes,
                );
                builder.push_reading_u64(
                    "L2",
                    "disk",
                    entity,
                    "val",
                    "used_bytes",
                    "bytes",
                    &disk.used_bytes,
                );
                builder.push_reading_f64(
                    "L2",
                    "disk",
                    entity,
                    "val",
                    "read_bytes_per_sec",
                    "bytes_per_sec",
                    &disk.read_bytes_per_sec,
                );
                builder.push_reading_f64(
                    "L2",
                    "disk",
                    entity,
                    "val",
                    "write_bytes_per_sec",
                    "bytes_per_sec",
                    &disk.write_bytes_per_sec,
                );
                builder.push_reading_u64(
                    "L0",
                    "disk",
                    entity,
                    "counter",
                    "read_bytes_total",
                    "bytes",
                    &disk.read_bytes_total,
                );
                builder.push_reading_u64(
                    "L0",
                    "disk",
                    entity,
                    "counter",
                    "write_bytes_total",
                    "bytes",
                    &disk.write_bytes_total,
                );
            }

            // Network gateways, interfaces, and RDMA ports.
            builder.push_reading_str(
                "L2",
                "net",
                AGG_ENTITY,
                "val",
                "default_gateway_v4",
                "text",
                &facts.default_gateway_v4,
            );
            builder.push_reading_str(
                "L2",
                "net",
                AGG_ENTITY,
                "val",
                "default_gateway_v6",
                "text",
                &facts.default_gateway_v6,
            );

            for iface in &facts.interfaces {
                let entity = iface.entity_id.as_str();
                builder.push_value_text(
                    "L1",
                    "net",
                    entity,
                    "meta",
                    "name",
                    "text",
                    &iface.name,
                    &default_prov,
                );
                builder.push_value_text(
                    "L1",
                    "net",
                    entity,
                    "meta",
                    "kind",
                    "text",
                    iface.kind.as_str(),
                    &default_prov,
                );
                builder.push_reading_f64(
                    "L1",
                    "net",
                    entity,
                    "meta",
                    "link_speed_mbps",
                    "mbps",
                    &iface.link_speed_mbps,
                );
                builder.push_reading_str(
                    "L1",
                    "net",
                    entity,
                    "meta",
                    "duplex",
                    "text",
                    &iface.duplex,
                );
                builder.push_reading_str(
                    "L2",
                    "net",
                    entity,
                    "val",
                    "operstate",
                    "text",
                    &iface.operstate,
                );
                builder.push_reading_bool(
                    "L2",
                    "net",
                    entity,
                    "val",
                    "carrier",
                    "bool",
                    &iface.carrier,
                );
                if !iface.ipv4.is_empty() {
                    let joined = iface.ipv4.join(",");
                    builder.push_value_text(
                        "L2",
                        "net",
                        entity,
                        "val",
                        "ipv4",
                        "text",
                        &joined,
                        &default_prov,
                    );
                }
                if !iface.ipv6.is_empty() {
                    let joined = iface.ipv6.join(",");
                    builder.push_value_text(
                        "L2",
                        "net",
                        entity,
                        "val",
                        "ipv6",
                        "text",
                        &joined,
                        &default_prov,
                    );
                }
                builder.push_reading_str(
                    "L2",
                    "net",
                    entity,
                    "val",
                    "gateway_v4",
                    "text",
                    &iface.gateway_v4,
                );
                builder.push_reading_str(
                    "L2",
                    "net",
                    entity,
                    "val",
                    "gateway_v6",
                    "text",
                    &iface.gateway_v6,
                );
                builder.push_reading_str(
                    "L2",
                    "net",
                    entity,
                    "val",
                    "wifi_security",
                    "text",
                    &iface.wifi_security,
                );
                builder.push_reading_str(
                    "L2",
                    "net",
                    entity,
                    "val",
                    "network_trust",
                    "text",
                    &iface.network_trust,
                );
                builder.push_reading_f64(
                    "L2",
                    "net",
                    entity,
                    "val",
                    "rx_bytes_per_sec",
                    "bytes_per_sec",
                    &iface.rx_bytes_per_sec,
                );
                builder.push_reading_f64(
                    "L2",
                    "net",
                    entity,
                    "val",
                    "tx_bytes_per_sec",
                    "bytes_per_sec",
                    &iface.tx_bytes_per_sec,
                );
                builder.push_reading_u64(
                    "L0",
                    "net",
                    entity,
                    "counter",
                    "rx_bytes_total",
                    "bytes",
                    &iface.rx_bytes_total,
                );
                builder.push_reading_u64(
                    "L0",
                    "net",
                    entity,
                    "counter",
                    "tx_bytes_total",
                    "bytes",
                    &iface.tx_bytes_total,
                );
            }

            for port in &facts.rdma_ports {
                let entity = port.entity_id.as_str();
                builder.push_value_text(
                    "L1",
                    "net",
                    entity,
                    "meta",
                    "device",
                    "text",
                    &port.device,
                    &default_prov,
                );
                builder.push_value_u64(
                    "L1",
                    "net",
                    entity,
                    "meta",
                    "port",
                    "count",
                    u64::from(port.port),
                    &default_prov,
                );
                builder.push_value_text(
                    "L1",
                    "net",
                    entity,
                    "meta",
                    "link_layer",
                    "text",
                    &port.link_layer,
                    &default_prov,
                );
                builder.push_value_text(
                    "L2",
                    "net",
                    entity,
                    "val",
                    "state",
                    "text",
                    &port.state,
                    &default_prov,
                );
                builder.push_value_bool(
                    "L2",
                    "net",
                    entity,
                    "val",
                    "active",
                    "bool",
                    port.active,
                    &default_prov,
                );
                builder.push_reading_f64(
                    "L2",
                    "net",
                    entity,
                    "val",
                    "rate_gbps",
                    "gbps",
                    &port.rate_gbps,
                );
            }

            // Temperatures.
            for temp in &facts.temps {
                let entity = temp.entity_id.as_str();
                builder.push_value_text(
                    "L1",
                    "temp",
                    entity,
                    "meta",
                    "label",
                    "text",
                    &temp.label,
                    &default_prov,
                );
                builder.push_value_text(
                    "L1",
                    "temp",
                    entity,
                    "meta",
                    "chip",
                    "text",
                    &temp.chip,
                    &default_prov,
                );
                builder.push_reading_f64(
                    "L2",
                    "temp",
                    entity,
                    "val",
                    "temp_c",
                    "celsius",
                    &temp.temp_c,
                );
            }

            // Fans.
            for fan in &facts.fans {
                let entity = fan.entity_id.as_str();
                builder.push_value_text(
                    "L1",
                    "fan",
                    entity,
                    "meta",
                    "label",
                    "text",
                    &fan.label,
                    &default_prov,
                );
                builder.push_value_text(
                    "L1",
                    "fan",
                    entity,
                    "meta",
                    "chip",
                    "text",
                    &fan.chip,
                    &default_prov,
                );
                builder.push_reading_f64("L2", "fan", entity, "val", "rpm", "rpm", &fan.rpm);
            }

            // Power meters (scoped, never summing nested meters).
            for meter in &facts.power_meters {
                let entity = meter.entity_id.as_str();
                builder.push_value_text(
                    "L1",
                    "power",
                    entity,
                    "meta",
                    "label",
                    "text",
                    &meter.label,
                    &default_prov,
                );
                builder.push_value_text(
                    "L1",
                    "power",
                    entity,
                    "meta",
                    "scope",
                    "text",
                    &meter.scope,
                    &default_prov,
                );
                builder.push_value_bool(
                    "L1",
                    "power",
                    entity,
                    "meta",
                    "nested",
                    "bool",
                    meter.nested,
                    &default_prov,
                );
                if let Some(max_uj) = meter.max_energy_range_uj {
                    builder.push_value_u64(
                        "L1",
                        "power",
                        entity,
                        "meta",
                        "max_energy_range_uj",
                        "microjoules",
                        max_uj,
                        &default_prov,
                    );
                }
                builder.push_reading_f64(
                    "L2",
                    "power",
                    entity,
                    "val",
                    "watts",
                    "watts",
                    &meter.watts,
                );
                builder.push_reading_u64(
                    "L0",
                    "power",
                    entity,
                    "counter",
                    "energy_uj",
                    "microjoules",
                    &meter.energy_uj,
                );
            }

            // Batteries.
            for bat in &facts.batteries {
                let entity = bat.entity_id.as_str();
                builder.push_value_text(
                    "L1",
                    "battery",
                    entity,
                    "meta",
                    "name",
                    "text",
                    &bat.name,
                    &default_prov,
                );
                builder.push_reading_f64(
                    "L2",
                    "battery",
                    entity,
                    "val",
                    "capacity_pct",
                    "percent",
                    &bat.capacity_pct,
                );
                builder.push_reading_str(
                    "L2",
                    "battery",
                    entity,
                    "val",
                    "status",
                    "text",
                    &bat.status,
                );
                builder.push_reading_f64(
                    "L2",
                    "battery",
                    entity,
                    "val",
                    "power_w",
                    "watts",
                    &bat.power_w,
                );
                builder.push_reading_f64(
                    "L2",
                    "battery",
                    entity,
                    "val",
                    "health_pct",
                    "percent",
                    &bat.health_pct,
                );
                builder.push_reading_u64(
                    "L2",
                    "battery",
                    entity,
                    "val",
                    "cycle_count",
                    "count",
                    &bat.cycle_count,
                );
            }

            // Opt-in top processes (`--top 1..=100`, short name only, never cmdline/env).
            let proc_cap = facts.top_limit.unwrap_or(facts.processes.len());
            for proc_entry in facts.processes.iter().take(proc_cap) {
                let entity = proc_entry.entity_id.as_str();
                builder.push_value_u64(
                    "L2",
                    "proc",
                    entity,
                    "val",
                    "pid",
                    "count",
                    u64::from(proc_entry.pid),
                    &default_prov,
                );
                builder.push_value_text(
                    "L2",
                    "proc",
                    entity,
                    "val",
                    "name",
                    "text",
                    &proc_entry.name,
                    &default_prov,
                );
                builder.push_reading_u64(
                    "L2",
                    "proc",
                    entity,
                    "val",
                    "rss_bytes",
                    "bytes",
                    &proc_entry.rss_bytes,
                );
                builder.push_reading_u64(
                    "L2",
                    "proc",
                    entity,
                    "val",
                    "gpu_mem_bytes",
                    "bytes",
                    &proc_entry.gpu_mem_bytes,
                );
                builder.push_reading_f64(
                    "L2",
                    "proc",
                    entity,
                    "val",
                    "cpu_pct",
                    "percent",
                    &proc_entry.cpu_pct,
                );
            }

            // Opt-in listening TCP and bound unconnected UDP sockets (`--ports`).
            for port in &facts.ports {
                let entity = port.entity_id.as_str();
                builder.push_value_text(
                    "L2",
                    "net",
                    entity,
                    "ports",
                    "proto",
                    "text",
                    &port.proto,
                    &default_prov,
                );
                builder.push_value_text(
                    "L2",
                    "net",
                    entity,
                    "ports",
                    "state",
                    "text",
                    &port.state,
                    &default_prov,
                );
                builder.push_value_text(
                    "L2",
                    "net",
                    entity,
                    "ports",
                    "local_addr",
                    "text",
                    &port.local_addr,
                    &default_prov,
                );
                builder.push_value_u64(
                    "L2",
                    "net",
                    entity,
                    "ports",
                    "local_port",
                    "count",
                    u64::from(port.local_port),
                    &default_prov,
                );
                builder.push_reading_str(
                    "L2",
                    "net",
                    entity,
                    "ports",
                    "bind_scope",
                    "text",
                    &port.bind_scope,
                );
                builder.push_reading_u32("L2", "net", entity, "ports", "pid", "count", &port.pid);
                builder.push_reading_str(
                    "L2",
                    "net",
                    entity,
                    "ports",
                    "owner",
                    "text",
                    &port.owner,
                );
            }

            // Opt-in read-only local firewall posture (`--firewall`, no sudo).
            if let Some(fw) = &facts.firewall {
                builder.push_reading_bool(
                    "L2",
                    "net",
                    AGG_ENTITY,
                    "firewall",
                    "enabled",
                    "bool",
                    &fw.enabled,
                );
                builder.push_reading_str(
                    "L2",
                    "net",
                    AGG_ENTITY,
                    "firewall",
                    "backend",
                    "text",
                    &fw.backend,
                );
                builder.push_reading_u64(
                    "L2",
                    "net",
                    AGG_ENTITY,
                    "firewall",
                    "rule_count",
                    "count",
                    &fw.rule_count,
                );
                builder.push_reading_str(
                    "L2",
                    "net",
                    AGG_ENTITY,
                    "firewall",
                    "allowed_ports",
                    "text",
                    &fw.allowed_ports,
                );
                builder.push_reading_str(
                    "L2",
                    "net",
                    AGG_ENTITY,
                    "firewall",
                    "denied_ports",
                    "text",
                    &fw.denied_ports,
                );
            }

            // Opt-in public external IP lookup (`--external-ip`).
            if let Some(ext_ip) = &facts.external_ip {
                builder.push_reading_str(
                    "L2",
                    "net",
                    AGG_ENTITY,
                    "external_ip",
                    "external_ip",
                    "text",
                    ext_ip,
                );
            }
        }

        // Determine health before emitting L4/health/status so the L4 metric reflects final health.
        let degraded = !warnings.is_empty() || builder.degraded_reading_seen;
        let health = if degraded {
            HealthStatus::Degraded
        } else {
            HealthStatus::Ok
        };
        let host_status = if degraded {
            HostStatus::Degraded
        } else {
            HostStatus::Ok
        };

        if plan.matches_local_host() {
            let derived_prov = Provenance::derived("sysinfo:local", facts.collected_at_unix_ms);

            // L4: health status, alert status, and oom_slope.
            builder.push_value_text(
                "L4",
                "health",
                AGG_ENTITY,
                "status",
                "status",
                "text",
                health.as_str(),
                &derived_prov,
            );
            builder.push_value_u64(
                "L4",
                "alert",
                AGG_ENTITY,
                "status",
                "active_count",
                "count",
                0,
                &derived_prov,
            );
            if let Some(slope) = &facts.oom_slope {
                let mut slope_meta_prov =
                    Provenance::derived(&slope.provider, facts.collected_at_unix_ms);
                slope_meta_prov.sample_count = slope.sample_count;
                builder.push_reading_f64(
                    "L4",
                    "mem",
                    AGG_ENTITY,
                    "oom_slope",
                    "oom_slope",
                    "gib_per_min",
                    &slope.slope_gib_per_min,
                );
                builder.push_value_u64(
                    "L4",
                    "mem",
                    AGG_ENTITY,
                    "oom_slope",
                    "sample_count",
                    "count",
                    u64::from(slope.sample_count),
                    &slope_meta_prov,
                );
                builder.push_value_f64(
                    "L4",
                    "mem",
                    AGG_ENTITY,
                    "oom_slope",
                    "span_secs",
                    "seconds",
                    slope.span_secs,
                    &slope_meta_prov,
                );
            } else {
                builder.push_unavailable(
                    "L4",
                    "mem",
                    AGG_ENTITY,
                    "oom_slope",
                    "oom_slope",
                    "gib_per_min",
                    Reason::InsufficientSamples,
                    &derived_prov,
                );
            }

            // L5: bounded internal summaries only (never raw ring/lease handles).
            if let Some(ring) = &facts.ring_summary {
                builder.push_value_u64(
                    "L5",
                    "mem",
                    AGG_ENTITY,
                    "ring",
                    "slots_used",
                    "count",
                    ring.slots_used,
                    &default_prov,
                );
                builder.push_value_u64(
                    "L5",
                    "mem",
                    AGG_ENTITY,
                    "ring",
                    "slots_capacity",
                    "count",
                    ring.slots_capacity,
                    &default_prov,
                );
                builder.push_value_u64(
                    "L5",
                    "mem",
                    AGG_ENTITY,
                    "ring",
                    "memory_bytes",
                    "bytes",
                    ring.memory_bytes,
                    &default_prov,
                );
                builder.push_value_u64(
                    "L5",
                    "mem",
                    AGG_ENTITY,
                    "ring",
                    "evicted_total",
                    "count",
                    ring.evicted_total,
                    &default_prov,
                );
                builder.push_value_bool(
                    "L5",
                    "mem",
                    AGG_ENTITY,
                    "ring",
                    "retention_shortened",
                    "bool",
                    ring.retention_shortened,
                    &default_prov,
                );
            } else {
                builder.push_value_u64(
                    "L5",
                    "mem",
                    AGG_ENTITY,
                    "ring",
                    "slots_used",
                    "count",
                    0,
                    &default_prov,
                );
            }

            if let Some(lease) = &facts.lease_summary {
                builder.push_value_u64(
                    "L5",
                    "poll",
                    AGG_ENTITY,
                    "lease",
                    "active_leases",
                    "count",
                    lease.active_leases,
                    &default_prov,
                );
                builder.push_value_u64(
                    "L5",
                    "poll",
                    AGG_ENTITY,
                    "lease",
                    "timed_out_total",
                    "count",
                    lease.timed_out_total,
                    &default_prov,
                );
                builder.push_value_bool(
                    "L5",
                    "poll",
                    AGG_ENTITY,
                    "lease",
                    "smu_backoff_active",
                    "bool",
                    lease.smu_backoff_active,
                    &default_prov,
                );
            } else {
                builder.push_value_u64(
                    "L5",
                    "poll",
                    AGG_ENTITY,
                    "lease",
                    "active_leases",
                    "count",
                    0,
                    &default_prov,
                );
            }

            // Explicitly requested disabled opt-in leaves emit excluded_by_select without running probes.
            for leaf in plan.disabled_leaves() {
                let address = format!(
                    "hw:{DEFAULT_FLEET}:{}:{}:{DEFAULT_HOST}:{AGG_ENTITY}:{}",
                    leaf.layer, leaf.noun, leaf.sub_plane
                );
                builder.metrics.push(MetricEntry {
                    address,
                    field: "status".to_string(),
                    value: None,
                    unit: "text".to_string(),
                    unavailable: Some(Reason::ExcludedBySelect.as_str().to_string()),
                    source: MetricSource {
                        provider: "sysinfo:plan".to_string(),
                        class: MetricClass::Observed.as_str().to_string(),
                        scope: None,
                        at: frame_at.clone(),
                        elapsed_ms: None,
                        sample_count: 0,
                        estimated: false,
                        partial: false,
                    },
                });
            }
        }

        let mut metrics = builder.metrics;
        metrics.sort_by(|a, b| {
            a.address
                .cmp(&b.address)
                .then_with(|| a.field.cmp(&b.field))
        });

        if plan.is_filtered() && metrics.is_empty() {
            warnings.push(FrameWarning {
                code: "empty_selection".to_string(),
                message: "Selector matched no telemetry metrics on this host.".to_string(),
                host: Some(host_id.clone()),
            });
        }

        let boot_id = facts
            .host
            .boot_id
            .value()
            .map(|id| sanitize_message(id))
            .filter(|id| !id.is_empty());

        Self {
            schema: SCHEMA_NAME.to_string(),
            schema_version: SCHEMA_VERSION,
            kind: FrameKind::Snapshot,
            at: frame_at.clone(),
            ok: true,
            health,
            warnings,
            error: None,
            hosts: vec![HostFrame {
                id: host_id,
                collector: CollectorKind::Local,
                status: host_status,
                at: frame_at,
                boot_id,
                elapsed_ms: facts
                    .sampled_elapsed_ms
                    .unwrap_or(facts.monotonic_elapsed_ms),
                metrics,
                error: None,
            }],
            alerts: Vec::new(),
            run_id: None,
            sequence: None,
            interval_ms: None,
            report: None,
        }
    }
}

/// Internal accumulator projecting typed [`Reading`] values through [`Plan`] into [`MetricEntry`] rows.
struct MetricBuilder<'a> {
    plan: &'a Plan,
    fleet: &'a str,
    host_id: &'a str,
    metrics: Vec<MetricEntry>,
    degraded_reading_seen: bool,
}

impl<'a> MetricBuilder<'a> {
    /// Projects core host/CPU/memory/GPU/disk/net/temp/fan/power/battery facts for remote POSIX hosts.
    fn push_all_facts(
        &mut self,
        facts: &Facts,
        default_prov: &Provenance,
        _frame_at: &str,
        _provider_tag: &str,
        _plan: &Plan,
    ) {
        self.push_reading_str(
            "L1",
            "host",
            AGG_ENTITY,
            "meta",
            "hostname",
            "text",
            &facts.host.hostname,
        );
        self.push_value_text(
            "L1",
            "host",
            AGG_ENTITY,
            "meta",
            "os",
            "text",
            &facts.host.os,
            default_prov,
        );
        self.push_reading_str(
            "L1",
            "host",
            AGG_ENTITY,
            "meta",
            "os_pretty",
            "text",
            &facts.host.os_pretty,
        );
        self.push_reading_str(
            "L1",
            "host",
            AGG_ENTITY,
            "meta",
            "kernel_release",
            "text",
            &facts.host.kernel_release,
        );
        self.push_value_text(
            "L1",
            "host",
            AGG_ENTITY,
            "meta",
            "arch",
            "text",
            &facts.host.arch,
            default_prov,
        );
        self.push_reading_str(
            "L1",
            "host",
            AGG_ENTITY,
            "meta",
            "boot_id",
            "text",
            &facts.host.boot_id,
        );
        self.push_reading_str(
            "L1",
            "host",
            AGG_ENTITY,
            "meta",
            "apple_chip_brand",
            "text",
            &facts.host.apple_chip_brand,
        );
        self.push_reading_f64(
            "L2",
            "host",
            AGG_ENTITY,
            "val",
            "uptime_secs",
            "seconds",
            &facts.host.uptime_secs,
        );

        self.push_reading_str(
            "L1",
            "cpu",
            AGG_ENTITY,
            "meta",
            "model",
            "text",
            &facts.cpu.model,
        );
        self.push_value_text(
            "L1",
            "cpu",
            AGG_ENTITY,
            "meta",
            "arch",
            "text",
            &facts.cpu.arch,
            default_prov,
        );
        self.push_reading_u32(
            "L1",
            "cpu",
            AGG_ENTITY,
            "meta",
            "physical_cores",
            "count",
            &facts.cpu.physical_cores,
        );
        self.push_reading_u32(
            "L1",
            "cpu",
            AGG_ENTITY,
            "meta",
            "logical_threads",
            "count",
            &facts.cpu.logical_threads,
        );
        self.push_reading_f64(
            "L2",
            "cpu",
            AGG_ENTITY,
            "val",
            "busy_pct",
            "percent",
            &facts.cpu.busy_pct,
        );
        self.push_reading_f64(
            "L2",
            "cpu",
            AGG_ENTITY,
            "val",
            "load_avg_1m",
            "ratio",
            &facts.cpu.load_avg_1m,
        );
        self.push_reading_u64(
            "L0",
            "cpu",
            AGG_ENTITY,
            "counter",
            "total_ticks",
            "count",
            &facts.cpu.total_ticks,
        );
        self.push_reading_u64(
            "L0",
            "cpu",
            AGG_ENTITY,
            "counter",
            "busy_ticks",
            "count",
            &facts.cpu.busy_ticks,
        );

        self.push_reading_u64(
            "L1",
            "mem",
            AGG_ENTITY,
            "meta",
            "os_visible_total_bytes",
            "bytes",
            &facts.memory.os_visible_total_bytes,
        );
        self.push_reading_u64(
            "L1",
            "mem",
            AGG_ENTITY,
            "meta",
            "cgroup_limit_bytes",
            "bytes",
            &facts.memory.cgroup_limit_bytes,
        );
        self.push_reading_u64(
            "L1",
            "mem",
            AGG_ENTITY,
            "meta",
            "effective_total_bytes",
            "bytes",
            &facts.memory.effective_total_bytes,
        );
        self.push_reading_u64(
            "L1",
            "mem",
            AGG_ENTITY,
            "meta",
            "swap_total_bytes",
            "bytes",
            &facts.memory.swap_total_bytes,
        );
        self.push_reading_u64(
            "L2",
            "mem",
            AGG_ENTITY,
            "val",
            "available_bytes",
            "bytes",
            &facts.memory.available_bytes,
        );
        self.push_reading_u64(
            "L2",
            "mem",
            AGG_ENTITY,
            "val",
            "used_bytes",
            "bytes",
            &facts.memory.used_bytes,
        );
        self.push_reading_u64(
            "L2",
            "mem",
            AGG_ENTITY,
            "val",
            "swap_free_bytes",
            "bytes",
            &facts.memory.swap_free_bytes,
        );
        self.push_reading_u64(
            "L2",
            "mem",
            AGG_ENTITY,
            "val",
            "swap_used_bytes",
            "bytes",
            &facts.memory.swap_used_bytes,
        );

        for pool in &facts.pools {
            let entity = pool.pool_id.0.as_str();
            self.push_value_text(
                "L1",
                "mem",
                entity,
                "meta",
                "pool_kind",
                "text",
                pool.kind.as_str(),
                default_prov,
            );
            self.push_reading_u64(
                "L1",
                "mem",
                entity,
                "meta",
                "effective_limit_bytes",
                "bytes",
                &pool.effective_limit_bytes,
            );
            self.push_reading_u64(
                "L2",
                "mem",
                entity,
                "val",
                "available_bytes",
                "bytes",
                &pool.available_bytes,
            );
            self.push_reading_u64(
                "L2",
                "mem",
                entity,
                "val",
                "used_bytes",
                "bytes",
                &pool.used_bytes,
            );
        }

        for disk in &facts.disks {
            let entity = disk.entity_id.as_str();
            self.push_value_text(
                "L1",
                "disk",
                entity,
                "meta",
                "mount_point",
                "text",
                &disk.mount_point,
                default_prov,
            );
            self.push_value_text(
                "L1",
                "disk",
                entity,
                "meta",
                "device",
                "text",
                &disk.device,
                default_prov,
            );
            self.push_value_text(
                "L1",
                "disk",
                entity,
                "meta",
                "fs_type",
                "text",
                &disk.fs_type,
                default_prov,
            );
            self.push_reading_u64(
                "L1",
                "disk",
                entity,
                "meta",
                "total_bytes",
                "bytes",
                &disk.total_bytes,
            );
            self.push_reading_u64(
                "L2",
                "disk",
                entity,
                "val",
                "available_bytes",
                "bytes",
                &disk.available_bytes,
            );
            self.push_reading_u64(
                "L2",
                "disk",
                entity,
                "val",
                "used_bytes",
                "bytes",
                &disk.used_bytes,
            );
        }

        for iface in &facts.interfaces {
            let entity = iface.entity_id.as_str();
            self.push_value_text(
                "L1",
                "net",
                entity,
                "meta",
                "kind",
                "text",
                iface.kind.as_str(),
                default_prov,
            );
            self.push_reading_str(
                "L2",
                "net",
                entity,
                "val",
                "operstate",
                "text",
                &iface.operstate,
            );
            self.push_reading_u64(
                "L0",
                "net",
                entity,
                "counter",
                "rx_bytes_total",
                "bytes",
                &iface.rx_bytes_total,
            );
            self.push_reading_u64(
                "L0",
                "net",
                entity,
                "counter",
                "tx_bytes_total",
                "bytes",
                &iface.tx_bytes_total,
            );
        }

        for temp in &facts.temps {
            let entity = temp.entity_id.as_str();
            self.push_value_text(
                "L1",
                "temp",
                entity,
                "meta",
                "label",
                "text",
                &temp.label,
                default_prov,
            );
            self.push_reading_f64(
                "L2",
                "temp",
                entity,
                "val",
                "temp_c",
                "celsius",
                &temp.temp_c,
            );
        }
    }

    /// Converts [`Provenance`] into a wire-safe [`MetricSource`].
    ///
    /// Accepts `prov: &Provenance`.
    /// Returns a [`MetricSource`] with sanitized provider/scope strings and UTC RFC3339 timestamp.
    /// Cannot fail.
    fn source_from_prov(prov: &Provenance) -> MetricSource {
        MetricSource {
            provider: sanitize_message(&prov.provider),
            class: prov.class.as_str().to_string(),
            scope: prov
                .scope
                .as_deref()
                .map(sanitize_message)
                .filter(|s| !s.is_empty()),
            at: format_utc_rfc3339(prov.at_unix_ms),
            elapsed_ms: prov.elapsed_ms,
            sample_count: prov.sample_count,
            estimated: prov.estimated,
            partial: prov.partial,
        }
    }

    /// Reports whether an unavailability [`Reason`] represents degradation rather than ordinary absence.
    ///
    /// Accepts `reason: Reason`.
    /// Returns `true` for timeouts, budget skips, counter resets, and invalid data; `false` for
    /// ordinary optional absence, sleeping GPUs, permission-restricted sensors, or missing delta pairs.
    /// Cannot fail.
    const fn is_degrading_reason(reason: Reason) -> bool {
        matches!(
            reason,
            Reason::SensorTimeout
                | Reason::InstantBudgetSkipped
                | Reason::CounterReset
                | Reason::InvalidData
        )
    }

    /// Normalizes a hardware entity identifier into a round-trip-safe canonical HwRAM segment.
    ///
    /// Replaces internal HwRAM separator characters (`:` -> `.`, `,` and `*` -> `_`) before
    /// applying [`encode_segment`] so emitted addresses never contain rejected separator aliases
    /// (`%3A`, `%2C`, `%2A`) and remain directly selectable via `--select`.
    /// Accepts `entity_raw: &str`.
    /// Returns a canonical segment string (defaulting to `"agg"` if empty).
    /// Cannot fail.
    fn canonical_entity_segment(entity_raw: &str) -> String {
        if entity_raw.is_empty() {
            return AGG_ENTITY.to_string();
        }
        let mut normalized = String::with_capacity(entity_raw.len());
        for ch in entity_raw.chars() {
            match ch {
                ':' => normalized.push('.'),
                ',' | '*' => normalized.push('_'),
                other => normalized.push(other),
            }
        }
        encode_segment(&normalized)
    }

    /// Resolves and checks canonical HwRAM projection for a candidate metric.
    ///
    /// Accepts `layer`, `noun`, `entity_raw`, and `sub_plane`.
    /// Returns `Some(canonical_address)` when `self.plan` selects the metric, or `None` when hidden.
    /// Cannot fail.
    fn resolve_address(
        &self,
        layer: &str,
        noun: &str,
        entity_raw: &str,
        sub_plane: &str,
    ) -> Option<String> {
        let entity = Self::canonical_entity_segment(entity_raw);
        if !self
            .plan
            .matches_metric(self.fleet, layer, noun, self.host_id, &entity, sub_plane)
        {
            return None;
        }
        Some(format!(
            "hw:{}:{layer}:{noun}:{}:{entity}:{sub_plane}",
            self.fleet, self.host_id
        ))
    }

    /// Appends an unavailable [`MetricEntry`] if the address matches the plan.
    ///
    /// Accepts address parts, `field`, `unit`, `reason`, and `prov`.
    /// Returns nothing; updates `degraded_reading_seen` if `reason` indicates degradation.
    /// Cannot fail.
    #[allow(clippy::too_many_arguments)]
    fn push_unavailable(
        &mut self,
        layer: &str,
        noun: &str,
        entity_raw: &str,
        sub_plane: &str,
        field: &str,
        unit: &str,
        reason: Reason,
        prov: &Provenance,
    ) {
        let Some(address) = self.resolve_address(layer, noun, entity_raw, sub_plane) else {
            return;
        };
        if Self::is_degrading_reason(reason) {
            self.degraded_reading_seen = true;
        }
        self.metrics.push(MetricEntry {
            address,
            field: field.to_string(),
            value: None,
            unit: unit.to_string(),
            unavailable: Some(reason.as_str().to_string()),
            source: Self::source_from_prov(prov),
        });
    }

    /// Appends an available [`MetricEntry`] with a [`MetricValue`] if the address matches the plan.
    ///
    /// Accepts address parts, `field`, `unit`, `value`, and `prov`.
    /// Returns nothing.
    /// Cannot fail.
    #[allow(clippy::too_many_arguments)]
    fn push_available(
        &mut self,
        layer: &str,
        noun: &str,
        entity_raw: &str,
        sub_plane: &str,
        field: &str,
        unit: &str,
        value: MetricValue,
        prov: &Provenance,
    ) {
        let Some(address) = self.resolve_address(layer, noun, entity_raw, sub_plane) else {
            return;
        };
        self.metrics.push(MetricEntry {
            address,
            field: field.to_string(),
            value: Some(value),
            unit: unit.to_string(),
            unavailable: None,
            source: Self::source_from_prov(prov),
        });
    }

    /// Appends a sanitized text metric if the address matches the plan.
    ///
    /// Accepts address parts, `field`, `unit`, `raw`, and `prov`.
    /// Returns nothing.
    /// Cannot fail.
    #[allow(clippy::too_many_arguments)]
    fn push_value_text(
        &mut self,
        layer: &str,
        noun: &str,
        entity_raw: &str,
        sub_plane: &str,
        field: &str,
        unit: &str,
        raw: &str,
        prov: &Provenance,
    ) {
        self.push_available(
            layer,
            noun,
            entity_raw,
            sub_plane,
            field,
            unit,
            MetricValue::Text(sanitize_message(raw)),
            prov,
        );
    }

    /// Appends a boolean metric if the address matches the plan.
    ///
    /// Accepts address parts, `field`, `unit`, `val`, and `prov`.
    /// Returns nothing.
    /// Cannot fail.
    #[allow(clippy::too_many_arguments)]
    fn push_value_bool(
        &mut self,
        layer: &str,
        noun: &str,
        entity_raw: &str,
        sub_plane: &str,
        field: &str,
        unit: &str,
        val: bool,
        prov: &Provenance,
    ) {
        self.push_available(
            layer,
            noun,
            entity_raw,
            sub_plane,
            field,
            unit,
            MetricValue::Bool(val),
            prov,
        );
    }

    /// Appends an unsigned integer metric if the address matches the plan.
    ///
    /// Accepts address parts, `field`, `unit`, `val`, and `prov`.
    /// Returns nothing.
    /// Cannot fail.
    #[allow(clippy::too_many_arguments)]
    fn push_value_u64(
        &mut self,
        layer: &str,
        noun: &str,
        entity_raw: &str,
        sub_plane: &str,
        field: &str,
        unit: &str,
        val: u64,
        prov: &Provenance,
    ) {
        self.push_available(
            layer,
            noun,
            entity_raw,
            sub_plane,
            field,
            unit,
            MetricValue::Uint(val),
            prov,
        );
    }

    /// Appends a floating-point metric after verifying finiteness; converts NaN/Inf to `invalid_data`.
    ///
    /// Accepts address parts, `field`, `unit`, `val`, and `prov`.
    /// Returns nothing; normalizes `-0.0` to `0.0`.
    /// Cannot fail.
    #[allow(clippy::too_many_arguments)]
    fn push_value_f64(
        &mut self,
        layer: &str,
        noun: &str,
        entity_raw: &str,
        sub_plane: &str,
        field: &str,
        unit: &str,
        val: f64,
        prov: &Provenance,
    ) {
        if !val.is_finite() {
            self.push_unavailable(
                layer,
                noun,
                entity_raw,
                sub_plane,
                field,
                unit,
                Reason::InvalidData,
                prov,
            );
            return;
        }
        let normalized = if val == 0.0 { 0.0 } else { val };
        self.push_available(
            layer,
            noun,
            entity_raw,
            sub_plane,
            field,
            unit,
            MetricValue::Float(normalized),
            prov,
        );
    }

    /// Projects a [`Reading<u64>`] into a [`MetricEntry`].
    ///
    /// Accepts address parts, `field`, `unit`, and `reading`.
    /// Returns nothing.
    /// Cannot fail.
    #[allow(clippy::too_many_arguments)]
    fn push_reading_u64(
        &mut self,
        layer: &str,
        noun: &str,
        entity_raw: &str,
        sub_plane: &str,
        field: &str,
        unit: &str,
        reading: &Reading<u64>,
    ) {
        match reading {
            Reading::Available(val, prov) => {
                self.push_value_u64(layer, noun, entity_raw, sub_plane, field, unit, *val, prov);
            }
            Reading::Unavailable(reason, prov) => {
                self.push_unavailable(
                    layer, noun, entity_raw, sub_plane, field, unit, *reason, prov,
                );
            }
        }
    }

    /// Projects a [`Reading<u32>`] into a [`MetricEntry`].
    ///
    /// Accepts address parts, `field`, `unit`, and `reading`.
    /// Returns nothing.
    /// Cannot fail.
    #[allow(clippy::too_many_arguments)]
    fn push_reading_u32(
        &mut self,
        layer: &str,
        noun: &str,
        entity_raw: &str,
        sub_plane: &str,
        field: &str,
        unit: &str,
        reading: &Reading<u32>,
    ) {
        match reading {
            Reading::Available(val, prov) => {
                self.push_value_u64(
                    layer,
                    noun,
                    entity_raw,
                    sub_plane,
                    field,
                    unit,
                    u64::from(*val),
                    prov,
                );
            }
            Reading::Unavailable(reason, prov) => {
                self.push_unavailable(
                    layer, noun, entity_raw, sub_plane, field, unit, *reason, prov,
                );
            }
        }
    }

    /// Projects a [`Reading<u8>`] into a [`MetricEntry`].
    ///
    /// Accepts address parts, `field`, `unit`, and `reading`.
    /// Returns nothing.
    /// Cannot fail.
    #[allow(clippy::too_many_arguments)]
    fn push_reading_u8(
        &mut self,
        layer: &str,
        noun: &str,
        entity_raw: &str,
        sub_plane: &str,
        field: &str,
        unit: &str,
        reading: &Reading<u8>,
    ) {
        match reading {
            Reading::Available(val, prov) => {
                self.push_value_u64(
                    layer,
                    noun,
                    entity_raw,
                    sub_plane,
                    field,
                    unit,
                    u64::from(*val),
                    prov,
                );
            }
            Reading::Unavailable(reason, prov) => {
                self.push_unavailable(
                    layer, noun, entity_raw, sub_plane, field, unit, *reason, prov,
                );
            }
        }
    }

    /// Projects a [`Reading<f64>`] into a [`MetricEntry`], converting non-finite values to `invalid_data`.
    ///
    /// Accepts address parts, `field`, `unit`, and `reading`.
    /// Returns nothing.
    /// Cannot fail.
    #[allow(clippy::too_many_arguments)]
    fn push_reading_f64(
        &mut self,
        layer: &str,
        noun: &str,
        entity_raw: &str,
        sub_plane: &str,
        field: &str,
        unit: &str,
        reading: &Reading<f64>,
    ) {
        match reading {
            Reading::Available(val, prov) => {
                self.push_value_f64(layer, noun, entity_raw, sub_plane, field, unit, *val, prov);
            }
            Reading::Unavailable(reason, prov) => {
                self.push_unavailable(
                    layer, noun, entity_raw, sub_plane, field, unit, *reason, prov,
                );
            }
        }
    }

    /// Projects a [`Reading<bool>`] into a [`MetricEntry`].
    ///
    /// Accepts address parts, `field`, `unit`, and `reading`.
    /// Returns nothing.
    /// Cannot fail.
    #[allow(clippy::too_many_arguments)]
    fn push_reading_bool(
        &mut self,
        layer: &str,
        noun: &str,
        entity_raw: &str,
        sub_plane: &str,
        field: &str,
        unit: &str,
        reading: &Reading<bool>,
    ) {
        match reading {
            Reading::Available(val, prov) => {
                self.push_value_bool(layer, noun, entity_raw, sub_plane, field, unit, *val, prov);
            }
            Reading::Unavailable(reason, prov) => {
                self.push_unavailable(
                    layer, noun, entity_raw, sub_plane, field, unit, *reason, prov,
                );
            }
        }
    }

    /// Projects a [`Reading<String>`] into a sanitized [`MetricEntry`].
    ///
    /// Accepts address parts, `field`, `unit`, and `reading`.
    /// Returns nothing.
    /// Cannot fail.
    #[allow(clippy::too_many_arguments)]
    fn push_reading_str(
        &mut self,
        layer: &str,
        noun: &str,
        entity_raw: &str,
        sub_plane: &str,
        field: &str,
        unit: &str,
        reading: &Reading<String>,
    ) {
        match reading {
            Reading::Available(val, prov) => {
                self.push_value_text(layer, noun, entity_raw, sub_plane, field, unit, val, prov);
            }
            Reading::Unavailable(reason, prov) => {
                self.push_unavailable(
                    layer, noun, entity_raw, sub_plane, field, unit, *reason, prov,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{BatteryFact, FanSensorFact, PowerMeterFact, TempSensorFact};
    use crate::sysinfo::args::{ResolvedFormat, RunMode, ValidatedArgs};
    use crate::sysinfo::plan::compile_local;

    /// Builds a [`Plan`] for unit testing with an optional `--select` string.
    ///
    /// Accepts `select: Option<&str>`.
    /// Returns a compiled [`Plan`].
    /// Panics only if the test selector is invalid.
    fn test_plan(select: Option<&str>) -> Plan {
        compile_local(&ValidatedArgs {
            mode: RunMode::Snapshot,
            format: ResolvedFormat::Json,
            pretty: false,
            select: select.map(ToString::to_string),
            output_dir: None,
            sample: None,
            top: None,
            ports: false,
            firewall: false,
            external_ip: false,
            watch: None,
        })
        .expect("test selector valid")
    }

    /// Verifies pure UTC RFC3339 formatting across Unix epoch, leap day, and 2026-12-24.
    ///
    /// Accepts no arguments.
    /// Returns nothing; panics if any assertion fails.
    /// Cannot fail outside assertion failures.
    #[test]
    fn utc_rfc3339_formatting() {
        assert_eq!(format_utc_rfc3339(0), "1970-01-01T00:00:00Z");
        // 2024-02-29T12:34:56Z => 1709210096 seconds
        assert_eq!(
            format_utc_rfc3339(1_709_210_096_000),
            "2024-02-29T12:34:56Z"
        );
        // 2026-12-24T13:20:00Z => 1798118400 seconds
        assert_eq!(
            format_utc_rfc3339(1_798_118_400_000),
            "2026-12-24T13:20:00Z"
        );
    }

    /// Verifies diagnostic sanitization strips control characters and caps strictly to 256 bytes
    /// on a valid UTF-8 character boundary.
    ///
    /// Accepts no arguments.
    /// Returns nothing; panics if any assertion fails.
    /// Cannot fail outside assertion failures.
    #[test]
    fn sanitize_message_truncation_and_controls() {
        let with_controls = "line1\n\r\tline2\x00end";
        assert_eq!(sanitize_message(with_controls), "line1 line2 end");

        // Multi-byte UTF-8 characters (3 bytes each) must truncate cleanly <= 256 bytes.
        let long_utf8 = "€".repeat(120);
        let sanitized = sanitize_message(&long_utf8);
        assert!(sanitized.len() <= 256);
        assert_eq!(sanitized.len(), 255);
    }

    /// Verifies mutual exclusivity of `value` vs `unavailable`, genuine zero preservation,
    /// NaN/Inf sanitization to `invalid_data`, deterministic sorting, and ordinary optional absence.
    ///
    /// Accepts no arguments.
    /// Returns nothing; panics if any assertion fails.
    /// Cannot fail outside assertion failures.
    #[test]
    fn frame_invariants_zeros_nan_sorting_and_optional_absence() {
        let prov = Provenance::observed("fixture", 1_798_118_400_000);
        let mut facts = Facts::empty(
            1_798_118_400_000,
            "linux",
            "x86_64",
            Reason::NotPresent,
            &prov,
        );
        facts.fans.push(FanSensorFact {
            entity_id: "fan:0".to_string(),
            label: "Chassis".to_string(),
            chip: "nct6775".to_string(),
            rpm: Reading::available(0.0, prov.clone()),
        });
        facts.batteries.push(BatteryFact {
            entity_id: "battery:BAT0".to_string(),
            name: "BAT0".to_string(),
            capacity_pct: Reading::available(100.0, prov.clone()),
            status: Reading::available("Full".to_string(), prov.clone()),
            power_w: Reading::available(0.0, prov.clone()),
            health_pct: Reading::available(98.5, prov.clone()),
            cycle_count: Reading::available(0, prov.clone()),
        });
        facts.temps.push(TempSensorFact {
            entity_id: "temp:bad".to_string(),
            label: "Corrupt".to_string(),
            chip: "hwmon0".to_string(),
            temp_c: Reading::available(f64::NAN, prov.clone()),
        });
        facts.temps.push(TempSensorFact {
            entity_id: "temp:inf".to_string(),
            label: "Overflow".to_string(),
            chip: "hwmon0".to_string(),
            temp_c: Reading::available(f64::INFINITY, prov.clone()),
        });

        let plan = test_plan(None);
        let frame = Frame::from_local_facts(&facts, &plan);
        assert_eq!(frame.schema, SCHEMA_NAME);
        assert_eq!(frame.schema_version, SCHEMA_VERSION);
        assert!(frame.ok);
        // NaN/Inf turned into invalid_data -> degraded health.
        assert_eq!(frame.health, HealthStatus::Degraded);

        let metrics = &frame.hosts[0].metrics;
        // Mutual exclusivity invariant on every emitted metric.
        for m in metrics {
            assert_ne!(
                m.value.is_some(),
                m.unavailable.is_some(),
                "value/unavailable mutual exclusivity broken for {} {}",
                m.address,
                m.field
            );
        }

        // Deterministic sort order by (address, field).
        for pair in metrics.windows(2) {
            let lhs = (&pair[0].address, &pair[0].field);
            let rhs = (&pair[1].address, &pair[1].field);
            assert!(lhs <= rhs, "metrics out of order: {lhs:?} > {rhs:?}");
        }

        // Genuine zero fan RPM and battery cycle count preserved as available.
        let fan_rpm = metrics
            .iter()
            .find(|m| m.address == "hw:local:L2:fan:local:fan.0:val" && m.field == "rpm")
            .expect("fan rpm present");
        assert_eq!(fan_rpm.value, Some(MetricValue::Float(0.0)));
        assert_eq!(fan_rpm.unavailable, None);

        let cycles = metrics
            .iter()
            .find(|m| {
                m.address == "hw:local:L2:battery:local:battery.BAT0:val"
                    && m.field == "cycle_count"
            })
            .expect("battery cycles present");
        assert_eq!(cycles.value, Some(MetricValue::Uint(0)));
        assert_eq!(cycles.unavailable, None);

        // NaN and Inf converted to unavailable: invalid_data.
        let nan_temp = metrics
            .iter()
            .find(|m| m.address == "hw:local:L2:temp:local:temp.bad:val" && m.field == "temp_c")
            .expect("nan temp entry present");
        assert_eq!(nan_temp.value, None);
        assert_eq!(nan_temp.unavailable.as_deref(), Some("invalid_data"));

        let inf_temp = metrics
            .iter()
            .find(|m| m.address == "hw:local:L2:temp:local:temp.inf:val" && m.field == "temp_c")
            .expect("inf temp entry present");
        assert_eq!(inf_temp.value, None);
        assert_eq!(inf_temp.unavailable.as_deref(), Some("invalid_data"));

        // Every emitted address must round-trip cleanly as a valid `--select` literal.
        for m in metrics {
            assert!(
                compile_local(&ValidatedArgs {
                    mode: RunMode::Snapshot,
                    format: ResolvedFormat::Json,
                    pretty: false,
                    select: Some(m.address.clone()),
                    output_dir: None,
                    sample: None,
                    top: None,
                    ports: false,
                    firewall: false,
                    external_ip: false,
                    watch: None,
                })
                .is_ok(),
                "emitted address failed selector round-trip: {}",
                m.address
            );
        }
    }

    /// Verifies ordinary optional absence keeps `health = HealthStatus::Ok` and `ok = true`.
    ///
    /// Accepts no arguments.
    /// Returns nothing; panics if any assertion fails.
    /// Cannot fail outside assertion failures.
    #[test]
    fn ordinary_optional_absence_stays_healthy() {
        let prov = Provenance::observed("fixture", 1_798_118_400_000);
        let facts = Facts::empty(
            1_798_118_400_000,
            "linux",
            "x86_64",
            Reason::NotPresent,
            &prov,
        );
        let frame = Frame::from_local_facts(&facts, &test_plan(None));
        assert!(frame.ok);
        assert_eq!(frame.health, HealthStatus::Ok);
        assert_eq!(frame.hosts[0].status, HostStatus::Ok);
    }

    /// Verifies filtered projection hides dependency-only metrics, emits `excluded_by_select`
    /// for explicitly selected disabled leaves, and warns on empty valid matches.
    ///
    /// Accepts no arguments.
    /// Returns nothing; panics if any assertion fails.
    /// Cannot fail outside assertion failures.
    #[test]
    fn filtered_projection_hides_dependencies_and_warns_when_empty() {
        let prov = Provenance::observed("fixture", 1_798_118_400_000);
        let mut facts = Facts::empty(
            1_798_118_400_000,
            "linux",
            "x86_64",
            Reason::NotPresent,
            &prov,
        );
        facts.memory.available_bytes = Reading::available(8 * 1024 * 1024 * 1024, prov.clone());
        facts.power_meters.push(PowerMeterFact {
            entity_id: "rapl0".to_string(),
            label: "Package".to_string(),
            scope: "package".to_string(),
            nested: false,
            watts: Reading::available(35.5, prov.clone()),
            energy_uj: Reading::available(1_000_000, prov.clone()),
            max_energy_range_uj: None,
        });

        // L4 oom_slope collects memory internally, but L2 mem must remain hidden.
        let slope_plan = test_plan(Some("hw:local:L4:mem:*:*:oom_slope"));
        let slope_frame = Frame::from_local_facts(&facts, &slope_plan);
        let slope_metrics = &slope_frame.hosts[0].metrics;
        assert_eq!(slope_metrics.len(), 1);
        assert_eq!(
            slope_metrics[0].address,
            "hw:local:L4:mem:local:agg:oom_slope"
        );
        assert_eq!(
            slope_metrics[0].unavailable.as_deref(),
            Some("insufficient_samples")
        );

        // Frank's power selector shows only L2 power val metrics.
        let power_plan = test_plan(Some("hw:local:L2:power:*"));
        let power_frame = Frame::from_local_facts(&facts, &power_plan);
        let power_metrics = &power_frame.hosts[0].metrics;
        assert_eq!(power_metrics.len(), 1);
        assert_eq!(
            power_metrics[0].address,
            "hw:local:L2:power:local:rapl0:val"
        );
        assert_eq!(power_metrics[0].value, Some(MetricValue::Float(35.5)));

        // Disabled leaf (proc) emits excluded_by_select without running probes.
        let proc_plan = test_plan(Some("hw:local:L2:proc:*"));
        let proc_frame = Frame::from_local_facts(&facts, &proc_plan);
        assert_eq!(proc_frame.hosts[0].metrics.len(), 1);
        assert_eq!(
            proc_frame.hosts[0].metrics[0].unavailable.as_deref(),
            Some("excluded_by_select")
        );

        // Valid selector targeting a non-local host emits empty_selection warning.
        let empty_plan = test_plan(Some("hw:local:L2:power:otherhost"));
        let empty_frame = Frame::from_local_facts(&facts, &empty_plan);
        assert!(empty_frame.hosts[0].metrics.is_empty());
        assert!(
            empty_frame
                .warnings
                .iter()
                .any(|w| w.code == "empty_selection")
        );

        // Exit code mapping checks across 0, 2, 1, and 64.
        assert_eq!(power_frame.exit_code(), 0);
        let usage_frame = Frame::error(
            ERR_INVALID_SELECTOR,
            "bad selector",
            None,
            Some((0, 4)),
            None,
        );
        assert_eq!(usage_frame.exit_code(), 64);
        let op_frame = Frame::error(ERR_COLLECTION_FAILED, "probe failed", None, None, None);
        assert_eq!(op_frame.exit_code(), 1);
    }

    /// Verifies UTC RFC3339 round-trip parsing, fractional milliseconds, timezone offsets, and invalid dates.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn parse_utc_rfc3339_ms_roundtrip_and_bounds() {
        for &unix_ms in &[
            0u64,
            1_000,
            951_782_400_000,   // 2000-02-29T00:00:00Z (leap year)
            1_709_164_800_000, // 2024-02-29T00:00:00Z (leap year)
            1_798_118_400_000, // 2026-12-24T13:20:00Z
        ] {
            let formatted = format_utc_rfc3339(unix_ms);
            assert_eq!(
                parse_utc_rfc3339_ms(&formatted),
                Some(unix_ms),
                "for {formatted}"
            );
        }
        assert_eq!(
            parse_utc_rfc3339_ms("2026-12-24T14:20:00.250+01:00"),
            Some(1_798_118_400_250)
        );
        assert_eq!(parse_utc_rfc3339_ms("2026-02-29T00:00:00Z"), None);
        assert_eq!(parse_utc_rfc3339_ms("2026-13-01T00:00:00Z"), None);
        assert_eq!(parse_utc_rfc3339_ms("not-a-timestamp"), None);
    }
}
