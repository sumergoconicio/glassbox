//! Module: glassbox-cli `sysinfo` declarative alert rule compiler, presets, and stateful evaluator.
//! File: sysinfo/rules.rs.
//! Responsibility: Compile and validate `<= 128` declarative rules and built-in degraded presets, evaluate threshold/status/slope conditions across `<= 1024` expanded state keys with deterministic transition IDs, enforce sustained `for:` windows, `cooldown` suppression, reboot/clock-reversal/gap continuity resets, and scheduled 3-point OLS slope estimation.

use crate::sysinfo::args::parse_duration;
use crate::sysinfo::config::{ConfigError, MAX_RULES, RuleConfig, RuleKind, RuleOp};
use crate::sysinfo::frame::{
    AlertEntry, Frame, FrameWarning, HealthStatus, HostStatus, MetricEntry, MetricValue,
    format_utc_rfc3339, parse_utc_rfc3339_ms, sanitize_message,
};
use crate::sysinfo::plan::{CompiledGlob, DEFAULT_FLEET, parse_single_rule_glob};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet};

/// Maximum number of expanded rule state keys tracked simultaneously (`ADR-003`).
pub const MAX_STATE_KEYS: usize = 1024;

/// Default repeat notification cooldown duration (`15m` in milliseconds).
pub const DEFAULT_COOLDOWN_MS: u64 = 15 * 60 * 1_000;

/// Default scheduled observation maximum continuity gap (`30m` in milliseconds).
pub const DEFAULT_MAX_GAP_MS: u64 = 30 * 60 * 1_000;

/// Maximum number of bounded pending transition deliveries retained in state.
pub const MAX_PENDING_DELIVERIES: usize = 128;

/// Maximum number of scheduled memory samples retained per host for 3-point OLS slope.
pub const MAX_SLOPE_SAMPLES: usize = 3;

/// Built-in preset rule ID for known offline hosts.
pub const PRESET_HOST_OFFLINE_ID: &str = "preset:host_offline";

/// Built-in preset rule ID for battery capacity below 10%.
pub const PRESET_BATTERY_LOW_ID: &str = "preset:battery_low";

/// Built-in preset rule ID for GPU temperature above 85°C.
pub const PRESET_GPU_HOT_ID: &str = "preset:gpu_hot";

/// One gibibyte in bytes as `f64` (`2^30`).
const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;

/// Known purely textual or boolean metric fields rejected for numeric `threshold` rules.
const KNOWN_NON_NUMERIC_FIELDS: &[&str] = &[
    "hostname",
    "os",
    "os_pretty",
    "kernel_release",
    "arch",
    "boot_id",
    "dmi_product_name",
    "apple_chip_brand",
    "model",
    "pressure_level",
    "pool_kind",
    "vendor",
    "name",
    "class",
    "pool_id",
    "driver",
    "compute_capability",
    "is_mobile",
    "pci_slot",
    "pcie_narrowed",
    "runtime_status",
    "sleeping",
    "mount_point",
    "device",
    "fs_type",
    "default_gateway_v4",
    "default_gateway_v6",
    "kind",
    "duplex",
    "operstate",
    "carrier",
    "ipv4",
    "ipv6",
    "gateway_v4",
    "gateway_v6",
    "wifi_security",
    "network_trust",
    "link_layer",
    "state",
    "active",
    "label",
    "chip",
    "scope",
    "nested",
    "status",
    "proto",
    "local_addr",
    "bind_scope",
    "owner",
    "enabled",
    "backend",
    "allowed_ports",
    "denied_ports",
    "external_ip",
];

/// Known purely numeric metric fields rejected for discrete `status` rules.
const KNOWN_NUMERIC_FIELDS: &[&str] = &[
    "uptime_secs",
    "physical_cores",
    "logical_threads",
    "frequency_mhz",
    "busy_pct",
    "load_avg_1m",
    "total_ticks",
    "busy_ticks",
    "installed_bytes",
    "os_visible_total_bytes",
    "cgroup_limit_bytes",
    "effective_total_bytes",
    "swap_total_bytes",
    "dimm_transfer_mts",
    "amd_apu_carveout_bytes",
    "amd_apu_recovered_ram_bytes",
    "cgroup_usage_bytes",
    "available_bytes",
    "used_bytes",
    "swap_free_bytes",
    "swap_used_bytes",
    "zfs_arc_bytes",
    "psi_some_avg10",
    "psi_full_avg10",
    "cpu_psi_some_avg10",
    "io_psi_some_avg10",
    "effective_limit_bytes",
    "metal_recommended_max_bytes",
    "gtt_total_bytes",
    "carveout_bytes",
    "modeled_working_set_bytes",
    "vram_total_bytes",
    "vram_used_bytes",
    "vram_free_bytes",
    "utilization_pct",
    "clock_mhz",
    "mem_clock_mhz",
    "temp_c",
    "gpu_c",
    "fan_rpm",
    "power_w",
    "total_bytes",
    "read_bytes_per_sec",
    "write_bytes_per_sec",
    "read_bytes_total",
    "write_bytes_total",
    "link_speed_mbps",
    "rx_bytes_per_sec",
    "tx_bytes_per_sec",
    "rx_bytes_total",
    "tx_bytes_total",
    "rate_gbps",
    "rpm",
    "watts",
    "energy_uj",
    "max_energy_range_uj",
    "capacity_pct",
    "health_pct",
    "cycle_count",
    "rss_bytes",
    "gpu_mem_bytes",
    "cpu_pct",
    "oom_slope",
];

/// Typed threshold or status comparison value stored on a compiled [`Rule`].
#[derive(Debug, Clone, PartialEq)]
pub enum RuleValue {
    /// Guaranteed-finite numeric threshold value.
    Number(f64),
    /// Boolean status literal.
    Bool(bool),
    /// Non-empty string enum status literal.
    Text(String),
}

impl RuleValue {
    /// Converts this rule target value into a wire [`MetricValue`] for alert payloads.
    ///
    /// Accepts `&self`. Returns [`MetricValue`]. Performs no I/O and cannot fail.
    pub fn to_metric_value(&self) -> MetricValue {
        match self {
            Self::Number(v) => MetricValue::Float(if *v == 0.0 { 0.0 } else { *v }),
            Self::Bool(b) => MetricValue::Bool(*b),
            Self::Text(s) => MetricValue::Text(s.clone()),
        }
    }

    /// Formats a canonical hash-stable string representation of this value.
    ///
    /// Accepts `&self`. Returns `String`. Cannot fail.
    fn canonical_repr(&self) -> String {
        match self {
            Self::Number(v) => {
                let norm = if *v == 0.0 { 0.0 } else { *v };
                format!("num:{:016x}", norm.to_bits())
            }
            Self::Bool(b) => format!("bool:{b}"),
            Self::Text(s) => format!("text:{s}"),
        }
    }
}

/// Compiled and validated declarative alert rule ready for planning and evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct Rule {
    /// Unique rule identifier.
    pub id: String,
    /// Sanitized display name.
    pub name: String,
    /// Original HwRAM selector string.
    pub select: String,
    /// Pre-parsed HwRAM glob for dependency planning and address matching.
    pub(crate) glob: CompiledGlob,
    /// Target metric field name.
    pub field: String,
    /// Evaluation kind (`threshold`, `status`, or `slope`).
    pub kind: RuleKind,
    /// Comparison operator (`lt`/`le`/`eq`/`ne`/`ge`/`gt`).
    pub op: RuleOp,
    /// Validated typed target value.
    pub value: RuleValue,
    /// Canonical registry unit string.
    pub unit: String,
    /// `None` for immediate firing (`immediate: true`), `Some(ms)` for sustained `for:` duration.
    pub for_duration_ms: Option<u64>,
    /// Cooldown duration in milliseconds suppressing repeat firing notifications (default `15m`).
    pub cooldown_ms: u64,
    /// Maximum scheduled continuity gap in milliseconds (default `30m`).
    pub max_gap_ms: u64,
    /// Deterministic SHA-256 prefix hash of the normalized rule definition.
    pub definition_hash: String,
}

impl Rule {
    /// Reports whether this rule fires immediately on the first matching observation.
    ///
    /// Accepts `&self`. Returns `true` when `for_duration_ms.is_none()`. Cannot fail.
    pub const fn is_immediate(&self) -> bool {
        self.for_duration_ms.is_none()
    }
}

/// Unique evaluation state key scoped by `(fleet, host, entity, rule_id, definition_hash)`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RuleKey {
    /// Canonical fleet segment (for example `"local"`).
    pub fleet: String,
    /// Host identifier (for example `"local"`).
    pub host: String,
    /// Canonical entity segment (for example `"agg"`, `"gpu0"`, `"battery.BAT0"`).
    pub entity: String,
    /// Rule or preset identifier.
    pub rule_id: String,
    /// Deterministic definition hash so rule edits reset continuity automatically.
    pub definition_hash: String,
}

/// Transition event state emitted when a rule fires or resolves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransitionState {
    /// Rule entered the active firing state.
    Firing,
    /// Previously firing rule returned to `ok`.
    Resolved,
}

impl TransitionState {
    /// Returns the wire string `"firing"` or `"resolved"`.
    ///
    /// Accepts `self`. Returns `&'static str`. Cannot fail.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Firing => "firing",
            Self::Resolved => "resolved",
        }
    }
}

/// Deterministic alert state transition produced by [`evaluate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Transition {
    /// Safe deterministic transition event identifier (`evt-<hex>`).
    pub id: String,
    /// Rule or preset identifier.
    pub rule_id: String,
    /// Human-readable rule name.
    pub name: String,
    /// Fleet identifier.
    pub fleet: String,
    /// Host identifier.
    pub host: String,
    /// Canonical HwRAM address evaluated by the rule.
    pub address: String,
    /// Transition kind (`firing` or `resolved`).
    pub state: TransitionState,
    /// UTC RFC3339 timestamp of the transition.
    pub at: String,
    /// UTC Unix milliseconds of the transition.
    pub at_unix_ms: u64,
    /// Observed finite metric value when available.
    pub observed: Option<MetricValue>,
    /// Rule threshold value when applicable.
    pub threshold: Option<MetricValue>,
    /// Canonical unit string.
    pub unit: String,
    /// True when the transition occurred while the underlying reading was stale.
    pub stale: bool,
    /// True when repeat firing notification delivery is suppressed by active `cooldown`.
    #[serde(default)]
    pub suppressed_by_cooldown: bool,
}

impl Transition {
    /// Converts this transition into a wire [`AlertEntry`] for `FrameKind::Alert` publication.
    ///
    /// Accepts `&self`. Returns [`AlertEntry`]. Performs no I/O and cannot fail.
    pub fn to_alert_entry(&self) -> AlertEntry {
        AlertEntry {
            id: self.id.clone(),
            rule_id: self.rule_id.clone(),
            name: self.name.clone(),
            host: self.host.clone(),
            address: self.address.clone(),
            state: self.state.as_str().to_string(),
            at: self.at.clone(),
            observed: self.observed.clone(),
            threshold: self.threshold.clone(),
            unit: self.unit.clone(),
            stale: self.stale,
        }
    }

    /// Returns the health status corresponding to this transition (`Degraded` for firing, `Ok` for resolved).
    ///
    /// Accepts `&self`. Returns [`HealthStatus`]. Cannot fail.
    pub const fn health_status(&self) -> HealthStatus {
        match self.state {
            TransitionState::Firing => HealthStatus::Degraded,
            TransitionState::Resolved => HealthStatus::Ok,
        }
    }
}

/// Lifetime mode governing how [`RuleState`] handles sustained windows, slope samples, and continuity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateMode {
    /// Ephemeral one-shot run without `--state-file`: immediate rules only, zero persistence.
    Stateless,
    /// In-process `--watch` session with monotonic timing and `2 * interval` gap continuity.
    Watch {
        /// Nominal watch interval in milliseconds.
        interval_ms: u64,
    },
    /// Durable scheduled one-shot run backed by `--state-file`.
    Persistent,
}

/// Single persisted observation sample used for scheduled 3-point OLS memory depletion slope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SlopeSample {
    /// UTC Unix milliseconds when available memory was observed.
    pub at_unix_ms: u64,
    /// Host `boot_id` when observed.
    pub boot_id: Option<String>,
    /// Effective available memory in bytes.
    pub available_bytes: u64,
}

/// Bounded pending delivery entry persisted BEFORE sink delivery and cleared after acknowledgement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PendingDelivery {
    /// Deterministic event ID (`evt-<hex>`), matching `transition.id`.
    pub event_id: String,
    /// Complete transition payload preserved for crash-safe idempotent replay.
    pub transition: Transition,
    /// Number of delivery attempts recorded so far.
    #[serde(default)]
    pub attempts: u32,
}

/// Per-key rule evaluation state persisted across scheduled runs or watch ticks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EntryState {
    /// Unique composite key `(fleet, host, entity, rule_id, definition_hash)`.
    pub key: RuleKey,
    /// Human-readable rule name.
    pub rule_name: String,
    /// Canonical HwRAM address last observed for this key.
    pub address: String,
    /// Canonical registry unit.
    pub unit: String,
    /// Threshold value cached so stale alerts retain threshold details.
    pub threshold: Option<MetricValue>,
    /// Last observed host `boot_id`.
    pub boot_id: Option<String>,
    /// Last observation UTC Unix milliseconds.
    pub last_observed_unix_ms: Option<u64>,
    /// Last valid observed finite value.
    pub last_valid_value: Option<MetricValue>,
    /// UTC Unix milliseconds when a sustained `pending` streak began.
    pub pending_since_unix_ms: Option<u64>,
    /// Whether this alert is currently active/firing.
    pub firing: bool,
    /// Whether this active firing alert has lost fresh readings (`unknown`/gap).
    pub stale: bool,
    /// UTC Unix milliseconds when the alert entered the active firing state.
    pub firing_since_unix_ms: Option<u64>,
    /// UTC Unix milliseconds of the last delivered firing notification (for cooldown).
    pub last_notified_unix_ms: Option<u64>,
    /// Deterministic ID of the currently active firing alert.
    pub active_alert_id: Option<String>,
    /// Deterministic ID of the most recent transition emitted for this key.
    pub last_transition_id: Option<String>,
    /// In-process monotonic timestamp (ms) of last observation (never persisted to disk).
    #[serde(skip)]
    pub last_observed_mono_ms: Option<u64>,
    /// In-process monotonic timestamp (ms) when `pending` began (never persisted to disk).
    #[serde(skip)]
    pub pending_since_mono_ms: Option<u64>,
    /// In-process monotonic timestamp (ms) of last firing notification (never persisted to disk).
    #[serde(skip)]
    pub last_notified_mono_ms: Option<u64>,
}

impl EntryState {
    /// Creates a clean initial [`EntryState`] for a newly discovered [`RuleKey`].
    ///
    /// Accepts `key`, `rule_name`, `address`, `unit`, and optional `threshold`.
    /// Returns [`EntryState`]. Performs no I/O and cannot fail.
    fn new(
        key: RuleKey,
        rule_name: String,
        address: String,
        unit: String,
        threshold: Option<MetricValue>,
    ) -> Self {
        Self {
            key,
            rule_name,
            address,
            unit,
            threshold,
            boot_id: None,
            last_observed_unix_ms: None,
            last_valid_value: None,
            pending_since_unix_ms: None,
            firing: false,
            stale: false,
            firing_since_unix_ms: None,
            last_notified_unix_ms: None,
            active_alert_id: None,
            last_transition_id: None,
            last_observed_mono_ms: None,
            pending_since_mono_ms: None,
            last_notified_mono_ms: None,
        }
    }

    /// Resets continuity on reboot or clock reversal while keeping identity metadata intact.
    ///
    /// Accepts `&mut self`. Returns `()`. Cannot fail.
    fn reset_continuity(&mut self) {
        self.pending_since_unix_ms = None;
        self.pending_since_mono_ms = None;
        self.firing = false;
        self.stale = false;
        self.firing_since_unix_ms = None;
        self.last_notified_unix_ms = None;
        self.last_notified_mono_ms = None;
        self.active_alert_id = None;
        self.last_observed_unix_ms = None;
        self.last_observed_mono_ms = None;
    }

    /// Converts an active firing entry into a wire [`AlertEntry`] for `Frame::alerts`.
    ///
    /// Accepts `&self` and current `at_rfc3339: &str`. Returns `Some(AlertEntry)` when firing.
    fn to_active_alert(&self, at_rfc3339: &str) -> Option<AlertEntry> {
        if !self.firing {
            return None;
        }
        let id = self
            .active_alert_id
            .clone()
            .unwrap_or_else(|| "evt-active".to_string());
        let observed = if self.stale {
            None
        } else {
            self.last_valid_value.clone()
        };
        let at = self
            .firing_since_unix_ms
            .map(format_utc_rfc3339)
            .unwrap_or_else(|| at_rfc3339.to_string());
        Some(AlertEntry {
            id,
            rule_id: self.key.rule_id.clone(),
            name: self.rule_name.clone(),
            host: self.key.host.clone(),
            address: self.address.clone(),
            state: TransitionState::Firing.as_str().to_string(),
            at,
            observed,
            threshold: self.threshold.clone(),
            unit: self.unit.clone(),
            stale: self.stale,
        })
    }
}

/// Complete rule evaluation state supporting stateless, in-process watch, and persistent checkpoint lifetimes.
#[derive(Debug, Clone)]
pub struct RuleState {
    mode: StateMode,
    pub(crate) entries: BTreeMap<RuleKey, EntryState>,
    pub(crate) slope_samples: BTreeMap<(String, String), Vec<SlopeSample>>,
    pub(crate) pending_deliveries: Vec<PendingDelivery>,
    /// Active firing alerts produced by the most recent [`evaluate`] call.
    last_active_alerts: Vec<AlertEntry>,
    /// Non-fatal warnings produced by the most recent [`evaluate`] call.
    last_warnings: Vec<FrameWarning>,
    /// Optional in-process monotonic timestamp (ms) set by `--watch` before each evaluation.
    watch_mono_ms: Option<u64>,
}

impl RuleState {
    /// Creates an ephemeral stateless [`RuleState`] for plain one-shot invocations (zero persistence).
    ///
    /// Accepts no arguments. Returns [`RuleState`]. Cannot fail.
    pub fn stateless() -> Self {
        Self::with_mode(StateMode::Stateless)
    }

    /// Creates an in-process monotonic [`RuleState`] for `--watch` with nominal `interval_ms`.
    ///
    /// Accepts `interval_ms: u64`. Returns [`RuleState`]. Cannot fail.
    pub fn watch(interval_ms: u64) -> Self {
        Self::with_mode(StateMode::Watch {
            interval_ms: interval_ms.max(1),
        })
    }

    /// Creates a durable scheduled one-shot [`RuleState`] for `--state-file` checkpoints.
    ///
    /// Accepts no arguments. Returns [`RuleState`]. Cannot fail.
    pub fn persistent() -> Self {
        Self::with_mode(StateMode::Persistent)
    }

    /// Internal constructor initializing an empty [`RuleState`] for `mode`.
    ///
    /// Accepts `mode: StateMode`. Returns [`RuleState`]. Cannot fail.
    fn with_mode(mode: StateMode) -> Self {
        Self {
            mode,
            entries: BTreeMap::new(),
            slope_samples: BTreeMap::new(),
            pending_deliveries: Vec::new(),
            last_active_alerts: Vec::new(),
            last_warnings: Vec::new(),
            watch_mono_ms: None,
        }
    }

    /// Returns the active [`StateMode`] governing this state container.
    ///
    /// Accepts `&self`. Returns [`StateMode`]. Cannot fail.
    #[allow(dead_code)]
    pub const fn mode(&self) -> StateMode {
        self.mode
    }

    /// Sets the current in-process monotonic clock offset (in ms) for `--watch` evaluations.
    ///
    /// Accepts `&mut self` and `mono_ms: u64`. Returns `()`. Cannot fail.
    pub fn set_monotonic_ms(&mut self, mono_ms: u64) {
        self.watch_mono_ms = Some(mono_ms);
    }

    /// Returns the active alerts from the most recent [`evaluate`] invocation.
    ///
    /// Accepts `&self`. Returns `&[AlertEntry]`. Cannot fail.
    pub fn active_alerts(&self) -> &[AlertEntry] {
        &self.last_active_alerts
    }

    /// Returns non-fatal warnings emitted by the most recent [`evaluate`] invocation.
    ///
    /// Accepts `&self`. Returns `&[FrameWarning]`. Cannot fail.
    #[allow(dead_code)]
    pub fn last_warnings(&self) -> &[FrameWarning] {
        &self.last_warnings
    }

    /// Returns the number of tracked state keys currently stored (bounded by [`MAX_STATE_KEYS`]).
    ///
    /// Accepts `&self`. Returns `usize`. Cannot fail.
    #[allow(dead_code)]
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Returns currently queued unacknowledged pending deliveries.
    ///
    /// Accepts `&self`. Returns `&[PendingDelivery]`. Cannot fail.
    pub fn pending_deliveries(&self) -> &[PendingDelivery] {
        &self.pending_deliveries
    }

    /// Enqueues deliverable transitions (`!suppressed_by_cooldown`) into the bounded pending queue.
    ///
    /// Deduplicates by `event_id` so replays never double-enqueue. Fails visibly with
    /// `Err(message)` if adding a transition would exceed [`MAX_PENDING_DELIVERIES`].
    /// Accepts `&mut self` and `transitions: &[Transition]`. Returns `Result<(), String>`.
    pub fn enqueue_pending_deliveries(&mut self, transitions: &[Transition]) -> Result<(), String> {
        for tr in transitions {
            if tr.suppressed_by_cooldown {
                continue;
            }
            if self.pending_deliveries.iter().any(|p| p.event_id == tr.id) {
                continue;
            }
            if self.pending_deliveries.len() >= MAX_PENDING_DELIVERIES {
                return Err(format!(
                    "Pending alert delivery queue reached maximum capacity of {MAX_PENDING_DELIVERIES} entries."
                ));
            }
            self.pending_deliveries.push(PendingDelivery {
                event_id: tr.id.clone(),
                transition: tr.clone(),
                attempts: 0,
            });
        }
        Ok(())
    }

    /// Removes acknowledged event IDs from the pending delivery queue after successful sink publication.
    ///
    /// Accepts `&mut self` and `acked_ids: &[String]`. Returns `()`. Cannot fail.
    pub fn acknowledge_deliveries(&mut self, acked_ids: &[String]) {
        if acked_ids.is_empty() {
            return;
        }
        let ack_set: HashSet<&str> = acked_ids.iter().map(String::as_str).collect();
        self.pending_deliveries
            .retain(|p| !ack_set.contains(p.event_id.as_str()));
    }

    /// Increments the attempt counter for any remaining pending delivery matching `event_id`.
    ///
    /// Accepts `&mut self` and `event_id: &str`. Returns `()`. Cannot fail.
    pub fn record_delivery_attempt(&mut self, event_id: &str) {
        if let Some(item) = self
            .pending_deliveries
            .iter_mut()
            .find(|p| p.event_id == event_id)
        {
            item.attempts = item.attempts.saturating_add(1);
        }
    }
}

/// Canonicalizes a registry unit string or ADR-003 unit alias into a stable unit identifier.
///
/// Rejects unknown or non-registry units (such as Fahrenheit `"F"`).
/// Accepts `raw: &str`. Returns `Some(&'static str)` for recognized registry units or `None`.
pub fn canonicalize_unit(raw: &str) -> Option<&'static str> {
    match raw.trim() {
        "celsius" | "C" | "degC" | "°C" => Some("celsius"),
        "percent" | "%" | "pct" => Some("percent"),
        "gib_per_min" | "GiB/min" => Some("gib_per_min"),
        "bytes" | "B" => Some("bytes"),
        "bytes_per_sec" | "B/s" => Some("bytes_per_sec"),
        "watts" | "W" => Some("watts"),
        "microjoules" | "uJ" => Some("microjoules"),
        "rpm" | "RPM" => Some("rpm"),
        "mhz" | "MHz" => Some("mhz"),
        "mts" | "MT/s" => Some("mts"),
        "seconds" | "s" => Some("seconds"),
        "gb_s" | "GB/s" => Some("gb_s"),
        "gbps" | "Gbps" | "Gb/s" => Some("gbps"),
        "mbps" | "Mbps" | "Mb/s" => Some("mbps"),
        "count" => Some("count"),
        "ratio" => Some("ratio"),
        "text" | "status" => Some("text"),
        "bool" => Some("bool"),
        _ => None,
    }
}

/// Compiles and validates a slice of raw [`RuleConfig`] definitions into executable [`Rule`] values.
///
/// Enforces `<= 128` rules, unique rule IDs, valid single HwRAM selectors without self-reference
/// or inaccessible sources, valid registry units, finite numeric values, `status` operator
/// restriction (`eq`/`ne` only), `immediate: true` XOR `for: <duration>`, and bounded durations.
/// Accepts `configs: &[RuleConfig]`. Returns `Vec<Rule>` sorted by `id` or [`ConfigError::InvalidConfig`].
pub fn compile_rules(configs: &[RuleConfig]) -> Result<Vec<Rule>, ConfigError> {
    if configs.len() > MAX_RULES {
        return Err(ConfigError::invalid_config(format!(
            "Too many rules ({}); maximum supported is {MAX_RULES}.",
            configs.len()
        )));
    }

    let mut seen_ids = HashSet::with_capacity(configs.len());
    let mut compiled = Vec::with_capacity(configs.len());

    for cfg in configs {
        let rule = compile_single_rule(cfg)?;
        if !seen_ids.insert(rule.id.clone()) {
            return Err(ConfigError::invalid_config(format!(
                "Duplicate rule id '{}' in sysinfo configuration.",
                rule.id
            )));
        }
        compiled.push(rule);
    }

    compiled.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(compiled)
}

/// Compiles and validates one [`RuleConfig`] into a [`Rule`].
///
/// Accepts `cfg: &RuleConfig`. Returns [`Rule`] or [`ConfigError::InvalidConfig`]. Performs no I/O.
fn compile_single_rule(cfg: &RuleConfig) -> Result<Rule, ConfigError> {
    if !is_valid_rule_id(&cfg.id) {
        return Err(ConfigError::invalid_config(format!(
            "Invalid rule id '{}': expected [A-Za-z0-9][A-Za-z0-9._-]{{0,62}} and must not use reserved 'preset:' prefix.",
            sanitize_message(&cfg.id)
        )));
    }
    if cfg.name.trim().is_empty() || cfg.name.len() > 128 || cfg.name.chars().any(char::is_control)
    {
        return Err(ConfigError::invalid_config(format!(
            "Rule '{}' must have a non-empty display name (<= 128 bytes, no control characters).",
            cfg.id
        )));
    }
    if !is_valid_field_name(&cfg.field) {
        return Err(ConfigError::invalid_config(format!(
            "Rule '{}' has invalid field name '{}'.",
            cfg.id,
            sanitize_message(&cfg.field)
        )));
    }

    let glob = parse_single_rule_glob(&cfg.select).map_err(|err| {
        ConfigError::invalid_config(format!(
            "Rule '{}' invalid selector: {}",
            cfg.id, err.message
        ))
    })?;

    let is_immediate = cfg.immediate.unwrap_or(false);
    if is_immediate && cfg.for_duration.is_some() {
        return Err(ConfigError::invalid_config(format!(
            "Rule '{}' cannot set both immediate: true and a sustained 'for' duration.",
            cfg.id
        )));
    }
    if !is_immediate && cfg.for_duration.is_none() {
        return Err(ConfigError::invalid_config(format!(
            "Rule '{}' must specify either immediate: true or a sustained 'for' duration.",
            cfg.id
        )));
    }

    let for_duration_ms = match cfg.for_duration.as_deref() {
        Some(raw) => {
            let dur = parse_duration(raw).map_err(|err| {
                ConfigError::invalid_config(format!(
                    "Rule '{}' invalid 'for' duration: {}",
                    cfg.id, err.message
                ))
            })?;
            Some(u64::try_from(dur.as_millis()).unwrap_or(u64::MAX))
        }
        None => None,
    };

    let cooldown_ms = match cfg.cooldown.as_deref() {
        Some(raw) => {
            let dur = parse_duration(raw).map_err(|err| {
                ConfigError::invalid_config(format!(
                    "Rule '{}' invalid 'cooldown' duration: {}",
                    cfg.id, err.message
                ))
            })?;
            u64::try_from(dur.as_millis()).unwrap_or(u64::MAX)
        }
        None => DEFAULT_COOLDOWN_MS,
    };

    let max_gap_ms = match cfg.max_gap.as_deref() {
        Some(raw) => {
            let dur = parse_duration(raw).map_err(|err| {
                ConfigError::invalid_config(format!(
                    "Rule '{}' invalid 'max_gap' duration: {}",
                    cfg.id, err.message
                ))
            })?;
            u64::try_from(dur.as_millis()).unwrap_or(u64::MAX)
        }
        None => DEFAULT_MAX_GAP_MS,
    };

    let canonical_unit = canonicalize_unit(&cfg.unit).ok_or_else(|| {
        ConfigError::invalid_config(format!(
            "Rule '{}' uses unknown unit '{}'; expected a registered telemetry unit.",
            cfg.id,
            sanitize_message(&cfg.unit)
        ))
    })?;

    let value = match cfg.kind {
        RuleKind::Threshold => {
            if matches!(canonical_unit, "text" | "bool") {
                return Err(ConfigError::invalid_config(format!(
                    "Threshold rule '{}' cannot use non-numeric unit '{}'.",
                    cfg.id, canonical_unit
                )));
            }
            if KNOWN_NON_NUMERIC_FIELDS.contains(&cfg.field.as_str()) {
                return Err(ConfigError::invalid_config(format!(
                    "Threshold rule '{}' cannot target non-numeric field '{}'.",
                    cfg.id, cfg.field
                )));
            }
            let num = extract_finite_json_f64(&cfg.value).ok_or_else(|| {
                ConfigError::invalid_config(format!(
                    "Threshold rule '{}' requires a finite numeric value.",
                    cfg.id
                ))
            })?;
            RuleValue::Number(num)
        }
        RuleKind::Status => {
            if !matches!(cfg.op, RuleOp::Eq | RuleOp::Ne) {
                return Err(ConfigError::invalid_config(format!(
                    "Status rule '{}' only permits 'eq' or 'ne' operators.",
                    cfg.id
                )));
            }
            if KNOWN_NUMERIC_FIELDS.contains(&cfg.field.as_str()) {
                return Err(ConfigError::invalid_config(format!(
                    "Status rule '{}' cannot target numeric field '{}'.",
                    cfg.id, cfg.field
                )));
            }
            match &cfg.value {
                serde_json::Value::Bool(b) => {
                    if canonical_unit != "bool" {
                        return Err(ConfigError::invalid_config(format!(
                            "Boolean status rule '{}' must use unit 'bool'.",
                            cfg.id
                        )));
                    }
                    RuleValue::Bool(*b)
                }
                serde_json::Value::String(s) => {
                    if s.is_empty() || s.len() > 128 || s.chars().any(char::is_control) {
                        return Err(ConfigError::invalid_config(format!(
                            "Status rule '{}' requires a non-empty literal status string.",
                            cfg.id
                        )));
                    }
                    if canonical_unit != "text" {
                        return Err(ConfigError::invalid_config(format!(
                            "Text status rule '{}' must use unit 'status' or 'text'.",
                            cfg.id
                        )));
                    }
                    RuleValue::Text(s.clone())
                }
                _ => {
                    return Err(ConfigError::invalid_config(format!(
                        "Status rule '{}' requires a string or boolean enum value.",
                        cfg.id
                    )));
                }
            }
        }
        RuleKind::Slope => {
            if canonical_unit != "gib_per_min" {
                return Err(ConfigError::invalid_config(format!(
                    "Slope rule '{}' must use unit 'GiB/min' or 'gib_per_min'.",
                    cfg.id
                )));
            }
            if !glob.matches_leaf_tuple("L4", "mem", "oom_slope")
                && !glob.matches_leaf_tuple("L2", "mem", "val")
            {
                return Err(ConfigError::invalid_config(format!(
                    "Slope rule '{}' selector must target L4 mem oom_slope or L2 mem available_bytes.",
                    cfg.id
                )));
            }
            let num = extract_finite_json_f64(&cfg.value).ok_or_else(|| {
                ConfigError::invalid_config(format!(
                    "Slope rule '{}' requires a finite numeric value.",
                    cfg.id
                ))
            })?;
            RuleValue::Number(num)
        }
    };

    let definition_hash = compute_definition_hash(
        &cfg.id,
        &cfg.select,
        &cfg.field,
        cfg.kind,
        cfg.op,
        &value,
        canonical_unit,
        for_duration_ms,
        cooldown_ms,
        max_gap_ms,
    );

    Ok(Rule {
        id: cfg.id.clone(),
        name: sanitize_message(&cfg.name),
        select: cfg.select.clone(),
        glob,
        field: cfg.field.clone(),
        kind: cfg.kind,
        op: cfg.op,
        value,
        unit: canonical_unit.to_string(),
        for_duration_ms,
        cooldown_ms,
        max_gap_ms,
        definition_hash,
    })
}

/// Evaluates built-in degraded presets and explicit declarative `rules` against `frame`,
/// updating `state` in place and returning ordered state [`Transition`] events.
///
/// Built-in presets evaluate against already-collected values only (known offline hosts,
/// battery `< 10%`, GPU temperature `> 85°C`). Explicit rules evaluate per
/// `(fleet, host, entity, rule_id, definition_hash)` within the 1024-key bound.
/// Accepts `frame: &Frame`, `rules: &[Rule]`, and `state: &mut RuleState`.
/// Returns `Vec<Transition>` in deterministic order. Performs no I/O and cannot panic.
pub fn evaluate(frame: &Frame, rules: &[Rule], state: &mut RuleState) -> Vec<Transition> {
    let mut transitions = Vec::new();
    let mut warnings = Vec::new();
    let mut touched_keys: BTreeSet<RuleKey> = BTreeSet::new();
    let mut state_limit_warned = false;

    let frame_unix_ms = parse_utc_rfc3339_ms(&frame.at).unwrap_or(0);
    let watch_mono_ms = state.watch_mono_ms;

    // 1. Update scheduled 3-point slope history for persistent runs (one sample per host).
    if state.mode == StateMode::Persistent {
        let max_slope_gap_ms = rules
            .iter()
            .filter(|r| r.kind == RuleKind::Slope)
            .map(|r| r.max_gap_ms)
            .max()
            .unwrap_or(DEFAULT_MAX_GAP_MS);
        for host in &frame.hosts {
            let host_unix_ms = parse_utc_rfc3339_ms(&host.at).unwrap_or(frame_unix_ms);
            let avail_bytes = host.metrics.iter().find_map(|m| {
                let parts = split_hw_address(&m.address)?;
                if parts.layer == "L2"
                    && parts.noun == "mem"
                    && parts.entity == "agg"
                    && parts.sub_plane == "val"
                    && m.field == "available_bytes"
                {
                    metric_value_as_u64(m.value.as_ref()?)
                } else {
                    None
                }
            });
            if let Some(avail) = avail_bytes {
                let fleet = host
                    .metrics
                    .first()
                    .and_then(|m| split_hw_address(&m.address).map(|p| p.fleet.to_string()))
                    .unwrap_or_else(|| DEFAULT_FLEET.to_string());
                record_slope_sample(
                    state,
                    &fleet,
                    &host.id,
                    SlopeSample {
                        at_unix_ms: host_unix_ms,
                        boot_id: host.boot_id.clone(),
                        available_bytes: avail,
                    },
                    max_slope_gap_ms,
                );
            }
        }
    }

    // 2. Evaluate built-in degraded presets against already-collected values only.
    for host in &frame.hosts {
        let host_unix_ms = parse_utc_rfc3339_ms(&host.at).unwrap_or(frame_unix_ms);
        let fleet = host
            .metrics
            .first()
            .and_then(|m| split_hw_address(&m.address).map(|p| p.fleet.to_string()))
            .unwrap_or_else(|| DEFAULT_FLEET.to_string());

        // Preset 1: known offline host.
        {
            let def_hash = preset_def_hash(PRESET_HOST_OFFLINE_ID, "status==offline");
            let key = RuleKey {
                fleet: fleet.clone(),
                host: host.id.clone(),
                entity: "agg".to_string(),
                rule_id: PRESET_HOST_OFFLINE_ID.to_string(),
                definition_hash: def_hash,
            };
            let address = format!("hw:{fleet}:L4:health:{}:agg:status", host.id);
            let obs = match host.status {
                HostStatus::Offline => {
                    Observation::MatchTrue(MetricValue::Text("offline".to_string()))
                }
                HostStatus::Ok | HostStatus::Degraded => {
                    Observation::MatchFalse(MetricValue::Text("online".to_string()))
                }
                HostStatus::Skipped | HostStatus::Error => Observation::Unknown,
            };
            let is_relevant =
                matches!(obs, Observation::MatchTrue(_)) || state.entries.contains_key(&key);
            if is_relevant {
                touched_keys.insert(key.clone());
                apply_observation(
                    state,
                    EvalTarget {
                        key,
                        rule_name: "Host offline",
                        address,
                        unit: "status",
                        threshold: Some(MetricValue::Text("offline".to_string())),
                        for_duration_ms: None,
                        cooldown_ms: DEFAULT_COOLDOWN_MS,
                        max_gap_ms: DEFAULT_MAX_GAP_MS,
                    },
                    obs,
                    EvalClock {
                        unix_ms: host_unix_ms,
                        mono_ms: watch_mono_ms,
                        boot_id: host.boot_id.as_deref(),
                    },
                    &mut transitions,
                    &mut warnings,
                    &mut state_limit_warned,
                );
            }
        }

        // Preset 2: battery capacity < 10% (collected observations only).
        for m in &host.metrics {
            let Some(parts) = split_hw_address(&m.address) else {
                continue;
            };
            if parts.layer == "L2"
                && parts.noun == "battery"
                && parts.sub_plane == "val"
                && m.field == "capacity_pct"
            {
                let def_hash = preset_def_hash(PRESET_BATTERY_LOW_ID, "capacity_pct<10");
                let key = RuleKey {
                    fleet: parts.fleet.to_string(),
                    host: host.id.clone(),
                    entity: parts.entity.to_string(),
                    rule_id: PRESET_BATTERY_LOW_ID.to_string(),
                    definition_hash: def_hash,
                };
                let obs = match m.value.as_ref().and_then(metric_value_as_f64) {
                    Some(v) if v.is_finite() => {
                        if v < 10.0 {
                            Observation::MatchTrue(MetricValue::Float(v))
                        } else {
                            Observation::MatchFalse(MetricValue::Float(v))
                        }
                    }
                    _ => Observation::Unknown,
                };
                let is_relevant =
                    matches!(obs, Observation::MatchTrue(_)) || state.entries.contains_key(&key);
                if is_relevant {
                    touched_keys.insert(key.clone());
                    apply_observation(
                        state,
                        EvalTarget {
                            key,
                            rule_name: "Battery low",
                            address: m.address.clone(),
                            unit: "percent",
                            threshold: Some(MetricValue::Float(10.0)),
                            for_duration_ms: None,
                            cooldown_ms: DEFAULT_COOLDOWN_MS,
                            max_gap_ms: DEFAULT_MAX_GAP_MS,
                        },
                        obs,
                        EvalClock {
                            unix_ms: host_unix_ms,
                            mono_ms: watch_mono_ms,
                            boot_id: host.boot_id.as_deref(),
                        },
                        &mut transitions,
                        &mut warnings,
                        &mut state_limit_warned,
                    );
                }
            }

            // Preset 3: GPU temperature > 85°C (collected observations only).
            if parts.layer == "L2"
                && parts.noun == "gpu"
                && parts.sub_plane == "val"
                && m.field == "temp_c"
            {
                let def_hash = preset_def_hash(PRESET_GPU_HOT_ID, "temp_c>85");
                let key = RuleKey {
                    fleet: parts.fleet.to_string(),
                    host: host.id.clone(),
                    entity: parts.entity.to_string(),
                    rule_id: PRESET_GPU_HOT_ID.to_string(),
                    definition_hash: def_hash,
                };
                let obs = match m.value.as_ref().and_then(metric_value_as_f64) {
                    Some(v) if v.is_finite() => {
                        if v > 85.0 {
                            Observation::MatchTrue(MetricValue::Float(v))
                        } else {
                            Observation::MatchFalse(MetricValue::Float(v))
                        }
                    }
                    _ => Observation::Unknown,
                };
                let is_relevant =
                    matches!(obs, Observation::MatchTrue(_)) || state.entries.contains_key(&key);
                if is_relevant {
                    touched_keys.insert(key.clone());
                    apply_observation(
                        state,
                        EvalTarget {
                            key,
                            rule_name: "GPU temperature high",
                            address: m.address.clone(),
                            unit: "celsius",
                            threshold: Some(MetricValue::Float(85.0)),
                            for_duration_ms: None,
                            cooldown_ms: DEFAULT_COOLDOWN_MS,
                            max_gap_ms: DEFAULT_MAX_GAP_MS,
                        },
                        obs,
                        EvalClock {
                            unix_ms: host_unix_ms,
                            mono_ms: watch_mono_ms,
                            boot_id: host.boot_id.as_deref(),
                        },
                        &mut transitions,
                        &mut warnings,
                        &mut state_limit_warned,
                    );
                }
            }
        }
    }

    // 3. Prune obsolete definition hashes for active explicit rule IDs so rule edits reset cleanly.
    if !rules.is_empty() {
        let current_defs: BTreeMap<&str, &str> = rules
            .iter()
            .map(|r| (r.id.as_str(), r.definition_hash.as_str()))
            .collect();
        state
            .entries
            .retain(|k, _| match current_defs.get(k.rule_id.as_str()) {
                Some(&expected_hash) => k.definition_hash == expected_hash,
                None => true,
            });
    }

    // 4. Evaluate explicit declarative rules in deterministic sorted order.
    let mut sorted_rules: Vec<&Rule> = rules.iter().collect();
    sorted_rules.sort_by(|a, b| a.id.cmp(&b.id));

    for rule in &sorted_rules {
        // Stateless one-shot: sustained and slope rules cannot build continuity; label insufficient.
        if state.mode == StateMode::Stateless
            && (!rule.is_immediate() || rule.kind == RuleKind::Slope)
        {
            let has_available_slope = rule.kind == RuleKind::Slope
                && frame.hosts.iter().any(|h| {
                    h.metrics
                        .iter()
                        .any(|m| m.value.is_some() && metric_matches_rule_address(m, rule))
                });
            if !rule.is_immediate() || !has_available_slope {
                warnings.push(FrameWarning {
                    code: "insufficient_samples".to_string(),
                    message: sanitize_message(&format!(
                        "Rule '{}' requires stateful continuity (--watch or --state-file) and was skipped as insufficient_samples.",
                        rule.id
                    )),
                    host: None,
                });
                continue;
            }
        }

        let frame_default_fleet = frame
            .hosts
            .iter()
            .flat_map(|h| h.metrics.iter())
            .find_map(|m| split_hw_address(&m.address).map(|p| p.fleet.to_string()))
            .unwrap_or_else(|| DEFAULT_FLEET.to_string());

        for host in &frame.hosts {
            let host_unix_ms = parse_utc_rfc3339_ms(&host.at).unwrap_or(frame_unix_ms);
            let fleet = host
                .metrics
                .first()
                .and_then(|m| split_hw_address(&m.address).map(|p| p.fleet.to_string()))
                .unwrap_or_else(|| frame_default_fleet.clone());

            if rule.kind == RuleKind::Slope {
                // Honor the rule's fleet/host selector BEFORE reading or computing slope!
                if !rule
                    .glob
                    .matches_metric(&fleet, "L4", "mem", &host.id, "agg", "oom_slope")
                {
                    continue;
                }
                // Prefer observed L4 oom_slope from watch Ring; otherwise compute from 3 persisted samples.
                let slope_metric = host.metrics.iter().find(|m| {
                    let Some(parts) = split_hw_address(&m.address) else {
                        return false;
                    };
                    parts.layer == "L4"
                        && parts.noun == "mem"
                        && parts.sub_plane == "oom_slope"
                        && m.field == "oom_slope"
                        && metric_matches_rule_address(m, rule)
                });

                let address = slope_metric
                    .map(|m| m.address.clone())
                    .unwrap_or_else(|| format!("hw:{fleet}:L4:mem:{}:agg:oom_slope", host.id));

                let slope_val = slope_metric
                    .and_then(|m| m.value.as_ref().and_then(metric_value_as_f64))
                    .filter(|v| v.is_finite())
                    .or_else(|| {
                        if state.mode == StateMode::Persistent {
                            compute_scheduled_slope(state, &fleet, &host.id, rule.max_gap_ms)
                        } else {
                            None
                        }
                    });

                let key = RuleKey {
                    fleet: fleet.clone(),
                    host: host.id.clone(),
                    entity: "agg".to_string(),
                    rule_id: rule.id.clone(),
                    definition_hash: rule.definition_hash.clone(),
                };
                let obs = match slope_val {
                    Some(v) => eval_rule_number(rule.op, v, &rule.value),
                    None => Observation::Unknown,
                };
                let is_relevant =
                    !matches!(obs, Observation::Unknown) || state.entries.contains_key(&key);
                if is_relevant {
                    touched_keys.insert(key.clone());
                    apply_observation(
                        state,
                        EvalTarget {
                            key,
                            rule_name: &rule.name,
                            address,
                            unit: &rule.unit,
                            threshold: Some(rule.value.to_metric_value()),
                            for_duration_ms: rule.for_duration_ms,
                            cooldown_ms: rule.cooldown_ms,
                            max_gap_ms: rule.max_gap_ms,
                        },
                        obs,
                        EvalClock {
                            unix_ms: host_unix_ms,
                            mono_ms: watch_mono_ms,
                            boot_id: host.boot_id.as_deref(),
                        },
                        &mut transitions,
                        &mut warnings,
                        &mut state_limit_warned,
                    );
                }
                continue;
            }

            // Threshold / Status rules: evaluate each matching metric entry in sorted order.
            for m in &host.metrics {
                if !metric_matches_rule_address(m, rule) {
                    continue;
                }
                let Some(parts) = split_hw_address(&m.address) else {
                    continue;
                };
                let key = RuleKey {
                    fleet: parts.fleet.to_string(),
                    host: host.id.clone(),
                    entity: parts.entity.to_string(),
                    rule_id: rule.id.clone(),
                    definition_hash: rule.definition_hash.clone(),
                };
                let obs = evaluate_metric_against_rule(m, rule);
                touched_keys.insert(key.clone());
                apply_observation(
                    state,
                    EvalTarget {
                        key,
                        rule_name: &rule.name,
                        address: m.address.clone(),
                        unit: &rule.unit,
                        threshold: Some(rule.value.to_metric_value()),
                        for_duration_ms: rule.for_duration_ms,
                        cooldown_ms: rule.cooldown_ms,
                        max_gap_ms: rule.max_gap_ms,
                    },
                    obs,
                    EvalClock {
                        unix_ms: host_unix_ms,
                        mono_ms: watch_mono_ms,
                        boot_id: host.boot_id.as_deref(),
                    },
                    &mut transitions,
                    &mut warnings,
                    &mut state_limit_warned,
                );
            }
        }
    }

    // 5. Any previously tracked keys not observed in this frame receive `Unknown`
    //    (breaks pending continuity; preserves active firing as stale without synthetic recovery).
    let missing_keys: Vec<RuleKey> = state
        .entries
        .keys()
        .filter(|k| !touched_keys.contains(*k))
        .cloned()
        .collect();
    for key in missing_keys {
        let host_meta = frame.hosts.iter().find(|h| h.id == key.host);
        let obs_unix_ms = host_meta
            .and_then(|h| parse_utc_rfc3339_ms(&h.at))
            .unwrap_or(frame_unix_ms);
        let boot_id = host_meta.and_then(|h| h.boot_id.as_deref());
        let (rule_name, address, unit, threshold, for_ms, cooldown_ms, max_gap_ms) =
            if let Some(existing) = state.entries.get(&key) {
                let matching_rule = sorted_rules.iter().find(|r| r.id == key.rule_id);
                (
                    existing.rule_name.clone(),
                    existing.address.clone(),
                    existing.unit.clone(),
                    existing.threshold.clone(),
                    matching_rule.and_then(|r| r.for_duration_ms),
                    matching_rule
                        .map(|r| r.cooldown_ms)
                        .unwrap_or(DEFAULT_COOLDOWN_MS),
                    matching_rule
                        .map(|r| r.max_gap_ms)
                        .unwrap_or(DEFAULT_MAX_GAP_MS),
                )
            } else {
                continue;
            };
        apply_observation(
            state,
            EvalTarget {
                key,
                rule_name: &rule_name,
                address,
                unit: &unit,
                threshold,
                for_duration_ms: for_ms,
                cooldown_ms,
                max_gap_ms,
            },
            Observation::Unknown,
            EvalClock {
                unix_ms: obs_unix_ms,
                mono_ms: watch_mono_ms,
                boot_id,
            },
            &mut transitions,
            &mut warnings,
            &mut state_limit_warned,
        );
    }

    // 6. Collect active firing alerts in deterministic order.
    let mut active_alerts: Vec<AlertEntry> = state
        .entries
        .values()
        .filter_map(|e| e.to_active_alert(&frame.at))
        .collect();
    active_alerts.sort_by(|a, b| {
        a.host
            .cmp(&b.host)
            .then_with(|| a.rule_id.cmp(&b.rule_id))
            .then_with(|| a.address.cmp(&b.address))
    });

    state.last_active_alerts = active_alerts;
    state.last_warnings = warnings;
    transitions
}

/// Evaluates rules against `eval_frame`, applies active alerts and warnings onto `out_frame`,
/// and returns emitted [`Transition`] events.
///
/// Using separate `eval_frame` and `out_frame` allows `--select` to narrow visible metrics while
/// rules still evaluate against collected hidden dependencies.
/// Accepts `eval_frame: &Frame`, `out_frame: &mut Frame`, `rules: &[Rule]`, and `state: &mut RuleState`.
/// Returns `Vec<Transition>`. Performs no I/O and cannot panic.
pub fn evaluate_and_apply(
    eval_frame: &Frame,
    out_frame: &mut Frame,
    rules: &[Rule],
    state: &mut RuleState,
) -> Vec<Transition> {
    let transitions = evaluate(eval_frame, rules, state);
    if !state.last_warnings.is_empty() {
        out_frame
            .warnings
            .extend(state.last_warnings.iter().cloned());
    }
    out_frame.apply_active_alerts(state.active_alerts().to_vec());
    transitions
}

/// Single observation outcome for one rule key on the current frame.
#[derive(Debug, Clone)]
enum Observation {
    MatchTrue(MetricValue),
    MatchFalse(MetricValue),
    Unknown,
}

/// Descriptor for applying one [`Observation`] to a [`RuleKey`] in [`RuleState`].
struct EvalTarget<'a> {
    key: RuleKey,
    rule_name: &'a str,
    address: String,
    unit: &'a str,
    threshold: Option<MetricValue>,
    for_duration_ms: Option<u64>,
    cooldown_ms: u64,
    max_gap_ms: u64,
}

/// Clock and boot identity snapshot for the current observation.
#[derive(Clone, Copy)]
struct EvalClock<'a> {
    unix_ms: u64,
    mono_ms: Option<u64>,
    boot_id: Option<&'a str>,
}

/// Applies one [`Observation`] to `state`, enforcing continuity resets, `for:` onset, `stale`
/// preservation, single-shot resolution, and repeat notification `cooldown`.
#[allow(clippy::too_many_arguments)]
fn apply_observation(
    state: &mut RuleState,
    target: EvalTarget<'_>,
    obs: Observation,
    clock: EvalClock<'_>,
    transitions: &mut Vec<Transition>,
    warnings: &mut Vec<FrameWarning>,
    state_limit_warned: &mut bool,
) {
    let exists = state.entries.contains_key(&target.key);
    if !exists {
        // Avoid consuming state-key slots for non-matching stateless entries.
        if state.mode == StateMode::Stateless && !matches!(obs, Observation::MatchTrue(_)) {
            return;
        }
        if state.entries.len() >= MAX_STATE_KEYS {
            if !*state_limit_warned {
                *state_limit_warned = true;
                warnings.push(FrameWarning {
                    code: "rule_state_limit_exceeded".to_string(),
                    message: format!(
                        "Expanded rule state reached the maximum limit of {MAX_STATE_KEYS} keys; additional keys were ignored."
                    ),
                    host: Some(target.key.host.clone()),
                });
            }
            return;
        }
        state.entries.insert(
            target.key.clone(),
            EntryState::new(
                target.key.clone(),
                target.rule_name.to_string(),
                target.address.clone(),
                target.unit.to_string(),
                target.threshold.clone(),
            ),
        );
    }

    let entry = state
        .entries
        .get_mut(&target.key)
        .expect("entry inserted above");
    entry.rule_name = target.rule_name.to_string();
    entry.address = target.address.clone();
    entry.unit = target.unit.to_string();
    entry.threshold = target.threshold.clone();

    let now_rfc3339 = format_utc_rfc3339(clock.unix_ms);

    // Stateless mode: evaluate immediate matches as fresh firing events; never retain prior state.
    if state.mode == StateMode::Stateless {
        match obs {
            Observation::MatchTrue(val) if target.for_duration_ms.is_none() => {
                let event_id =
                    compute_transition_id(&target.key, TransitionState::Firing, clock.unix_ms);
                entry.firing = true;
                entry.stale = false;
                entry.firing_since_unix_ms = Some(clock.unix_ms);
                entry.last_observed_unix_ms = Some(clock.unix_ms);
                entry.last_valid_value = Some(val.clone());
                entry.active_alert_id = Some(event_id.clone());
                entry.last_transition_id = Some(event_id.clone());
                transitions.push(Transition {
                    id: event_id,
                    rule_id: target.key.rule_id.clone(),
                    name: target.rule_name.to_string(),
                    fleet: target.key.fleet.clone(),
                    host: target.key.host.clone(),
                    address: target.address,
                    state: TransitionState::Firing,
                    at: now_rfc3339,
                    at_unix_ms: clock.unix_ms,
                    observed: Some(val),
                    threshold: target.threshold,
                    unit: target.unit.to_string(),
                    stale: false,
                    suppressed_by_cooldown: false,
                });
            }
            _ => {
                entry.firing = false;
                entry.stale = false;
            }
        }
        return;
    }

    // Stateful mode (`Watch` or `Persistent`): check reboot, clock reversal, and continuity gap.
    let rebooted = match (entry.boot_id.as_deref(), clock.boot_id) {
        (Some(prev), Some(curr)) => prev != curr,
        _ => false,
    };

    let clock_reversed = match state.mode {
        StateMode::Watch { .. } => match (entry.last_observed_mono_ms, clock.mono_ms) {
            (Some(prev), Some(curr)) => curr < prev,
            _ => match entry.last_observed_unix_ms {
                Some(prev) => clock.unix_ms < prev,
                None => false,
            },
        },
        StateMode::Persistent => match entry.last_observed_unix_ms {
            Some(prev) => clock.unix_ms < prev,
            None => false,
        },
        StateMode::Stateless => false,
    };

    if rebooted || clock_reversed {
        entry.reset_continuity();
    }

    if let Some(curr_boot) = clock.boot_id {
        entry.boot_id = Some(curr_boot.to_string());
    }

    // Gap limit: Watch allows `2 * interval` (or max_gap), Persistent allows `rule.max_gap`.
    let gap_limit_ms = match state.mode {
        StateMode::Watch { interval_ms } => interval_ms.saturating_mul(2).max(1),
        StateMode::Persistent => target.max_gap_ms,
        StateMode::Stateless => u64::MAX,
    };

    let gap_exceeded = match state.mode {
        StateMode::Watch { .. } => match (entry.last_observed_mono_ms, clock.mono_ms) {
            (Some(prev), Some(curr)) => curr.saturating_sub(prev) > gap_limit_ms,
            _ => match entry.last_observed_unix_ms {
                Some(prev) => clock.unix_ms.saturating_sub(prev) > gap_limit_ms,
                None => false,
            },
        },
        StateMode::Persistent => match entry.last_observed_unix_ms {
            Some(prev) => clock.unix_ms.saturating_sub(prev) > gap_limit_ms,
            None => false,
        },
        StateMode::Stateless => false,
    };

    if gap_exceeded {
        // Gap breaks pending continuity; preserve prior firing as stale without synthetic recovery.
        entry.pending_since_unix_ms = None;
        entry.pending_since_mono_ms = None;
        if entry.firing {
            entry.stale = true;
        }
    }

    match obs {
        Observation::MatchTrue(val) => {
            entry.last_observed_unix_ms = Some(clock.unix_ms);
            entry.last_observed_mono_ms = clock.mono_ms;
            entry.last_valid_value = Some(val.clone());

            if entry.firing {
                // Already firing: clear stale flag and retain active alert without emitting duplicates.
                entry.stale = false;
                return;
            }

            let should_fire = match target.for_duration_ms {
                None => true,
                Some(required_ms) => {
                    let onset_elapsed = match state.mode {
                        StateMode::Watch { .. } => {
                            if let (Some(since_mono), Some(curr_mono)) =
                                (entry.pending_since_mono_ms, clock.mono_ms)
                            {
                                Some(curr_mono.saturating_sub(since_mono))
                            } else {
                                entry
                                    .pending_since_unix_ms
                                    .map(|since| clock.unix_ms.saturating_sub(since))
                            }
                        }
                        StateMode::Persistent => entry
                            .pending_since_unix_ms
                            .map(|since| clock.unix_ms.saturating_sub(since)),
                        StateMode::Stateless => None,
                    };

                    match onset_elapsed {
                        Some(elapsed) => elapsed >= required_ms,
                        None => {
                            entry.pending_since_unix_ms = Some(clock.unix_ms);
                            entry.pending_since_mono_ms = clock.mono_ms;
                            false
                        }
                    }
                }
            };

            if should_fire {
                let suppressed = is_within_cooldown(state.mode, entry, clock, target.cooldown_ms);
                let event_id =
                    compute_transition_id(&target.key, TransitionState::Firing, clock.unix_ms);
                entry.pending_since_unix_ms = None;
                entry.pending_since_mono_ms = None;
                entry.firing = true;
                entry.stale = false;
                entry.firing_since_unix_ms = Some(clock.unix_ms);
                entry.active_alert_id = Some(event_id.clone());
                entry.last_transition_id = Some(event_id.clone());
                if !suppressed {
                    entry.last_notified_unix_ms = Some(clock.unix_ms);
                    entry.last_notified_mono_ms = clock.mono_ms;
                }
                transitions.push(Transition {
                    id: event_id,
                    rule_id: target.key.rule_id.clone(),
                    name: target.rule_name.to_string(),
                    fleet: target.key.fleet.clone(),
                    host: target.key.host.clone(),
                    address: target.address,
                    state: TransitionState::Firing,
                    at: now_rfc3339,
                    at_unix_ms: clock.unix_ms,
                    observed: Some(val),
                    threshold: target.threshold,
                    unit: target.unit.to_string(),
                    stale: false,
                    suppressed_by_cooldown: suppressed,
                });
            }
        }
        Observation::MatchFalse(val) => {
            entry.last_observed_unix_ms = Some(clock.unix_ms);
            entry.last_observed_mono_ms = clock.mono_ms;
            entry.last_valid_value = Some(val.clone());
            entry.pending_since_unix_ms = None;
            entry.pending_since_mono_ms = None;

            if entry.firing {
                let event_id =
                    compute_transition_id(&target.key, TransitionState::Resolved, clock.unix_ms);
                entry.firing = false;
                entry.stale = false;
                entry.firing_since_unix_ms = None;
                entry.active_alert_id = None;
                entry.last_transition_id = Some(event_id.clone());
                transitions.push(Transition {
                    id: event_id,
                    rule_id: target.key.rule_id.clone(),
                    name: target.rule_name.to_string(),
                    fleet: target.key.fleet.clone(),
                    host: target.key.host.clone(),
                    address: target.address,
                    state: TransitionState::Resolved,
                    at: now_rfc3339,
                    at_unix_ms: clock.unix_ms,
                    observed: Some(val),
                    threshold: target.threshold,
                    unit: target.unit.to_string(),
                    stale: false,
                    // Cooldown never suppresses recovery transitions.
                    suppressed_by_cooldown: false,
                });
            }
        }
        Observation::Unknown => {
            // Unknown breaks pending continuity; preserves prior firing as stale without synthetic recovery.
            entry.pending_since_unix_ms = None;
            entry.pending_since_mono_ms = None;
            if entry.firing {
                entry.stale = true;
            }
        }
    }
}

/// Checks whether a newly firing transition falls within the rule's repeat notification `cooldown`.
///
/// Accepts `mode`, `entry`, `clock`, and `cooldown_ms`. Returns `true` when within cooldown.
fn is_within_cooldown(
    mode: StateMode,
    entry: &EntryState,
    clock: EvalClock<'_>,
    cooldown_ms: u64,
) -> bool {
    if cooldown_ms == 0 {
        return false;
    }
    let elapsed = match mode {
        StateMode::Watch { .. } => {
            if let (Some(prev_mono), Some(curr_mono)) = (entry.last_notified_mono_ms, clock.mono_ms)
            {
                Some(curr_mono.saturating_sub(prev_mono))
            } else {
                entry
                    .last_notified_unix_ms
                    .map(|prev| clock.unix_ms.saturating_sub(prev))
            }
        }
        StateMode::Persistent => entry
            .last_notified_unix_ms
            .map(|prev| clock.unix_ms.saturating_sub(prev)),
        StateMode::Stateless => None,
    };
    elapsed.is_some_and(|dt| dt < cooldown_ms)
}

/// Records one scheduled available-memory sample into `state.slope_samples`, enforcing reboot,
/// clock-reversal, and `max_gap_ms` continuity resets and retaining at most 3 points.
fn record_slope_sample(
    state: &mut RuleState,
    fleet: &str,
    host: &str,
    sample: SlopeSample,
    max_gap_ms: u64,
) {
    let key = (fleet.to_string(), host.to_string());
    let series = state.slope_samples.entry(key).or_default();

    if let Some(last) = series.last() {
        let reboot = match (last.boot_id.as_deref(), sample.boot_id.as_deref()) {
            (Some(a), Some(b)) => a != b,
            _ => false,
        };
        let reversal_or_dup = sample.at_unix_ms <= last.at_unix_ms;
        let gap = sample.at_unix_ms.saturating_sub(last.at_unix_ms) > max_gap_ms;
        if reboot || reversal_or_dup || gap {
            series.clear();
        }
    }

    series.push(sample);
    if series.len() > MAX_SLOPE_SAMPLES {
        let excess = series.len() - MAX_SLOPE_SAMPLES;
        series.drain(0..excess);
    }
}

/// Computes negative OLS depletion slope (`GiB/min`, positive for depletion) from 3 persisted samples.
///
/// Accepts `state`, `fleet`, `host`, and `max_gap_ms`. Returns `Some(slope_gib_per_min)` when
/// 3 contiguous same-boot points with positive elapsed span exist within `max_gap_ms`, else `None`.
fn compute_scheduled_slope(
    state: &RuleState,
    fleet: &str,
    host: &str,
    max_gap_ms: u64,
) -> Option<f64> {
    let series = state
        .slope_samples
        .get(&(fleet.to_string(), host.to_string()))?;
    if series.len() < MAX_SLOPE_SAMPLES {
        return None;
    }
    let pts = &series[series.len() - MAX_SLOPE_SAMPLES..];
    for pair in pts.windows(2) {
        let a = &pair[0];
        let b = &pair[1];
        if b.at_unix_ms <= a.at_unix_ms {
            return None;
        }
        if b.at_unix_ms - a.at_unix_ms > max_gap_ms {
            return None;
        }
        if let (Some(ba), Some(bb)) = (a.boot_id.as_deref(), b.boot_id.as_deref())
            && ba != bb
        {
            return None;
        }
    }

    let t0 = pts[0].at_unix_ms;
    let nf = pts.len() as f64;
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    for p in pts {
        sum_x += (p.at_unix_ms - t0) as f64 / 60_000.0;
        sum_y += (p.available_bytes as f64) / GIB_F64;
    }
    let mean_x = sum_x / nf;
    let mean_y = sum_y / nf;
    let mut sxx = 0.0_f64;
    let mut sxy = 0.0_f64;
    for p in pts {
        let dx = ((p.at_unix_ms - t0) as f64 / 60_000.0) - mean_x;
        let dy = ((p.available_bytes as f64) / GIB_F64) - mean_y;
        sxx += dx * dx;
        sxy += dx * dy;
    }
    if !sxx.is_finite() || sxx <= 0.0 || !sxy.is_finite() {
        return None;
    }
    let slope = sxy / sxx;
    let oom_slope = if slope == 0.0 { 0.0 } else { -slope };
    oom_slope.is_finite().then_some(oom_slope)
}

/// Checks whether a [`MetricEntry`] address, field, and unit match `rule` (never matching L3/L5/L4 alerts).
fn metric_matches_rule_address(metric: &MetricEntry, rule: &Rule) -> bool {
    if metric.field != rule.field {
        return false;
    }
    let Some(parts) = split_hw_address(&metric.address) else {
        return false;
    };
    // Prevent self-reference or internal summary evaluation even under wildcards.
    if matches!(parts.layer, "L3" | "L5") {
        return false;
    }
    if parts.layer == "L4" && matches!(parts.noun, "health" | "alert") {
        return false;
    }
    if !rule.glob.matches_metric(
        parts.fleet,
        parts.layer,
        parts.noun,
        parts.host,
        parts.entity,
        parts.sub_plane,
    ) {
        return false;
    }
    canonicalize_unit(&metric.unit).is_some_and(|u| u == rule.unit)
}

/// Evaluates one matched [`MetricEntry`] against `rule` into an [`Observation`].
fn evaluate_metric_against_rule(metric: &MetricEntry, rule: &Rule) -> Observation {
    let Some(val) = metric.value.as_ref() else {
        return Observation::Unknown;
    };
    match rule.kind {
        RuleKind::Threshold | RuleKind::Slope => {
            let Some(obs_num) = metric_value_as_f64(val) else {
                return Observation::Unknown;
            };
            if !obs_num.is_finite() {
                return Observation::Unknown;
            }
            eval_rule_number(rule.op, obs_num, &rule.value)
        }
        RuleKind::Status => match (&rule.value, val) {
            (RuleValue::Bool(target), MetricValue::Bool(actual)) => {
                let matched = match rule.op {
                    RuleOp::Eq => actual == target,
                    RuleOp::Ne => actual != target,
                    _ => false,
                };
                if matched {
                    Observation::MatchTrue(MetricValue::Bool(*actual))
                } else {
                    Observation::MatchFalse(MetricValue::Bool(*actual))
                }
            }
            (RuleValue::Text(target), MetricValue::Text(actual)) => {
                let matched = match rule.op {
                    RuleOp::Eq => actual == target,
                    RuleOp::Ne => actual != target,
                    _ => false,
                };
                if matched {
                    Observation::MatchTrue(MetricValue::Text(actual.clone()))
                } else {
                    Observation::MatchFalse(MetricValue::Text(actual.clone()))
                }
            }
            _ => Observation::Unknown,
        },
    }
}

/// Compares a finite observed `f64` against a numeric [`RuleValue`] using `op`.
fn eval_rule_number(op: RuleOp, actual: f64, target: &RuleValue) -> Observation {
    let RuleValue::Number(threshold) = *target else {
        return Observation::Unknown;
    };
    let norm = if actual == 0.0 { 0.0 } else { actual };
    let matched = match op {
        RuleOp::Lt => norm < threshold,
        RuleOp::Le => norm <= threshold,
        RuleOp::Eq => (norm - threshold).abs() <= f64::EPSILON * threshold.abs().max(1.0),
        RuleOp::Ne => (norm - threshold).abs() > f64::EPSILON * threshold.abs().max(1.0),
        RuleOp::Ge => norm >= threshold,
        RuleOp::Gt => norm > threshold,
    };
    if matched {
        Observation::MatchTrue(MetricValue::Float(norm))
    } else {
        Observation::MatchFalse(MetricValue::Float(norm))
    }
}

/// Parsed 7-segment `hw:` address slices.
struct HwAddressParts<'a> {
    fleet: &'a str,
    layer: &'a str,
    noun: &'a str,
    host: &'a str,
    entity: &'a str,
    sub_plane: &'a str,
}

/// Splits a canonical 7-segment `hw:<fleet>:<layer>:<noun>:<host>:<entity>:<sub_plane>` address.
fn split_hw_address(address: &str) -> Option<HwAddressParts<'_>> {
    let mut iter = address.split(':');
    if iter.next()? != "hw" {
        return None;
    }
    let fleet = iter.next()?;
    let layer = iter.next()?;
    let noun = iter.next()?;
    let host = iter.next()?;
    let entity = iter.next()?;
    let sub_plane = iter.next()?;
    if iter.next().is_some() {
        return None;
    }
    Some(HwAddressParts {
        fleet,
        layer,
        noun,
        host,
        entity,
        sub_plane,
    })
}

/// Extracts a finite `f64` from a JSON number value.
fn extract_finite_json_f64(val: &serde_json::Value) -> Option<f64> {
    val.as_f64().filter(|v| v.is_finite())
}

/// Extracts a finite numeric `f64` from a [`MetricValue`].
fn metric_value_as_f64(val: &MetricValue) -> Option<f64> {
    match val {
        MetricValue::Float(f) if f.is_finite() => Some(*f),
        MetricValue::Uint(u) => Some(*u as f64),
        MetricValue::Int(i) => Some(*i as f64),
        MetricValue::Bool(_) | MetricValue::Text(_) | MetricValue::Float(_) => None,
    }
}

/// Extracts an unsigned integer byte count from a [`MetricValue`].
fn metric_value_as_u64(val: &MetricValue) -> Option<u64> {
    match val {
        MetricValue::Uint(u) => Some(*u),
        MetricValue::Int(i) if *i >= 0 => Some(*i as u64),
        _ => None,
    }
}

/// Validates a user rule ID (`[A-Za-z0-9][A-Za-z0-9._-]{0,62}`, disallowing reserved `preset:` prefix).
fn is_valid_rule_id(id: &str) -> bool {
    if id.is_empty() || id.len() > 63 || id.starts_with("preset:") {
        return false;
    }
    let bytes = id.as_bytes();
    bytes[0].is_ascii_alphanumeric()
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Validates a metric field identifier (`^[A-Za-z_][A-Za-z0-9_]{0,63}$`).
fn is_valid_field_name(field: &str) -> bool {
    let bytes = field.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 {
        return false;
    }
    (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Computes a deterministic 32-hex-char definition hash for a compiled rule.
#[allow(clippy::too_many_arguments)]
fn compute_definition_hash(
    id: &str,
    select: &str,
    field: &str,
    kind: RuleKind,
    op: RuleOp,
    value: &RuleValue,
    unit: &str,
    for_duration_ms: Option<u64>,
    cooldown_ms: u64,
    max_gap_ms: u64,
) -> String {
    let canonical = format!(
        "v1|id={id}|select={select}|field={field}|kind={}|op={}|val={}|unit={unit}|for={:?}|cd={cooldown_ms}|gap={max_gap_ms}",
        kind.as_str(),
        op.as_str(),
        value.canonical_repr(),
        for_duration_ms
    );
    sha256_hex(canonical.as_bytes())[..32].to_string()
}

/// Computes a deterministic 32-hex-char definition hash for a built-in preset rule.
fn preset_def_hash(preset_id: &str, expr: &str) -> String {
    let canonical = format!("preset-v1|{preset_id}|{expr}");
    sha256_hex(canonical.as_bytes())[..32].to_string()
}

/// Computes a safe deterministic transition event ID (`evt-<24-hex-chars>`) for idempotent replay.
fn compute_transition_id(key: &RuleKey, state: TransitionState, at_unix_ms: u64) -> String {
    let canonical = format!(
        "evt-v1|{}|{}|{}|{}|{}|{}|{}",
        key.fleet,
        key.host,
        key.entity,
        key.rule_id,
        key.definition_hash,
        state.as_str(),
        at_unix_ms
    );
    format!("evt-{}", &sha256_hex(canonical.as_bytes())[..24])
}

/// Pure-Rust FIPS 180-4 SHA-256 returning 64 lowercase hex characters (zero external dependencies).
///
/// Accepts `data: &[u8]`. Returns 64-byte lowercase hexadecimal digest `String`. Cannot fail.
pub(crate) fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for word in h {
        for byte in word.to_be_bytes() {
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sysinfo::frame::{
        CollectorKind, FrameKind, HostFrame, MetricSource, SCHEMA_NAME, SCHEMA_VERSION,
    };

    /// Helper creating a single-host [`Frame`] at `unix_ms` with custom `status`, `boot_id`, and metrics.
    fn make_frame(
        unix_ms: u64,
        status: HostStatus,
        boot_id: Option<&str>,
        metrics: Vec<MetricEntry>,
    ) -> Frame {
        let at = format_utc_rfc3339(unix_ms);
        Frame {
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
                status,
                at,
                boot_id: boot_id.map(ToString::to_string),
                elapsed_ms: 2,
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

    /// Helper creating one available [`MetricEntry`].
    fn metric(
        address: &str,
        field: &str,
        value: Option<MetricValue>,
        unit: &str,
        at_ms: u64,
    ) -> MetricEntry {
        MetricEntry {
            address: address.to_string(),
            field: field.to_string(),
            value: value.clone(),
            unit: unit.to_string(),
            unavailable: if value.is_none() {
                Some("sensor_timeout".to_string())
            } else {
                None
            },
            source: MetricSource {
                provider: "fixture".to_string(),
                class: "observed".to_string(),
                scope: None,
                at: format_utc_rfc3339(at_ms),
                elapsed_ms: Some(1),
                sample_count: 1,
                estimated: false,
                partial: false,
            },
        }
    }

    /// Verifies `SI-V-09`: 128 rules accepted, 129 rejected, XOR `immediate`/`for`, `status` op restriction, and self-reference rejection.
    #[test]
    fn rule_compilation_limits_and_validation() {
        let mk_cfg = |idx: usize| RuleConfig {
            id: format!("rule-{idx:03}"),
            name: format!("Rule {idx}"),
            select: "hw:*:L2:temp:*:*:val".to_string(),
            field: "temp_c".to_string(),
            kind: RuleKind::Threshold,
            op: RuleOp::Gt,
            value: serde_json::json!(85.0),
            unit: "C".to_string(),
            immediate: Some(true),
            for_duration: None,
            cooldown: Some("15m".to_string()),
            max_gap: None,
        };

        let rules_128: Vec<RuleConfig> = (0..128).map(mk_cfg).collect();
        assert_eq!(
            compile_rules(&rules_128).expect("128 rules valid").len(),
            128
        );

        let rules_129: Vec<RuleConfig> = (0..129).map(mk_cfg).collect();
        let err = compile_rules(&rules_129).expect_err("129 rules must fail");
        assert_eq!(err.exit_code(), 1);

        // Both immediate: true and for: "2m" -> rejected.
        let mut both = mk_cfg(0);
        both.for_duration = Some("2m".to_string());
        assert!(compile_rules(&[both]).is_err());

        // Neither immediate nor for -> rejected.
        let mut neither = mk_cfg(0);
        neither.immediate = None;
        assert!(compile_rules(&[neither]).is_err());

        // Status rule with `gt` -> rejected; with `eq` and `bool` -> accepted.
        let bad_status = RuleConfig {
            id: "pcie-narrow".to_string(),
            name: "PCIe narrowed".to_string(),
            select: "hw:*:L1:gpu:*:*:meta".to_string(),
            field: "pcie_narrowed".to_string(),
            kind: RuleKind::Status,
            op: RuleOp::Gt,
            value: serde_json::json!(true),
            unit: "bool".to_string(),
            immediate: Some(true),
            for_duration: None,
            cooldown: None,
            max_gap: None,
        };
        assert!(compile_rules(std::slice::from_ref(&bad_status)).is_err());

        let mut good_status = bad_status;
        good_status.op = RuleOp::Eq;
        assert!(compile_rules(&[good_status]).is_ok());

        // Self-reference to L4:alert or L4:health or L3 rejected.
        for bad_sel in [
            "hw:*:L4:alert:*:*:status",
            "hw:*:L4:health:*:*:status",
            "hw:*:L3:power:*:*:val",
            "hw:*:L5:mem:*:*:ring",
        ] {
            let mut r = mk_cfg(0);
            r.select = bad_sel.to_string();
            assert!(
                compile_rules(&[r]).is_err(),
                "selector {bad_sel} must be rejected in rules"
            );
        }

        // Unknown unit rejected.
        let mut bad_unit = mk_cfg(0);
        bad_unit.unit = "F".to_string();
        assert!(compile_rules(&[bad_unit]).is_err());
    }

    /// Verifies `SI-V-09`: built-in presets fire on offline host, battery < 10%, GPU > 85°C, and stay silent when absent.
    #[test]
    fn builtin_presets_evaluate_collected_values_only() {
        let t0 = 1_798_118_400_000u64;

        // Absent optional sensors -> zero alerts, healthy.
        let empty_frame = make_frame(t0, HostStatus::Ok, Some("b1"), vec![]);
        let mut st = RuleState::stateless();
        assert!(evaluate(&empty_frame, &[], &mut st).is_empty());
        assert!(st.active_alerts().is_empty());

        // Offline host + battery 8% + GPU 88°C -> 3 immediate alerts.
        let hot_frame = make_frame(
            t0,
            HostStatus::Offline,
            Some("b1"),
            vec![
                metric(
                    "hw:local:L2:battery:local:BAT0:val",
                    "capacity_pct",
                    Some(MetricValue::Float(8.0)),
                    "percent",
                    t0,
                ),
                metric(
                    "hw:local:L2:gpu:local:gpu0:val",
                    "temp_c",
                    Some(MetricValue::Float(88.0)),
                    "celsius",
                    t0,
                ),
            ],
        );
        let mut st2 = RuleState::stateless();
        let trs = evaluate(&hot_frame, &[], &mut st2);
        assert_eq!(trs.len(), 3);
        assert_eq!(st2.active_alerts().len(), 3);
        let rule_ids: BTreeSet<&str> = trs.iter().map(|t| t.rule_id.as_str()).collect();
        assert!(rule_ids.contains(PRESET_HOST_OFFLINE_ID));
        assert!(rule_ids.contains(PRESET_BATTERY_LOW_ID));
        assert!(rule_ids.contains(PRESET_GPU_HOT_ID));
    }

    /// Verifies Frank's GWT (Task 4.1.1) and `SI-V-09`: sustained `for: 2m`, gap restarts timer,
    /// unknown breaks pending / preserves firing as stale, recovery fires once, cooldown suppresses repeat firing,
    /// and reboot/clock reversal resets continuity.
    #[test]
    fn sustained_gap_unknown_stale_recovery_cooldown_and_reboot_timeline() {
        let rules = compile_rules(&[RuleConfig {
            id: "hot".to_string(),
            name: "GPU hot".to_string(),
            select: "hw:*:L2:temp:*:*:val".to_string(),
            field: "temp_c".to_string(),
            kind: RuleKind::Threshold,
            op: RuleOp::Gt,
            value: serde_json::json!(85.0),
            unit: "C".to_string(),
            immediate: None,
            for_duration: Some("2m".to_string()),
            cooldown: Some("15m".to_string()),
            max_gap: Some("30m".to_string()),
        }])
        .expect("rule compiles");

        let base = 1_798_118_400_000u64;
        let min = 60_000u64;
        let temp_frame = |mins: u64, boot: &str, temp: Option<f64>| {
            let ts = base + mins * min;
            make_frame(
                ts,
                HostStatus::Ok,
                Some(boot),
                vec![metric(
                    "hw:local:L2:temp:local:gpu0:val",
                    "temp_c",
                    temp.map(MetricValue::Float),
                    "celsius",
                    ts,
                )],
            )
        };

        // Stateless run must forget and skip sustained rule with insufficient_samples warning.
        let mut stateless = RuleState::stateless();
        assert!(evaluate(&temp_frame(0, "boot-1", Some(90.0)), &rules, &mut stateless).is_empty());
        assert!(stateless.active_alerts().is_empty());
        assert!(
            stateless
                .last_warnings()
                .iter()
                .any(|w| w.code == "insufficient_samples")
        );

        // Stateful persistent run:
        let mut state = RuleState::persistent();

        // t=0m: 90C -> pending starts (not firing).
        assert!(evaluate(&temp_frame(0, "boot-1", Some(90.0)), &rules, &mut state).is_empty());
        assert!(state.active_alerts().is_empty());

        // t=1m: 90C -> still pending (elapsed 1m < 2m).
        assert!(evaluate(&temp_frame(1, "boot-1", Some(90.0)), &rules, &mut state).is_empty());
        assert!(state.active_alerts().is_empty());

        // t=40m: gap (39m > 30m max_gap) breaks pending! Timer restarts at t=40m (must NOT fire yet!).
        assert!(evaluate(&temp_frame(40, "boot-1", Some(90.0)), &rules, &mut state).is_empty());
        assert!(state.active_alerts().is_empty());

        // t=41m: 90C -> elapsed 1m < 2m (still pending).
        assert!(evaluate(&temp_frame(41, "boot-1", Some(90.0)), &rules, &mut state).is_empty());
        assert!(state.active_alerts().is_empty());

        // t=42m: 90C -> elapsed 2m >= 2m -> FIRES!
        let fired = evaluate(&temp_frame(42, "boot-1", Some(90.0)), &rules, &mut state);
        assert_eq!(fired.len(), 1);
        assert_eq!(fired[0].state, TransitionState::Firing);
        assert!(!fired[0].suppressed_by_cooldown);
        assert_eq!(state.active_alerts().len(), 1);
        assert!(!state.active_alerts()[0].stale);

        // t=43m: still 90C -> already firing, zero new transitions, alert remains active.
        assert!(evaluate(&temp_frame(43, "boot-1", Some(90.0)), &rules, &mut state).is_empty());
        assert_eq!(state.active_alerts().len(), 1);

        // t=44m: sensor becomes unknown -> alert preserved as stale, NO synthetic recovery!
        assert!(evaluate(&temp_frame(44, "boot-1", None), &rules, &mut state).is_empty());
        assert_eq!(state.active_alerts().len(), 1);
        assert!(state.active_alerts()[0].stale);
        assert!(state.active_alerts()[0].observed.is_none());

        // t=45m: drops to 60C -> emits `resolved` ONCE and returns to ok!
        let resolved = evaluate(&temp_frame(45, "boot-1", Some(60.0)), &rules, &mut state);
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0].state, TransitionState::Resolved);
        assert!(!resolved[0].suppressed_by_cooldown);
        assert!(state.active_alerts().is_empty());

        // t=46m: still 60C -> no duplicate resolved.
        assert!(evaluate(&temp_frame(46, "boot-1", Some(60.0)), &rules, &mut state).is_empty());

        // t=47m..49m: heats back up and sustains 2m while still within 15m cooldown (49-42 = 7m < 15m).
        // State transitions to firing (alert active in frame.alerts), notification suppressed by cooldown!
        assert!(evaluate(&temp_frame(47, "boot-1", Some(92.0)), &rules, &mut state).is_empty());
        let refired = evaluate(&temp_frame(49, "boot-1", Some(92.0)), &rules, &mut state);
        assert_eq!(refired.len(), 1);
        assert_eq!(refired[0].state, TransitionState::Firing);
        assert!(refired[0].suppressed_by_cooldown);
        assert_eq!(state.active_alerts().len(), 1);

        // t=50m: reboot (`boot-2`) resets continuity cleanly! Pending starts fresh at t=50m.
        assert!(evaluate(&temp_frame(50, "boot-2", Some(92.0)), &rules, &mut state).is_empty());
        assert!(state.active_alerts().is_empty());

        // t=52m: 2m sustained on boot-2 -> fires fresh (not suppressed after reboot reset).
        let post_reboot = evaluate(&temp_frame(52, "boot-2", Some(92.0)), &rules, &mut state);
        assert_eq!(post_reboot.len(), 1);
        assert_eq!(post_reboot[0].state, TransitionState::Firing);
        assert!(!post_reboot[0].suppressed_by_cooldown);
    }

    /// Verifies scheduled 3-point OLS slope evaluation in `Persistent` mode (`3 -> 2 -> 1 GiB` over `2m` = `+1.0 GiB/min`).
    #[test]
    fn scheduled_three_point_slope_rule() {
        let rules = compile_rules(&[RuleConfig {
            id: "mem-leak".to_string(),
            name: "Fast memory depletion".to_string(),
            select: "hw:*:L4:mem:*:*:oom_slope".to_string(),
            field: "oom_slope".to_string(),
            kind: RuleKind::Slope,
            op: RuleOp::Ge,
            value: serde_json::json!(0.5),
            unit: "GiB/min".to_string(),
            immediate: Some(true),
            for_duration: None,
            cooldown: None,
            max_gap: Some("30m".to_string()),
        }])
        .expect("slope rule compiles");

        let base = 1_798_118_400_000u64;
        let gib = 1024u64 * 1024 * 1024;
        let mem_frame = |mins: u64, avail_gib: u64| {
            let ts = base + mins * 60_000;
            make_frame(
                ts,
                HostStatus::Ok,
                Some("boot-slope"),
                vec![metric(
                    "hw:local:L2:mem:local:agg:val",
                    "available_bytes",
                    Some(MetricValue::Uint(avail_gib * gib)),
                    "bytes",
                    ts,
                )],
            )
        };

        let mut state = RuleState::persistent();
        assert!(evaluate(&mem_frame(0, 3), &rules, &mut state).is_empty());
        assert!(evaluate(&mem_frame(1, 2), &rules, &mut state).is_empty());
        let trs = evaluate(&mem_frame(2, 1), &rules, &mut state);
        assert_eq!(trs.len(), 1);
        assert_eq!(trs[0].state, TransitionState::Firing);
        let obs = trs[0]
            .observed
            .as_ref()
            .and_then(metric_value_as_f64)
            .expect("slope observed");
        assert!((obs - 1.0).abs() < 1e-9);
    }

    /// Regression test for `final-slope-rule-ignores-host-selector`: a slope rule scoped strictly
    /// to `host-a` must NEVER trigger on `host-b`'s memory depletion or persisted slope.
    #[test]
    fn final_slope_rule_honors_host_selector_across_multi_host_fleet() {
        let rules = compile_rules(&[RuleConfig {
            id: "host-a-slope".to_string(),
            name: "Host A memory depletion".to_string(),
            select: "hw:prod:L4:mem:host-a:agg:oom_slope".to_string(),
            field: "oom_slope".to_string(),
            kind: RuleKind::Slope,
            op: RuleOp::Ge,
            value: serde_json::json!(0.5),
            unit: "GiB/min".to_string(),
            immediate: Some(true),
            for_duration: None,
            cooldown: None,
            max_gap: Some("30m".to_string()),
        }])
        .expect("host-scoped slope rule compiles");

        let base = 1_798_118_400_000u64;
        let gib = 1024u64 * 1024 * 1024;
        let mk_fleet_frame = |mins: u64, a_gib: u64, b_gib: u64, b_slope: Option<f64>| {
            let ts = base + mins * 60_000;
            let at = format_utc_rfc3339(ts);
            let mut b_metrics = vec![metric(
                "hw:prod:L2:mem:host-b:agg:val",
                "available_bytes",
                Some(MetricValue::Uint(b_gib * gib)),
                "bytes",
                ts,
            )];
            if let Some(s) = b_slope {
                b_metrics.push(metric(
                    "hw:prod:L4:mem:host-b:agg:oom_slope",
                    "oom_slope",
                    Some(MetricValue::Float(s)),
                    "gib_per_min",
                    ts,
                ));
            }
            Frame::from_fleet_hosts(
                vec![
                    HostFrame {
                        id: "host-a".to_string(),
                        collector: CollectorKind::Glassbox,
                        status: HostStatus::Ok,
                        at: at.clone(),
                        boot_id: Some("boot-a".to_string()),
                        elapsed_ms: 5,
                        metrics: vec![metric(
                            "hw:prod:L2:mem:host-a:agg:val",
                            "available_bytes",
                            Some(MetricValue::Uint(a_gib * gib)),
                            "bytes",
                            ts,
                        )],
                        error: None,
                    },
                    HostFrame {
                        id: "host-b".to_string(),
                        collector: CollectorKind::Glassbox,
                        status: HostStatus::Ok,
                        at,
                        boot_id: Some("boot-b".to_string()),
                        elapsed_ms: 5,
                        metrics: b_metrics,
                        error: None,
                    },
                ],
                Vec::new(),
                None,
            )
        };

        // Host A stays completely flat (10 -> 10 -> 10 GiB), while Host B depletes rapidly (10 -> 8 -> 6 GiB, +2.0 GiB/min).
        let mut state = RuleState::persistent();
        assert!(evaluate(&mk_fleet_frame(0, 10, 10, None), &rules, &mut state).is_empty());
        assert!(evaluate(&mk_fleet_frame(1, 10, 8, None), &rules, &mut state).is_empty());
        let trs_b_only = evaluate(&mk_fleet_frame(2, 10, 6, Some(2.0)), &rules, &mut state);
        assert!(
            trs_b_only.is_empty(),
            "slope rule scoped to host-a must NEVER fire on host-b depletion: {trs_b_only:?}"
        );

        // Now deplete Host A (10 -> 10 -> 10 -> 8 GiB, OLS slope +0.6 GiB/min >= 0.5) and verify
        // Host A fires while Host B STILL does not!
        let trs_a = evaluate(&mk_fleet_frame(3, 8, 4, Some(2.0)), &rules, &mut state);
        assert_eq!(trs_a.len(), 1);
        assert_eq!(trs_a[0].host, "host-a");
        assert_eq!(trs_a[0].state, TransitionState::Firing);
    }

    /// Verifies FIPS 180-4 SHA-256 test vector (`"abc"`).
    #[test]
    fn sha256_matches_nist_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
