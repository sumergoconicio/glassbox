//! Module: glassbox-cli `sysinfo` CLI argument definitions and validation.
//! File: sysinfo/args.rs.
//! Responsibility: Define Slice 1A `glassbox sysinfo` flags, pre-Clap machine-output detection, checked duration parsing, and mode/format conflict validation.

use std::ffi::OsString;
use std::fmt;
use std::path::PathBuf;
use std::time::Duration;

/// Maximum byte length allowed for sanitized diagnostic messages.
pub(crate) const MAX_DIAGNOSTIC_BYTES: usize = 256;

/// Maximum supported duration in milliseconds (`365d`).
const MAX_DURATION_MS: u64 = 365 * 86_400 * 1_000;

/// Minimum accepted `--sample` duration (`100ms`).
const MIN_SAMPLE_MS: u64 = 100;

/// Maximum accepted `--sample` duration (`60s`).
const MAX_SAMPLE_MS: u64 = 60_000;

/// Minimum accepted `--timeout` duration (`250ms`).
const MIN_TIMEOUT_MS: u64 = 250;

/// Maximum accepted `--timeout` duration (`60s`).
const MAX_TIMEOUT_MS: u64 = 60_000;

/// Default per-host fleet timeout (`4s`).
pub const DEFAULT_FLEET_TIMEOUT: Duration = Duration::from_secs(4);

/// Default local watch interval (`5s`).
pub const DEFAULT_LOCAL_WATCH_INTERVAL: Duration = Duration::from_secs(5);

/// Default fleet watch interval (`10s`).
pub const DEFAULT_FLEET_WATCH_INTERVAL: Duration = Duration::from_secs(10);

/// Default watch retention window (`5m`).
pub const DEFAULT_WATCH_WINDOW: Duration = Duration::from_secs(300);

/// Default bounded ring arena cap in MiB (`32 MiB`).
pub const DEFAULT_MAX_RING_MB: usize = 32;

/// Default local bind address for `--serve` (`127.0.0.1:7420`).
pub const DEFAULT_SERVE_BIND: &str = "127.0.0.1:7420";

/// Default idle sleep timeout for `--serve --ring` (`15m`).
pub const DEFAULT_SERVE_IDLE_SLEEP: Duration = Duration::from_secs(15 * 60);

/// Output format selector for `glassbox sysinfo --format`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum FormatArg {
    /// Human-readable plain text report.
    #[value(name = "text")]
    Text,
    /// Single structured `glassbox.sysinfo/v1` JSON document.
    #[value(name = "json")]
    Json,
    /// Compact newline-delimited `glassbox.sysinfo/v1` JSON frames (one per round).
    #[value(name = "jsonl")]
    Jsonl,
}

/// CLI subcommands under `glassbox sysinfo`.
#[derive(Debug, Clone, PartialEq, Eq, clap::Subcommand)]
pub enum SysinfoCommand {
    /// Generate an offline bounded-memory summary report from a recorded JSONL history file.
    Report(ReportArgs),
    /// Manage configured fleet inventory (`fleet init`).
    Fleet(FleetCommandArgs),
}

/// CLI arguments for `glassbox sysinfo fleet`.
#[derive(Debug, Clone, PartialEq, Eq, clap::Args)]
pub struct FleetCommandArgs {
    /// Fleet management subcommand (`init`).
    #[command(subcommand)]
    pub action: FleetSubcommand,
}

/// Subcommands under `glassbox sysinfo fleet`.
#[derive(Debug, Clone, PartialEq, Eq, clap::Subcommand)]
pub enum FleetSubcommand {
    /// Discover literal SSH aliases from `~/.ssh/config` and save selected hosts to `fleet.json`.
    Init(FleetInitArgs),
}

/// CLI arguments for `glassbox sysinfo fleet init`.
#[derive(Debug, Clone, Default, PartialEq, Eq, clap::Args)]
pub struct FleetInitArgs {
    /// Preview discovered literal SSH aliases without writing `fleet.json`.
    #[arg(long, default_value_t = false)]
    pub dry_run: bool,

    /// Allow replacing an existing `fleet.json` file atomically.
    #[arg(long, default_value_t = false)]
    pub force: bool,
}

/// CLI arguments for `glassbox sysinfo report`.
#[derive(Debug, Clone, PartialEq, Eq, clap::Args)]
pub struct ReportArgs {
    /// Recorded JSONL history file path to summarize offline.
    #[arg(long)]
    pub from: PathBuf,

    /// Lookback duration window (`ms`, `s`, `m`, `h`, or `d` through `365d`).
    #[arg(long)]
    pub since: String,
}

/// Internal sentinel inserted by Clap when bare `--rules` is passed without `=<PATH>`.
const RULES_DEFAULT_SENTINEL: &str = "__GLASSBOX_DEFAULT_SYSINFO_CONFIG__";

/// Boxed Wave 5 fleet, placement fit, and external alert sink CLI flags flattened into [`Args`].
#[derive(Debug, Clone, Default, PartialEq, Eq, clap::Args)]
pub struct FleetAndSinkArgs {
    /// Opt-in absolute executable path invoked with JSON transition payload on stdin (no shell).
    #[arg(long)]
    pub on_alert: Option<PathBuf>,

    /// Opt-in local/private webhook URL receiving JSON POST transition payloads.
    #[arg(long)]
    pub webhook_url: Option<String>,

    /// Ad-hoc comma-separated SSH host aliases (`1..=64`; excludes `--fleet`).
    #[arg(long)]
    pub hosts: Option<String>,

    /// Poll hosts configured in `fleet.json` (excludes `--hosts`).
    #[arg(long, default_value_t = false)]
    pub fleet: bool,

    /// Hard per-host fleet deadline (`250ms..=60s`, default `4s`; requires `--hosts` or `--fleet`).
    #[arg(long)]
    pub timeout: Option<String>,

    /// Evaluate paired static and live model placement across configured `--fleet` hosts.
    #[arg(long)]
    pub fit: Option<String>,

    /// Target per-request context length for `--fleet --fit` (default `32768`; supports `k`/`m`).
    #[arg(long)]
    pub ctx: Option<String>,

    /// Target concurrent chats for `--fleet --fit` (default `1`).
    #[arg(long)]
    pub chats: Option<u32>,

    /// Static engine allocator for `--fleet --fit` (`llamacpp`, `llamacpp-partitioned`, `vllm`, `mlx`).
    #[arg(long, value_enum)]
    pub engine: Option<crate::calc::CalcEngineArg>,

    /// Optional KV cache quantization override for `--fleet --fit` (`f16`, `fp8`, `q8_0`, `q4_0`, `mlx-4bit`).
    #[arg(long, value_enum)]
    pub kv_quant: Option<crate::calc::CalcKvQuantArg>,

    /// Run exclusive lazy read-only HTTP/1 or Unix socket telemetry server (`GET /v1/sysinfo`).
    #[arg(long, default_value_t = false)]
    pub serve: bool,

    /// Server bind address (`127.0.0.1:7420` default, concrete tailnet IP:port, or `unix:<abs-path>`; requires `--serve`).
    #[arg(long)]
    pub bind: Option<String>,

    /// Environment variable name holding the Bearer auth token for `--serve` (never a raw token; requires `--serve`).
    #[arg(long)]
    pub token_env: Option<String>,

    /// Optional lazy idle-sleeping ring retention duration for `--serve` (`1ms..=365d`; requires `--serve`).
    #[arg(long)]
    pub ring: Option<String>,

    /// Idle sleep timeout for `--serve --ring` before stopping background polling (default `15m`; requires `--ring`).
    #[arg(long)]
    pub idle_sleep: Option<String>,
}

/// CLI arguments for `glassbox sysinfo` (Slices 1A–2).
#[derive(Debug, Clone, Default, PartialEq, Eq, clap::Args)]
pub struct Args {
    /// Optional `sysinfo` subcommand (such as `report`).
    #[command(subcommand)]
    pub command: Option<SysinfoCommand>,

    /// Explicit output format (`text`, `json`, or `jsonl`).
    #[arg(long, value_enum, global = true)]
    pub format: Option<FormatArg>,

    /// Shorthand alias for `--format json`.
    #[arg(long, default_value_t = false, global = true)]
    pub json: bool,

    /// Pretty-print a single JSON document (invalid with text or jsonl output).
    #[arg(long, default_value_t = false, global = true)]
    pub pretty: bool,

    /// Comma-separated HwRAM selector globs (`hw:<fleet>:<layer>:<noun>:<host>[:<entity>[:<sub_plane>]]`).
    #[arg(long)]
    pub select: Option<String>,

    /// Take one local paired delta sample over `<DUR>` (`100ms..=60s`).
    #[arg(long)]
    pub sample: Option<String>,

    /// Opt-in top-N process inventory (`1..=100`, short names only, no cmdline/env).
    #[arg(long)]
    pub top: Option<u32>,

    /// Opt-in local listening TCP and bound unconnected UDP socket inventory (capped at 4096).
    #[arg(long, default_value_t = false)]
    pub ports: bool,

    /// Opt-in read-only local firewall posture without privilege escalation (`sudo`).
    #[arg(long, default_value_t = false)]
    pub firewall: bool,

    /// Opt-in public external IP lookup against `https://api.ipify.org` (2s, 128 bytes max).
    #[arg(long, default_value_t = false)]
    pub external_ip: bool,

    /// Stream bounded periodic rounds (`text` or `jsonl`) until `q`, `SIGINT`, or `SIGTERM`.
    #[arg(long, default_value_t = false)]
    pub watch: bool,

    /// Sampling cadence for `--watch` or `--serve --ring` (default `5s` local, `10s` fleet; warns below `1s`).
    #[arg(long)]
    pub interval: Option<String>,

    /// Watch ring retention window (default `5m`; must be `>= interval`).
    #[arg(long)]
    pub window: Option<String>,

    /// Hard ring arena cap in MiB (`1..=1024`, default `32`).
    #[arg(long)]
    pub max_ring_mb: Option<u32>,

    /// Opt-in append-only UTC JSONL history path (snapshot/watch/fleet/fit; local anchored `0600` file).
    #[arg(long)]
    pub record: Option<PathBuf>,

    /// Optional per-segment size cap in MiB before exclusive rotation (requires `--record`).
    #[arg(long)]
    pub max_file_mb: Option<u64>,

    /// Load declarative alert rules from default `sysinfo.json` or an explicit JSON file (`--rules[=<PATH>]`).
    #[arg(long, num_args = 0..=1, default_missing_value = RULES_DEFAULT_SENTINEL)]
    pub rules: Option<String>,

    /// Opt-in locked atomic checkpoint file for scheduled one-shot rule continuity (snapshot/sample/fleet).
    #[arg(long)]
    pub state_file: Option<PathBuf>,

    /// Opt-in private directory (`0700`/`0600`) publishing one immutable transition JSON per event ID.
    #[arg(long)]
    pub alert_dir: Option<PathBuf>,

    /// Flattened boxed fleet, placement fit, and external alert sink options.
    #[command(flatten)]
    pub ext: Box<FleetAndSinkArgs>,

    /// Emit a bare `HardwareProfileRegistry` v1 JSON document for `glassbox calc modelfit`.
    #[arg(long, default_value_t = false)]
    pub export_profile: bool,

    /// Publish one-shot snapshot JSON, profile registry, or report privately (`0700`/`0600`, no overwrite).
    #[arg(long, global = true)]
    pub output_dir: Option<PathBuf>,
}

/// Structured CLI usage or selector validation error mapped to exit code `64`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsageError {
    /// Stable machine-readable error code (for example `"invalid_usage"` or `"invalid_selector"`).
    pub code: &'static str,
    /// Sanitized human-readable diagnostic capped at 256 UTF-8 bytes.
    pub message: String,
    /// Optional sanitized remediation hint capped at 256 UTF-8 bytes.
    pub hint: Option<String>,
    /// Optional byte-offset span `(start, end)` within the offending input.
    pub span: Option<(usize, usize)>,
    /// Optional suggested replacement token.
    pub did_you_mean: Option<String>,
}

impl UsageError {
    /// Constructs a new [`UsageError`] with a sanitized message capped at 256 bytes.
    ///
    /// Accepts a stable error `code` and human-readable `message`.
    /// Returns a [`UsageError`] with no hint, span, or suggestion set.
    /// Performs no I/O and cannot fail.
    pub fn new(code: &'static str, message: impl AsRef<str>) -> Self {
        Self {
            code,
            message: sanitize_diagnostic(message.as_ref()),
            hint: None,
            span: None,
            did_you_mean: None,
        }
    }

    /// Attaches a sanitized remediation hint to this [`UsageError`].
    ///
    /// Accepts `self` and a hint string.
    /// Returns the updated [`UsageError`].
    /// Performs no I/O and cannot fail.
    pub fn with_hint(mut self, hint: impl AsRef<str>) -> Self {
        let cleaned = sanitize_diagnostic(hint.as_ref());
        if !cleaned.is_empty() {
            self.hint = Some(cleaned);
        }
        self
    }

    /// Attaches a byte-offset span `(start, end)` to this [`UsageError`].
    ///
    /// Accepts `self`, starting byte offset `start`, and exclusive ending byte offset `end`.
    /// Returns the updated [`UsageError`].
    /// Performs no I/O and cannot fail.
    pub fn with_span(mut self, start: usize, end: usize) -> Self {
        self.span = Some((start, end.max(start)));
        self
    }

    /// Attaches a sanitized replacement suggestion to this [`UsageError`].
    ///
    /// Accepts `self` and a suggested literal token.
    /// Returns the updated [`UsageError`].
    /// Performs no I/O and cannot fail.
    pub fn with_did_you_mean(mut self, suggestion: impl AsRef<str>) -> Self {
        let cleaned = sanitize_diagnostic(suggestion.as_ref());
        if !cleaned.is_empty() {
            self.did_you_mean = Some(cleaned);
        }
        self
    }
}

impl fmt::Display for UsageError {
    /// Formats this [`UsageError`] as a single-line human-readable diagnostic.
    ///
    /// Accepts `&self` and a [`fmt::Formatter`].
    /// Returns `fmt::Result`.
    /// Fails only if the underlying formatter returns an error.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)?;
        if let Some(suggestion) = &self.did_you_mean {
            write!(f, " (did you mean '{suggestion}'?)")?;
        }
        if let Some(hint) = &self.hint {
            write!(f, " Hint: {hint}")?;
        }
        Ok(())
    }
}

impl std::error::Error for UsageError {}

/// Effective output format resolved after validating CLI flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedFormat {
    /// Human-readable plain text.
    Text,
    /// Structured JSON (`glassbox.sysinfo/v1` or bare `HardwareProfileRegistry` v1).
    Json,
    /// Compact newline-delimited `glassbox.sysinfo/v1` JSON frames.
    Jsonl,
}

/// Validated execution mode for `glassbox sysinfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunMode {
    /// Local instant hardware snapshot.
    Snapshot,
    /// Local paired delta sample over `100ms..=60s`.
    Sample,
    /// Bounded continuous watch loop (`text` or `jsonl`; local or fleet).
    Watch,
    /// Bare `HardwareProfileRegistry` v1 export (local or fleet).
    ExportProfile,
    /// Offline history rollup report (`report --from <PATH> --since <DUR>`).
    Report,
    /// Multi-host one-shot fleet collection (`--hosts` or `--fleet`).
    Fleet,
    /// SSH alias discovery and private `fleet.json` creation (`fleet init`).
    FleetInit,
    /// Paired static + live headroom model placement across configured fleet (`--fleet --fit`).
    Fit,
    /// Exclusive lazy read-only HTTP/1 or Unix socket server (`--serve`).
    Serve,
}

/// Validated idle-sleeping ring options for `--serve --ring`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServeRingConfig {
    /// Ring retention duration (`--ring`).
    pub ring_duration: Duration,
    /// Sampler tick interval (`--interval`, default `5s`, always `<= ring_duration`).
    pub interval: Duration,
    /// Hard ring arena memory ceiling in MiB (`1..=1024`, default `32`).
    pub max_ring_mb: usize,
    /// Idle timeout before stopping sampling and clearing baselines/rule continuity (default `15m`).
    pub idle_sleep: Duration,
}

/// Validated options for `glassbox sysinfo --serve`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedServeArgs {
    /// Explicit CLI `--bind` string (`None` defaults to `sysinfo.json` `serve.bind` or `127.0.0.1:7420`).
    pub bind: Option<String>,
    /// Explicit CLI `--token-env` variable name (validated via `validate_env_var_name`).
    pub token_env: Option<String>,
    /// Optional idle-sleeping ring configuration when `--ring` is active.
    pub ring: Option<ServeRingConfig>,
}

/// Source of fleet hosts when `--hosts` or `--fleet` is active.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FleetSource {
    /// Configured `$GLASSBOX_CONFIG_DIR` / XDG `fleet.json`.
    ConfiguredFleet,
    /// Validated ordered unique ad-hoc SSH aliases (`1..=64`).
    AdHocHosts(Vec<String>),
}

/// Validated fleet targeting and timeout options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedFleetArgs {
    /// Configured fleet or ad-hoc SSH alias list.
    pub source: FleetSource,
    /// Hard per-host deadline (`250ms..=60s`, default `4s`).
    pub timeout: Duration,
}

/// Validated arguments for `glassbox sysinfo fleet init`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidatedFleetInitArgs {
    /// Preview only without writing `fleet.json`.
    pub dry_run: bool,
    /// Allow replacing an existing `fleet.json`.
    pub force: bool,
}

/// Validated arguments for `glassbox sysinfo --fleet --fit <TARGET>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedFitArgs {
    /// Target model path, Hugging Face repo ID, or Hugging Face URL.
    pub target: String,
    /// Target context string (default `"32768"`).
    pub ctx: String,
    /// Target simultaneous chats (default `1`).
    pub chats: u32,
    /// Engine allocator (default `llamacpp`).
    pub engine: crate::calc::CalcEngineArg,
    /// Optional explicit KV quantization override.
    pub kv_quant: Option<crate::calc::CalcKvQuantArg>,
}

/// Validated recording configuration for `--record <PATH>` and optional `--max-file-mb <N>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordConfig {
    /// Target JSONL history path.
    pub path: PathBuf,
    /// Optional positive segment byte ceiling (`max_file_mb * 2^20`).
    pub max_file_bytes: Option<u64>,
}

/// Validated arguments for `glassbox sysinfo report`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedReportArgs {
    /// Recorded JSONL history file path.
    pub from: PathBuf,
    /// Validated lookback window (`1ms..=365d`).
    pub since: Duration,
}

/// Source of explicit declarative alert rules when `--rules[=<PATH>]` is passed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RulesSource {
    /// Load default `sysinfo.json` from the resolved Glassbox config directory.
    DefaultConfig,
    /// Load rules from an explicit user-supplied JSON file path.
    ExplicitPath(PathBuf),
}

/// Validated Slice 1D–2 alerting, checkpoint, and sink options.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AlertConfig {
    /// Optional explicit rules source (`--rules[=<PATH>]`).
    pub rules: Option<RulesSource>,
    /// Optional scheduled one-shot checkpoint path (`--state-file <PATH>`).
    pub state_file: Option<PathBuf>,
    /// Optional private transition publication directory (`--alert-dir <DIR>`).
    pub alert_dir: Option<PathBuf>,
    /// Optional validated absolute executable path (`--on-alert <ABS_EXEC>`).
    pub on_alert: Option<PathBuf>,
    /// Optional validated webhook destination URL (`--webhook-url <URL>`).
    pub webhook_url: Option<String>,
}

/// Complete validated `glassbox sysinfo` invocation combining core planner args with Slices 1C–2 options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedInvocation {
    /// Core HwRAM planner and rendering arguments.
    pub core: ValidatedArgs,
    /// Opt-in history recording configuration (snapshot/sample/watch/fleet/fit).
    pub record: Option<RecordConfig>,
    /// Offline report configuration when `core.mode == RunMode::Report`.
    pub report: Option<ValidatedReportArgs>,
    /// Opt-in rules, scheduled state checkpoint, and alert sink configuration.
    pub alerts: AlertConfig,
    /// Validated fleet target source and timeout when `--hosts` or `--fleet` is active.
    pub fleet: Option<ValidatedFleetArgs>,
    /// Validated `fleet init` options when `core.mode == RunMode::FleetInit`.
    pub fleet_init: Option<ValidatedFleetInitArgs>,
    /// Validated `--fleet --fit` options when `core.mode == RunMode::Fit`.
    pub fit: Option<ValidatedFitArgs>,
    /// Validated `--serve` options when `core.mode == RunMode::Serve`.
    pub serve: Option<ValidatedServeArgs>,
}

/// Validated configuration for `--watch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WatchConfig {
    /// Absolute scheduling period (default `5s`).
    pub interval: Duration,
    /// Ring retention window (default `5m`, always `>= interval`).
    pub window: Duration,
    /// Hard ring arena memory ceiling in MiB (`1..=1024`, default `32`).
    pub max_ring_mb: usize,
}

/// Validated CLI arguments ready for HwRAM planning and execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedArgs {
    /// Selected execution mode.
    pub mode: RunMode,
    /// Resolved output format.
    pub format: ResolvedFormat,
    /// Whether JSON output should be pretty-printed.
    pub pretty: bool,
    /// Optional raw `--select` value (validated and compiled by `plan`).
    pub select: Option<String>,
    /// Optional private publication directory.
    pub output_dir: Option<PathBuf>,
    /// Validated `--sample` window (`100ms..=60s`), when in [`RunMode::Sample`].
    pub sample: Option<Duration>,
    /// Opt-in `--top` process count (`1..=100`).
    pub top: Option<usize>,
    /// Opt-in `--ports` listening socket inventory.
    pub ports: bool,
    /// Opt-in `--firewall` read-only firewall posture.
    pub firewall: bool,
    /// Opt-in `--external-ip` public IP lookup.
    pub external_ip: bool,
    /// Validated watch configuration when `--watch` is active.
    pub watch: Option<WatchConfig>,
}

impl Args {
    /// Reports whether these arguments request machine-readable JSON/JSONL output.
    ///
    /// Accepts `&self`.
    /// Returns `true` when `--json`, `--format json`, `--format jsonl`, `--export-profile`, or
    /// `--output-dir` (without explicit `--format text`) is set; otherwise `false`.
    /// Performs no I/O and cannot fail.
    pub fn wants_machine_output(&self) -> bool {
        if self.json
            || matches!(self.format, Some(FormatArg::Json | FormatArg::Jsonl))
            || self.export_profile
        {
            return true;
        }
        if matches!(
            self.command,
            Some(SysinfoCommand::Report(_) | SysinfoCommand::Fleet(_))
        ) {
            return false;
        }
        self.output_dir.is_some() && self.format != Some(FormatArg::Text)
    }

    /// Validates all CLI arguments and subcommands, returning [`ValidatedInvocation`] (core args plus Slices 1C–2 options).
    ///
    /// Accepts `&self`.
    /// Returns [`ValidatedInvocation`] on success.
    /// Returns [`UsageError`] with code `"invalid_usage"` on any conflict or out-of-range parameter.
    pub fn validate_full(&self) -> Result<ValidatedInvocation, UsageError> {
        if self.json && matches!(self.format, Some(FormatArg::Text | FormatArg::Jsonl)) {
            return Err(UsageError::new(
                "invalid_usage",
                "Conflicting output formats: --json cannot be combined with --format text or --format jsonl.",
            )
            .with_hint("Remove --json or pass --format json."));
        }

        if let Some(SysinfoCommand::Fleet(fleet_cmd)) = &self.command {
            let FleetSubcommand::Init(init_args) = &fleet_cmd.action;
            if self.select.is_some()
                || self.sample.is_some()
                || self.top.is_some()
                || self.ports
                || self.firewall
                || self.external_ip
                || self.watch
                || self.interval.is_some()
                || self.window.is_some()
                || self.max_ring_mb.is_some()
                || self.record.is_some()
                || self.max_file_mb.is_some()
                || self.rules.is_some()
                || self.state_file.is_some()
                || self.alert_dir.is_some()
                || self.ext.on_alert.is_some()
                || self.ext.webhook_url.is_some()
                || self.ext.hosts.is_some()
                || self.ext.fleet
                || self.ext.timeout.is_some()
                || self.ext.fit.is_some()
                || self.ext.ctx.is_some()
                || self.ext.chats.is_some()
                || self.ext.engine.is_some()
                || self.ext.kv_quant.is_some()
                || self.ext.serve
                || self.ext.bind.is_some()
                || self.ext.token_env.is_some()
                || self.ext.ring.is_some()
                || self.ext.idle_sleep.is_some()
                || self.export_profile
                || self.output_dir.is_some()
            {
                return Err(UsageError::new(
                    "invalid_usage",
                    "`sysinfo fleet init` accepts only --dry-run, --force, --format, --json, and --pretty.",
                )
                .with_hint("Remove collection, watch, fit, export, sink, or output-dir flags."));
            }

            if self.format == Some(FormatArg::Jsonl) {
                return Err(UsageError::new(
                    "invalid_usage",
                    "`sysinfo fleet init` supports text or single JSON only (not jsonl).",
                ));
            }

            let format = if self.json || self.format == Some(FormatArg::Json) {
                ResolvedFormat::Json
            } else {
                ResolvedFormat::Text
            };

            if self.pretty && format != ResolvedFormat::Json {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--pretty requires single JSON output (not text).",
                )
                .with_hint("Pass --json or --format json alongside --pretty."));
            }

            return Ok(ValidatedInvocation {
                core: ValidatedArgs {
                    mode: RunMode::FleetInit,
                    format,
                    pretty: self.pretty,
                    select: None,
                    output_dir: None,
                    sample: None,
                    top: None,
                    ports: false,
                    firewall: false,
                    external_ip: false,
                    watch: None,
                },
                record: None,
                report: None,
                alerts: AlertConfig::default(),
                fleet: None,
                fleet_init: Some(ValidatedFleetInitArgs {
                    dry_run: init_args.dry_run,
                    force: init_args.force,
                }),
                fit: None,
                serve: None,
            });
        }

        if let Some(SysinfoCommand::Report(rep)) = &self.command {
            if self.select.is_some()
                || self.sample.is_some()
                || self.top.is_some()
                || self.ports
                || self.firewall
                || self.external_ip
                || self.watch
                || self.interval.is_some()
                || self.window.is_some()
                || self.max_ring_mb.is_some()
                || self.record.is_some()
                || self.max_file_mb.is_some()
                || self.rules.is_some()
                || self.state_file.is_some()
                || self.alert_dir.is_some()
                || self.ext.on_alert.is_some()
                || self.ext.webhook_url.is_some()
                || self.ext.hosts.is_some()
                || self.ext.fleet
                || self.ext.timeout.is_some()
                || self.ext.fit.is_some()
                || self.ext.ctx.is_some()
                || self.ext.chats.is_some()
                || self.ext.engine.is_some()
                || self.ext.kv_quant.is_some()
                || self.ext.serve
                || self.ext.bind.is_some()
                || self.ext.token_env.is_some()
                || self.ext.ring.is_some()
                || self.ext.idle_sleep.is_some()
                || self.export_profile
            {
                return Err(UsageError::new(
                    "invalid_usage",
                    "`sysinfo report` accepts only --from, --since, --format, --json, --pretty, and --output-dir.",
                )
                .with_hint("Remove live collection, watch, selector, rules, fleet, fit, export, or recording flags."));
            }

            if rep.from.as_os_str().is_empty() {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--from must specify a non-empty history file path.",
                ));
            }

            let since = parse_duration(&rep.since)?;

            if let Some(dir) = &self.output_dir
                && dir.as_os_str().is_empty()
            {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--output-dir must specify a non-empty directory path.",
                ));
            }

            let format = if self.format == Some(FormatArg::Jsonl) {
                ResolvedFormat::Jsonl
            } else if self.json || self.format == Some(FormatArg::Json) {
                ResolvedFormat::Json
            } else {
                ResolvedFormat::Text
            };

            if self.pretty && format != ResolvedFormat::Json {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--pretty requires single JSON output (not text or jsonl).",
                )
                .with_hint("Pass --json or --format json alongside --pretty."));
            }

            return Ok(ValidatedInvocation {
                core: ValidatedArgs {
                    mode: RunMode::Report,
                    format,
                    pretty: self.pretty,
                    select: None,
                    output_dir: self.output_dir.clone(),
                    sample: None,
                    top: None,
                    ports: false,
                    firewall: false,
                    external_ip: false,
                    watch: None,
                },
                record: None,
                report: Some(ValidatedReportArgs {
                    from: rep.from.clone(),
                    since,
                }),
                alerts: AlertConfig::default(),
                fleet: None,
                fleet_init: None,
                fit: None,
                serve: None,
            });
        }

        // Validate exclusive `--serve` mode and its sub-options before other modes.
        if !self.ext.serve
            && (self.ext.bind.is_some()
                || self.ext.token_env.is_some()
                || self.ext.ring.is_some()
                || self.ext.idle_sleep.is_some())
        {
            return Err(UsageError::new(
                "invalid_usage",
                "--bind, --token-env, --ring, and --idle-sleep require --serve.",
            )
            .with_hint("Pass --serve to start the lazy read-only HTTP/Unix telemetry server."));
        }

        if self.ext.serve {
            if self.ext.fleet
                || self.ext.hosts.is_some()
                || self.ext.timeout.is_some()
                || self.ext.fit.is_some()
                || self.ext.ctx.is_some()
                || self.ext.chats.is_some()
                || self.ext.engine.is_some()
                || self.ext.kv_quant.is_some()
                || self.export_profile
                || self.record.is_some()
                || self.max_file_mb.is_some()
                || self.state_file.is_some()
                || self.alert_dir.is_some()
                || self.ext.on_alert.is_some()
                || self.ext.webhook_url.is_some()
                || self.top.is_some()
                || self.ports
                || self.firewall
                || self.external_ip
                || self.sample.is_some()
                || self.watch
                || self.window.is_some()
                || self.output_dir.is_some()
                || self.format.is_some()
                || self.json
                || self.pretty
            {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--serve is an exclusive read-only server mode and cannot be combined with fleet, fit, export, recording, state, alert sink, posture, sample, watch, output-dir, or format flags.",
                )
                .with_hint(
                    "Allowed with --serve: --bind, --token-env, --select, --rules, --ring, --interval, --max-ring-mb, and --idle-sleep.",
                ));
            }

            if let Some(bind) = self.ext.bind.as_deref()
                && bind.trim().is_empty()
            {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--bind must specify a non-empty socket address or unix:<absolute-path>.",
                ));
            }

            let token_env = if let Some(raw_env) = self.ext.token_env.as_deref() {
                crate::models::validate_env_var_name(raw_env).map_err(|_| {
                    UsageError::new(
                        "invalid_token_name",
                        "--token-env must name a valid environment variable matching ^[A-Za-z_][A-Za-z0-9_]*$ (never a raw credential).",
                    )
                })?;
                Some(raw_env.to_string())
            } else {
                None
            };

            if self.ext.idle_sleep.is_some() && self.ext.ring.is_none() {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--idle-sleep requires --ring <DUR>.",
                )
                .with_hint("Example: --serve --ring 5m --idle-sleep 15m"));
            }

            if (self.interval.is_some() || self.max_ring_mb.is_some()) && self.ext.ring.is_none() {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--interval and --max-ring-mb with --serve require --ring <DUR>.",
                )
                .with_hint("Pass --ring <DUR> to enable the idle-sleeping ring sampler."));
            }

            let ring_cfg = if let Some(raw_ring) = self.ext.ring.as_deref() {
                let ring_duration = parse_duration(raw_ring)?;
                let interval = match self.interval.as_deref() {
                    Some(raw) => parse_duration(raw)?,
                    None => DEFAULT_LOCAL_WATCH_INTERVAL,
                };
                if ring_duration < interval {
                    return Err(UsageError::new(
                        "invalid_usage",
                        "--ring duration must be greater than or equal to --interval.",
                    )
                    .with_hint("Increase --ring or decrease --interval."));
                }
                let max_ring_mb = match self.max_ring_mb {
                    Some(n) if (1..=1024).contains(&n) => n as usize,
                    Some(_) => {
                        return Err(UsageError::new(
                            "invalid_usage",
                            "--max-ring-mb must be an integer between 1 and 1024.",
                        ));
                    }
                    None => DEFAULT_MAX_RING_MB,
                };
                let idle_sleep = match self.ext.idle_sleep.as_deref() {
                    Some(raw) => parse_duration(raw)?,
                    None => DEFAULT_SERVE_IDLE_SLEEP,
                };
                Some(ServeRingConfig {
                    ring_duration,
                    interval,
                    max_ring_mb,
                    idle_sleep,
                })
            } else {
                None
            };

            let rules_source = match self.rules.as_deref() {
                None => None,
                Some(RULES_DEFAULT_SENTINEL) => Some(RulesSource::DefaultConfig),
                Some("") => {
                    return Err(UsageError::new(
                        "invalid_usage",
                        "--rules path must not be empty.",
                    )
                    .with_hint("Pass --rules for default sysinfo.json or --rules=<PATH>."));
                }
                Some(path) => Some(RulesSource::ExplicitPath(PathBuf::from(path))),
            };

            return Ok(ValidatedInvocation {
                core: ValidatedArgs {
                    mode: RunMode::Serve,
                    format: ResolvedFormat::Json,
                    pretty: false,
                    select: self.select.clone(),
                    output_dir: None,
                    sample: None,
                    top: None,
                    ports: false,
                    firewall: false,
                    external_ip: false,
                    watch: None,
                },
                record: None,
                report: None,
                alerts: AlertConfig {
                    rules: rules_source,
                    state_file: None,
                    alert_dir: None,
                    on_alert: None,
                    webhook_url: None,
                },
                fleet: None,
                fleet_init: None,
                fit: None,
                serve: Some(ValidatedServeArgs {
                    bind: self.ext.bind.clone(),
                    token_env,
                    ring: ring_cfg,
                }),
            });
        }

        // Validate fleet sources (`--hosts` vs `--fleet`) and `--timeout`.
        if self.ext.fleet && self.ext.hosts.is_some() {
            return Err(UsageError::new(
                "invalid_usage",
                "--hosts cannot be combined with --fleet.",
            )
            .with_hint("Choose either --hosts <CSV> or configured --fleet."));
        }

        let fleet_source = if self.ext.fleet {
            Some(FleetSource::ConfiguredFleet)
        } else if let Some(raw_hosts) = self.ext.hosts.as_deref() {
            let parsed = parse_hosts_csv(raw_hosts)?;
            Some(FleetSource::AdHocHosts(parsed))
        } else {
            None
        };

        if self.ext.timeout.is_some() && fleet_source.is_none() {
            return Err(UsageError::new(
                "invalid_usage",
                "--timeout requires --hosts <CSV> or --fleet.",
            )
            .with_hint("Pass --hosts <CSV> or --fleet alongside --timeout."));
        }

        let fleet_timeout = match self.ext.timeout.as_deref() {
            Some(raw) => {
                let dur = parse_duration(raw)?;
                let ms = u64::try_from(dur.as_millis()).unwrap_or(u64::MAX);
                if !(MIN_TIMEOUT_MS..=MAX_TIMEOUT_MS).contains(&ms) {
                    return Err(UsageError::new(
                        "invalid_usage",
                        "--timeout must be between 250ms and 60s.",
                    )
                    .with_hint("Example: --timeout 4s"));
                }
                dur
            }
            None => DEFAULT_FLEET_TIMEOUT,
        };

        let validated_fleet = fleet_source.map(|source| ValidatedFleetArgs {
            source,
            timeout: fleet_timeout,
        });

        // Validate `--fit` pass-through flags and conflicts.
        let has_fit_passthrough = self.ext.ctx.is_some()
            || self.ext.chats.is_some()
            || self.ext.engine.is_some()
            || self.ext.kv_quant.is_some();
        if has_fit_passthrough && self.ext.fit.is_none() {
            return Err(UsageError::new(
                "invalid_usage",
                "--ctx, --chats, --engine, and --kv-quant require --fleet --fit <TARGET>.",
            ));
        }

        let validated_fit = if let Some(target_raw) = self.ext.fit.as_deref() {
            if !self.ext.fleet {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--fit requires --fleet (and cannot be combined with --hosts or local-only mode).",
                )
                .with_hint("Run `glassbox sysinfo --fleet --fit <TARGET>`."));
            }
            if target_raw.trim().is_empty() {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--fit requires a non-empty model path, repo ID, or URL.",
                ));
            }
            if self.watch
                || self.select.is_some()
                || self.output_dir.is_some()
                || self.export_profile
                || self.sample.is_some()
                || self.top.is_some()
                || self.ports
                || self.firewall
                || self.external_ip
                || self.rules.is_some()
                || self.state_file.is_some()
                || self.alert_dir.is_some()
                || self.ext.on_alert.is_some()
                || self.ext.webhook_url.is_some()
            {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--fleet --fit cannot be combined with --watch, --hosts, --select, --output-dir, --export-profile, --sample, posture, or alert flags.",
                ));
            }
            let ctx = self.ext.ctx.clone().unwrap_or_else(|| "32768".to_string());
            let chats = self.ext.chats.unwrap_or(1);
            if chats == 0 {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--chats must be at least 1.",
                ));
            }
            if crate::calc::parse_token_count(&ctx).is_err() {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--ctx must be a positive integer or scaled token count (for example 32768 or 32k).",
                ));
            }
            let engine = self
                .ext
                .engine
                .unwrap_or(crate::calc::CalcEngineArg::Llamacpp);
            if let Some(kv) = self.ext.kv_quant
                && crate::calc::validate_kv_quant_for_allocator(engine.into(), kv.into()).is_err()
            {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--kv-quant is incompatible with the selected --engine.",
                ));
            }
            Some(ValidatedFitArgs {
                target: target_raw.to_string(),
                ctx,
                chats,
                engine,
                kv_quant: self.ext.kv_quant,
            })
        } else {
            None
        };

        // Local-only posture and paired-sample flags cannot be used with fleet mode.
        if validated_fleet.is_some()
            && (self.sample.is_some()
                || self.top.is_some()
                || self.ports
                || self.firewall
                || self.external_ip)
        {
            return Err(UsageError::new(
                "invalid_usage",
                "--sample, --top, --ports, --firewall, and --external-ip are local-only and cannot be combined with --hosts or --fleet.",
            ));
        }

        if self.max_file_mb.is_some() && self.record.is_none() {
            return Err(UsageError::new(
                "invalid_usage",
                "--max-file-mb requires --record <PATH>.",
            )
            .with_hint("Specify --record <PATH> alongside --max-file-mb."));
        }

        let record_cfg = if let Some(path) = &self.record {
            if path.as_os_str().is_empty() {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--record must specify a non-empty history file path.",
                ));
            }
            let max_file_bytes = match self.max_file_mb {
                Some(0) => {
                    return Err(UsageError::new(
                        "invalid_usage",
                        "--max-file-mb must be a positive integer.",
                    ));
                }
                Some(mb) => match mb.checked_mul(1_048_576) {
                    Some(bytes) => Some(bytes),
                    None => {
                        return Err(UsageError::new(
                            "invalid_usage",
                            "--max-file-mb exceeds supported u64 byte range.",
                        ));
                    }
                },
                None => None,
            };
            Some(RecordConfig {
                path: path.clone(),
                max_file_bytes,
            })
        } else {
            None
        };

        if let Some(top_n) = self.top
            && !(1..=100).contains(&top_n)
        {
            return Err(UsageError::new(
                "invalid_usage",
                "--top must be an integer between 1 and 100.",
            )
            .with_hint("Example: --top 10"));
        }

        let sample_dur = if let Some(raw) = &self.sample {
            let dur = parse_duration(raw)?;
            let ms = u64::try_from(dur.as_millis()).unwrap_or(u64::MAX);
            if !(MIN_SAMPLE_MS..=MAX_SAMPLE_MS).contains(&ms) {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--sample duration must be between 100ms and 60s.",
                )
                .with_hint("Example: --sample 200ms"));
            }
            Some(dur)
        } else {
            None
        };

        if self.export_profile {
            if matches!(self.format, Some(FormatArg::Text | FormatArg::Jsonl)) {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--export-profile emits single JSON only and cannot be combined with --format text or jsonl.",
                )
                .with_hint("Remove --format text/jsonl."));
            }
            if self.select.is_some() {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--export-profile cannot be combined with --select.",
                )
                .with_hint(
                    "Remove --select to export a complete HardwareProfileRegistry v1 JSON.",
                ));
            }
            if self.watch
                || sample_dur.is_some()
                || self.top.is_some()
                || self.ports
                || self.firewall
                || self.external_ip
                || self.interval.is_some()
                || self.window.is_some()
                || self.max_ring_mb.is_some()
                || self.record.is_some()
                || self.max_file_mb.is_some()
                || self.rules.is_some()
                || self.state_file.is_some()
                || self.alert_dir.is_some()
                || self.ext.on_alert.is_some()
                || self.ext.webhook_url.is_some()
            {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--export-profile cannot be combined with --watch, --sample, --record, --max-file-mb, --rules, --state-file, alert sinks, or posture flags.",
                ));
            }
        }

        if let Some(on_alert) = &self.ext.on_alert {
            if on_alert.as_os_str().is_empty() || !on_alert.is_absolute() {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--on-alert must specify an absolute executable path.",
                )
                .with_hint("Example: --on-alert /usr/local/bin/notify-alert"));
            }
            if on_alert
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
            {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--on-alert path must not contain '..' traversal segments.",
                ));
            }
        }

        if let Some(raw_url) = self.ext.webhook_url.as_deref()
            && let Err(err) = crate::calc::net_policy::validate_webhook_url_syntax(raw_url)
        {
            return Err(UsageError::new("invalid_usage", err.message)
                .with_hint("Provide a valid http:// or https:// URL without embedded credentials or fragments."));
        }

        let rules_source = match self.rules.as_deref() {
            None => None,
            Some(RULES_DEFAULT_SENTINEL) => Some(RulesSource::DefaultConfig),
            Some("") => {
                return Err(
                    UsageError::new("invalid_usage", "--rules path must not be empty.")
                        .with_hint("Pass --rules for default sysinfo.json or --rules=<PATH>."),
                );
            }
            Some(path) => Some(RulesSource::ExplicitPath(PathBuf::from(path))),
        };

        if let Some(sf) = &self.state_file {
            if sf.as_os_str().is_empty() {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--state-file must specify a non-empty checkpoint path.",
                ));
            }
            if self.watch {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--state-file is for scheduled one-shot checkpoints only and cannot be combined with --watch.",
                )
                .with_hint("Remove --state-file; --watch retains monotonic rule state in memory."));
            }
        }

        if let Some(ad) = &self.alert_dir
            && ad.as_os_str().is_empty()
        {
            return Err(UsageError::new(
                "invalid_usage",
                "--alert-dir must specify a non-empty directory path.",
            ));
        }

        if self.watch && sample_dur.is_some() {
            return Err(UsageError::new(
                "invalid_usage",
                "--watch cannot be combined with --sample.",
            )
            .with_hint("Use --interval with --watch for periodic delta sampling."));
        }

        if !self.watch
            && (self.interval.is_some() || self.window.is_some() || self.max_ring_mb.is_some())
        {
            return Err(UsageError::new(
                "invalid_usage",
                "--interval, --window, and --max-ring-mb require --watch.",
            )
            .with_hint("Add --watch to start periodic bounded streaming."));
        }

        if self.watch {
            if self.json || self.format == Some(FormatArg::Json) {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--watch supports text or --format jsonl only; single --format json is not allowed.",
                )
                .with_hint("Use --format jsonl for machine-readable watch streams."));
            }
            if self.output_dir.is_some() {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--watch cannot be combined with --output-dir.",
                ));
            }
            if self.pretty {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--pretty is only valid for single JSON documents and cannot be used with --watch.",
                ));
            }
        }

        let watch_cfg = if self.watch {
            let interval = match &self.interval {
                Some(raw) => parse_duration(raw)?,
                None => {
                    if validated_fleet.is_some() {
                        DEFAULT_FLEET_WATCH_INTERVAL
                    } else {
                        DEFAULT_LOCAL_WATCH_INTERVAL
                    }
                }
            };
            let window = match &self.window {
                Some(raw) => parse_duration(raw)?,
                None => DEFAULT_WATCH_WINDOW,
            };
            if window < interval {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--window must be greater than or equal to --interval.",
                )
                .with_hint("Increase --window or decrease --interval."));
            }
            let max_ring_mb = match self.max_ring_mb {
                Some(n) if (1..=1024).contains(&n) => n as usize,
                Some(_) => {
                    return Err(UsageError::new(
                        "invalid_usage",
                        "--max-ring-mb must be an integer between 1 and 1024.",
                    ));
                }
                None => DEFAULT_MAX_RING_MB,
            };
            Some(WatchConfig {
                interval,
                window,
                max_ring_mb,
            })
        } else {
            None
        };

        if let Some(dir) = &self.output_dir {
            if matches!(self.format, Some(FormatArg::Text | FormatArg::Jsonl)) {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--output-dir only supports single JSON snapshots or profile exports.",
                )
                .with_hint("Remove --format text/jsonl or omit --output-dir."));
            }
            if dir.as_os_str().is_empty() {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--output-dir must specify a non-empty directory path.",
                ));
            }
        }

        let format = if self.format == Some(FormatArg::Jsonl) {
            ResolvedFormat::Jsonl
        } else if self.json
            || self.format == Some(FormatArg::Json)
            || self.export_profile
            || self.output_dir.is_some()
        {
            ResolvedFormat::Json
        } else {
            ResolvedFormat::Text
        };

        if self.pretty && format != ResolvedFormat::Json {
            return Err(UsageError::new(
                "invalid_usage",
                "--pretty requires single JSON output (not text or jsonl).",
            )
            .with_hint("Pass --json or --format json alongside --pretty."));
        }

        let mode = if self.export_profile {
            RunMode::ExportProfile
        } else if validated_fit.is_some() {
            RunMode::Fit
        } else if self.watch {
            RunMode::Watch
        } else if validated_fleet.is_some() {
            RunMode::Fleet
        } else if sample_dur.is_some() {
            RunMode::Sample
        } else {
            RunMode::Snapshot
        };

        Ok(ValidatedInvocation {
            core: ValidatedArgs {
                mode,
                format,
                pretty: self.pretty,
                select: self.select.clone(),
                output_dir: self.output_dir.clone(),
                sample: sample_dur,
                top: self.top.map(|n| n as usize),
                ports: self.ports,
                firewall: self.firewall,
                external_ip: self.external_ip,
                watch: watch_cfg,
            },
            record: record_cfg,
            report: None,
            alerts: AlertConfig {
                rules: rules_source,
                state_file: self.state_file.clone(),
                alert_dir: self.alert_dir.clone(),
                on_alert: self.ext.on_alert.clone(),
                webhook_url: self.ext.webhook_url.clone(),
            },
            fleet: validated_fleet,
            fleet_init: None,
            fit: validated_fit,
            serve: None,
        })
    }

    /// Validates flag combinations, duration/integer bounds, and resolves effective mode and output format.
    ///
    /// Accepts `&self`.
    /// Returns [`ValidatedArgs`] on success.
    /// Returns [`UsageError`] with code `"invalid_usage"` on any conflict or out-of-range parameter.
    #[allow(dead_code)]
    pub fn validate(&self) -> Result<ValidatedArgs, UsageError> {
        self.validate_full().map(|inv| inv.core)
    }
}

/// Parses and validates a comma-separated `--hosts <CSV>` alias list (`1..=64` unique aliases).
///
/// Enforces ADR-004 alias syntax `^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$`, rejecting empty entries,
/// whitespace, options, `user@host`, shell syntax, duplicates (case-insensitive), and >64 hosts.
/// Accepts `raw: &str`. Returns ordered `Vec<String>` or [`UsageError`] (exit `64`).
pub fn parse_hosts_csv(raw: &str) -> Result<Vec<String>, UsageError> {
    if raw.is_empty() {
        return Err(UsageError::new(
            "invalid_usage",
            "--hosts must contain at least one SSH host alias.",
        ));
    }
    let mut hosts = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for token in raw.split(',') {
        if token.is_empty() {
            return Err(UsageError::new(
                "invalid_usage",
                "--hosts contains an empty alias entry.",
            ));
        }
        if !crate::sysinfo::config::is_valid_host_identifier(token) {
            return Err(UsageError::new(
                "invalid_usage",
                "Invalid SSH host alias in --hosts; expected [A-Za-z0-9][A-Za-z0-9._-]{0,62}.",
            )
            .with_hint(
                "Use literal ~/.ssh/config Host aliases without user@, flags, or shell syntax.",
            ));
        }
        if !seen.insert(token.to_ascii_lowercase()) {
            return Err(UsageError::new(
                "invalid_usage",
                "Duplicate host alias in --hosts (aliases must be unique case-insensitively).",
            ));
        }
        hosts.push(token.to_string());
        if hosts.len() > crate::sysinfo::config::MAX_FLEET_HOSTS {
            return Err(UsageError::new(
                "invalid_usage",
                "--hosts exceeds the maximum of 64 hosts.",
            ));
        }
    }
    Ok(hosts)
}

/// Parses a strictly positive bounded duration string (`ms`, `s`, `m`, `h`, or `d` through `365d`).
///
/// Accepts `raw: &str` containing only ASCII digits followed by one unit suffix.
/// Returns a [`Duration`] on success.
/// Returns [`UsageError`] with code `"invalid_usage"` on empty input, whitespace, signs,
/// floating-point values, zero, unknown suffixes, integer overflow, or values above `365d`.
#[allow(dead_code)]
pub fn parse_duration(raw: &str) -> Result<Duration, UsageError> {
    if raw.is_empty() {
        return Err(
            UsageError::new("invalid_usage", "Duration must not be empty.")
                .with_hint("Use a positive integer with unit ms, s, m, h, or d (up to 365d)."),
        );
    }

    if raw.bytes().any(|b| b.is_ascii_whitespace()) {
        return Err(
            UsageError::new("invalid_usage", "Duration must not contain whitespace.")
                .with_hint("Use a compact value such as 200ms, 5s, 10m, 2h, or 7d."),
        );
    }

    let digit_end = raw.bytes().take_while(u8::is_ascii_digit).count();
    if digit_end == 0 {
        return Err(UsageError::new(
            "invalid_usage",
            "Duration must start with a positive integer.",
        )
        .with_hint("Use a positive integer with unit ms, s, m, h, or d (up to 365d)."));
    }

    let (digits, suffix) = raw.split_at(digit_end);
    let multiplier_ms: u64 = match suffix {
        "ms" => 1,
        "s" => 1_000,
        "m" => 60_000,
        "h" => 3_600_000,
        "d" => 86_400_000,
        _ => {
            return Err(UsageError::new(
                "invalid_usage",
                "Duration has an invalid or missing unit suffix.",
            )
            .with_hint("Supported suffixes are ms, s, m, h, and d (integers only, up to 365d)."));
        }
    };

    let amount = digits.parse::<u64>().map_err(|_| {
        UsageError::new("invalid_usage", "Duration exceeds maximum supported range.")
            .with_hint("Maximum supported duration is 365d.")
    })?;

    if amount == 0 {
        return Err(UsageError::new(
            "invalid_usage",
            "Duration must be greater than zero.",
        ));
    }

    let total_ms = amount.checked_mul(multiplier_ms).ok_or_else(|| {
        UsageError::new("invalid_usage", "Duration exceeds maximum supported range.")
            .with_hint("Maximum supported duration is 365d.")
    })?;

    if total_ms > MAX_DURATION_MS {
        return Err(
            UsageError::new("invalid_usage", "Duration exceeds the 365d maximum.")
                .with_hint("Use a duration of at most 365d."),
        );
    }

    Ok(Duration::from_millis(total_ms))
}

/// Inspects raw `OsString` arguments before Clap parsing to determine whether `sysinfo`
/// parse errors must be emitted as a structured `glassbox.sysinfo/v1` JSON error object.
///
/// Accepts the raw process argument slice `argv` (where `argv[0]` is the executable name).
/// Returns `true` whenever `argv[1]` is `"sysinfo"` and machine output is requested before
/// literal `"--"` via `--json`, `--format=json`, `--format=jsonl`, split `--format json|jsonl`,
/// `--export-profile`, or `--output-dir` (without explicit `--format text`/`--format=text`).
/// Callers (`main.rs`) still let Clap handle genuine `ErrorKind::DisplayHelp` and
/// `ErrorKind::DisplayVersion` exits (`0`) normally, while converting rejected combinations such
/// as `sysinfo --format json --bogus --help` or `sysinfo --json --version` into sanitized JSON
/// errors on stdout with exit `64`.
/// Performs no I/O and cannot fail.
pub fn preflight_machine_output(argv: &[OsString]) -> bool {
    if argv.get(1).and_then(|arg| arg.to_str()) != Some("sysinfo") {
        return false;
    }

    let mut explicit_machine = false;
    let mut saw_output_dir = false;
    let mut explicit_text = false;
    let mut saw_subcommand = false;

    let mut idx = 2;
    while idx < argv.len() {
        let os_arg = &argv[idx];
        let bytes = os_arg.as_encoded_bytes();

        if bytes == b"--" {
            break;
        }

        if let Some(arg) = os_arg.to_str() {
            match arg {
                "report" | "fleet" => {
                    saw_subcommand = true;
                }
                "--json" | "--export-profile" | "--format=json" | "--format=jsonl" => {
                    explicit_machine = true;
                }
                "--format=text" => {
                    explicit_text = true;
                }
                "--format" => {
                    if let Some(next) = argv.get(idx + 1)
                        && !next.as_encoded_bytes().starts_with(b"-")
                    {
                        if let Some(val) = next.to_str() {
                            match val {
                                "json" | "jsonl" => explicit_machine = true,
                                "text" => explicit_text = true,
                                _ => {}
                            }
                        }
                        idx += 1;
                    }
                }
                "--output-dir" => {
                    saw_output_dir = true;
                    if let Some(next) = argv.get(idx + 1)
                        && !next.as_encoded_bytes().starts_with(b"-")
                    {
                        idx += 1;
                    }
                }
                "--select" | "--sample" | "--top" | "--interval" | "--window" | "--max-ring-mb"
                | "--record" | "--max-file-mb" | "--from" | "--since" | "--state-file"
                | "--alert-dir" | "--on-alert" | "--webhook-url" | "--hosts" | "--timeout"
                | "--fit" | "--ctx" | "--chats" | "--engine" | "--kv-quant" | "--bind"
                | "--token-env" | "--ring" | "--idle-sleep" => {
                    if let Some(next) = argv.get(idx + 1)
                        && !next.as_encoded_bytes().starts_with(b"-")
                    {
                        idx += 1;
                    }
                }
                "--rules" => {
                    if let Some(next) = argv.get(idx + 1)
                        && !next.as_encoded_bytes().starts_with(b"-")
                        && !matches!(next.to_str(), Some("report" | "fleet"))
                    {
                        idx += 1;
                    }
                }
                _ => {
                    if bytes.starts_with(b"--output-dir=") {
                        saw_output_dir = true;
                    }
                }
            }
        } else if bytes.starts_with(b"--output-dir=") {
            saw_output_dir = true;
        }

        idx += 1;
    }

    explicit_machine || (saw_output_dir && !explicit_text && !saw_subcommand)
}

/// Sanitizes diagnostic text by collapsing ASCII control characters into spaces,
/// trimming outer whitespace, and truncating strictly within `MAX_DIAGNOSTIC_BYTES`
/// on a valid UTF-8 character boundary.
///
/// Accepts `raw: &str`.
/// Returns a sanitized `String` with byte length `<= 256`.
/// Performs no I/O and cannot fail.
pub(crate) fn sanitize_diagnostic(raw: &str) -> String {
    let mut cleaned = String::with_capacity(raw.len().min(MAX_DIAGNOSTIC_BYTES));
    let mut prev_space = false;

    for ch in raw.chars() {
        let mapped = if ch.is_control() { ' ' } else { ch };
        if mapped == ' ' {
            if cleaned.is_empty() || prev_space {
                continue;
            }
            prev_space = true;
        } else {
            prev_space = false;
        }

        if cleaned.len() + mapped.len_utf8() > MAX_DIAGNOSTIC_BYTES {
            break;
        }
        cleaned.push(mapped);
    }

    while cleaned.ends_with(' ') {
        cleaned.pop();
    }

    cleaned
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper converting string slices to `Vec<OsString>` for argv preflight tests.
    ///
    /// Accepts `items: &[&str]`.
    /// Returns `Vec<OsString>`.
    /// Cannot fail.
    fn os_argv(items: &[&str]) -> Vec<OsString> {
        items.iter().map(OsString::from).collect()
    }

    /// Verifies `preflight_machine_output` across split, joined, shorthand, export, output-dir,
    /// help/version preservation, `--` termination, and non-sysinfo verbs.
    ///
    /// Accepts no arguments.
    /// Returns nothing; panics if any assertion fails.
    /// Cannot fail outside assertion failures.
    #[test]
    fn preflight_machine_output_matrix() {
        assert!(preflight_machine_output(&os_argv(&[
            "glassbox", "sysinfo", "--format", "json", "--bogus"
        ])));
        assert!(preflight_machine_output(&os_argv(&[
            "glassbox",
            "sysinfo",
            "--format=json",
            "--bogus"
        ])));
        assert!(preflight_machine_output(&os_argv(&[
            "glassbox", "sysinfo", "--format", "jsonl"
        ])));
        assert!(preflight_machine_output(&os_argv(&[
            "glassbox",
            "sysinfo",
            "--format=jsonl"
        ])));
        assert!(preflight_machine_output(&os_argv(&[
            "glassbox", "sysinfo", "--json", "--bogus"
        ])));
        assert!(preflight_machine_output(&os_argv(&[
            "glassbox",
            "sysinfo",
            "--export-profile",
            "--bogus"
        ])));
        assert!(preflight_machine_output(&os_argv(&[
            "glassbox",
            "sysinfo",
            "--output-dir",
            "/tmp/out",
            "--bogus"
        ])));
        assert!(preflight_machine_output(&os_argv(&[
            "glassbox",
            "sysinfo",
            "--output-dir=/tmp/out",
            "--bogus"
        ])));

        // Explicit text overrides implicit output-dir machine detection.
        assert!(!preflight_machine_output(&os_argv(&[
            "glassbox",
            "sysinfo",
            "--output-dir",
            "/tmp/out",
            "--format",
            "text"
        ])));
        assert!(!preflight_machine_output(&os_argv(&[
            "glassbox",
            "sysinfo",
            "--output-dir=/tmp/out",
            "--format=text"
        ])));

        // Machine flags keep preflight true even when `-h`/`--help`/`-V`/`--version` appear in argv;
        // `main.rs` lets genuine `DisplayHelp`/`DisplayVersion` exit 0 while formatting rejected
        // invocations (for example `--format json --bogus --help` or `--json --version`) as JSON!
        assert!(preflight_machine_output(&os_argv(&[
            "glassbox", "sysinfo", "--json", "--help"
        ])));
        assert!(preflight_machine_output(&os_argv(&[
            "glassbox", "sysinfo", "--json", "-h"
        ])));
        assert!(preflight_machine_output(&os_argv(&[
            "glassbox", "sysinfo", "--format", "json", "--bogus", "--help"
        ])));
        assert!(preflight_machine_output(&os_argv(&[
            "glassbox",
            "sysinfo",
            "--json",
            "--version"
        ])));
        assert!(preflight_machine_output(&os_argv(&[
            "glassbox", "sysinfo", "--json", "-V"
        ])));

        // Literal `--` terminates scanning.
        assert!(!preflight_machine_output(&os_argv(&[
            "glassbox", "sysinfo", "--", "--json"
        ])));
        assert!(!preflight_machine_output(&os_argv(&[
            "glassbox",
            "sysinfo",
            "--",
            "--format=json"
        ])));

        // Missing value followed by another flag must not swallow the next flag.
        assert!(preflight_machine_output(&os_argv(&[
            "glassbox", "sysinfo", "--select", "--json"
        ])));
        assert!(preflight_machine_output(&os_argv(&[
            "glassbox", "sysinfo", "--format", "--json"
        ])));
        assert!(!preflight_machine_output(&os_argv(&[
            "glassbox",
            "sysinfo",
            "--output-dir",
            "--format",
            "text"
        ])));
        assert!(!preflight_machine_output(&os_argv(&[
            "glassbox", "sysinfo", "--select", "--help"
        ])));

        // Non-sysinfo verbs and plain sysinfo stay false.
        assert!(!preflight_machine_output(&os_argv(&[
            "glassbox", "calc", "modelfit", "--json"
        ])));
        assert!(!preflight_machine_output(&os_argv(&[
            "glassbox", "sysinfo"
        ])));
        assert!(!preflight_machine_output(&os_argv(&["glassbox"])));
    }

    /// Verifies `parse_duration` boundaries, valid units, and rejection of invalid inputs.
    ///
    /// Accepts no arguments.
    /// Returns nothing; panics if any assertion fails.
    /// Cannot fail outside assertion failures.
    #[test]
    fn parse_duration_boundaries_and_rejections() {
        assert_eq!(
            parse_duration("1ms").expect("1ms valid"),
            Duration::from_millis(1)
        );
        assert_eq!(
            parse_duration("200ms").expect("200ms valid"),
            Duration::from_millis(200)
        );
        assert_eq!(
            parse_duration("5s").expect("5s valid"),
            Duration::from_secs(5)
        );
        assert_eq!(
            parse_duration("5m").expect("5m valid"),
            Duration::from_secs(300)
        );
        assert_eq!(
            parse_duration("24h").expect("24h valid"),
            Duration::from_secs(86_400)
        );
        assert_eq!(
            parse_duration("365d").expect("365d valid"),
            Duration::from_secs(365 * 86_400)
        );

        for invalid in [
            "",
            "0ms",
            "0s",
            "0d",
            "366d",
            "31536000001ms",
            "-1s",
            "+5s",
            "1.5s",
            "5 s",
            " 5s",
            "5s ",
            "5w",
            "10",
            "99999999999999999999999s",
            "18446744073709551615d",
        ] {
            let err = parse_duration(invalid).expect_err("expected duration error");
            assert_eq!(err.code, "invalid_usage", "for input {invalid:?}");
            assert!(err.message.len() <= MAX_DIAGNOSTIC_BYTES);
        }
    }

    /// Verifies `Args::validate` across valid modes and every Slice 1A conflict rule.
    ///
    /// Accepts no arguments.
    /// Returns nothing; panics if any assertion fails.
    /// Cannot fail outside assertion failures.
    #[test]
    fn validate_conflict_matrix() {
        // Default plain invocation -> text snapshot.
        let plain = Args::default().validate().expect("plain args valid");
        assert_eq!(plain.mode, RunMode::Snapshot);
        assert_eq!(plain.format, ResolvedFormat::Text);
        assert!(!plain.pretty);

        // --json + --pretty -> pretty JSON snapshot.
        let json_pretty = Args {
            json: true,
            pretty: true,
            ..Args::default()
        }
        .validate()
        .expect("json pretty valid");
        assert_eq!(json_pretty.format, ResolvedFormat::Json);
        assert!(json_pretty.pretty);

        // --export-profile implies JSON.
        let export = Args {
            export_profile: true,
            ..Args::default()
        };
        assert!(export.wants_machine_output());
        let validated_export = export.validate().expect("export profile valid");
        assert_eq!(validated_export.mode, RunMode::ExportProfile);
        assert_eq!(validated_export.format, ResolvedFormat::Json);

        // --output-dir implies JSON.
        let out_dir = Args {
            output_dir: Some(PathBuf::from("/tmp/gb")),
            ..Args::default()
        };
        assert!(out_dir.wants_machine_output());
        let validated_out = out_dir.validate().expect("output dir valid");
        assert_eq!(validated_out.format, ResolvedFormat::Json);

        // Conflicts must fail with invalid_usage.
        let conflicts = [
            Args {
                json: true,
                format: Some(FormatArg::Text),
                ..Args::default()
            },
            Args {
                export_profile: true,
                format: Some(FormatArg::Text),
                ..Args::default()
            },
            Args {
                export_profile: true,
                select: Some("hw:local:L2:power:*".to_string()),
                ..Args::default()
            },
            Args {
                output_dir: Some(PathBuf::from("/tmp/gb")),
                format: Some(FormatArg::Text),
                ..Args::default()
            },
            Args {
                output_dir: Some(PathBuf::new()),
                ..Args::default()
            },
            Args {
                pretty: true,
                ..Args::default()
            },
            Args {
                pretty: true,
                format: Some(FormatArg::Text),
                ..Args::default()
            },
        ];

        for bad in conflicts {
            let err = bad.validate().expect_err("conflict should fail");
            assert_eq!(err.code, "invalid_usage");
            assert!(err.message.len() <= MAX_DIAGNOSTIC_BYTES);
        }
    }

    /// Verifies Slice 1C `--record`, `--max-file-mb`, and `report` validation rules and preflight checks.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn slice_1c_record_and_report_validation_matrix() {
        // `--max-file-mb` without `--record` fails with exit 64 (`invalid_usage`).
        let err = Args {
            max_file_mb: Some(1),
            ..Args::default()
        }
        .validate_full()
        .expect_err("max-file-mb without record must fail");
        assert_eq!(err.code, "invalid_usage");

        // `--max-file-mb 0` and overflow fail.
        for bad_mb in [0u64, u64::MAX] {
            let err = Args {
                record: Some(PathBuf::from("/tmp/h.jsonl")),
                max_file_mb: Some(bad_mb),
                ..Args::default()
            }
            .validate_full()
            .expect_err("invalid max-file-mb must fail");
            assert_eq!(err.code, "invalid_usage");
        }

        // Valid snapshot + `--record` + `--max-file-mb 1`.
        let inv = Args {
            record: Some(PathBuf::from("/tmp/h.jsonl")),
            max_file_mb: Some(1),
            ..Args::default()
        }
        .validate_full()
        .expect("valid record config");
        assert_eq!(inv.core.mode, RunMode::Snapshot);
        assert_eq!(
            inv.record.as_ref().and_then(|r| r.max_file_bytes),
            Some(1_048_576)
        );

        // `report --from PATH --since 1d` accepts text/json/jsonl and `--output-dir` for all three.
        let rep_text_out = Args {
            command: Some(SysinfoCommand::Report(ReportArgs {
                from: PathBuf::from("/tmp/h.jsonl"),
                since: "1d".to_string(),
            })),
            output_dir: Some(PathBuf::from("/tmp/out")),
            ..Args::default()
        };
        assert!(!rep_text_out.wants_machine_output());
        let inv_rep = rep_text_out
            .validate_full()
            .expect("valid text report with output-dir");
        assert_eq!(inv_rep.core.mode, RunMode::Report);
        assert_eq!(inv_rep.core.format, ResolvedFormat::Text);

        let rep_jsonl_out = Args {
            command: Some(SysinfoCommand::Report(ReportArgs {
                from: PathBuf::from("/tmp/h.jsonl"),
                since: "24h".to_string(),
            })),
            format: Some(FormatArg::Jsonl),
            output_dir: Some(PathBuf::from("/tmp/out")),
            ..Args::default()
        };
        assert!(rep_jsonl_out.wants_machine_output());
        let inv_jsonl = rep_jsonl_out.validate_full().expect("valid jsonl report");
        assert_eq!(inv_jsonl.core.format, ResolvedFormat::Jsonl);

        // `report` rejects live/watch/record flags.
        let bad_rep = Args {
            command: Some(SysinfoCommand::Report(ReportArgs {
                from: PathBuf::from("/tmp/h.jsonl"),
                since: "1d".to_string(),
            })),
            watch: true,
            ..Args::default()
        }
        .validate_full()
        .expect_err("report + watch must fail");
        assert_eq!(bad_rep.code, "invalid_usage");

        // Preflight for `report --output-dir` stays text unless JSON/JSONL explicitly requested.
        assert!(!preflight_machine_output(&os_argv(&[
            "glassbox",
            "sysinfo",
            "report",
            "--from",
            "/tmp/h.jsonl",
            "--since",
            "1d",
            "--output-dir",
            "/tmp/out"
        ])));
        assert!(preflight_machine_output(&os_argv(&[
            "glassbox",
            "sysinfo",
            "report",
            "--from",
            "/tmp/h.jsonl",
            "--since",
            "1d",
            "--format",
            "json",
            "--watch"
        ])));
    }
}
