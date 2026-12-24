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

/// Default local watch interval (`5s`).
pub const DEFAULT_LOCAL_WATCH_INTERVAL: Duration = Duration::from_secs(5);

/// Default watch retention window (`5m`).
pub const DEFAULT_WATCH_WINDOW: Duration = Duration::from_secs(300);

/// Default bounded ring arena cap in MiB (`32 MiB`).
pub const DEFAULT_MAX_RING_MB: usize = 32;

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

/// CLI arguments for `glassbox sysinfo` (Slices 1A–1D).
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

    /// Watch tick cadence (default `5s` local; warns below `1s`).
    #[arg(long)]
    pub interval: Option<String>,

    /// Watch ring retention window (default `5m`; must be `>= interval`).
    #[arg(long)]
    pub window: Option<String>,

    /// Hard ring arena cap in MiB (`1..=1024`, default `32`).
    #[arg(long)]
    pub max_ring_mb: Option<u32>,

    /// Opt-in append-only UTC JSONL history path (snapshot/watch only; local anchored `0600` file).
    #[arg(long)]
    pub record: Option<PathBuf>,

    /// Optional per-segment size cap in MiB before exclusive rotation (requires `--record`).
    #[arg(long)]
    pub max_file_mb: Option<u64>,

    /// Load declarative alert rules from default `sysinfo.json` or an explicit JSON file (`--rules[=<PATH>]`).
    #[arg(long, num_args = 0..=1, default_missing_value = RULES_DEFAULT_SENTINEL)]
    pub rules: Option<String>,

    /// Opt-in locked atomic checkpoint file for scheduled one-shot rule continuity (snapshot/sample only).
    #[arg(long)]
    pub state_file: Option<PathBuf>,

    /// Opt-in private directory (`0700`/`0600`) publishing one immutable transition JSON per event ID.
    #[arg(long)]
    pub alert_dir: Option<PathBuf>,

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
    /// Bounded continuous watch loop (`text` or `jsonl`).
    Watch,
    /// Bare `HardwareProfileRegistry` v1 export.
    ExportProfile,
    /// Offline history rollup report (`report --from <PATH> --since <DUR>`).
    Report,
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

/// Validated Slice 1D alerting, checkpoint, and sink options.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AlertConfig {
    /// Optional explicit rules source (`--rules[=<PATH>]`).
    pub rules: Option<RulesSource>,
    /// Optional scheduled one-shot checkpoint path (`--state-file <PATH>`).
    pub state_file: Option<PathBuf>,
    /// Optional private transition publication directory (`--alert-dir <DIR>`).
    pub alert_dir: Option<PathBuf>,
}

/// Complete validated `glassbox sysinfo` invocation combining core planner args with Slices 1C–1D options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedInvocation {
    /// Core HwRAM planner and rendering arguments.
    pub core: ValidatedArgs,
    /// Opt-in history recording configuration (snapshot/sample/watch only).
    pub record: Option<RecordConfig>,
    /// Offline report configuration when `core.mode == RunMode::Report`.
    pub report: Option<ValidatedReportArgs>,
    /// Opt-in rules, scheduled state checkpoint, and alert sink configuration.
    pub alerts: AlertConfig,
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
        if matches!(self.command, Some(SysinfoCommand::Report(_))) {
            return false;
        }
        self.output_dir.is_some() && self.format != Some(FormatArg::Text)
    }

    /// Validates all CLI arguments and subcommands, returning [`ValidatedInvocation`] (core args plus Slice 1C options).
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
                || self.export_profile
            {
                return Err(UsageError::new(
                    "invalid_usage",
                    "`sysinfo report` accepts only --from, --since, --format, --json, --pretty, and --output-dir.",
                )
                .with_hint("Remove live collection, watch, selector, rules, export, or recording flags."));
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
            });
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
            {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--export-profile cannot be combined with --watch, --sample, --record, --rules, --state-file, --alert-dir, or posture flags.",
                ));
            }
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
                None => DEFAULT_LOCAL_WATCH_INTERVAL,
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
        } else if self.watch {
            RunMode::Watch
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
            },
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
/// Returns `true` only when `argv[1]` is `"sysinfo"`, no help/version flag appears before
/// literal `"--"`, and machine output is requested via `--json`, `--format=json`,
/// `--format=jsonl`, split `--format json|jsonl`, `--export-profile`, or `--output-dir`
/// (without explicit `--format text`/`--format=text`).
/// Performs no I/O and cannot fail.
pub fn preflight_machine_output(argv: &[OsString]) -> bool {
    if argv.get(1).and_then(|arg| arg.to_str()) != Some("sysinfo") {
        return false;
    }

    let mut explicit_machine = false;
    let mut saw_output_dir = false;
    let mut explicit_text = false;
    let mut saw_report_subcommand = false;

    let mut idx = 2;
    while idx < argv.len() {
        let os_arg = &argv[idx];
        let bytes = os_arg.as_encoded_bytes();

        if bytes == b"--" {
            break;
        }

        if let Some(arg) = os_arg.to_str() {
            if matches!(arg, "-h" | "--help" | "-V" | "--version") {
                return false;
            }

            match arg {
                "report" => {
                    saw_report_subcommand = true;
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
                | "--alert-dir" => {
                    if let Some(next) = argv.get(idx + 1)
                        && !next.as_encoded_bytes().starts_with(b"-")
                    {
                        idx += 1;
                    }
                }
                "--rules" => {
                    if let Some(next) = argv.get(idx + 1)
                        && !next.as_encoded_bytes().starts_with(b"-")
                        && next.to_str() != Some("report")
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

    explicit_machine || (saw_output_dir && !explicit_text && !saw_report_subcommand)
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

        // Help and version flags always preserve normal CLI help/version behavior.
        assert!(!preflight_machine_output(&os_argv(&[
            "glassbox", "sysinfo", "--json", "--help"
        ])));
        assert!(!preflight_machine_output(&os_argv(&[
            "glassbox", "sysinfo", "--json", "-h"
        ])));
        assert!(!preflight_machine_output(&os_argv(&[
            "glassbox",
            "sysinfo",
            "--json",
            "--version"
        ])));
        assert!(!preflight_machine_output(&os_argv(&[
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
