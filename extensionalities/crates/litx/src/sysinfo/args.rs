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

/// Output format selector for `glassbox sysinfo --format`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum FormatArg {
    /// Human-readable plain text report.
    #[value(name = "text")]
    Text,
    /// Single structured `glassbox.sysinfo/v1` JSON document.
    #[value(name = "json")]
    Json,
}

/// CLI arguments for `glassbox sysinfo` (Slice 1A).
#[derive(Debug, Clone, Default, PartialEq, Eq, clap::Args)]
pub struct Args {
    /// Explicit output format (`text` or `json`).
    #[arg(long, value_enum)]
    pub format: Option<FormatArg>,

    /// Shorthand alias for `--format json`.
    #[arg(long, default_value_t = false)]
    pub json: bool,

    /// Pretty-print a single JSON document (invalid with text output).
    #[arg(long, default_value_t = false)]
    pub pretty: bool,

    /// Comma-separated HwRAM selector globs (`hw:<fleet>:<layer>:<noun>:<host>[:<entity>[:<sub_plane>]]`).
    #[arg(long)]
    pub select: Option<String>,

    /// Emit a bare `HardwareProfileRegistry` v1 JSON document for `glassbox calc modelfit`.
    #[arg(long, default_value_t = false)]
    pub export_profile: bool,

    /// Publish one-shot JSON output privately (`0700`/`0600`, no overwrite) into this directory.
    #[arg(long)]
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
}

/// Validated execution mode for Slice 1A `glassbox sysinfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunMode {
    /// Local instant hardware snapshot.
    Snapshot,
    /// Bare `HardwareProfileRegistry` v1 export.
    ExportProfile,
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
}

impl Args {
    /// Reports whether these arguments request machine-readable JSON output.
    ///
    /// Accepts `&self`.
    /// Returns `true` when `--json`, `--format json`, `--export-profile`, or `--output-dir`
    /// (without explicit `--format text`) is set; otherwise `false`.
    /// Performs no I/O and cannot fail.
    pub fn wants_machine_output(&self) -> bool {
        if self.json || self.format == Some(FormatArg::Json) || self.export_profile {
            return true;
        }
        self.output_dir.is_some() && self.format != Some(FormatArg::Text)
    }

    /// Validates flag combinations and resolves effective mode and output format.
    ///
    /// Accepts `&self`.
    /// Returns [`ValidatedArgs`] on success.
    /// Returns [`UsageError`] with code `"invalid_usage"` on conflicting formats, invalid
    /// `--pretty` with text output, `--export-profile` with `--select` or `--format text`,
    /// or `--output-dir` with `--format text` or an empty path.
    pub fn validate(&self) -> Result<ValidatedArgs, UsageError> {
        if self.json && self.format == Some(FormatArg::Text) {
            return Err(UsageError::new(
                "invalid_usage",
                "Conflicting output formats: --json cannot be combined with --format text.",
            )
            .with_hint("Remove --json or pass --format json."));
        }

        if self.export_profile && self.format == Some(FormatArg::Text) {
            return Err(UsageError::new(
                "invalid_usage",
                "--export-profile emits JSON only and cannot be combined with --format text.",
            )
            .with_hint("Remove --format text."));
        }

        if self.export_profile && self.select.is_some() {
            return Err(UsageError::new(
                "invalid_usage",
                "--export-profile cannot be combined with --select.",
            )
            .with_hint("Remove --select to export a complete HardwareProfileRegistry v1 JSON."));
        }

        if let Some(dir) = &self.output_dir {
            if self.format == Some(FormatArg::Text) {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--output-dir only supports JSON snapshots or profile exports.",
                )
                .with_hint("Remove --format text or omit --output-dir."));
            }
            if dir.as_os_str().is_empty() {
                return Err(UsageError::new(
                    "invalid_usage",
                    "--output-dir must specify a non-empty directory path.",
                ));
            }
        }

        let format = if self.json
            || self.format == Some(FormatArg::Json)
            || self.export_profile
            || self.output_dir.is_some()
        {
            ResolvedFormat::Json
        } else {
            ResolvedFormat::Text
        };

        if self.pretty && format == ResolvedFormat::Text {
            return Err(
                UsageError::new("invalid_usage", "--pretty requires JSON output.")
                    .with_hint("Pass --json or --format json alongside --pretty."),
            );
        }

        let mode = if self.export_profile {
            RunMode::ExportProfile
        } else {
            RunMode::Snapshot
        };

        Ok(ValidatedArgs {
            mode,
            format,
            pretty: self.pretty,
            select: self.select.clone(),
            output_dir: self.output_dir.clone(),
        })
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
                "--select" => {
                    if let Some(next) = argv.get(idx + 1)
                        && !next.as_encoded_bytes().starts_with(b"-")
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

    explicit_machine || (saw_output_dir && !explicit_text)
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
}
