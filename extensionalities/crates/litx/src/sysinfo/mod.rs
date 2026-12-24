//! Module: glassbox-cli `sysinfo` command entry point and artifact publication.
//! File: sysinfo/mod.rs.
//! Responsibility: Wire `sysinfo` CLI execution, pre-Clap machine error formatting, bounded passive hardware collection, bare `HardwareProfileRegistry` v1 export, and private `0700`/`0600` no-overwrite publication.

pub mod args;
pub mod frame;
pub mod history;
pub mod plan;
pub mod render;
pub mod report;
pub mod sample;
pub mod watch;

pub use args::{Args, preflight_machine_output};

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Soft local wall-clock budget in milliseconds for instant passive hardware collection.
const INSTANT_BUDGET_MS: u64 = 40;

/// Emits a sanitized `glassbox.sysinfo/v1` JSON error object for a pre-Clap argument parse failure.
///
/// Maps `error.kind()` to a static local template so raw argv values, secret tokens, and Clap
/// formatting strings are never echoed to stdout. Accepts `error: &clap::Error` and `out: &mut dyn Write`.
/// Writes one compact JSON line ending in `\n`, flushes `out`, and returns exit code `64`.
/// Write errors on `out` are ignored so the caller still exits with usage status `64`.
pub fn emit_pre_clap_error(error: &clap::Error, out: &mut dyn Write) -> i32 {
    let message = match error.kind() {
        clap::error::ErrorKind::UnknownArgument => {
            "Unknown option or argument for glassbox sysinfo."
        }
        clap::error::ErrorKind::InvalidValue | clap::error::ErrorKind::ValueValidation => {
            "Invalid option value for glassbox sysinfo."
        }
        clap::error::ErrorKind::ArgumentConflict => "Conflicting options for glassbox sysinfo.",
        clap::error::ErrorKind::MissingRequiredArgument
        | clap::error::ErrorKind::MissingSubcommand => {
            "Missing required argument for glassbox sysinfo."
        }
        clap::error::ErrorKind::TooManyValues | clap::error::ErrorKind::TooFewValues => {
            "Invalid number of values for a glassbox sysinfo option."
        }
        _ => "Invalid command-line usage for glassbox sysinfo.",
    };

    let err_frame = frame::Frame::error(
        frame::ERR_INVALID_USAGE,
        message,
        Some("Run `glassbox sysinfo --help` for valid options."),
        None,
        None,
    );
    let _ = render::render_json(&err_frame, false, out);
    let _ = out.flush();
    64
}

/// Writes a compact `glassbox.sysinfo/v1` error frame to `out` and flushes the stream.
///
/// Accepts stable error `code: &str`, operator `message: &str`, and destination `out: &mut dyn Write`.
/// Returns nothing; best-effort writes compact JSON + `\n` and flushes `out`.
/// Suppresses write errors because the caller is already on an error exit path.
fn emit_error_frame(code: &str, message: &str, out: &mut dyn Write) {
    let err_frame = frame::Frame::error(code, message, None, None, None);
    let _ = render::render_json(&err_frame, false, out);
    let _ = out.flush();
}

/// Emits a validated CLI or selector [`args::UsageError`] in machine JSON or plain-text stderr form.
///
/// Accepts `usage_err: &args::UsageError`, `machine_out: bool`, and `out: &mut dyn Write`.
/// Returns exit code `64` after emitting compact `glassbox.sysinfo/v1` JSON to `out` when
/// `machine_out` is `true`, or printing `error: <message>` to stderr otherwise.
/// Best-effort flushes `out` and never panics.
fn emit_usage_error(usage_err: &args::UsageError, machine_out: bool, out: &mut dyn Write) -> i32 {
    if machine_out {
        let err_frame = frame::Frame::from_usage_error(usage_err);
        let _ = render::render_json(&err_frame, false, out);
        let _ = out.flush();
    } else {
        eprintln!("error: {}", usage_err.message);
    }
    64
}

/// Maps an I/O publication failure into a bounded, sanitized diagnostic capped at 256 UTF-8 bytes.
///
/// Accepts `err: &std::io::Error` returned by directory initialization or artifact publication.
/// Returns a sanitized `String` with control characters removed and length `<= 256` bytes.
/// Performs no I/O and cannot fail.
fn sanitize_io_pub_error(err: &std::io::Error) -> String {
    let raw = match err.kind() {
        std::io::ErrorKind::AlreadyExists => {
            "Output artifact already exists; refusing to overwrite.".to_string()
        }
        std::io::ErrorKind::PermissionDenied => {
            "Output directory permission denied or mode is broader than 0700.".to_string()
        }
        std::io::ErrorKind::Unsupported => {
            "Private artifact publication is unsupported on this platform.".to_string()
        }
        std::io::ErrorKind::InvalidInput => {
            let detail = err.to_string();
            if detail.contains("symbolic-link") {
                "Symbolic-link output path component or target rejected.".to_string()
            } else {
                format!("Invalid output publication path: {detail}")
            }
        }
        _ => format!("Failed to publish output artifact: {err}"),
    };
    frame::sanitize_message(&raw)
}

/// Publishes one sysinfo JSON artifact privately (`0700` dir, `0600` file, no-overwrite, no-follow).
///
/// Accepts destination directory `dir: &Path`, single filename `filename: &str`, and complete
/// payload `bytes: &[u8]`. On Linux and macOS, initializes and validates `dir` through anchored
/// no-follow descriptors (`0700`) before publishing `filename` with exclusive `0600` no-overwrite
/// semantics; on unsupported hosts, calls `publish_single_file` directly so `Unsupported` is
/// returned without creating any directory. Returns the published [`PathBuf`] on success or an
/// [`std::io::Error`] on symlink rejection, non-private directory mode, collision, or I/O failure.
fn publish_sysinfo_artifact(dir: &Path, filename: &str, bytes: &[u8]) -> std::io::Result<PathBuf> {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        let validated_dir = crate::output::initialize_output_directory(dir)?;
        crate::output::publish_single_file(&validated_dir.join(filename), bytes)
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        crate::output::publish_single_file(&dir.join(filename), bytes)
    }
}

/// Emits an operational error in machine JSON (`glassbox.sysinfo/v1`) or stderr plain-text form.
///
/// Accepts `code`, `message`, `machine_out`, and `out`. Returns exit code `1`.
fn emit_operational_error(
    code: &str,
    message: &str,
    machine_out: bool,
    out: &mut dyn Write,
) -> i32 {
    if machine_out {
        emit_error_frame(code, message, out);
    } else {
        eprintln!("error[{code}]: {}", frame::sanitize_message(message));
    }
    1
}

/// Maps a history I/O failure into a sanitized diagnostic capped at 256 UTF-8 bytes.
///
/// Accepts `err: &std::io::Error`. Returns a sanitized [`String`]. Performs no I/O.
fn sanitize_history_io_error(err: &std::io::Error) -> String {
    let raw = match err.kind() {
        std::io::ErrorKind::WouldBlock => {
            "History file is currently locked by another writer.".to_string()
        }
        std::io::ErrorKind::NotFound => "History file does not exist.".to_string(),
        std::io::ErrorKind::Unsupported => {
            "Private anchored history storage is unsupported on this platform.".to_string()
        }
        _ => err.to_string(),
    };
    frame::sanitize_message(&raw)
}

/// Executes `glassbox sysinfo` synchronously without config file reads, Tokio startup, or sleeps.
///
/// Accepts parsed [`Args`] and output writer `out: &mut dyn Write`. Validates flag combinations,
/// handles offline `report` without touching hardware, compiles the HwRAM execution plan for live
/// modes, collects passive/sampled/watched facts, optionally records compact UTC JSONL history,
/// and dispatches either bare `HardwareProfileRegistry` v1 export or a `glassbox.sysinfo/v1`
/// envelope with optional private `--output-dir` publication.
/// Returns a CLI exit code (`0` healthy, `1` operational/publication/history/write failure, `2`
/// degraded, or `64` usage/selector error). Never panics on runtime I/O or validation errors.
pub fn run(args: Args, out: &mut dyn Write) -> i32 {
    let machine_out = args.wants_machine_output();

    let invocation = match args.validate_full() {
        Ok(invocation) => invocation,
        Err(usage_err) => return emit_usage_error(&usage_err, machine_out, out),
    };
    let validated = invocation.core;

    if validated.mode == args::RunMode::Report {
        let rep_args = invocation
            .report
            .expect("validated report mode always carries ValidatedReportArgs");
        return run_report(&validated, &rep_args, machine_out, out);
    }

    let compiled_plan = match plan::compile(&validated, &[]) {
        Ok(compiled_plan) => compiled_plan,
        Err(usage_err) => return emit_usage_error(&usage_err, machine_out, out),
    };

    match validated.mode {
        args::RunMode::Report => unreachable!("handled above"),
        args::RunMode::Watch => {
            let watch_cfg = validated
                .watch
                .expect("validated watch mode always carries WatchConfig");
            watch::run_watch_with_record(
                &validated,
                &compiled_plan,
                watch_cfg,
                invocation.record,
                out,
            )
        }
        args::RunMode::Sample => {
            let sample_dur = validated
                .sample
                .expect("validated sample mode always carries sample duration");
            let (derived_facts, mut sampled_frame) =
                sample::collect_sample_pair(&compiled_plan, sample_dur);
            if let Some(rec) = invocation.record.as_ref() {
                let mut recorder = history::HistoryRecorder::new(
                    rec.path.clone(),
                    rec.max_file_bytes,
                    u64::try_from(sample_dur.as_millis()).ok(),
                );
                match recorder.record_frame(&sampled_frame) {
                    Ok(rep) => sampled_frame.warnings.extend(rep.warnings),
                    Err(io_err) => {
                        return emit_operational_error(
                            frame::ERR_HISTORY_INVALID,
                            &sanitize_history_io_error(&io_err),
                            machine_out,
                            out,
                        );
                    }
                }
            }
            emit_snapshot_or_sample(
                &validated,
                &compiled_plan,
                &derived_facts,
                &sampled_frame,
                out,
            )
        }
        args::RunMode::ExportProfile => {
            let deadline = Instant::now() + Duration::from_millis(INSTANT_BUDGET_MS);
            let mut families = crate::hardware::FamilyMask::empty();
            families.host = true;
            families.cpu = true;
            families.memory = true;
            families.gpu = true;
            families.gpu_sleep_check = true;
            families.disk = true;
            families.rdma = true;
            let request = crate::hardware::Request::instant(families);
            let facts = crate::hardware::collect(&request, deadline);
            run_export_profile(&validated, &facts, out)
        }
        args::RunMode::Snapshot => {
            let has_opt_in_posture = validated.top.is_some()
                || validated.ports
                || validated.firewall
                || validated.external_ip;
            let budget = if has_opt_in_posture {
                Duration::from_secs(3)
            } else {
                Duration::from_millis(INSTANT_BUDGET_MS)
            };
            let deadline = Instant::now() + budget;
            let request = compiled_plan.hardware_request();
            let facts = crate::hardware::collect(&request, deadline);
            let mut snapshot_frame = frame::Frame::from_local_facts(&facts, &compiled_plan);
            if let Some(rec) = invocation.record.as_ref() {
                let mut recorder =
                    history::HistoryRecorder::new(rec.path.clone(), rec.max_file_bytes, None);
                match recorder.record_frame(&snapshot_frame) {
                    Ok(rep) => snapshot_frame.warnings.extend(rep.warnings),
                    Err(io_err) => {
                        return emit_operational_error(
                            frame::ERR_HISTORY_INVALID,
                            &sanitize_history_io_error(&io_err),
                            machine_out,
                            out,
                        );
                    }
                }
            }
            emit_snapshot_or_sample(&validated, &compiled_plan, &facts, &snapshot_frame, out)
        }
    }
}

/// Runs offline `glassbox sysinfo report --from <PATH> --since <DUR>` without touching hardware.
///
/// Opens the named history file up to its opening length under a shared lock when available,
/// streams a bounded-memory rollup, and either publishes `report.{txt,json,jsonl}` privately via
/// `--output-dir` (printing the saved path for text or keeping machine payload on stdout) or
/// renders directly to `out`.
/// Accepts `validated`, `rep_args`, `machine_out`, and `out`.
/// Returns `0` on success or `1` on history/publication/write failure.
fn run_report(
    validated: &args::ValidatedArgs,
    rep_args: &args::ValidatedReportArgs,
    machine_out: bool,
    out: &mut dyn Write,
) -> i32 {
    let reader = match history::open_for_report(&rep_args.from) {
        Ok(reader) => reader,
        Err(io_err) => {
            return emit_operational_error(
                frame::ERR_HISTORY_INVALID,
                &sanitize_history_io_error(&io_err),
                machine_out,
                out,
            );
        }
    };

    let now_ms = frame::now_utc_unix_ms();
    let since_dur_ms = u64::try_from(rep_args.since.as_millis()).unwrap_or(u64::MAX);
    let since_ms = now_ms.saturating_sub(since_dur_ms);

    let summary = match report::rollup_until(reader, since_ms, Some(now_ms)) {
        Ok(summary) => summary,
        Err(rep_err) => {
            return emit_operational_error(rep_err.code, &rep_err.message, machine_out, out);
        }
    };

    let report_frame = summary.into_frame();

    if let Some(dir) = validated.output_dir.as_deref() {
        let (filename, bytes) = match validated.format {
            args::ResolvedFormat::Text => {
                let mut buf = Vec::with_capacity(2048);
                if render::render_text(&report_frame, None, false, &mut buf).is_err() {
                    return emit_operational_error(
                        frame::ERR_PUBLICATION_FAILED,
                        "Failed to render text report payload.",
                        machine_out,
                        out,
                    );
                }
                ("report.txt", buf)
            }
            args::ResolvedFormat::Json => {
                let encoded = match render::encode_json(&report_frame, validated.pretty) {
                    Ok(bytes) => bytes,
                    Err(_) => {
                        return emit_operational_error(
                            frame::ERR_PUBLICATION_FAILED,
                            "Failed to encode JSON report payload.",
                            machine_out,
                            out,
                        );
                    }
                };
                ("report.json", encoded)
            }
            args::ResolvedFormat::Jsonl => {
                let encoded = match render::encode_json(&report_frame, false) {
                    Ok(bytes) => bytes,
                    Err(_) => {
                        return emit_operational_error(
                            frame::ERR_PUBLICATION_FAILED,
                            "Failed to encode JSONL report payload.",
                            machine_out,
                            out,
                        );
                    }
                };
                ("report.jsonl", encoded)
            }
        };

        let published = match publish_sysinfo_artifact(dir, filename, &bytes) {
            Ok(path) => path,
            Err(io_err) => {
                return emit_operational_error(
                    frame::ERR_PUBLICATION_FAILED,
                    &sanitize_io_pub_error(&io_err),
                    machine_out,
                    out,
                );
            }
        };

        let write_ok = match validated.format {
            args::ResolvedFormat::Text => writeln!(out, "{}", published.display()).is_ok(),
            args::ResolvedFormat::Json | args::ResolvedFormat::Jsonl => {
                out.write_all(&bytes).is_ok()
            }
        };
        if !write_ok || out.flush().is_err() {
            return 1;
        }
        return i32::from(report_frame.exit_code());
    }

    let write_res = match validated.format {
        args::ResolvedFormat::Json => render::render_json(&report_frame, validated.pretty, out),
        args::ResolvedFormat::Jsonl => render::render_jsonl(&report_frame, out),
        args::ResolvedFormat::Text => render::render_text(&report_frame, None, false, out),
    };
    if write_res.is_err() || out.flush().is_err() {
        return 1;
    }

    i32::from(report_frame.exit_code())
}

/// Builds, validates, optionally publishes, and writes a bare `HardwareProfileRegistry` v1 document.
///
/// Accepts validated CLI args `validated`, collected hardware `facts`, and output writer `out`.
/// Validates the exact serialized UTF-8 bytes through `glassbox_calc::parse_hardware_profiles_json`
/// before publishing to `--output-dir` (`hardware_profiles.json`) or writing to `out`.
/// Returns `0` on success or `1` if profile synthesis, schema validation, publication, or writing fails.
fn run_export_profile(
    validated: &args::ValidatedArgs,
    facts: &crate::hardware::Facts,
    out: &mut dyn Write,
) -> i32 {
    let profile = match crate::calc::probe::profile(facts) {
        Ok(profile) => profile,
        Err(profile_err) => {
            emit_error_frame(
                frame::ERR_COLLECTION_FAILED,
                &frame::sanitize_message(&profile_err.message),
                out,
            );
            return 1;
        }
    };

    let registry = glassbox_calc::HardwareProfileRegistry {
        schema_version: glassbox_calc::REGISTRY_SCHEMA_VERSION,
        profiles: vec![profile],
    };

    let serialized = if validated.pretty {
        serde_json::to_string_pretty(&registry)
    } else {
        serde_json::to_string(&registry)
    };
    let mut json_str = match serialized {
        Ok(text) => text,
        Err(_) => {
            emit_error_frame(
                frame::ERR_COLLECTION_FAILED,
                "Failed to serialize exported hardware profile registry.",
                out,
            );
            return 1;
        }
    };
    json_str.push('\n');

    if glassbox_calc::parse_hardware_profiles_json(&json_str).is_err() {
        emit_error_frame(
            frame::ERR_COLLECTION_FAILED,
            "Exported hardware profile failed schema v1 validation.",
            out,
        );
        return 1;
    }

    if let Some(dir) = validated.output_dir.as_deref()
        && let Err(io_err) =
            publish_sysinfo_artifact(dir, "hardware_profiles.json", json_str.as_bytes())
    {
        emit_error_frame(
            frame::ERR_PUBLICATION_FAILED,
            &sanitize_io_pub_error(&io_err),
            out,
        );
        return 1;
    }

    if out.write_all(json_str.as_bytes()).is_err() || out.flush().is_err() {
        return 1;
    }
    0
}

/// Publishes (when `--output-dir` is set) and renders a local `glassbox.sysinfo/v1` snapshot or paired sample.
///
/// Accepts validated CLI args `validated`, compiled HwRAM `compiled_plan`, `facts`, prebuilt
/// `snapshot_frame`, and output writer `out`. Returns `snapshot_frame.exit_code()` (`0` or `2`)
/// on success, or `1` if JSON encoding, artifact publication, or writing fails.
fn emit_snapshot_or_sample(
    validated: &args::ValidatedArgs,
    compiled_plan: &plan::Plan,
    facts: &crate::hardware::Facts,
    snapshot_frame: &frame::Frame,
    out: &mut dyn Write,
) -> i32 {
    if let Some(dir) = validated.output_dir.as_deref() {
        let bytes = match render::encode_json(snapshot_frame, validated.pretty) {
            Ok(bytes) => bytes,
            Err(_) => {
                emit_error_frame(
                    frame::ERR_COLLECTION_FAILED,
                    "Failed to encode sysinfo snapshot JSON.",
                    out,
                );
                return 1;
            }
        };

        if let Err(io_err) = publish_sysinfo_artifact(dir, "sysinfo.json", &bytes) {
            emit_error_frame(
                frame::ERR_PUBLICATION_FAILED,
                &sanitize_io_pub_error(&io_err),
                out,
            );
            return 1;
        }

        if out.write_all(&bytes).is_err() || out.flush().is_err() {
            return 1;
        }
        return i32::from(snapshot_frame.exit_code());
    }

    let write_res = match validated.format {
        args::ResolvedFormat::Json => render::render_json(snapshot_frame, validated.pretty, out),
        args::ResolvedFormat::Jsonl => render::render_jsonl(snapshot_frame, out),
        args::ResolvedFormat::Text => render::render_text(
            snapshot_frame,
            Some(facts),
            compiled_plan.is_filtered(),
            out,
        ),
    };
    if write_res.is_err() || out.flush().is_err() {
        return 1;
    }

    i32::from(snapshot_frame.exit_code())
}
