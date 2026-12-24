//! Module: glassbox-cli `sysinfo` command entry point and artifact publication.
//! File: sysinfo/mod.rs.
//! Responsibility: Wire `sysinfo` CLI execution, pre-Clap machine error formatting, bounded passive hardware collection, bare `HardwareProfileRegistry` v1 export, and private `0700`/`0600` no-overwrite publication.

pub mod args;
pub mod config;
pub mod fit;
pub mod fleet;
pub mod frame;
pub mod history;
pub mod http;
pub mod plan;
pub mod render;
pub mod report;
pub mod rules;
pub mod sample;
pub mod serve;
pub mod sinks;
pub mod ssh;
pub mod state;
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

/// Emits a structured [`config::ConfigError`] in machine JSON or plain-text stderr form.
///
/// Accepts `cfg_err`, `machine_out`, and `out`. Returns `64` for `invalid_token_name` or `1` for `invalid_config`.
fn emit_config_error(cfg_err: &config::ConfigError, machine_out: bool, out: &mut dyn Write) -> i32 {
    if machine_out {
        emit_error_frame(cfg_err.code(), cfg_err.message(), out);
    } else {
        eprintln!("error[{}]: {}", cfg_err.code(), cfg_err.message());
    }
    cfg_err.exit_code()
}

/// Evaluates presets and explicit rules on one-shot `snapshot`/`sample`/`fleet` frames, persisting
/// optional locked `--state-file` checkpoints before and after transition delivery.
///
/// Preserves `SI-AC-01` (zero disk writes when neither `--state-file` nor sinks are passed).
/// On external delivery failures (`--on-alert` / `--webhook-url`), attaches the structured error
/// onto `out_frame` while PRESERVING collected `health`, `hosts`, and `alerts` (and keeping the
/// pending event ID unacknowledged in `--state-file` for at-least-once retry), returning `Ok(Some(1))`
/// so the caller renders the health-preserving frame and exits `1`.
/// On `--alert-dir` publication/collision or state errors, emits the operational error and returns `Err(1)`.
#[allow(clippy::too_many_arguments)]
fn evaluate_and_deliver_oneshot(
    compiled_plan: &plan::Plan,
    facts: Option<&crate::hardware::Facts>,
    out_frame: &mut frame::Frame,
    compiled_rules: &[rules::Rule],
    checkpoint_and_state: Option<(state::StateCheckpoint, rules::RuleState)>,
    alert_sinks: &sinks::AlertSinks,
    machine_out: bool,
    out: &mut dyn Write,
) -> Result<Option<i32>, i32> {
    let (mut checkpoint, mut rule_state) = match checkpoint_and_state {
        Some((ckpt, st)) => (Some(ckpt), st),
        None => (None, rules::RuleState::stateless()),
    };

    let transitions = if compiled_plan.is_filtered()
        && !compiled_rules.is_empty()
        && let Some(local_facts) = facts
    {
        let eval_plan = compiled_plan.for_rule_evaluation();
        let eval_frame = frame::Frame::from_local_facts(local_facts, &eval_plan);
        rules::evaluate_and_apply(&eval_frame, out_frame, compiled_rules, &mut rule_state)
    } else {
        let eval_snapshot = out_frame.clone();
        rules::evaluate_and_apply(&eval_snapshot, out_frame, compiled_rules, &mut rule_state)
    };

    let mut delivery_err: Option<sinks::SinkError> = None;

    if let Some(ckpt) = checkpoint.as_mut() {
        // Persist bounded pending delivery IDs BEFORE sink publication when any sink is configured.
        if alert_sinks.has_any()
            && let Err(queue_err) = rule_state.enqueue_pending_deliveries(&transitions)
        {
            return Err(emit_operational_error(
                frame::ERR_DELIVERY_FAILED,
                &queue_err,
                machine_out,
                out,
            ));
        }
        if let Err(st_err) = ckpt.save(&rule_state) {
            return Err(emit_operational_error(
                st_err.code(),
                st_err.message(),
                machine_out,
                out,
            ));
        }

        if alert_sinks.has_any() && !rule_state.pending_deliveries().is_empty() {
            let pending_snapshot: Vec<rules::PendingDelivery> =
                rule_state.pending_deliveries().to_vec();
            let mut acked = Vec::new();
            let mut first_err: Option<sinks::SinkError> = None;

            for item in &pending_snapshot {
                match sinks::deliver_transition(alert_sinks, &item.transition) {
                    Ok(()) => acked.push(item.event_id.clone()),
                    Err(sink_err) => {
                        rule_state.record_delivery_attempt(&item.event_id);
                        if first_err.is_none() {
                            first_err = Some(sink_err);
                        }
                    }
                }
            }

            rule_state.acknowledge_deliveries(&acked);
            if let Err(st_err) = ckpt.save(&rule_state) {
                return Err(emit_operational_error(
                    st_err.code(),
                    st_err.message(),
                    machine_out,
                    out,
                ));
            }
            delivery_err = first_err;
        }
    } else if alert_sinks.has_any() {
        for tr in &transitions {
            if tr.suppressed_by_cooldown {
                continue;
            }
            if let Err(sink_err) = sinks::deliver_transition(alert_sinks, tr)
                && delivery_err.is_none()
            {
                delivery_err = Some(sink_err);
            }
        }
    }

    if let Some(sink_err) = delivery_err {
        if sink_err.is_external_delivery() {
            // Preserve collected `health`, `hosts`, and `alerts` while surfacing exit `1` operational error.
            out_frame.ok = false;
            out_frame.error = Some(frame::FrameError {
                code: sink_err.code().to_string(),
                message: frame::sanitize_message(sink_err.message()),
                hint: None,
                span: None,
                did_you_mean: None,
            });
            out_frame.warnings.push(frame::FrameWarning {
                code: sink_err.code().to_string(),
                message: frame::sanitize_message(sink_err.message()),
                host: None,
            });
            if !machine_out {
                eprintln!("error[{}]: {}", sink_err.code(), sink_err.message());
            }
            return Ok(Some(1));
        }
        return Err(emit_operational_error(
            sink_err.code(),
            sink_err.message(),
            machine_out,
            out,
        ));
    }

    Ok(None)
}

/// Executes `glassbox sysinfo` synchronously without config file reads, Tokio startup, or sleeps.
///
/// Accepts parsed [`Args`] and output writer `out: &mut dyn Write`. Validates flag combinations,
/// handles offline `report` without touching hardware, loads `sysinfo.json` ONLY when `--rules`
/// is explicitly activated (`SI-AC-01`), compiles the HwRAM execution plan with rule dependencies,
/// collects passive/sampled/watched facts, evaluates presets and explicit rules with explicit
/// stateless/watch/`--state-file` lifetimes, delivers transitions to `--alert-dir`, optionally
/// records compact UTC JSONL history, and dispatches either bare `HardwareProfileRegistry` v1
/// export or a `glassbox.sysinfo/v1` envelope with optional private `--output-dir` publication.
/// Returns a CLI exit code (`0` healthy, `1` operational/config/state/publication/history failure,
/// `2` degraded or active alerts, or `64` usage/selector/token-name error).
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

    if validated.mode == args::RunMode::FleetInit {
        let init_args = invocation
            .fleet_init
            .expect("validated fleet init mode always carries ValidatedFleetInitArgs");
        return run_fleet_init_command(&validated, init_args, machine_out, out);
    }

    // SI-AC-01: NEVER read sysinfo.json, fleet.json, or models.json unless explicitly activated.
    let (compiled_rules, webhook_token_env, preloaded_serve_cfg) =
        if let Some(rules_src) = &invocation.alerts.rules {
            let cfg_path = match rules_src {
                args::RulesSource::DefaultConfig => match config::resolve_sysinfo_config_path() {
                    Ok(path) => path,
                    Err(cfg_err) => return emit_config_error(&cfg_err, machine_out, out),
                },
                args::RulesSource::ExplicitPath(path) => path.clone(),
            };
            let sysinfo_cfg = match config::load_sysinfo_config(&cfg_path) {
                Ok(cfg) => cfg,
                Err(cfg_err) => return emit_config_error(&cfg_err, machine_out, out),
            };
            let compiled = match rules::compile_rules(&sysinfo_cfg.rules) {
                Ok(rules_vec) => rules_vec,
                Err(cfg_err) => return emit_config_error(&cfg_err, machine_out, out),
            };
            (compiled, sysinfo_cfg.webhook_token_env, sysinfo_cfg.serve)
        } else {
            (Vec::new(), None, None)
        };

    let compiled_plan = match plan::compile(&validated, &compiled_rules) {
        Ok(compiled_plan) => compiled_plan,
        Err(usage_err) => return emit_usage_error(&usage_err, machine_out, out),
    };

    let alert_sinks = sinks::AlertSinks {
        alert_dir: invocation.alerts.alert_dir.clone(),
        on_alert: invocation.alerts.on_alert.clone(),
        webhook_url: invocation.alerts.webhook_url.clone(),
        webhook_token_env,
        verified_tailnet: false,
    };

    // Resolve fleet hosts strictly when `--fleet` or `--hosts` is active.
    let resolved_fleet_hosts: Option<(Vec<fleet::Host>, Duration)> = if let Some(fleet_args) =
        invocation.fleet.as_ref()
    {
        let hosts = match &fleet_args.source {
            args::FleetSource::ConfiguredFleet => {
                let fleet_path = match config::resolve_fleet_config_path() {
                    Ok(p) => p,
                    Err(cfg_err) => return emit_config_error(&cfg_err, machine_out, out),
                };
                let fleet_cfg = match config::load_fleet_config(&fleet_path) {
                    Ok(cfg) => cfg,
                    Err(cfg_err) => return emit_config_error(&cfg_err, machine_out, out),
                };
                fleet::Host::list_from_config(&fleet_cfg)
            }
            args::FleetSource::AdHocHosts(aliases) => fleet::Host::list_from_adhoc_aliases(aliases),
        };
        Some((hosts, fleet_args.timeout))
    } else {
        None
    };

    match validated.mode {
        args::RunMode::Report | args::RunMode::FleetInit => unreachable!("handled above"),
        args::RunMode::Serve => {
            let serve_args = invocation
                .serve
                .expect("validated serve mode always carries ValidatedServeArgs");
            match serve::run_serve(
                &serve_args,
                compiled_plan,
                compiled_rules,
                preloaded_serve_cfg,
            ) {
                Ok(()) => 0,
                Err(err) => {
                    if machine_out {
                        emit_error_frame(err.code, &err.message, out);
                    } else {
                        eprintln!("error[{}]: {}", err.code, err.message);
                    }
                    err.exit_code
                }
            }
        }
        args::RunMode::Fit => {
            let fit_args = invocation
                .fit
                .expect("validated fit mode always carries ValidatedFitArgs");
            let (hosts, timeout) = resolved_fleet_hosts
                .expect("validated fit mode always carries configured fleet hosts");
            run_fleet_fit(
                &validated,
                &compiled_plan,
                &fit_args,
                &hosts,
                timeout,
                invocation.record.as_ref(),
                machine_out,
                out,
            )
        }
        args::RunMode::Fleet => {
            let (hosts, timeout) =
                resolved_fleet_hosts.expect("validated fleet mode always carries hosts");
            run_fleet_oneshot(
                &validated,
                &compiled_plan,
                &hosts,
                timeout,
                &compiled_rules,
                invocation.alerts.state_file.as_deref(),
                &alert_sinks,
                invocation.record.as_ref(),
                machine_out,
                out,
            )
        }
        args::RunMode::Watch => {
            let watch_cfg = validated
                .watch
                .expect("validated watch mode always carries WatchConfig");
            if let Some((hosts, timeout)) = resolved_fleet_hosts {
                return fleet::run_fleet_watch(
                    hosts,
                    &validated,
                    &compiled_plan,
                    watch_cfg,
                    timeout,
                    invocation.record,
                    compiled_rules,
                    alert_sinks,
                    out,
                );
            }
            watch::run_watch_with_options(
                &validated,
                &compiled_plan,
                watch_cfg,
                invocation.record,
                compiled_rules,
                alert_sinks,
                out,
            )
        }
        args::RunMode::Sample => {
            // Acquire and validate `--state-file` lock BEFORE collection so contention/corruption fails fast.
            let checkpoint_and_state = match invocation.alerts.state_file.as_deref() {
                Some(path) => match state::StateCheckpoint::open(path) {
                    Ok(pair) => Some(pair),
                    Err(st_err) => {
                        return emit_operational_error(
                            st_err.code(),
                            st_err.message(),
                            machine_out,
                            out,
                        );
                    }
                },
                None => None,
            };

            let sample_dur = validated
                .sample
                .expect("validated sample mode always carries sample duration");
            let (derived_facts, mut sampled_frame) =
                sample::collect_sample_pair(&compiled_plan, sample_dur);

            let delivery_override = match evaluate_and_deliver_oneshot(
                &compiled_plan,
                Some(&derived_facts),
                &mut sampled_frame,
                &compiled_rules,
                checkpoint_and_state,
                &alert_sinks,
                machine_out,
                out,
            ) {
                Ok(code_opt) => code_opt,
                Err(exit_code) => return exit_code,
            };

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
            let emit_code = emit_snapshot_or_sample(
                &validated,
                &compiled_plan,
                Some(&derived_facts),
                &sampled_frame,
                out,
            );
            delivery_override.unwrap_or(emit_code)
        }
        args::RunMode::ExportProfile => {
            if let Some((hosts, timeout)) = resolved_fleet_hosts {
                return run_fleet_export_profile(
                    &validated,
                    &compiled_plan,
                    &hosts,
                    timeout,
                    invocation.record.as_ref(),
                    out,
                );
            }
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
            // Acquire and validate `--state-file` lock BEFORE collection so contention/corruption fails fast.
            let checkpoint_and_state = match invocation.alerts.state_file.as_deref() {
                Some(path) => match state::StateCheckpoint::open(path) {
                    Ok(pair) => Some(pair),
                    Err(st_err) => {
                        return emit_operational_error(
                            st_err.code(),
                            st_err.message(),
                            machine_out,
                            out,
                        );
                    }
                },
                None => None,
            };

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

            let delivery_override = match evaluate_and_deliver_oneshot(
                &compiled_plan,
                Some(&facts),
                &mut snapshot_frame,
                &compiled_rules,
                checkpoint_and_state,
                &alert_sinks,
                machine_out,
                out,
            ) {
                Ok(code_opt) => code_opt,
                Err(exit_code) => return exit_code,
            };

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
            let emit_code = emit_snapshot_or_sample(
                &validated,
                &compiled_plan,
                Some(&facts),
                &snapshot_frame,
                out,
            );
            delivery_override.unwrap_or(emit_code)
        }
    }
}

/// Runs `glassbox sysinfo fleet init` without touching hardware or private SSH keys.
fn run_fleet_init_command(
    validated: &args::ValidatedArgs,
    init_args: args::ValidatedFleetInitArgs,
    machine_out: bool,
    out: &mut dyn Write,
) -> i32 {
    let env = match ssh::run_fleet_init(init_args.dry_run, init_args.force) {
        Ok(e) => e,
        Err(cfg_err) => return emit_config_error(&cfg_err, machine_out, out),
    };

    let res = match validated.format {
        args::ResolvedFormat::Json | args::ResolvedFormat::Jsonl => {
            render::encode_envelope_json(&env, validated.pretty)
                .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))
                .and_then(|bytes| out.write_all(&bytes))
        }
        args::ResolvedFormat::Text => render::render_init_text(&env, out),
    };
    if res.is_err() || out.flush().is_err() {
        return 1;
    }
    0
}

/// Runs one-shot multi-host fleet collection (`--hosts` or `--fleet`) with optional rules, state, sinks, and recording.
#[allow(clippy::too_many_arguments)]
fn run_fleet_oneshot(
    validated: &args::ValidatedArgs,
    compiled_plan: &plan::Plan,
    hosts: &[fleet::Host],
    timeout: Duration,
    compiled_rules: &[rules::Rule],
    state_file: Option<&Path>,
    alert_sinks: &sinks::AlertSinks,
    record: Option<&args::RecordConfig>,
    machine_out: bool,
    out: &mut dyn Write,
) -> i32 {
    let checkpoint_and_state = match state_file {
        Some(path) => match state::StateCheckpoint::open(path) {
            Ok(pair) => Some(pair),
            Err(st_err) => {
                return emit_operational_error(st_err.code(), st_err.message(), machine_out, out);
            }
        },
        None => None,
    };

    let results = fleet::poll_fleet_once(
        hosts,
        compiled_plan,
        timeout,
        ssh::SshInvokeOptions::default(),
    );
    let mut host_frames = Vec::with_capacity(results.len());
    let mut warnings = Vec::new();
    for r in results {
        warnings.extend(r.warnings);
        host_frames.push(r.frame);
    }
    if compiled_plan.is_filtered() && host_frames.is_empty() {
        warnings.push(frame::FrameWarning {
            code: "empty_selection".to_string(),
            message: "Selector matched no fleet hosts.".to_string(),
            host: None,
        });
    }

    let mut fleet_frame = frame::Frame::from_fleet_hosts(host_frames, warnings, None);

    let delivery_override = match evaluate_and_deliver_oneshot(
        compiled_plan,
        None,
        &mut fleet_frame,
        compiled_rules,
        checkpoint_and_state,
        alert_sinks,
        machine_out,
        out,
    ) {
        Ok(code_opt) => code_opt,
        Err(exit_code) => return exit_code,
    };

    // Preserve collected host frames (including error rows!) in history independently of presentation.
    if let Some(rec) = record {
        let mut recorder =
            history::HistoryRecorder::new(rec.path.clone(), rec.max_file_bytes, None);
        match recorder.record_frame(&fleet_frame) {
            Ok(rep) => fleet_frame.warnings.extend(rep.warnings),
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

    let emit_code = emit_snapshot_or_sample(validated, compiled_plan, None, &fleet_frame, out);
    delivery_override.unwrap_or(emit_code)
}

/// Runs multi-host `--export-profile` (`--fleet` or `--hosts`) in deterministic input order.
fn run_fleet_export_profile(
    validated: &args::ValidatedArgs,
    compiled_plan: &plan::Plan,
    hosts: &[fleet::Host],
    timeout: Duration,
    record: Option<&args::RecordConfig>,
    out: &mut dyn Write,
) -> i32 {
    let results = fleet::poll_fleet_once(
        hosts,
        compiled_plan,
        timeout,
        ssh::SshInvokeOptions::default(),
    );

    if let Some(rec) = record {
        let host_frames: Vec<frame::HostFrame> = results.iter().map(|r| r.frame.clone()).collect();
        let raw_frame = frame::Frame::from_fleet_hosts(host_frames, Vec::new(), None);
        let mut recorder =
            history::HistoryRecorder::new(rec.path.clone(), rec.max_file_bytes, None);
        if let Err(io_err) = recorder.record_frame(&raw_frame) {
            emit_error_frame(
                frame::ERR_HISTORY_INVALID,
                &sanitize_history_io_error(&io_err),
                out,
            );
            return 1;
        }
    }

    let (json_bytes, skipped, _count) =
        match fleet::build_fleet_profile_registry_json(&results, validated.pretty) {
            Ok(tuple) => tuple,
            Err(msg) => {
                emit_error_frame(frame::ERR_COLLECTION_FAILED, &msg, out);
                return 1;
            }
        };

    if let Some(dir) = validated.output_dir.as_deref()
        && let Err(io_err) = publish_sysinfo_artifact(dir, "hardware_profiles.json", &json_bytes)
    {
        emit_error_frame(
            frame::ERR_PUBLICATION_FAILED,
            &sanitize_io_pub_error(&io_err),
            out,
        );
        return 1;
    }

    if out.write_all(&json_bytes).is_err() || out.flush().is_err() {
        return 1;
    }
    if skipped > 0 { 2 } else { 0 }
}

/// Runs `--fleet --fit <TARGET>`: resolves model geometry ONCE on the controller before polling
/// any remote hosts, evaluates paired static capacity and live headroom per host, and emits
/// ranked `glassbox.sysinfo/v1` `kind: "fit"` output.
#[allow(clippy::too_many_arguments)]
fn run_fleet_fit(
    validated: &args::ValidatedArgs,
    compiled_plan: &plan::Plan,
    fit_args: &args::ValidatedFitArgs,
    hosts: &[fleet::Host],
    timeout: Duration,
    record: Option<&args::RecordConfig>,
    machine_out: bool,
    out: &mut dyn Write,
) -> i32 {
    let hf_cfg = crate::calc::hf::HfClientConfig::from_env();
    let target_req = crate::calc::FitTargetRequest {
        target: &fit_args.target,
        ctx: &fit_args.ctx,
        chats: fit_args.chats,
        engine: fit_args.engine,
        kv_quant: fit_args.kv_quant,
    };

    // Resolve target ONCE on the controller BEFORE polling any remote hosts!
    let prepared_target = match crate::calc::prepare_fit_target(&target_req, &hf_cfg) {
        Ok(t) => t,
        Err(err) => {
            let code = if err.exit_code == 1 {
                frame::ERR_INVALID_USAGE
            } else {
                frame::ERR_COLLECTION_FAILED
            };
            if err.exit_code == 1 {
                let usage = args::UsageError::new(code, err.message);
                return emit_usage_error(&usage, machine_out, out);
            }
            return emit_operational_error(code, &err.message, machine_out, out);
        }
    };

    let results = fleet::poll_fleet_once(
        hosts,
        compiled_plan,
        timeout,
        ssh::SshInvokeOptions::default(),
    );

    if let Some(rec) = record {
        let host_frames: Vec<frame::HostFrame> = results.iter().map(|r| r.frame.clone()).collect();
        let raw_frame = frame::Frame::from_fleet_hosts(host_frames, Vec::new(), None);
        let mut recorder =
            history::HistoryRecorder::new(rec.path.clone(), rec.max_file_bytes, None);
        if let Err(io_err) = recorder.record_frame(&raw_frame) {
            return emit_operational_error(
                frame::ERR_HISTORY_INVALID,
                &sanitize_history_io_error(&io_err),
                machine_out,
                out,
            );
        }
    }

    let env = fit::build_fleet_fit_envelope(
        &prepared_target,
        &results,
        Some(fit::DEFAULT_MAX_LIVE_AGE_MS),
        fit::current_fit_now_ms(),
    );

    let write_res = match validated.format {
        args::ResolvedFormat::Json => render::encode_envelope_json(&env, validated.pretty)
            .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))
            .and_then(|bytes| out.write_all(&bytes)),
        args::ResolvedFormat::Jsonl => render::encode_envelope_json(&env, false)
            .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))
            .and_then(|bytes| out.write_all(&bytes)),
        args::ResolvedFormat::Text => render::render_fit_text(&env, out),
    };
    if write_res.is_err() || out.flush().is_err() {
        return 1;
    }

    if !env.frame.ok {
        return 1;
    }
    if env.frame.health == frame::HealthStatus::Degraded {
        2
    } else {
        0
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
    facts: Option<&crate::hardware::Facts>,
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
            facts,
            compiled_plan.is_filtered() || facts.is_none(),
            out,
        ),
    };
    if write_res.is_err() || out.flush().is_err() {
        return 1;
    }

    i32::from(snapshot_frame.exit_code())
}
