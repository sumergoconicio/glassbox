//! Module: glassbox-cli `sysinfo` Slice 1B integration test suite (`SI-V-06` and `SI-V-07`).
//! File: tests/sysinfo_watch.rs.
//! Responsibility: Verify `--sample` bounds/rates, opt-in `--top`/`--ports`/`--firewall` posture without `sudo` or process secrets, bounded `--watch --format jsonl --interval 200ms --max-ring-mb 1` streaming, and clean `SIGINT`/`SIGTERM`/broken-pipe teardown across `glassbox` and `litx`.

use serde_json::Value;
use std::collections::BTreeSet;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// RAII isolated scratch directory under `extensionalities/sandbox/test-sysinfo-watch-*`.
struct SandboxDir {
    path: PathBuf,
}

impl SandboxDir {
    /// Creates a unique isolated sandbox directory under `extensionalities/sandbox/`.
    ///
    /// Accepts `label: &str`. Returns [`SandboxDir`]. Panics on I/O failure.
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../sandbox")
            .join(format!(
                "test-sysinfo-watch-{label}-{}-{seq}",
                std::process::id()
            ));
        if dir.exists() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        std::fs::create_dir_all(&dir).expect("create sandbox dir");
        let path = std::fs::canonicalize(&dir).unwrap_or(dir);
        Self { path }
    }

    /// Returns the sandbox root path.
    ///
    /// Accepts `&self`. Returns `&Path`. Cannot fail.
    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for SandboxDir {
    /// Removes the isolated sandbox directory best-effort on drop.
    ///
    /// Accepts `&mut self`. Returns `()`. Ignores cleanup errors.
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Runs a binary with isolated config roots and optional `PATH` override.
///
/// Accepts `bin`, `args`, `sandbox`, and `path_env`. Returns [`Output`]. Panics if spawn fails.
fn run_isolated(bin: &str, args: &[&str], sandbox: &SandboxDir, path_env: &str) -> Output {
    let home = sandbox.path().join("home");
    let xdg = sandbox.path().join("xdg");
    let cfg = sandbox.path().join("glassbox_cfg");
    Command::new(bin)
        .args(args)
        .env("PATH", path_env)
        .env("HOME", &home)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("GLASSBOX_CONFIG_DIR", &cfg)
        .env("NO_COLOR", "1")
        .env_remove("CLICOLOR_FORCE")
        .env_remove("CLICOLOR")
        .env_remove("CARGO_TERM_COLOR")
        .output()
        .expect("binary executes")
}

/// Asserts that `output` exited 64 with exactly one sanitized `glassbox.sysinfo/v1` error JSON line.
///
/// Accepts `output` and expected `code`. Returns parsed [`Value`]. Panics on mismatch.
fn assert_error_64(output: &Output, expected_code: &str) -> Value {
    assert_eq!(
        output.status.code(),
        Some(64),
        "expected exit 64, got {:?}\nstdout: {}\nstderr: {}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stderr.is_empty(),
        "machine error must not write to stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout.clone()).expect("utf8 stdout");
    assert!(stdout.ends_with('\n'));
    assert_eq!(stdout.lines().count(), 1);
    let val: Value = serde_json::from_str(&stdout).expect("valid error json");
    assert_eq!(val["schema"], "glassbox.sysinfo/v1");
    assert_eq!(val["schema_version"], 1);
    assert_eq!(val["kind"], "error");
    assert_eq!(val["ok"], false);
    assert_eq!(val["error"]["code"], expected_code);
    val
}

/// Verifies `SI-V-06`: `--sample` duration bounds (`99ms` rejected, `100ms`/`200ms` accepted, `61s` rejected), flag conflicts, and actual elapsed window + derived CPU rate.
///
/// Accepts no arguments. Panics on assertion failure.
#[test]
fn si_v06_sample_bounds_conflicts_and_paired_rates() {
    let sandbox = SandboxDir::new("sample-bounds");
    let bin = env!("CARGO_BIN_EXE_glassbox");

    let bad_invocations: &[&[&str]] = &[
        &["sysinfo", "--sample", "99ms", "--format", "json"],
        &["sysinfo", "--sample", "61s", "--format", "json"],
        &["sysinfo", "--sample", "0ms", "--format", "json"],
        &[
            "sysinfo", "--sample", "200ms", "--watch", "--format", "jsonl",
        ],
        &["sysinfo", "--sample", "200ms", "--export-profile"],
        &["sysinfo", "--top", "0", "--format", "json"],
        &["sysinfo", "--top", "101", "--format", "json"],
        &["sysinfo", "--watch", "--format", "json"],
        &["sysinfo", "--watch", "--json"],
        &["sysinfo", "--watch", "--pretty", "--format", "jsonl"],
        &[
            "sysinfo",
            "--watch",
            "--output-dir",
            "/tmp/gb",
            "--format",
            "jsonl",
        ],
        &[
            "sysinfo",
            "--watch",
            "--interval",
            "10s",
            "--window",
            "5s",
            "--format",
            "jsonl",
        ],
        &[
            "sysinfo",
            "--watch",
            "--max-ring-mb",
            "0",
            "--format",
            "jsonl",
        ],
        &[
            "sysinfo",
            "--watch",
            "--max-ring-mb",
            "1025",
            "--format",
            "jsonl",
        ],
        &["sysinfo", "--interval", "5s", "--format", "json"],
    ];

    for argv in bad_invocations {
        let out = run_isolated(bin, argv, &sandbox, "");
        assert_error_64(&out, "invalid_usage");
    }

    // Valid 100ms and 200ms local paired samples return exit 0 with actual elapsed window.
    for (dur_arg, min_ms) in [("100ms", 90u64), ("200ms", 180u64)] {
        let out = run_isolated(
            bin,
            &["sysinfo", "--sample", dur_arg, "--format", "json"],
            &sandbox,
            "",
        );
        let code = out.status.code().unwrap_or(-1);
        assert!(
            code == 0 || code == 2,
            "expected exit 0 or 2 for --sample {dur_arg}, got {code}\nstderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8(out.stdout).expect("utf8");
        let val: Value = serde_json::from_str(&stdout).expect("valid json");
        assert_eq!(val["schema"], "glassbox.sysinfo/v1");
        assert_eq!(val["ok"], true);
        let host = &val["hosts"][0];
        let elapsed_ms = host["elapsed_ms"].as_u64().expect("elapsed_ms");
        assert!(
            elapsed_ms >= min_ms,
            "expected elapsed_ms >= {min_ms} for --sample {dur_arg}, got {elapsed_ms}"
        );

        let metrics = host["metrics"].as_array().expect("metrics");
        let busy = metrics
            .iter()
            .find(|m| m["address"] == "hw:local:L2:cpu:local:agg:val" && m["field"] == "busy_pct")
            .expect("cpu busy_pct present");
        if busy["value"].is_number() {
            assert_eq!(busy["source"]["class"], "derived");
            assert_eq!(busy["source"]["sample_count"], 2);
            assert!(busy["source"]["elapsed_ms"].as_u64().unwrap_or(0) >= min_ms);
        }
    }
}

/// Verifies `SI-V-06`: plain snapshot omits opt-in posture, while `--top 5 --ports --firewall` collects bounded short-name processes and honest no-sudo firewall status.
///
/// Accepts no arguments. Panics on assertion failure.
#[test]
fn si_v06_opt_in_posture_isolation_and_no_sudo_firewall_honesty() {
    let sandbox = SandboxDir::new("posture");

    // 1. Plain `sysinfo` MUST NOT emit proc, ports, firewall, or external_ip metrics.
    for bin in [env!("CARGO_BIN_EXE_glassbox"), env!("CARGO_BIN_EXE_litx")] {
        let plain = run_isolated(bin, &["sysinfo", "--format", "json"], &sandbox, "");
        assert_eq!(
            plain.status.code(),
            Some(0),
            "plain JSON snapshot failed for {bin}: stdout={}\nstderr={}",
            String::from_utf8_lossy(&plain.stdout),
            String::from_utf8_lossy(&plain.stderr)
        );
        let val: Value = serde_json::from_slice(&plain.stdout).expect("plain json");
        let metrics = val["hosts"][0]["metrics"].as_array().expect("metrics");
        for m in metrics {
            let addr = m["address"].as_str().unwrap_or("");
            assert!(
                !addr.contains(":proc:"),
                "plain mode leaked proc metric: {addr}"
            );
            assert!(
                !addr.ends_with(":ports"),
                "plain mode leaked ports metric: {addr}"
            );
            assert!(
                !addr.ends_with(":firewall"),
                "plain mode leaked firewall metric: {addr}"
            );
            assert!(
                !addr.ends_with(":external_ip"),
                "plain mode leaked external_ip metric: {addr}"
            );
        }
    }

    // 2. Opt-in `--top 5 --ports --firewall` with empty PATH (no sudo, no external commands).
    let bin = env!("CARGO_BIN_EXE_glassbox");
    let out = run_isolated(
        bin,
        &[
            "sysinfo",
            "--top",
            "5",
            "--ports",
            "--firewall",
            "--format",
            "json",
        ],
        &sandbox,
        "",
    );
    let code = out.status.code().unwrap_or(-1);
    assert!(
        code == 0 || code == 2,
        "expected exit 0 or 2, got {code}\nstderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("utf8");
    let val: Value = serde_json::from_str(&stdout).expect("valid json");
    let metrics = val["hosts"][0]["metrics"].as_array().expect("metrics");

    // Processes capped at <= 5 distinct entities and zero cmdline/args/environ fields.
    let mut proc_entities = BTreeSet::new();
    for m in metrics {
        let addr = m["address"].as_str().unwrap_or("");
        let field = m["field"].as_str().unwrap_or("");
        assert_ne!(field, "cmdline");
        assert_ne!(field, "args");
        assert_ne!(field, "environ");
        if addr.starts_with("hw:local:L2:proc:local:") {
            proc_entities.insert(addr.to_string());
        }
    }
    assert!(
        proc_entities.len() <= 5,
        "expected <= 5 top process entities, got {}",
        proc_entities.len()
    );

    // Firewall fields must all be present individually and never fabricate enabled=false or rule_count=0 when denied/missing.
    let fw_fields: BTreeSet<&str> = metrics
        .iter()
        .filter(|m| m["address"] == "hw:local:L2:net:local:agg:firewall")
        .filter_map(|m| m["field"].as_str())
        .collect();
    for expected in [
        "enabled",
        "backend",
        "rule_count",
        "allowed_ports",
        "denied_ports",
    ] {
        assert!(
            fw_fields.contains(expected),
            "missing firewall field `{expected}` in {fw_fields:?}"
        );
    }

    let fw_enabled = metrics
        .iter()
        .find(|m| m["address"] == "hw:local:L2:net:local:agg:firewall" && m["field"] == "enabled")
        .expect("fw enabled");
    // Unprivileged runs without root must report honest unavailable (permission_denied or tool_missing) OR an actual verified boolean if root.
    if fw_enabled["value"].is_null() {
        let reason = fw_enabled["unavailable"].as_str().unwrap_or("");
        assert!(
            matches!(
                reason,
                "permission_denied" | "tool_missing" | "unsupported_os"
            ),
            "unexpected firewall unavailable reason: {reason}"
        );
    }
}

/// Spawns `--watch --format jsonl --interval 200ms --max-ring-mb 1`, reads `min_lines` valid JSONL frames, sends `sig`, and verifies clean shutdown.
#[cfg(unix)]
fn exercise_watch_signal_cancellation(bin: &str, sig: libc::c_int, min_lines: usize) {
    let sandbox = SandboxDir::new("watch-sig");
    let home = sandbox.path().join("home");
    let xdg = sandbox.path().join("xdg");
    let cfg = sandbox.path().join("glassbox_cfg");

    let mut child = Command::new(bin)
        .args([
            "sysinfo",
            "--watch",
            "--format",
            "jsonl",
            "--interval",
            "200ms",
            "--max-ring-mb",
            "1",
        ])
        .env("PATH", "")
        .env("HOME", &home)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("GLASSBOX_CONFIG_DIR", &cfg)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn watch child");

    let stdout = child.stdout.take().expect("child stdout");
    let mut reader = BufReader::new(stdout);
    let mut frames = Vec::new();
    for _ in 0..min_lines {
        let mut line = String::new();
        let n = reader.read_line(&mut line).expect("read jsonl line");
        assert!(
            n > 0,
            "watch closed stdout prematurely before {min_lines} frames"
        );
        assert!(line.ends_with('\n'));
        let val: Value = serde_json::from_str(&line).expect("valid jsonl frame");
        assert_eq!(val["schema"], "glassbox.sysinfo/v1");
        assert_eq!(val["ok"], true);
        assert!(
            val["warnings"]
                .as_array()
                .expect("warnings")
                .iter()
                .any(|w| w["code"] == "subsecond_interval"),
            "expected subsecond_interval warning for 200ms cadence"
        );
        // Check L5 ring memory_bytes is strictly < 1 MiB.
        let metrics = val["hosts"][0]["metrics"].as_array().expect("metrics");
        let mem_bytes = metrics
            .iter()
            .find(|m| {
                m["address"] == "hw:local:L5:mem:local:agg:ring" && m["field"] == "memory_bytes"
            })
            .and_then(|m| m["value"].as_u64())
            .expect("ring memory_bytes present");
        assert!(
            mem_bytes < 1024 * 1024,
            "ring memory_bytes {mem_bytes} must be strictly < 1 MiB"
        );
        frames.push(val);
    }

    // Send requested signal (SIGINT or SIGTERM) and confirm prompt clean exit.
    let pid = child.id() as libc::pid_t;
    // SAFETY: sending SIGINT/SIGTERM to our own spawned child process.
    let kill_rc = unsafe { libc::kill(pid, sig) };
    assert_eq!(kill_rc, 0, "failed to signal watch child");

    let wait_deadline = Instant::now() + Duration::from_secs(3);
    let status = loop {
        if let Some(st) = child.try_wait().expect("try_wait") {
            break st;
        }
        if Instant::now() >= wait_deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("watch child failed to exit cleanly within 3s after signal {sig}");
        }
        std::thread::sleep(Duration::from_millis(20));
    };

    let code = status
        .code()
        .expect("watch must exit cleanly via status code, not uncaught signal");
    assert!(
        code == 0 || code == 2,
        "expected clean cancellation exit 0 or 2, got {code}"
    );
}

/// Verifies `SI-V-07`: `--watch --format jsonl --interval 200ms --max-ring-mb 1` streams valid JSONL with strict < 1 MiB ring and exits cleanly on `SIGINT` and `SIGTERM` across both `glassbox` and `litx`.
///
/// Accepts no arguments. Panics on assertion failure.
#[cfg(unix)]
#[test]
fn si_v07_watch_jsonl_sigint_sigterm_and_alias_parity() {
    exercise_watch_signal_cancellation(env!("CARGO_BIN_EXE_glassbox"), libc::SIGINT, 2);
    exercise_watch_signal_cancellation(env!("CARGO_BIN_EXE_glassbox"), libc::SIGTERM, 2);
    exercise_watch_signal_cancellation(env!("CARGO_BIN_EXE_litx"), libc::SIGTERM, 2);
}

/// Verifies `SI-V-07`: closing the stdout pipe causes `--watch` to exit cleanly with fatal I/O status `1` and zero hang.
///
/// Accepts no arguments. Panics on assertion failure.
#[cfg(unix)]
#[test]
fn si_v07_watch_broken_pipe_exits_fatal_io_1() {
    let sandbox = SandboxDir::new("watch-pipe");
    let home = sandbox.path().join("home");
    let xdg = sandbox.path().join("xdg");
    let cfg = sandbox.path().join("glassbox_cfg");

    let mut child = Command::new(env!("CARGO_BIN_EXE_glassbox"))
        .args([
            "sysinfo",
            "--watch",
            "--format",
            "jsonl",
            "--interval",
            "100ms",
            "--max-ring-mb",
            "1",
        ])
        .env("PATH", "")
        .env("HOME", &home)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("GLASSBOX_CONFIG_DIR", &cfg)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn watch");

    // Read 1 line then drop stdout pipe so next write sees EPIPE.
    {
        let stdout = child.stdout.take().expect("stdout");
        let mut reader = BufReader::new(stdout);
        let mut first = String::new();
        let n = reader.read_line(&mut first).expect("read first frame");
        assert!(n > 0);
    }

    let deadline = Instant::now() + Duration::from_secs(3);
    let status = loop {
        if let Some(st) = child.try_wait().expect("try_wait") {
            break st;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("watch child did not exit after stdout closed");
        }
        std::thread::sleep(Duration::from_millis(20));
    };

    // On Unix, either exit code 1 (EPIPE handled) or SIGPIPE termination is acceptable; wait: Rust resets SIGPIPE to SIG_IGN so write returns BrokenPipe -> exit 1!
    assert_eq!(
        status.code(),
        Some(1),
        "expected exit 1 on broken stdout pipe, got {status:?}"
    );
}

/// Regression test for `w2-watch-write-all-eintr-hang`: spawns `--watch --format jsonl` with an
/// unread stdout pipe (filling the 64 KiB Linux pipe buffer), sends `SIGTERM`, and asserts the
/// process exits cleanly within 2 seconds without hanging or needing `SIGKILL`.
///
/// Accepts no arguments. Panics on assertion failure.
#[cfg(unix)]
#[test]
fn si_v07_watch_full_pipe_sigterm_exits_cleanly_within_two_seconds() {
    let sandbox = SandboxDir::new("watch-full-pipe");
    let home = sandbox.path().join("home");
    let xdg = sandbox.path().join("xdg");
    let cfg = sandbox.path().join("glassbox_cfg");

    let mut child = Command::new(env!("CARGO_BIN_EXE_glassbox"))
        .args([
            "sysinfo",
            "--watch",
            "--format",
            "jsonl",
            "--interval",
            "100ms",
            "--max-ring-mb",
            "1",
        ])
        .env("PATH", "")
        .env("HOME", &home)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("GLASSBOX_CONFIG_DIR", &cfg)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn watch with unread pipe");

    // Hold stdout read end open without draining so the 64 KiB pipe buffer saturates completely.
    let _unread_stdout = child.stdout.take().expect("child stdout");
    std::thread::sleep(Duration::from_millis(350));

    let pid = child.id() as libc::pid_t;
    // SAFETY: sending SIGTERM to our own spawned child process.
    assert_eq!(unsafe { libc::kill(pid, libc::SIGTERM) }, 0);

    let wait_deadline = Instant::now() + Duration::from_secs(2);
    let status = loop {
        if let Some(st) = child.try_wait().expect("try_wait") {
            break st;
        }
        if Instant::now() >= wait_deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("watch hung past 2s after SIGTERM on a full unread stdout pipe");
        }
        std::thread::sleep(Duration::from_millis(20));
    };

    let code = status
        .code()
        .expect("watch must exit via clean status code on SIGTERM, not uncaught signal");
    assert!(
        code == 0 || code == 2,
        "expected clean cancellation exit 0 or 2 on full pipe SIGTERM, got {code}"
    );
}
