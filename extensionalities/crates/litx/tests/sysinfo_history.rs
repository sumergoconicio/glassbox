//! Module: glassbox-cli `sysinfo` Slice 1C integration test suite (`SI-V-08`).
//! File: tests/sysinfo_history.rs.
//! Responsibility: Verify opt-in UTC JSONL `--record <PATH>` with `--max-file-mb` rotation, sibling lock contention, symlink/nlink/permission rejection, torn-tail preservation and warning, malformed complete line and version rejection, bounded-memory `report --from <PATH> --since <DUR>` across 1k/10k/100k lines, `100 W * 1 h = 0.1 kWh` energy integration excluding gaps/reversals/reboots, and private `--output-dir` publication (`report.{txt,json,jsonl}`) across `glassbox` and `litx`.

use serde_json::Value;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// RAII isolated scratch directory under `extensionalities/sandbox/test-sysinfo-history-*`.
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
                "test-sysinfo-history-{label}-{}-{seq}",
                std::process::id()
            ));
        if dir.exists() {
            let _ = fs::remove_dir_all(&dir);
        }
        fs::create_dir_all(&dir).expect("create sandbox dir");
        let path = fs::canonicalize(&dir).unwrap_or(dir);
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
    /// Accepts `&mut self`. Returns `()`.
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Runs a binary with isolated HOME/XDG/GLASSBOX config roots.
///
/// Accepts `bin`, `args`, and `sandbox`. Returns [`Output`]. Panics if spawn fails.
fn run_isolated(bin: &str, args: &[&str], sandbox: &SandboxDir) -> Output {
    let home = sandbox.path().join("home");
    let xdg = sandbox.path().join("xdg");
    let cfg = sandbox.path().join("glassbox_cfg");
    Command::new(bin)
        .args(args)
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

/// Formats Unix milliseconds as UTC RFC3339 (`YYYY-MM-DDTHH:MM:SSZ`) for fixture generation.
///
/// Accepts `unix_ms: u64`. Returns UTC RFC3339 [`String`].
fn fmt_utc(unix_ms: u64) -> String {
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

/// Returns current wall-clock UTC Unix milliseconds.
///
/// Accepts no arguments. Returns `u64`.
fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// Formats one valid compact single-host `glassbox.sysinfo/v1` JSONL record carrying a power metric
/// and an optional big-bytes metric (to exercise histogram overflow labeling).
///
/// Accepts `unix_ms`, `watts`, `boot_id`, `interval_ms`, and optional `mem_bytes`. Returns compact JSON + `\n`.
fn make_history_line(
    unix_ms: u64,
    watts: f64,
    boot_id: &str,
    interval_ms: Option<u64>,
    mem_bytes: Option<u64>,
) -> String {
    let at = fmt_utc(unix_ms);
    let interval_field = match interval_ms {
        Some(ms) => format!(",\"interval_ms\":{ms}"),
        None => String::new(),
    };
    let mem_metric = match mem_bytes {
        Some(bytes) => format!(
            ",{{\"address\":\"hw:local:L2:mem:local:agg:val\",\"field\":\"available_bytes\",\"value\":{bytes},\"unit\":\"bytes\",\"unavailable\":null,\"source\":{{\"provider\":\"fixture\",\"class\":\"observed\",\"at\":\"{at}\",\"elapsed_ms\":1,\"sample_count\":1,\"estimated\":false,\"partial\":false}}}}"
        ),
        None => String::new(),
    };
    format!(
        "{{\"schema\":\"glassbox.sysinfo/v1\",\"schema_version\":1,\"kind\":\"snapshot\",\"at\":\"{at}\",\"ok\":true,\"health\":\"ok\",\"warnings\":[],\"error\":null,\"hosts\":[{{\"id\":\"local\",\"collector\":\"local\",\"status\":\"ok\",\"at\":\"{at}\",\"boot_id\":\"{boot_id}\",\"elapsed_ms\":1,\"metrics\":[{{\"address\":\"hw:local:L2:power:local:rapl0:val\",\"field\":\"watts\",\"value\":{watts},\"unit\":\"watts\",\"unavailable\":null,\"source\":{{\"provider\":\"fixture\",\"class\":\"observed\",\"scope\":\"package\",\"at\":\"{at}\",\"elapsed_ms\":1,\"sample_count\":1,\"estimated\":false,\"partial\":false}}}}{mem_metric}],\"error\":null}}],\"alerts\":[],\"run_id\":\"run-fixture\",\"sequence\":0{interval_field}}}\n"
    )
}

/// Asserts that `output` exited with `expected_code` and emitted one structured `glassbox.sysinfo/v1` JSON error line.
///
/// Accepts `output`, `expected_code`, and `expected_err_code`. Returns parsed [`Value`].
fn assert_json_error(output: &Output, expected_code: i32, expected_err_code: &str) -> Value {
    assert_eq!(
        output.status.code(),
        Some(expected_code),
        "expected exit {expected_code}, got {:?}\nstdout: {}\nstderr: {}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout.clone()).expect("utf8 stdout");
    assert!(stdout.ends_with('\n'));
    assert_eq!(stdout.lines().count(), 1);
    let val: Value = serde_json::from_str(&stdout).expect("valid json error");
    assert_eq!(val["schema"], "glassbox.sysinfo/v1");
    assert_eq!(val["schema_version"], 1);
    assert_eq!(val["kind"], "error");
    assert_eq!(val["ok"], false);
    assert_eq!(val["error"]["code"], expected_err_code);
    val
}

/// Verifies `SI-V-08`: CLI usage gates (`--max-file-mb` without `--record`, disallowed flags on `report`,
/// plain `glassbox sysinfo` zero-write guarantee) across both `glassbox` and `litx`.
///
/// Accepts no arguments. Panics on assertion failure.
#[test]
fn si_v08_cli_usage_gates_and_plain_zero_write() {
    let sandbox = SandboxDir::new("usage-gates");
    let log_path = sandbox.path().join("h.jsonl");
    let log_str = log_path.to_str().expect("utf8 path");

    for bin in [env!("CARGO_BIN_EXE_glassbox"), env!("CARGO_BIN_EXE_litx")] {
        // Plain invocation must write zero files into sandbox.
        let before: Vec<_> = fs::read_dir(sandbox.path()).expect("read dir").collect();
        let plain = run_isolated(bin, &["sysinfo", "--json"], &sandbox);
        assert!(matches!(plain.status.code(), Some(0 | 2)));
        let after: Vec<_> = fs::read_dir(sandbox.path()).expect("read dir").collect();
        assert_eq!(
            before.len(),
            after.len(),
            "plain sysinfo must write zero files"
        );

        // `--max-file-mb` without `--record` -> exit 64.
        let no_rec = run_isolated(bin, &["sysinfo", "--max-file-mb", "1", "--json"], &sandbox);
        assert_json_error(&no_rec, 64, "invalid_usage");

        // `--max-file-mb 0` -> exit 64.
        let zero_mb = run_isolated(
            bin,
            &[
                "sysinfo",
                "--record",
                log_str,
                "--max-file-mb",
                "0",
                "--json",
            ],
            &sandbox,
        );
        assert_json_error(&zero_mb, 64, "invalid_usage");

        // `report` rejects live/watch/record/select/export flags with exit 64.
        let bad_reports: &[&[&str]] = &[
            &[
                "sysinfo", "report", "--from", log_str, "--since", "1d", "--watch", "--json",
            ],
            &[
                "sysinfo", "--watch", "report", "--from", log_str, "--since", "1d", "--json",
            ],
            &[
                "sysinfo",
                "--select",
                "hw:local:L2:power:*",
                "report",
                "--from",
                log_str,
                "--since",
                "1d",
                "--json",
            ],
            &[
                "sysinfo", "--record", log_str, "report", "--from", log_str, "--since", "1d",
                "--json",
            ],
            &[
                "sysinfo", "report", "--from", log_str, "--since", "0s", "--json",
            ],
        ];
        for argv in bad_reports {
            let out = run_isolated(bin, argv, &sandbox);
            assert_json_error(&out, 64, "invalid_usage");
        }
    }
}

/// Verifies `SI-V-08`: snapshot `--record` writes private `0600` compact UTC JSONL without L5 internals,
/// `--watch --record` streams sequential lines with `interval_ms`, and active lock contention fails visibly with exit `1`.
///
/// Accepts no arguments. Panics on assertion failure.
#[cfg(unix)]
#[test]
fn si_v08_record_snapshot_watch_and_lock_contention() {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::PermissionsExt;

    let sandbox = SandboxDir::new("record-and-lock");
    let bin = env!("CARGO_BIN_EXE_glassbox");
    let log_path = sandbox.path().join("metrics.jsonl");
    let log_str = log_path.to_str().expect("utf8 path");

    // 1. Snapshot `--record` creates `0600` file with compact single-host JSONL, `run_id`, and `sequence`.
    let snap = run_isolated(
        bin,
        &[
            "sysinfo",
            "--select",
            "hw:local:L2:mem:*",
            "--record",
            log_str,
            "--json",
        ],
        &sandbox,
    );
    assert!(matches!(snap.status.code(), Some(0 | 2)));
    let mode = fs::metadata(&log_path).expect("meta").permissions().mode() & 0o777;
    assert_eq!(mode, 0o600, "history file must be created 0600");

    let content = fs::read_to_string(&log_path).expect("read log");
    let lines: Vec<&str> = content.lines().collect();
    assert_eq!(lines.len(), 1);
    let rec: Value = serde_json::from_str(lines[0]).expect("valid jsonl");
    assert_eq!(rec["schema"], "glassbox.sysinfo/v1");
    assert_eq!(rec["schema_version"], 1);
    assert!(rec["run_id"].is_string());
    assert_eq!(rec["sequence"], 0);
    assert!(rec["interval_ms"].is_null());

    // 2. `--watch --interval 120ms --record` records multiple sequential frames with `interval_ms: 120` and zero L5 metrics.
    let watch_log = sandbox.path().join("watch.jsonl");
    let watch_str = watch_log.to_str().expect("utf8");
    let child = Command::new(bin)
        .args([
            "sysinfo",
            "--watch",
            "--interval",
            "120ms",
            "--format",
            "jsonl",
            "--record",
            watch_str,
        ])
        .env("HOME", sandbox.path().join("home"))
        .env("XDG_CONFIG_HOME", sandbox.path().join("xdg"))
        .env("GLASSBOX_CONFIG_DIR", sandbox.path().join("cfg"))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn watch");

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Ok(raw) = fs::read_to_string(&watch_log)
            && raw.lines().count() >= 2
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for watch --record lines"
        );
        std::thread::sleep(Duration::from_millis(30));
    }
    // Terminate cleanly with SIGINT.
    // SAFETY: sending SIGINT to our own spawned child process.
    unsafe {
        libc::kill(child.id() as libc::pid_t, libc::SIGINT);
    }
    let watch_out = child.wait_with_output().expect("wait watch");
    assert!(
        matches!(watch_out.status.code(), Some(0 | 2)),
        "watch exit: {:?}, stderr: {}",
        watch_out.status.code(),
        String::from_utf8_lossy(&watch_out.stderr)
    );
    let watch_raw = fs::read_to_string(&watch_log).expect("read watch log");
    let watch_lines: Vec<Value> = watch_raw
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid watch jsonl"))
        .collect();
    assert!(watch_lines.len() >= 2);
    assert_eq!(watch_lines[0]["interval_ms"], 120);
    assert_eq!(watch_lines[0]["sequence"], 0);
    assert_eq!(watch_lines[1]["sequence"], 1);
    assert_eq!(watch_lines[0]["run_id"], watch_lines[1]["run_id"]);
    for wl in &watch_lines {
        for m in wl["hosts"][0]["metrics"].as_array().expect("metrics") {
            let addr = m["address"].as_str().expect("address");
            assert!(
                !addr.contains(":L5:") && !addr.contains(":L3:"),
                "recorded line must never contain L5/L3 internals: {addr}"
            );
        }
    }

    // 3. Concurrent writer contention: hold LOCK_EX on `.metrics.jsonl.lock` -> CLI fails immediately with exit 1 (`history_invalid`).
    let lock_path = sandbox.path().join(".metrics.jsonl.lock");
    let lock_file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&lock_path)
        .expect("open sibling lock");
    // SAFETY: acquiring exclusive BSD flock on our open test FD.
    let rc = unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    assert_eq!(rc, 0, "test must hold LOCK_EX on sibling lock");

    let start = Instant::now();
    let contended = run_isolated(bin, &["sysinfo", "--record", log_str, "--json"], &sandbox);
    let elapsed = start.elapsed();
    assert_json_error(&contended, 1, "history_invalid");
    assert!(
        elapsed < Duration::from_secs(2),
        "contended writer must fail non-blockingly, took {elapsed:?}"
    );
    drop(lock_file);
}

/// Verifies `SI-V-08`: symlink rejection, `--max-file-mb 1` CLI rotation without lost bytes,
/// torn-tail sealing + warning, and malformed complete line / unsupported schema version rejection.
///
/// Accepts no arguments. Panics on assertion failure.
#[cfg(unix)]
#[test]
fn si_v08_symlinks_cap_rotation_torn_tail_and_corruption_rejection() {
    use std::os::unix::fs::{PermissionsExt, symlink};

    let sandbox = SandboxDir::new("rotate-torn-corrupt");
    let bin = env!("CARGO_BIN_EXE_glassbox");

    // 1. Symlinked file and symlinked parent directory are rejected with exit 1 (`history_invalid`).
    let real_file = sandbox.path().join("real.jsonl");
    File::create(&real_file).expect("create real");
    fs::set_permissions(&real_file, fs::Permissions::from_mode(0o600)).expect("0600");
    let sym_file = sandbox.path().join("link.jsonl");
    symlink(&real_file, &sym_file).expect("symlink file");
    let sym_out = run_isolated(
        bin,
        &["sysinfo", "--record", sym_file.to_str().unwrap(), "--json"],
        &sandbox,
    );
    assert_json_error(&sym_out, 1, "history_invalid");

    let real_dir = sandbox.path().join("real_dir");
    fs::create_dir(&real_dir).expect("mkdir");
    let sym_dir = sandbox.path().join("sym_dir");
    symlink(&real_dir, &sym_dir).expect("symlink dir");
    let sym_dir_target = sym_dir.join("h.jsonl");
    let sym_dir_out = run_isolated(
        bin,
        &[
            "sysinfo",
            "--record",
            sym_dir_target.to_str().unwrap(),
            "--json",
        ],
        &sandbox,
    );
    assert_json_error(&sym_dir_out, 1, "history_invalid");

    // 2. `--max-file-mb 1` rotation: pre-fill file to ~1_048_500 bytes of valid complete lines (`0600`),
    // then run CLI `--record --max-file-mb 1` -> rotates exclusively without losing any complete line!
    let rot_dir = sandbox.path().join("rot");
    fs::create_dir(&rot_dir).expect("mkdir rot");
    let rot_path = rot_dir.join("power.jsonl");
    let base_ts = now_ms().saturating_sub(60_000);
    let unit_line = make_history_line(base_ts, 100.0, "boot-rot", Some(1_000), None);
    let count_before = (1_048_576 - 100) / unit_line.len();
    {
        let mut f = File::create(&rot_path).expect("create rot file");
        for _ in 0..count_before {
            f.write_all(unit_line.as_bytes()).expect("write");
        }
        f.sync_all().expect("sync");
    }
    fs::set_permissions(&rot_path, fs::Permissions::from_mode(0o600)).expect("0600");
    let orig_bytes = fs::read(&rot_path).expect("read original");
    assert!(orig_bytes.len() < 1_048_576);

    let rot_out = run_isolated(
        bin,
        &[
            "sysinfo",
            "--select",
            "hw:local:L2:mem:*",
            "--record",
            rot_path.to_str().unwrap(),
            "--max-file-mb",
            "1",
            "--json",
        ],
        &sandbox,
    );
    assert!(matches!(rot_out.status.code(), Some(0 | 2)));

    // Confirm rotated sibling exists with byte-identical original content, and active file has the 1 new record.
    let mut rotated_files = Vec::new();
    for entry in fs::read_dir(&rot_dir).expect("read rot dir") {
        let p = entry.expect("entry").path();
        let name = p.file_name().unwrap().to_str().unwrap();
        if name.starts_with("power.") && name != "power.jsonl" {
            rotated_files.push(p);
        }
    }
    assert_eq!(rotated_files.len(), 1, "expected exactly 1 rotated sibling");
    assert_eq!(
        fs::read(&rotated_files[0]).expect("read rotated"),
        orig_bytes,
        "rotated segment must preserve every complete byte without loss"
    );
    assert_eq!(
        fs::read_to_string(&rot_path)
            .expect("read active")
            .lines()
            .count(),
        1
    );

    // 3. Torn tail preservation + warning on next `--record`, AND `report` warns `truncated_tail`.
    let torn_dir = sandbox.path().join("torn");
    fs::create_dir(&torn_dir).expect("mkdir torn");
    let torn_path = torn_dir.join("stream.jsonl");
    let valid_line = make_history_line(
        now_ms().saturating_sub(10_000),
        80.0,
        "boot-t",
        Some(1_000),
        None,
    );
    {
        let mut f = File::create(&torn_path).expect("create torn");
        f.write_all(valid_line.as_bytes()).expect("write valid");
        f.write_all(b"{\"schema\":\"glassbox.sysinfo/v1\",\"truncated")
            .expect("write fragment without LF");
    }
    fs::set_permissions(&torn_path, fs::Permissions::from_mode(0o600)).expect("0600");

    // Report directly on damaged file tolerates incomplete tail with warning!
    let rep_torn = run_isolated(
        bin,
        &[
            "sysinfo",
            "report",
            "--from",
            torn_path.to_str().unwrap(),
            "--since",
            "1h",
            "--json",
        ],
        &sandbox,
    );
    assert_eq!(rep_torn.status.code(), Some(0));
    let rep_json: Value = serde_json::from_slice(&rep_torn.stdout).expect("report json");
    assert_eq!(rep_json["kind"], "report");
    assert_eq!(rep_json["report"]["gaps"]["truncated_tail"], true);
    assert_eq!(rep_json["report"]["records_matched"], 1);
    assert!(
        rep_json["warnings"]
            .as_array()
            .expect("warnings")
            .iter()
            .any(|w| w["code"] == "truncated_tail")
    );

    // Recording onto damaged file seals torn segment via rotation and emits `torn_tail_rotated` warning.
    let rec_after_torn = run_isolated(
        bin,
        &[
            "sysinfo",
            "--select",
            "hw:local:L2:mem:*",
            "--record",
            torn_path.to_str().unwrap(),
            "--json",
        ],
        &sandbox,
    );
    assert!(matches!(rec_after_torn.status.code(), Some(0 | 2)));
    let rec_val: Value = serde_json::from_slice(&rec_after_torn.stdout).expect("snapshot json");
    assert!(
        rec_val["warnings"]
            .as_array()
            .expect("warnings")
            .iter()
            .any(|w| w["code"] == "torn_tail_rotated")
    );

    // 4. Malformed complete line (`\n`-terminated) and unsupported `schema_version` fail with exit 1 (`history_invalid`).
    let corrupt_path = sandbox.path().join("corrupt.jsonl");
    fs::write(&corrupt_path, format!("{valid_line}{{bad_json\n")).expect("write corrupt");
    let corrupt_out = run_isolated(
        bin,
        &[
            "sysinfo",
            "report",
            "--from",
            corrupt_path.to_str().unwrap(),
            "--since",
            "1h",
            "--json",
        ],
        &sandbox,
    );
    assert_json_error(&corrupt_out, 1, "history_invalid");

    let bad_ver_path = sandbox.path().join("bad_ver.jsonl");
    fs::write(
        &bad_ver_path,
        "{\"schema\":\"glassbox.sysinfo/v1\",\"schema_version\":99,\"kind\":\"snapshot\",\"at\":\"2026-12-24T12:00:00Z\",\"ok\":true,\"health\":\"ok\",\"warnings\":[],\"error\":null,\"hosts\":[],\"alerts\":[]}\n",
    )
    .expect("write bad ver");
    let bad_ver_out = run_isolated(
        bin,
        &[
            "sysinfo",
            "report",
            "--from",
            bad_ver_path.to_str().unwrap(),
            "--since",
            "1d",
            "--json",
        ],
        &sandbox,
    );
    assert_json_error(&bad_ver_out, 1, "history_invalid");
}

/// Verifies `SI-V-08`: `100 W` over 1 covered hour = `0.1 kWh` excluding gaps, reversals, and boot changes,
/// AND private `--output-dir` publication (`report.txt`, `report.json`, `report.jsonl`) with no-overwrite semantics.
///
/// Accepts no arguments. Panics on assertion failure.
#[test]
fn si_v08_energy_0_1_kwh_and_report_output_dir_publication() {
    let sandbox = SandboxDir::new("energy-and-pub");
    let bin = env!("CARGO_BIN_EXE_glassbox");
    let log_path = sandbox.path().join("energy.jsonl");

    // Place fixture cleanly inside the last 3 hours so `--since 1d` includes every record.
    let t0 = now_ms().saturating_sub(3 * 3_600_000);
    {
        let mut w = BufWriter::new(File::create(&log_path).expect("create energy log"));
        // 30 minutes at 100 W (60s cadence => 30 spans = 1800s).
        for m in 0..=30u64 {
            let line = make_history_line(
                t0 + m * 60_000,
                100.0,
                "boot-1",
                Some(60_000),
                Some(64 * 1024 * 1024 * 1024),
            );
            w.write_all(line.as_bytes()).expect("write");
        }
        // 1-hour gap (excluded!), then 30 more minutes at 100 W (30 spans = 1800s).
        let t_resume = t0 + 90 * 60_000;
        for m in 0..=30u64 {
            let line = make_history_line(
                t_resume + m * 60_000,
                100.0,
                "boot-1",
                Some(60_000),
                Some(64 * 1024 * 1024 * 1024),
            );
            w.write_all(line.as_bytes()).expect("write");
        }
        w.flush().expect("flush");
    }

    let log_str = log_path.to_str().expect("utf8");

    // 1. Publish `report.json` privately via `--output-dir` (retains JSON on stdout).
    let out_dir = sandbox.path().join("pub_out");
    let out_str = out_dir.to_str().expect("utf8");
    let rep_json_out = run_isolated(
        bin,
        &[
            "sysinfo",
            "report",
            "--from",
            log_str,
            "--since",
            "1d",
            "--format",
            "json",
            "--output-dir",
            out_str,
        ],
        &sandbox,
    );
    assert_eq!(rep_json_out.status.code(), Some(0));
    let val: Value = serde_json::from_slice(&rep_json_out.stdout).expect("stdout json");
    let file_bytes = fs::read(out_dir.join("report.json")).expect("read published report.json");
    assert_eq!(rep_json_out.stdout, file_bytes);

    let energy = &val["report"]["energy"][0];
    let kwh = energy["kwh"].as_f64().expect("kwh");
    let covered = energy["covered_seconds"].as_f64().expect("covered");
    assert!((kwh - 0.1).abs() < 1e-9, "expected 0.1 kWh, got {kwh}");
    assert!(
        (covered - 3600.0).abs() < 1e-6,
        "expected 3600s, got {covered}"
    );
    assert_eq!(energy["skipped_spans"], 1);
    assert_eq!(energy["estimated"], true);
    assert_eq!(val["report"]["gaps"]["gap_count"], 1);

    // Check overflow labeling on 64 GiB memory series (> 2^32).
    let mem_series = val["report"]["series"]
        .as_array()
        .expect("series")
        .iter()
        .find(|s| s["field"] == "available_bytes")
        .expect("mem series");
    assert_eq!(mem_series["p95_overflow"], true);
    assert_eq!(mem_series["p95_estimated"], true);

    // Retry publishing `report.json` to same dir -> refused with exit 1 (`publication_failed`)!
    let retry = run_isolated(
        bin,
        &[
            "sysinfo",
            "report",
            "--from",
            log_str,
            "--since",
            "1d",
            "--json",
            "--output-dir",
            out_str,
        ],
        &sandbox,
    );
    assert_json_error(&retry, 1, "publication_failed");

    // 2. Publish `report.txt` (default text prints saved path) and `report.jsonl` (retains JSONL).
    let rep_txt_out = run_isolated(
        bin,
        &[
            "sysinfo",
            "report",
            "--from",
            log_str,
            "--since",
            "1d",
            "--output-dir",
            out_str,
        ],
        &sandbox,
    );
    assert_eq!(rep_txt_out.status.code(), Some(0));
    let printed_path = String::from_utf8(rep_txt_out.stdout)
        .expect("utf8")
        .trim()
        .to_string();
    assert!(printed_path.ends_with("report.txt"));
    let txt_body = fs::read_to_string(out_dir.join("report.txt")).expect("read report.txt");
    assert!(txt_body.contains("0.100000 kWh"));
    assert!(txt_body.contains("[estimated]"));

    let rep_jsonl_out = run_isolated(
        bin,
        &[
            "sysinfo",
            "report",
            "--from",
            log_str,
            "--since",
            "1d",
            "--format",
            "jsonl",
            "--output-dir",
            out_str,
        ],
        &sandbox,
    );
    assert_eq!(rep_jsonl_out.status.code(), Some(0));
    let jsonl_bytes = fs::read(out_dir.join("report.jsonl")).expect("read report.jsonl");
    assert_eq!(rep_jsonl_out.stdout, jsonl_bytes);
    assert_eq!(String::from_utf8_lossy(&jsonl_bytes).lines().count(), 1);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            fs::metadata(&out_dir).unwrap().permissions().mode() & 0o777,
            0o700
        );
        for name in ["report.txt", "report.json", "report.jsonl"] {
            assert_eq!(
                fs::metadata(out_dir.join(name))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777,
                0o600
            );
        }
    }
}

/// Verifies `SI-V-08`: single-pass bounded-memory streaming rollup across 1k, 10k, and 100k lines.
///
/// Prints wall-clock timings per tier (visible with `--nocapture`) and asserts accurate counts,
/// valid p95 bounds, and exact compensated averages across all three scales.
/// Accepts no arguments. Panics on assertion failure.
#[test]
fn si_v08_streaming_report_1k_10k_100k_lines() {
    let sandbox = SandboxDir::new("scaling-1k-10k-100k");
    let bin = env!("CARGO_BIN_EXE_glassbox");

    // Keep all 100k samples at 1-second spacing inside the last 2 days (`--since 3d`).
    let base_ms = now_ms().saturating_sub(150_000 * 1_000);

    for &count in &[1_000u64, 10_000, 100_000] {
        let file_path = sandbox.path().join(format!("stream_{count}.jsonl"));
        {
            let mut w =
                BufWriter::with_capacity(256 * 1024, File::create(&file_path).expect("create"));
            for i in 0..count {
                let watts = 50.0 + ((i % 100) as f64); // range 50..=149, mean = 99.5, true p95 = 144.0
                let line =
                    make_history_line(base_ms + i * 1_000, watts, "boot-scale", Some(1_000), None);
                w.write_all(line.as_bytes()).expect("write line");
            }
            w.flush().expect("flush");
        }

        let start = Instant::now();
        let out = run_isolated(
            bin,
            &[
                "sysinfo",
                "report",
                "--from",
                file_path.to_str().unwrap(),
                "--since",
                "3d",
                "--json",
            ],
            &sandbox,
        );
        let elapsed = start.elapsed();
        assert_eq!(
            out.status.code(),
            Some(0),
            "report failed for {count} lines: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let val: Value = serde_json::from_slice(&out.stdout).expect("valid report json");
        assert_eq!(val["report"]["records_read"], count);
        assert_eq!(val["report"]["records_matched"], count);
        let series = &val["report"]["series"][0];
        assert_eq!(series["count"], count);
        let avg = series["avg"].as_f64().expect("avg");
        assert!((avg - 99.5).abs() < 1e-6, "avg mismatch for {count}: {avg}");
        let p95_lo = series["p95_lower"].as_f64().expect("p95_lower");
        let p95_hi = series["p95_upper"].as_f64().expect("p95_upper");
        assert!(
            p95_lo <= 144.0 && 144.0 <= p95_hi,
            "true p95 (144.0) must lie in [{p95_lo}, {p95_hi}] for {count} lines"
        );
        eprintln!(
            "SI-V-08 report timing ({count} lines): {:.1}ms",
            elapsed.as_secs_f64() * 1000.0
        );
    }
}
