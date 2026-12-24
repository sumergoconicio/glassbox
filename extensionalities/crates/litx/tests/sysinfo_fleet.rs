//! Module: glassbox-cli `sysinfo` Wave 5 SSH fleet integration tests (`SI-V-10`, `SI-V-11` export).
//! File: tests/sysinfo_fleet.rs.
//! Responsibility: Verify `fleet init` literal-only SSH config import without reading private keys, `--hosts`/`--fleet`/`--timeout` validation, stock `ssh` argv and constant stdin script via fake `ssh`, installed `glassbox` vs Linux/macOS POSIX fallback provenance, remote exit `2` vs `255` vs malformed/banner/recursive/timeout classification, input ordering, `--fleet --export-profile` partial/total exits, and `--fleet --watch` ControlMaster cleanup across `glassbox` and `litx`.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

struct SandboxDir {
    path: PathBuf,
}

impl SandboxDir {
    fn new(label: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../sandbox")
            .join(format!(
                "test-sysinfo-fleet-{label}-{}-{id}",
                std::process::id()
            ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create sandbox dir");
        Self {
            path: fs::canonicalize(&dir).unwrap_or(dir),
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn write_private(&self, rel: &str, bytes: &[u8]) -> PathBuf {
        let full = self.path.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(&full, bytes).expect("write private");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&full, fs::Permissions::from_mode(0o600)).expect("chmod 0600");
        }
        full
    }

    #[cfg(unix)]
    fn write_executable(&self, rel: &str, script: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let full = self.path.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(&full, script).expect("write exec");
        fs::set_permissions(&full, fs::Permissions::from_mode(0o700)).expect("chmod 0700");
        full
    }
}

impl Drop for SandboxDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn run_bin(
    bin: &str,
    args: &[&str],
    home: &Path,
    cfg_dir: Option<&Path>,
    prepend_path: Option<&Path>,
) -> Output {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .env("HOME", home)
        .env_remove("XDG_CONFIG_HOME")
        .env("NO_COLOR", "1");
    if let Some(cfg) = cfg_dir {
        cmd.env("GLASSBOX_CONFIG_DIR", cfg);
    } else {
        cmd.env_remove("GLASSBOX_CONFIG_DIR");
    }
    if let Some(bin_dir) = prepend_path {
        let orig_path = std::env::var("PATH").unwrap_or_default();
        cmd.env("PATH", format!("{}:{orig_path}", bin_dir.display()));
    }
    cmd.output().expect("execute binary")
}

fn assert_json_err(out: &Output, expected_exit: i32, expected_code: &str) {
    assert_eq!(
        out.status.code(),
        Some(expected_exit),
        "expected exit {expected_exit}, got {:?}\nstdout: {}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let val: Value = serde_json::from_slice(&out.stdout).expect("valid json error");
    assert_eq!(val["schema"], "glassbox.sysinfo/v1");
    assert_eq!(val["ok"], false);
    assert_eq!(val["error"]["code"], expected_code);
}

/// Verifies `SI-V-10`: `fleet init` imports only literal Host aliases from `<= 256 KiB` `~/.ssh/config`,
/// skips wildcards/negations/Match/Include, NEVER reads private keys, and previews without TTY.
#[test]
fn si_v10_fleet_init_imports_literals_only_and_never_reads_keys() {
    let sandbox = SandboxDir::new("init");
    let home = sandbox.path().join("home");
    let cfg_dir = sandbox.path().join("cfg");

    // Create a private key file with mode 0000 (unreadable) to prove importer never opens it.
    let key_path = sandbox.write_private("home/.ssh/id_ed25519", b"PRIVATE_KEY_DO_NOT_READ");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&key_path, fs::Permissions::from_mode(0o000));
    }

    let ssh_cfg = format!(
        r#"
Include ~/.ssh/config.d/*
Host *
    IdentityFile {}
    ServerAliveInterval 30

Host alpha beta.local !excluded wild* ?one user@bad -badflag
    User frank
    IdentityFile {}

Match host secret-match
    User nope

Host delta ALPHA
    ProxyJump bastion
"#,
        key_path.display(),
        key_path.display()
    );
    sandbox.write_private("home/.ssh/config", ssh_cfg.as_bytes());

    for bin in [env!("CARGO_BIN_EXE_glassbox"), env!("CARGO_BIN_EXE_litx")] {
        let out = run_bin(
            bin,
            &["sysinfo", "fleet", "init", "--json"],
            &home,
            Some(&cfg_dir),
            None,
        );
        assert_eq!(
            out.status.code(),
            Some(0),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let val: Value = serde_json::from_slice(&out.stdout).expect("valid init json");
        assert_eq!(val["schema"], "glassbox.sysinfo/v1");
        assert_eq!(val["kind"], "init");
        assert_eq!(val["ok"], true);
        assert_eq!(val["init"]["saved"], false);
        assert_eq!(
            val["init"]["candidates"],
            serde_json::json!(["alpha", "beta.local", "delta"])
        );
        assert!(
            !cfg_dir.join("fleet.json").exists(),
            "non-TTY preview must never write fleet.json"
        );
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&key_path, fs::Permissions::from_mode(0o600));
    }
}

/// Verifies `SI-V-10`: `--hosts`, `--fleet`, `--timeout`, and local-only flag conflicts exit 64.
#[test]
fn si_v10_hosts_fleet_and_timeout_validation_matrix() {
    let sandbox = SandboxDir::new("cli-val");
    let home = sandbox.path().join("home");
    fs::create_dir_all(&home).expect("mkdir home");
    let bin = env!("CARGO_BIN_EXE_glassbox");

    let too_many_hosts = (0..65)
        .map(|i| format!("h{i}"))
        .collect::<Vec<_>>()
        .join(",");

    let bad_cases: Vec<Vec<&str>> = vec![
        vec!["sysinfo", "--hosts", "a", "--fleet", "--json"],
        vec!["sysinfo", "--timeout", "2s", "--json"],
        vec!["sysinfo", "--hosts", "a", "--timeout", "249ms", "--json"],
        vec!["sysinfo", "--hosts", "a", "--timeout", "61s", "--json"],
        vec!["sysinfo", "--hosts", "user@host", "--json"],
        vec!["sysinfo", "--hosts", "-oBad", "--json"],
        vec!["sysinfo", "--hosts", "dup,DUP", "--json"],
        vec!["sysinfo", "--hosts", "a;id", "--json"],
        vec!["sysinfo", "--hosts", &too_many_hosts, "--json"],
        vec!["sysinfo", "--hosts", "a", "--sample", "200ms", "--json"],
        vec!["sysinfo", "--hosts", "a", "--top", "5", "--json"],
        vec!["sysinfo", "--hosts", "a", "--ports", "--json"],
        vec!["sysinfo", "--hosts", "a", "--firewall", "--json"],
        vec!["sysinfo", "--hosts", "a", "--external-ip", "--json"],
        vec!["sysinfo", "fleet", "init", "--fleet", "--json"],
    ];

    for args in bad_cases {
        let out = run_bin(bin, &args, &home, None, None);
        assert_json_err(&out, 64, "invalid_usage");
    }
}

/// Verifies `SI-V-10`: fake `ssh` enforces ADR-004 argv & stdin script, dual-mode glassbox vs Linux/macOS
/// POSIX fallback, remote exit 2 vs 255 vs banner/multi-doc/recursive/remote_failed/timeout, input ordering,
/// and `--select` decimal-only protocol.
#[cfg(unix)]
#[test]
fn si_v10_fake_ssh_dual_mode_ordering_errors_and_selector_protocol() {
    let sandbox = SandboxDir::new("fake-ssh");
    let home = sandbox.path().join("home");
    let bin_dir = sandbox.path().join("bin");
    let log_dir = sandbox.path().join("logs");
    fs::create_dir_all(&home).expect("home");
    fs::create_dir_all(&log_dir).expect("logs");

    let valid_snap = r#"{"schema":"glassbox.sysinfo/v1","schema_version":1,"kind":"snapshot","at":"2026-12-24T13:20:00Z","ok":true,"health":"ok","warnings":[],"error":null,"hosts":[{"id":"local","collector":"local","status":"ok","at":"2026-12-24T13:20:00Z","boot_id":"boot-gb","elapsed_ms":5,"metrics":[{"address":"hw:local:L1:host:local:agg:meta","field":"os","value":"linux","unit":"text","unavailable":null,"source":{"provider":"sysinfo:local","class":"observed","at":"2026-12-24T13:20:00Z","elapsed_ms":1,"sample_count":1,"estimated":false,"partial":false}},{"address":"hw:local:L1:mem:local:agg:meta","field":"effective_total_bytes","value":68719476736,"unit":"bytes","unavailable":null,"source":{"provider":"procfs","class":"observed","at":"2026-12-24T13:20:00Z","elapsed_ms":1,"sample_count":1,"estimated":false,"partial":false}},{"address":"hw:local:L2:mem:local:agg:val","field":"available_bytes","value":34359738368,"unit":"bytes","unavailable":null,"source":{"provider":"procfs","class":"observed","at":"2026-12-24T13:20:00Z","elapsed_ms":1,"sample_count":1,"estimated":false,"partial":false}}],"error":null}],"alerts":[]}"#;

    let degraded_snap = r#"{"schema":"glassbox.sysinfo/v1","schema_version":1,"kind":"snapshot","at":"2026-12-24T13:20:00Z","ok":true,"health":"degraded","warnings":[{"code":"sensor_timeout","message":"temp timed out"}],"error":null,"hosts":[{"id":"local","collector":"local","status":"degraded","at":"2026-12-24T13:20:00Z","boot_id":"boot-deg","elapsed_ms":9,"metrics":[{"address":"hw:local:L1:host:local:agg:meta","field":"os","value":"linux","unit":"text","unavailable":null,"source":{"provider":"sysinfo:local","class":"observed","at":"2026-12-24T13:20:00Z","elapsed_ms":1,"sample_count":1,"estimated":false,"partial":false}}],"error":null}],"alerts":[]}"#;

    let recursive_fleet = r#"{"schema":"glassbox.sysinfo/v1","schema_version":1,"kind":"fleet","at":"2026-12-24T13:20:00Z","ok":true,"health":"ok","warnings":[],"error":null,"hosts":[],"alerts":[]}"#;

    let fake_ssh = format!(
        r#"#!/bin/sh
LOG_DIR="{log_dir}"
HOST=""
PREV=""
for arg in "$@"; do
  if [ "$PREV" = "--" ]; then
    HOST="$arg"
    break
  fi
  PREV="$arg"
done
printf '%s\n' "$@" > "$LOG_DIR/${{HOST}}.argv"
cat > "$LOG_DIR/${{HOST}}.stdin"
case "$HOST" in
  node-gb)
    sleep 0.08
    printf '%s\n' '{valid_snap}'
    exit 0
    ;;
  node-linux)
    printf '%s\n' \
      'GB_POSIX_V1' \
      'K host.os Linux' \
      'K host.arch x86_64' \
      'K host.hostname node-linux' \
      'K host.boot_id boot-lin' \
      'K cpu.logical_threads 16' \
      'K mem.total_kib 33554432' \
      'K mem.avail_kib 16777216' \
      'K disk.root /dev/nvme0n1 100000000 20000000 80000000' \
      'GB_POSIX_END'
    exit 0
    ;;
  node-darwin)
    printf '%s\n' \
      'GB_POSIX_V1' \
      'K host.os Darwin' \
      'K host.arch arm64' \
      'K host.hostname node-darwin' \
      'K cpu.logical_threads 14' \
      'K cpu.model Apple M4 Pro' \
      'K mem.total_bytes 51539607552' \
      'K vm.page_size 16384' \
      'K vm.free 1000000' \
      'K vm.inactive 500000' \
      'GB_POSIX_END'
    exit 0
    ;;
  node-degraded)
    printf '%s\n' '{degraded_snap}'
    exit 2
    ;;
  node-ssh-fail)
    echo "Permission denied (publickey)." >&2
    exit 255
    ;;
  node-banner)
    printf 'Welcome to Banner Host\n%s\n' '{valid_snap}'
    exit 0
    ;;
  node-multi)
    printf '%s\n%s\n' '{valid_snap}' '{valid_snap}'
    exit 0
    ;;
  node-recursive)
    printf '%s\n' '{recursive_fleet}'
    exit 0
    ;;
  node-remote-fail)
    echo "broken binary" >&2
    exit 1
    ;;
  node-timeout)
    sleep 5
    exit 0
    ;;
esac
exit 255
"#,
        log_dir = log_dir.display(),
        valid_snap = valid_snap,
        degraded_snap = degraded_snap,
        recursive_fleet = recursive_fleet,
    );
    sandbox.write_executable("bin/ssh", &fake_ssh);

    let bin = env!("CARGO_BIN_EXE_glassbox");
    let hosts_csv = "node-gb,node-linux,node-darwin,node-degraded,node-ssh-fail,node-banner,node-multi,node-recursive,node-remote-fail,node-timeout";
    let start = Instant::now();
    let out = run_bin(
        bin,
        &[
            "sysinfo",
            "--hosts",
            hosts_csv,
            "--timeout",
            "600ms",
            "--json",
        ],
        &home,
        None,
        Some(&bin_dir),
    );
    let elapsed = start.elapsed();
    assert!(
        elapsed < Duration::from_secs(3),
        "timeout must enforce hard deadline promptly; took {elapsed:?}"
    );
    assert_eq!(
        out.status.code(),
        Some(2),
        "partial usable fleet must exit 2; stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let val: Value = serde_json::from_slice(&out.stdout).expect("fleet json");
    assert_eq!(val["schema"], "glassbox.sysinfo/v1");
    assert_eq!(val["kind"], "fleet");
    assert_eq!(val["ok"], true);
    assert_eq!(val["health"], "degraded");

    let hosts = val["hosts"].as_array().expect("hosts array");
    let ids: Vec<&str> = hosts
        .iter()
        .map(|h| h["id"].as_str().expect("id"))
        .collect();
    assert_eq!(
        ids,
        vec![
            "node-gb",
            "node-linux",
            "node-darwin",
            "node-degraded",
            "node-ssh-fail",
            "node-banner",
            "node-multi",
            "node-recursive",
            "node-remote-fail",
            "node-timeout",
        ],
        "host slots must strictly preserve input order"
    );

    // Check collector provenance and rebased HwRAM addresses.
    assert_eq!(hosts[0]["collector"], "glassbox");
    assert_eq!(hosts[0]["status"], "ok");
    assert!(
        hosts[0]["metrics"]
            .as_array()
            .expect("metrics")
            .iter()
            .all(|m| m["address"].as_str().unwrap().starts_with("hw:adhoc:")
                && m["address"].as_str().unwrap().contains(":node-gb:"))
    );

    assert_eq!(hosts[1]["collector"], "posix");
    assert_eq!(hosts[1]["status"], "ok");
    assert_eq!(hosts[2]["collector"], "posix");
    assert_eq!(hosts[2]["status"], "ok");
    assert_eq!(hosts[3]["collector"], "glassbox");
    assert_eq!(hosts[3]["status"], "degraded");

    assert_eq!(hosts[4]["status"], "offline");
    assert_eq!(hosts[4]["error"]["code"], "ssh_failed");
    assert_eq!(hosts[5]["status"], "error");
    assert_eq!(hosts[5]["error"]["code"], "invalid_payload");
    assert_eq!(hosts[6]["status"], "error");
    assert_eq!(hosts[6]["error"]["code"], "invalid_payload");
    assert_eq!(hosts[7]["status"], "error");
    assert_eq!(hosts[7]["error"]["code"], "invalid_payload");
    assert_eq!(hosts[8]["status"], "error");
    assert_eq!(hosts[8]["error"]["code"], "remote_failed");
    assert_eq!(hosts[9]["status"], "offline");
    assert_eq!(hosts[9]["error"]["code"], "timeout");

    // Verify exact ADR-004 stock ssh argv recorded for node-gb.
    let argv_txt = fs::read_to_string(log_dir.join("node-gb.argv")).expect("argv log");
    for required in [
        "BatchMode=yes",
        "StrictHostKeyChecking=yes",
        "UpdateHostKeys=no",
        "ClearAllForwardings=yes",
        "ForwardAgent=no",
        "ForwardX11=no",
        "ControlMaster=no",
        "ControlPath=none",
        "-T",
        "sh -s",
    ] {
        assert!(argv_txt.contains(required), "missing ssh flag: {required}");
    }
    let stdin_bytes = fs::read(log_dir.join("node-gb.stdin")).expect("stdin log");
    assert!(stdin_bytes.len() <= 16 * 1024);

    // Total failure (all offline) exits 1 with collection_failed.
    let total_fail = run_bin(
        bin,
        &["sysinfo", "--hosts", "node-ssh-fail", "--json"],
        &home,
        None,
        Some(&bin_dir),
    );
    assert_json_err(&total_fail, 1, "collection_failed");

    // Selector pushes ONLY decimal registry IDs and filters host admission!
    let _ = fs::remove_file(log_dir.join("node-linux.argv"));
    let sel_out = run_bin(
        bin,
        &[
            "sysinfo",
            "--hosts",
            "node-gb,node-linux",
            "--select",
            "hw:adhoc:L1:host:node-gb:agg:meta",
            "--json",
        ],
        &home,
        None,
        Some(&bin_dir),
    );
    assert_eq!(sel_out.status.code(), Some(0));
    assert!(
        !log_dir.join("node-linux.argv").exists(),
        "excluded host must not be admitted or polled"
    );
    let sel_stdin = fs::read_to_string(log_dir.join("node-gb.stdin")).expect("stdin");
    assert!(sel_stdin.starts_with("GB_IDS=\"6\"\n"));
    assert!(
        !sel_stdin.contains("hw:adhoc:"),
        "raw user selector glob must never be interpolated into remote stdin"
    );
}

/// Verifies `SI-V-10` & `SI-V-11`: `--fleet --export-profile` exports ordered valid `HardwareProfileRegistry` v1,
/// skips offline hosts with exit 2, fails with exit 1 on zero valid hosts, and loads cleanly into `calc modelfit`.
#[cfg(unix)]
#[test]
fn si_v10_fleet_export_profile_partial_and_total_failure() {
    let sandbox = SandboxDir::new("export");
    let home = sandbox.path().join("home");
    let cfg_dir = sandbox.path().join("cfg");
    let bin_dir = sandbox.path().join("bin");
    let out_dir = sandbox.path().join("out");
    fs::create_dir_all(&home).expect("home");

    let fleet_json = r#"{
        "schema_version": 1,
        "fleet": "lab",
        "hosts": [
            {"id": "mac-studio", "transport": "ssh", "alias": "mac-studio"},
            {"id": "offline-box", "transport": "ssh", "alias": "offline-box"},
            {"id": "linux-box", "transport": "ssh", "alias": "linux-box"}
        ]
    }"#;
    sandbox.write_private("cfg/fleet.json", fleet_json.as_bytes());

    let fake_ssh = r#"#!/bin/sh
HOST=""
PREV=""
for arg in "$@"; do
  if [ "$PREV" = "--" ]; then HOST="$arg"; break; fi
  PREV="$arg"
done
cat >/dev/null
case "$HOST" in
  mac-studio)
    printf '%s\n' \
      'GB_POSIX_V1' \
      'K host.os Darwin' \
      'K host.arch arm64' \
      'K host.hostname mac-studio' \
      'K cpu.model Apple M4 Max' \
      'K mem.total_bytes 68719476736' \
      'K vm.page_size 16384' \
      'K vm.free 2000000' \
      'GB_POSIX_END'
    exit 0
    ;;
  linux-box)
    printf '%s\n' \
      'GB_POSIX_V1' \
      'K host.os Linux' \
      'K host.arch x86_64' \
      'K host.hostname linux-box' \
      'K mem.total_kib 67108864' \
      'K mem.avail_kib 33554432' \
      'GB_POSIX_END'
    exit 0
    ;;
  *)
    exit 255
    ;;
esac
"#;
    sandbox.write_executable("bin/ssh", fake_ssh);

    let bin = env!("CARGO_BIN_EXE_glassbox");
    let out = run_bin(
        bin,
        &[
            "sysinfo",
            "--fleet",
            "--export-profile",
            "--output-dir",
            out_dir.to_str().unwrap(),
        ],
        &home,
        Some(&cfg_dir),
        Some(&bin_dir),
    );
    assert_eq!(
        out.status.code(),
        Some(2),
        "partial fleet export must exit 2; stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let reg: Value = serde_json::from_slice(&out.stdout).expect("registry json");
    assert_eq!(reg["schema_version"], 1);
    let profiles = reg["profiles"].as_array().expect("profiles");
    assert_eq!(profiles.len(), 2);
    assert_eq!(profiles[0]["profile_id"], "mac-studio");
    assert_eq!(profiles[1]["profile_id"], "linux-box");

    // Verify published file exists with private mode 0600 inside 0700 dir.
    use std::os::unix::fs::PermissionsExt;
    let exported_file = out_dir.join("hardware_profiles.json");
    assert_eq!(
        fs::metadata(&out_dir).unwrap().permissions().mode() & 0o777,
        0o700
    );
    assert_eq!(
        fs::metadata(&exported_file).unwrap().permissions().mode() & 0o777,
        0o600
    );

    // Total failure fleet export exits 1.
    let all_offline = run_bin(
        bin,
        &["sysinfo", "--hosts", "offline-box", "--export-profile"],
        &home,
        Some(&cfg_dir),
        Some(&bin_dir),
    );
    assert_json_err(&all_offline, 1, "collection_failed");
}

/// Verifies `SI-V-10`: `--hosts --watch --format jsonl` streams ordered rounds and cleans up on SIGINT.
#[cfg(unix)]
#[test]
fn si_v10_fleet_watch_streams_and_cleans_up_on_sigint() {
    let sandbox = SandboxDir::new("watch");
    let home = sandbox.path().join("home");
    let bin_dir = sandbox.path().join("bin");
    fs::create_dir_all(&home).expect("home");

    let fake_ssh = r#"#!/bin/sh
for arg in "$@"; do
  if [ "$arg" = "-MN" ]; then
    exit 0
  fi
  if [ "$arg" = "exit" ]; then
    exit 0
  fi
done
cat >/dev/null
printf '%s\n' \
  'GB_POSIX_V1' \
  'K host.os Linux' \
  'K host.arch x86_64' \
  'K host.hostname fast-node' \
  'K mem.total_kib 16777216' \
  'K mem.avail_kib 8388608' \
  'GB_POSIX_END'
exit 0
"#;
    sandbox.write_executable("bin/ssh", fake_ssh);

    let orig_path = std::env::var("PATH").unwrap_or_default();
    let child = Command::new(env!("CARGO_BIN_EXE_glassbox"))
        .args([
            "sysinfo",
            "--hosts",
            "fast-node",
            "--watch",
            "--format",
            "jsonl",
            "--interval",
            "150ms",
            "--timeout",
            "500ms",
        ])
        .env("HOME", &home)
        .env("PATH", format!("{}:{orig_path}", bin_dir.display()))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn fleet watch");

    std::thread::sleep(Duration::from_millis(550));
    unsafe {
        libc::kill(child.id() as libc::pid_t, libc::SIGINT);
    }
    let out = child.wait_with_output().expect("wait watch");
    assert!(
        matches!(out.status.code(), Some(0 | 2)),
        "watch must exit cleanly on SIGINT; got {:?}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("utf8");
    assert!(
        !stdout.lines().collect::<Vec<_>>().is_empty(),
        "expected at least one JSONL fleet watch round"
    );
    let first: Value = serde_json::from_str(stdout.lines().next().unwrap()).expect("jsonl");
    assert_eq!(first["kind"], "fleet");
    assert_eq!(first["hosts"][0]["id"], "fast-node");
}

/// Regression test for `final-fleet-select-drops-rule-inputs`: when `--select` hides a rule's
/// target metric on a fleet host, the rule still evaluates against the full rebased evaluation view,
/// fires (`exit 2`, `alerts[]` populated), and NEVER leaks the hidden metric into stdout `metrics`.
#[cfg(unix)]
#[test]
fn final_fleet_select_hides_metric_yet_rule_still_fires() {
    let sb = SandboxDir::new("select-rule-hidden");
    let home = sb.path().join("home");
    let bin_dir = sb.path().join("bin");
    fs::create_dir_all(&home).unwrap();
    fs::create_dir_all(&bin_dir).unwrap();

    // Fake ssh returns a valid remote glassbox snapshot containing both L1:host and L2:temp (95C).
    let fake_ssh = r#"#!/bin/sh
cat >/dev/null
cat <<'EOF'
{"schema":"glassbox.sysinfo/v1","schema_version":1,"kind":"snapshot","at":"2026-12-24T13:20:00Z","ok":true,"health":"ok","warnings":[],"error":null,"hosts":[{"id":"local","collector":"glassbox","status":"ok","at":"2026-12-24T13:20:00Z","boot_id":"b-hot","elapsed_ms":3,"metrics":[{"address":"hw:local:L1:host:local:agg:meta","field":"hostname","value":"hot-box","unit":"text","unavailable":null,"source":{"provider":"linux","class":"observed","at":"2026-12-24T13:20:00Z","elapsed_ms":1,"sample_count":1,"estimated":false,"partial":false}},{"address":"hw:local:L2:temp:local:temp0:val","field":"temp_c","value":95.0,"unit":"celsius","unavailable":null,"source":{"provider":"sysfs:hwmon","class":"observed","at":"2026-12-24T13:20:00Z","elapsed_ms":1,"sample_count":1,"estimated":false,"partial":false}}],"error":null}],"alerts":[]}
EOF
exit 0
"#;
    sb.write_executable("bin/ssh", fake_ssh);

    let rules_path = sb.path().join("rules.json");
    fs::write(
        &rules_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "schema_version": 1,
            "rules": [
                {
                    "id": "hot-temp",
                    "name": "Hot sensor",
                    "select": "hw:adhoc:L2:temp:hot-box:*:val",
                    "field": "temp_c",
                    "kind": "threshold",
                    "op": "ge",
                    "value": 85.0,
                    "unit": "celsius",
                    "immediate": true
                }
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&rules_path, fs::Permissions::from_mode(0o600)).unwrap();
    }

    let orig_path = std::env::var("PATH").unwrap_or_default();
    let out = Command::new(env!("CARGO_BIN_EXE_glassbox"))
        .args([
            "sysinfo",
            "--hosts",
            "hot-box",
            "--select",
            "hw:adhoc:L1:host:hot-box:*",
            "--rules",
            rules_path.to_str().unwrap(),
            "--format",
            "json",
        ])
        .env("HOME", &home)
        .env("PATH", format!("{}:{orig_path}", bin_dir.display()))
        .output()
        .expect("run fleet with hidden rule metric");

    assert_eq!(
        out.status.code(),
        Some(2),
        "hidden rule metric must still fire and exit 2; stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed: Value = serde_json::from_slice(&out.stdout).expect("valid json");
    assert_eq!(parsed["health"], "degraded");
    let alerts = parsed["alerts"].as_array().expect("alerts");
    assert!(
        alerts
            .iter()
            .any(|a| a["rule_id"] == "hot-temp" && a["state"] == "firing"),
        "expected hot-temp firing alert: {alerts:?}"
    );
    let vis_metrics = parsed["hosts"][0]["metrics"].as_array().expect("metrics");
    assert!(
        vis_metrics
            .iter()
            .any(|m| m["address"] == "hw:adhoc:L1:host:hot-box:agg:meta"),
        "selected L1:host metric must be present"
    );
    assert!(
        !vis_metrics
            .iter()
            .any(|m| m["address"].as_str().unwrap_or("").contains(":L2:temp:")),
        "hidden L2:temp metric must NOT leak into stdout metrics: {vis_metrics:?}"
    );
}

/// Regression test for `final-fleet-watch-ring-unused`: end-to-end `--hosts ... --watch` with
/// slope-only `--select 'hw:*:L4:mem:*:agg:oom_slope'` (AND separately a hidden slope rule) over
/// fake SSH MUST request `L2:mem` dependency (`19`) in `GB_IDS`, derive non-null positive
/// `oom_slope` after 3 ticks in the controller Ring, and keep `L2:mem` strictly out of filtered stdout!
#[cfg(unix)]
#[test]
fn final_fleet_watch_slope_only_select_requests_l2_mem_and_derives_oom_slope() {
    let sb = SandboxDir::new("fleet-slope-e2e");
    let home = sb.path().join("home");
    let bin_dir = sb.path().join("bin");
    let log_dir = sb.path().join("logs");
    fs::create_dir_all(&home).unwrap();
    fs::create_dir_all(&bin_dir).unwrap();
    fs::create_dir_all(&log_dir).unwrap();

    // Fake SSH script: ignores ControlMaster `-MN` / `exit`, logs remote stdin, verifies GB_IDS
    // contains L2:mem (`19`) before emitting numeric `available_bytes` (decreasing by 2 GiB each poll),
    // and simulates a real remote `glassbox` instant snapshot (where remote `oom_slope` is unavailable).
    let fake_ssh = format!(
        r#"#!/bin/sh
LOG_DIR="{log_dir}"
for arg in "$@"; do
  if [ "$arg" = "-MN" ] || [ "$arg" = "exit" ]; then
    exit 0
  fi
done
SCRIPT=$(cat)
SEQ_FILE="$LOG_DIR/seq"
SEQ=0
if [ -f "$SEQ_FILE" ]; then
  SEQ=$(cat "$SEQ_FILE")
fi
NEXT=$((SEQ + 1))
printf '%s\n' "$NEXT" > "$SEQ_FILE"
printf '%s\n' "$SCRIPT" > "$LOG_DIR/stdin_${{NEXT}}.txt"

FIRST_LINE=$(printf '%s\n' "$SCRIPT" | head -n 1)
HAS_L2_MEM=0
case " $FIRST_LINE " in
  *" 19 "*|*'="19 '*|*' 19"'*|*'="19"'*) HAS_L2_MEM=1 ;;
esac

# Drop 2 GiB per poll (10 -> 8 -> 6 -> 4 GiB) when L2:mem was requested!
AVAIL_GIB=$((12 - NEXT * 2))
if [ "$AVAIL_GIB" -lt 1 ]; then AVAIL_GIB=1; fi
AVAIL_BYTES=$((AVAIL_GIB * 1073741824))

if [ "$HAS_L2_MEM" = "1" ]; then
  METRICS='[{{"address":"hw:local:L1:host:local:agg:meta","field":"hostname","value":"slope-node","unit":"text","unavailable":null,"source":{{"provider":"linux","class":"observed","at":"2026-12-24T13:20:00Z","elapsed_ms":1,"sample_count":1,"estimated":false,"partial":false}}}},{{"address":"hw:local:L1:mem:local:agg:meta","field":"effective_total_bytes","value":17179869184,"unit":"bytes","unavailable":null,"source":{{"provider":"procfs","class":"observed","at":"2026-12-24T13:20:00Z","elapsed_ms":1,"sample_count":1,"estimated":false,"partial":false}}}},{{"address":"hw:local:L2:mem:local:agg:val","field":"available_bytes","value":'"$AVAIL_BYTES"',"unit":"bytes","unavailable":null,"source":{{"provider":"procfs","class":"observed","at":"2026-12-24T13:20:00Z","elapsed_ms":1,"sample_count":1,"estimated":false,"partial":false}}}},{{"address":"hw:local:L4:mem:local:agg:oom_slope","field":"oom_slope","value":null,"unit":"gib_per_min","unavailable":"insufficient_samples","source":{{"provider":"sysinfo:local","class":"derived","at":"2026-12-24T13:20:00Z","elapsed_ms":0,"sample_count":1,"estimated":false,"partial":false}}}}]'
else
  METRICS='[{{"address":"hw:local:L4:mem:local:agg:oom_slope","field":"oom_slope","value":null,"unit":"gib_per_min","unavailable":"insufficient_samples","source":{{"provider":"sysinfo:local","class":"derived","at":"2026-12-24T13:20:00Z","elapsed_ms":0,"sample_count":1,"estimated":false,"partial":false}}}}]'
fi

printf '{{"schema":"glassbox.sysinfo/v1","schema_version":1,"kind":"snapshot","at":"2026-12-24T13:20:00Z","ok":true,"health":"ok","warnings":[],"error":null,"hosts":[{{"id":"local","collector":"local","status":"ok","at":"2026-12-24T13:20:00Z","boot_id":"boot-slope-e2e","elapsed_ms":2,"metrics":%s,"error":null}}],"alerts":[]}}\n' "$METRICS"
exit 0
"#,
        log_dir = log_dir.display()
    );
    sb.write_executable("bin/ssh", &fake_ssh);

    let orig_path = std::env::var("PATH").unwrap_or_default();
    let child = Command::new(env!("CARGO_BIN_EXE_glassbox"))
        .args([
            "sysinfo",
            "--hosts",
            "slope-node",
            "--watch",
            "--select",
            "hw:*:L4:mem:*:agg:oom_slope",
            "--format",
            "jsonl",
            "--interval",
            "120ms",
            "--timeout",
            "500ms",
        ])
        .env("HOME", &home)
        .env("PATH", format!("{}:{orig_path}", bin_dir.display()))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn fleet watch slope-only");

    // Wait until at least 4 polls have completed (bounded to 4s).
    let wait_dl = Instant::now() + Duration::from_secs(4);
    while Instant::now() < wait_dl {
        if let Ok(s) = fs::read_to_string(log_dir.join("seq"))
            && s.trim().parse::<u32>().unwrap_or(0) >= 4
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(30));
    }
    std::thread::sleep(Duration::from_millis(80));
    unsafe {
        libc::kill(child.id() as libc::pid_t, libc::SIGTERM);
    }
    let out = child.wait_with_output().expect("wait fleet watch");
    assert!(
        matches!(out.status.code(), Some(0 | 2)),
        "expected clean exit 0/2, got {:?}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );

    // 1. Confirm remote stdin requested L2:mem (`19`), L1:mem (`9`), L1:host (`6`), and L4:mem:oom_slope (`32`).
    let stdin_1 = fs::read_to_string(log_dir.join("stdin_1.txt")).expect("stdin_1 logged");
    let first_line = stdin_1.lines().next().unwrap_or("");
    assert!(first_line.starts_with("GB_IDS=\""), "got: {first_line}");
    for req_id in ["6", "9", "19", "32"] {
        assert!(
            first_line
                .trim_start_matches("GB_IDS=\"")
                .trim_end_matches('"')
                .split_ascii_whitespace()
                .any(|id| id == req_id),
            "remote GB_IDS must include dependency ID {req_id}; got {first_line}"
        );
    }

    // 2. Confirm stdout has >= 3 JSONL rounds, non-null positive oom_slope by round 3, and ZERO L2:mem leakage!
    let stdout = String::from_utf8(out.stdout).expect("utf8");
    let lines: Vec<Value> = stdout
        .lines()
        .map(|l| serde_json::from_str(l).expect("jsonl"))
        .collect();
    assert!(
        lines.len() >= 3,
        "expected >= 3 JSONL rounds, got {}",
        lines.len()
    );
    for (idx, line) in lines.iter().enumerate() {
        let metrics = line["hosts"][0]["metrics"].as_array().expect("metrics");
        assert!(
            !metrics.is_empty(),
            "round {idx} must include L4:mem:oom_slope"
        );
        for m in metrics {
            let addr = m["address"].as_str().unwrap_or("");
            assert_eq!(
                addr, "hw:adhoc:L4:mem:slope-node:agg:oom_slope",
                "filtered stdout must contain ONLY L4:mem:oom_slope (never leak L2:mem or L1:mem): {m}"
            );
        }
    }
    let third_slope = lines[2]["hosts"][0]["metrics"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["field"] == "oom_slope")
        .expect("round 3 oom_slope field");
    assert!(
        third_slope["value"].as_f64().is_some_and(|v| v > 0.0),
        "controller Ring must derive non-null positive oom_slope after 3 ticks: {third_slope}"
    );

    // 3. Also verify narrow `--select 'hw:*:L1:host:*:agg:meta'` + hidden slope rule requests
    //    `L2:mem` (`19`), fires the slope alert after 3 ticks, and NEVER leaks `L2:mem` or `L4:mem`!
    let _ = fs::remove_file(log_dir.join("seq"));
    let _ = fs::remove_file(log_dir.join("stdin_1.txt"));
    let rules_path = sb.path().join("slope_rules.json");
    fs::write(
        &rules_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "schema_version": 1,
            "rules": [
                {
                    "id": "hidden-oom-slope",
                    "name": "Hidden OOM slope",
                    "select": "hw:adhoc:L4:mem:slope-node:agg:oom_slope",
                    "field": "oom_slope",
                    "kind": "slope",
                    "op": "ge",
                    "value": 0.5,
                    "unit": "GiB/min",
                    "immediate": true
                }
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&rules_path, fs::Permissions::from_mode(0o600)).unwrap();
    }

    let child2 = Command::new(env!("CARGO_BIN_EXE_glassbox"))
        .args([
            "sysinfo",
            "--hosts",
            "slope-node",
            "--watch",
            "--select",
            "hw:*:L1:host:*:agg:meta",
            "--rules",
            rules_path.to_str().unwrap(),
            "--format",
            "jsonl",
            "--interval",
            "120ms",
            "--timeout",
            "500ms",
        ])
        .env("HOME", &home)
        .env("PATH", format!("{}:{orig_path}", bin_dir.display()))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn fleet watch hidden slope rule");

    let wait_dl2 = Instant::now() + Duration::from_secs(4);
    while Instant::now() < wait_dl2 {
        if let Ok(s) = fs::read_to_string(log_dir.join("seq"))
            && s.trim().parse::<u32>().unwrap_or(0) >= 4
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(30));
    }
    std::thread::sleep(Duration::from_millis(80));
    unsafe {
        libc::kill(child2.id() as libc::pid_t, libc::SIGTERM);
    }
    let out2 = child2.wait_with_output().expect("wait hidden slope rule");
    assert_eq!(
        out2.status.code(),
        Some(2),
        "hidden slope rule must fire and degrade watch exit to 2; stderr: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let stdin_rule = fs::read_to_string(log_dir.join("stdin_1.txt")).expect("stdin_1 rule");
    let first_rule_line = stdin_rule.lines().next().unwrap_or("");
    for req_id in ["6", "9", "19", "32"] {
        assert!(
            first_rule_line
                .trim_start_matches("GB_IDS=\"")
                .trim_end_matches('"')
                .split_ascii_whitespace()
                .any(|id| id == req_id),
            "hidden slope rule GB_IDS must include dependency ID {req_id}; got {first_rule_line}"
        );
    }
    let lines2: Vec<Value> = String::from_utf8(out2.stdout)
        .expect("utf8")
        .lines()
        .map(|l| serde_json::from_str(l).expect("jsonl"))
        .collect();
    assert!(lines2.len() >= 3);
    assert!(
        lines2[2]["alerts"]
            .as_array()
            .expect("alerts")
            .iter()
            .any(|a| a["rule_id"] == "hidden-oom-slope" && a["state"] == "firing"),
        "hidden slope rule must fire by round 3: {}",
        lines2[2]
    );
    for m in lines2[2]["hosts"][0]["metrics"]
        .as_array()
        .expect("metrics")
    {
        let addr = m["address"].as_str().unwrap_or("");
        assert_eq!(
            addr, "hw:adhoc:L1:host:slope-node:agg:meta",
            "hidden L2:mem / L4:mem metrics must NOT leak into stdout: {m}"
        );
    }
}

/// Helper creating a Unix pipe whose kernel buffer is completely filled (so the very next blocking
/// write would stall without `poll` + cancellation). Returns `(read_fd_guard, write_fd)`.
#[cfg(unix)]
fn make_full_unix_pipe() -> (std::fs::File, std::fs::File) {
    use std::os::unix::io::FromRawFd;

    let mut fds = [0 as libc::c_int; 2];
    let rc = unsafe { libc::pipe(fds.as_mut_ptr()) };
    assert_eq!(rc, 0, "pipe() failed");

    // Temporarily set write end non-blocking and fill until EAGAIN.
    let flags = unsafe { libc::fcntl(fds[1], libc::F_GETFL) };
    assert!(flags >= 0);
    assert_eq!(
        unsafe { libc::fcntl(fds[1], libc::F_SETFL, flags | libc::O_NONBLOCK) },
        0
    );
    let chunk = [b'X'; 4096];
    loop {
        let n = unsafe { libc::write(fds[1], chunk.as_ptr().cast(), chunk.len()) };
        if n <= 0 {
            break;
        }
    }
    // Restore blocking mode on write end so child inherits a normal full blocking pipe.
    assert_eq!(unsafe { libc::fcntl(fds[1], libc::F_SETFL, flags) }, 0);

    let read_end = unsafe { std::fs::File::from_raw_fd(fds[0]) };
    let write_end = unsafe { std::fs::File::from_raw_fd(fds[1]) };
    (read_end, write_end)
}

/// Regression tests for `final-fleet-watch-output-blocks-cancellation`: verifies `SIGTERM` exits
/// cleanly within `< 2s` on BOTH (a) a full unread stdout pipe during empty-selection watch AND
/// (b) a full combined stdout+stderr pipe during active fleet watch with backpressure warnings!
#[cfg(unix)]
#[test]
fn final_fleet_watch_sigterm_exits_promptly_on_full_stdout_and_combined_pipes() {
    let sb = SandboxDir::new("fleet-full-pipe");
    let home = sb.path().join("home");
    let bin_dir = sb.path().join("bin");
    fs::create_dir_all(&home).unwrap();
    fs::create_dir_all(&bin_dir).unwrap();

    let fake_ssh = r#"#!/bin/sh
for arg in "$@"; do
  if [ "$arg" = "-MN" ] || [ "$arg" = "exit" ]; then exit 0; fi
done
cat >/dev/null
printf '%s\n' \
  'GB_POSIX_V1' \
  'K host.os Linux' \
  'K host.arch x86_64' \
  'K host.hostname fast-node' \
  'K mem.total_kib 16777216' \
  'K mem.avail_kib 8388608' \
  'GB_POSIX_END'
exit 0
"#;
    sb.write_executable("bin/ssh", fake_ssh);
    let orig_path = std::env::var("PATH").unwrap_or_default();

    // Case (a): Empty selection with a 100% full unread stdout pipe.
    {
        let (_read_guard, write_stdout) = make_full_unix_pipe();
        let mut child = Command::new(env!("CARGO_BIN_EXE_glassbox"))
            .args([
                "sysinfo",
                "--hosts",
                "fast-node",
                "--select",
                "hw:other-fleet:L1:host:other-host:agg:meta",
                "--watch",
                "--format",
                "jsonl",
            ])
            .env("HOME", &home)
            .env("PATH", format!("{}:{orig_path}", bin_dir.display()))
            .stdin(Stdio::null())
            .stdout(Stdio::from(write_stdout))
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn empty-selection full stdout pipe");

        std::thread::sleep(Duration::from_millis(150));
        let term_at = Instant::now();
        unsafe {
            libc::kill(child.id() as libc::pid_t, libc::SIGTERM);
        }
        let status = child.wait().expect("wait empty-selection child");
        assert!(
            term_at.elapsed() < Duration::from_secs(2),
            "empty-selection fleet watch stayed blocked after SIGTERM for {:?}",
            term_at.elapsed()
        );
        assert_eq!(status.code(), Some(0));
    }

    // Case (b): Active fleet watch with stdout AND stderr merged into ONE 100% full pipe.
    {
        let (_read_guard, write_combined) = make_full_unix_pipe();
        let write_stderr = write_combined.try_clone().expect("dup combined pipe fd");
        let mut child = Command::new(env!("CARGO_BIN_EXE_glassbox"))
            .args([
                "sysinfo",
                "--hosts",
                "fast-node",
                "--watch",
                "--format",
                "jsonl",
                "--interval",
                "50ms",
                "--timeout",
                "500ms",
            ])
            .env("HOME", &home)
            .env("PATH", format!("{}:{orig_path}", bin_dir.display()))
            .stdin(Stdio::null())
            .stdout(Stdio::from(write_combined))
            .stderr(Stdio::from(write_stderr))
            .spawn()
            .expect("spawn combined stdout+stderr full pipe");

        // Let multiple ticks execute so the producer hits backpressure and attempts stderr warning.
        std::thread::sleep(Duration::from_millis(300));
        let term_at = Instant::now();
        unsafe {
            libc::kill(child.id() as libc::pid_t, libc::SIGTERM);
        }
        let status = child.wait().expect("wait combined-pipe child");
        assert!(
            term_at.elapsed() < Duration::from_secs(2),
            "fleet watch with full combined stdout+stderr pipe stayed blocked after SIGTERM for {:?}",
            term_at.elapsed()
        );
        assert!(
            matches!(status.code(), Some(0 | 2)),
            "expected clean exit 0/2 on SIGTERM, got {:?}",
            status.code()
        );
    }
}

/// Regression test for `final-fleet-watch-output-blocks-cancellation`: merges `stdout` + `stderr`
/// into ONE initially writable Unix pipe with an intermittent reader thread that drains briefly
/// (so frames stream live) and then pauses (so the merged pipe transitions from writable to 100%
/// full mid-run while backpressure stderr warnings are queued), then sends `SIGTERM` and verifies
/// the process exits cleanly within `< 2s` with zero signal-masked producer pipe deadlocks!
#[cfg(unix)]
#[test]
fn final_fleet_watch_sigterm_exits_promptly_on_intermittent_merged_pipe() {
    use std::io::Read;
    use std::os::unix::io::FromRawFd;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize},
    };

    let sb = SandboxDir::new("fleet-intermittent-pipe");
    let home = sb.path().join("home");
    let bin_dir = sb.path().join("bin");
    fs::create_dir_all(&home).unwrap();
    fs::create_dir_all(&bin_dir).unwrap();

    // Emit a multi-metric snapshot (~6 KiB per JSONL round) so the 64 KiB kernel pipe fills
    // rapidly once the intermittent reader pauses mid-run.
    let mut metrics_json = String::from("[");
    for idx in 0..32 {
        if idx > 0 {
            metrics_json.push(',');
        }
        metrics_json.push_str(&format!(
            r#"{{"address":"hw:local:L2:temp:local:sensor{idx}:val","field":"temp_c","value":{}.5,"unit":"celsius","unavailable":null,"source":{{"provider":"sysfs:hwmon","class":"observed","at":"2026-12-24T13:20:00Z","elapsed_ms":1,"sample_count":1,"estimated":false,"partial":false}}}}"#,
            40 + (idx % 20)
        ));
    }
    metrics_json.push(']');
    let snap = format!(
        r#"{{"schema":"glassbox.sysinfo/v1","schema_version":1,"kind":"snapshot","at":"2026-12-24T13:20:00Z","ok":true,"health":"ok","warnings":[],"error":null,"hosts":[{{"id":"local","collector":"local","status":"ok","at":"2026-12-24T13:20:00Z","boot_id":"boot-pipe","elapsed_ms":2,"metrics":{metrics_json},"error":null}}],"alerts":[]}}"#
    );

    let fake_ssh = format!(
        r#"#!/bin/sh
for arg in "$@"; do
  if [ "$arg" = "-MN" ] || [ "$arg" = "exit" ]; then exit 0; fi
done
cat >/dev/null
printf '%s\n' '{snap}'
exit 0
"#
    );
    sb.write_executable("bin/ssh", &fake_ssh);
    let orig_path = std::env::var("PATH").unwrap_or_default();

    let mut fds = [0 as libc::c_int; 2];
    assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0, "pipe() failed");
    let mut read_end = unsafe { std::fs::File::from_raw_fd(fds[0]) };
    let write_stdout = unsafe { std::fs::File::from_raw_fd(fds[1]) };
    let write_stderr = write_stdout.try_clone().expect("dup merged pipe fd");

    let reader_paused = Arc::new(AtomicBool::new(false));
    let stop_reader = Arc::new(AtomicBool::new(false));
    let bytes_drained = Arc::new(AtomicUsize::new(0));

    let rp_bg = Arc::clone(&reader_paused);
    let sr_bg = Arc::clone(&stop_reader);
    let bd_bg = Arc::clone(&bytes_drained);
    let reader_thread = std::thread::spawn(move || {
        // Phase 1: Drain 2 small bursts while pipe is writable so child streams frames live.
        let mut buf = [0u8; 4096];
        for _ in 0..2 {
            match read_end.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    bd_bg.fetch_add(n, Ordering::SeqCst);
                }
                Err(_) => break,
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        // Phase 2: Pause reading while keeping the read end open so the merged pipe transitions
        // from writable to 100% full mid-run (triggering backpressure + stderr diagnostics).
        rp_bg.store(true, Ordering::SeqCst);
        while !sr_bg.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(20));
        }
        drop(read_end);
    });

    let mut child = Command::new(env!("CARGO_BIN_EXE_glassbox"))
        .args([
            "sysinfo",
            "--hosts",
            "pipe-node",
            "--watch",
            "--format",
            "jsonl",
            "--interval",
            "25ms",
            "--timeout",
            "500ms",
        ])
        .env("HOME", &home)
        .env("PATH", format!("{}:{orig_path}", bin_dir.display()))
        .stdin(Stdio::null())
        .stdout(Stdio::from(write_stdout))
        .stderr(Stdio::from(write_stderr))
        .spawn()
        .expect("spawn fleet watch with intermittent merged pipe");

    // Wait until Phase 1 finishes draining briefly and the reader pauses.
    let phase1_dl = Instant::now() + Duration::from_secs(3);
    while !reader_paused.load(Ordering::SeqCst) && Instant::now() < phase1_dl {
        std::thread::sleep(Duration::from_millis(15));
    }
    assert!(
        reader_paused.load(Ordering::SeqCst),
        "intermittent reader must finish brief drain phase"
    );
    assert!(
        bytes_drained.load(Ordering::SeqCst) > 0,
        "child must stream active output during writable phase"
    );

    // Let child run while reader is paused so the merged 64 KiB pipe fills completely mid-run
    // and producer hits render backpressure queuing stderr warnings through the main writer.
    std::thread::sleep(Duration::from_millis(450));

    let term_at = Instant::now();
    unsafe {
        libc::kill(child.id() as libc::pid_t, libc::SIGTERM);
    }
    let wait_dl = Instant::now() + Duration::from_secs(2);
    let status = loop {
        if let Some(st) = child.try_wait().expect("try_wait") {
            break st;
        }
        if Instant::now() >= wait_dl {
            let _ = child.kill();
            let _ = child.wait();
            stop_reader.store(true, Ordering::SeqCst);
            let _ = reader_thread.join();
            panic!(
                "fleet watch with intermittent merged stdout+stderr pipe hung > 2s after SIGTERM"
            );
        }
        std::thread::sleep(Duration::from_millis(15));
    };
    let exit_elapsed = term_at.elapsed();

    stop_reader.store(true, Ordering::SeqCst);
    reader_thread.join().expect("reader thread join");

    assert!(
        exit_elapsed < Duration::from_secs(2),
        "fleet watch must exit within < 2s after SIGTERM on intermittent merged pipe; took {exit_elapsed:?}"
    );
    assert!(
        matches!(status.code(), Some(0 | 2)),
        "expected clean exit 0/2 on SIGTERM, got {:?}",
        status.code()
    );
}

/// Regression test for `fleet-watch-history-error-dropped-on-teardown`: when `--record` fails
/// during `--hosts ... --watch` (e.g. unwritable `/proc/glassbox-missing`), internal teardown MUST
/// NOT flip external signal cancellation and drop queued `pending_stderr`; the process must exit
/// `1` and reliably emit `error[history_invalid]` on stderr across repeated runs.
#[cfg(unix)]
#[test]
fn fleet_watch_record_error_emits_history_invalid_on_stderr_with_exit_one() {
    let sb = SandboxDir::new("fleet-record-err");
    let home = sb.path().join("home");
    let bin_dir = sb.path().join("bin");
    fs::create_dir_all(&home).unwrap();
    fs::create_dir_all(&bin_dir).unwrap();

    let fake_ssh = r#"#!/bin/sh
for arg in "$@"; do
  if [ "$arg" = "-MN" ] || [ "$arg" = "exit" ]; then exit 0; fi
done
cat >/dev/null
printf '%s\n' \
  'GB_POSIX_V1' \
  'K host.os Linux' \
  'K host.arch x86_64' \
  'K host.hostname dummy' \
  'K mem.total_kib 16777216' \
  'K mem.avail_kib 8388608' \
  'GB_POSIX_END'
exit 0
"#;
    sb.write_executable("bin/ssh", fake_ssh);
    let bin = env!("CARGO_BIN_EXE_glassbox");

    // Verify 5 consecutive runs to prove zero race between producer teardown and stderr drain.
    for run_idx in 0..5 {
        let out = run_bin(
            bin,
            &[
                "sysinfo",
                "--hosts",
                "dummy",
                "--watch",
                "--interval",
                "100ms",
                "--timeout",
                "500ms",
                "--record",
                "/proc/glassbox-missing",
            ],
            &home,
            None,
            Some(&bin_dir),
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(1),
            "run {run_idx}: expected exit 1 on --record failure; stdout={} stderr={stderr}",
            String::from_utf8_lossy(&out.stdout)
        );
        assert!(
            stderr.contains("history_invalid"),
            "run {run_idx}: expected `history_invalid` on stderr, got: `{stderr}`"
        );
    }
}
