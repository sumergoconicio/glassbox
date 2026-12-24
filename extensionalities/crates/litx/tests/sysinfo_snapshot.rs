//! Module: glassbox-cli `sysinfo` Slice 1A integration test suite.
//! File: tests/sysinfo_snapshot.rs.
//! Responsibility: Verify offline config-independent defaults (`SI-V-01`), HwRAM selector/pre-Clap error parity (`SI-V-04`), and private `--export-profile` / `--output-dir` publication with `calc modelfit` round-trips (`SI-V-05`) across both `glassbox` and `litx` binaries.

use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

/// RAII isolated scratch directory under `extensionalities/sandbox/test-sysinfo-snapshot-*`.
struct SandboxDir {
    path: PathBuf,
}

impl SandboxDir {
    /// Creates a unique isolated sandbox directory under `extensionalities/sandbox/`.
    ///
    /// Accepts a short descriptive `label`.
    /// Returns a [`SandboxDir`] that removes its directory tree automatically on drop.
    /// Panics if directory creation or canonicalization fails.
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../sandbox")
            .join(format!(
                "test-sysinfo-snapshot-{label}-{}-{seq}",
                std::process::id()
            ));
        if dir.exists() {
            let _ = fs::remove_dir_all(&dir);
        }
        fs::create_dir_all(&dir).expect("create sandbox dir");
        let path = fs::canonicalize(&dir).unwrap_or(dir);
        Self { path }
    }

    /// Returns the root path of this sandbox directory.
    ///
    /// Accepts `&self`.
    /// Returns `&Path`.
    /// Cannot fail.
    fn path(&self) -> &Path {
        &self.path
    }

    /// Writes `bytes` to `rel` relative to this sandbox root, creating parent directories.
    ///
    /// Accepts relative path `rel: &str` and payload `bytes: &[u8]`.
    /// Returns the created [`PathBuf`].
    /// Panics if directory creation or file write fails.
    fn write(&self, rel: &str, bytes: &[u8]) -> PathBuf {
        let full = self.path.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(&full, bytes).expect("write sandbox fixture");
        full
    }
}

impl Drop for SandboxDir {
    /// Cleans up the isolated sandbox directory best-effort on scope exit.
    ///
    /// Accepts `&mut self`.
    /// Returns `()`.
    /// Ignores cleanup I/O errors.
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Captures a deterministic recursive snapshot of relative paths and exact byte contents under `root`.
///
/// Accepts directory `root: &Path`.
/// Returns a sorted map from relative path to raw file bytes.
/// Panics if traversing the local sandbox directory fails.
fn snapshot_tree(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut out = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).expect("read sandbox dir") {
            let entry = entry.expect("dir entry");
            let path = entry.path();
            let meta = fs::symlink_metadata(&path).expect("symlink_metadata");
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file() {
                let rel = path.strip_prefix(root).expect("strip prefix").to_path_buf();
                let bytes = fs::read(&path).expect("read file bytes");
                out.insert(rel, bytes);
            }
        }
    }
    out
}

/// Executes a compiled binary (`glassbox` or `litx`) with empty `PATH` and isolated config roots.
///
/// Accepts executable `bin: &str`, CLI `args: &[&str]`, and `sandbox: &SandboxDir` providing
/// isolated `HOME`, `XDG_CONFIG_HOME`, and `GLASSBOX_CONFIG_DIR` roots.
/// Returns the captured [`Output`].
/// Panics if spawning the binary fails.
fn run_isolated(bin: &str, args: &[&str], sandbox: &SandboxDir) -> Output {
    let home = sandbox.path().join("home");
    let xdg = sandbox.path().join("xdg");
    let cfg = sandbox.path().join("glassbox_cfg");
    Command::new(bin)
        .args(args)
        .env("PATH", "")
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

/// Populates hostile malformed JSON config files across every Glassbox config root in `sandbox`.
///
/// Accepts `sandbox: &SandboxDir`.
/// Writes invalid JSON into `models.json`, `fleet.json`, and `sysinfo.json` inside `HOME`,
/// `XDG_CONFIG_HOME`, and `GLASSBOX_CONFIG_DIR`.
/// Panics if fixture creation fails.
fn seed_hostile_configs(sandbox: &SandboxDir) {
    let poison = b"{INVALID_JSON_HOSTILE_CONFIG:::!!!";
    for prefix in ["home/.config/glassbox", "xdg/glassbox", "glassbox_cfg"] {
        for name in ["models.json", "fleet.json", "sysinfo.json"] {
            sandbox.write(&format!("{prefix}/{name}"), poison);
        }
    }
}

/// Builds a minimal valid little-endian GGUF v3 file readable by `glassbox calc modelfit`.
///
/// Accepts `name: &str`, `block_count: u32`, `hidden_size: u32`, and `file_type: u32`.
/// Returns aligned valid GGUF v3 bytes.
/// Cannot fail.
fn build_synthetic_gguf(name: &str, block_count: u32, hidden_size: u32, file_type: u32) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes()); // v3
    buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
    buf.extend_from_slice(&8u64.to_le_bytes()); // 8 KV pairs

    let push_str_kv = |out: &mut Vec<u8>, key: &str, val: &str| {
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(val.len() as u64).to_le_bytes());
        out.extend_from_slice(val.as_bytes());
    };
    let push_u32_kv = |out: &mut Vec<u8>, key: &str, val: u32| {
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    };

    push_str_kv(&mut buf, "general.architecture", "llama");
    push_str_kv(&mut buf, "general.name", name);
    push_u32_kv(&mut buf, "general.file_type", file_type);
    push_u32_kv(&mut buf, "llama.block_count", block_count);
    push_u32_kv(&mut buf, "llama.embedding_length", hidden_size);
    push_u32_kv(&mut buf, "llama.context_length", 131_072);
    push_u32_kv(&mut buf, "llama.attention.head_count", 32);
    push_u32_kv(&mut buf, "llama.attention.head_count_kv", 8);

    let tname = b"w";
    buf.extend_from_slice(&(tname.len() as u64).to_le_bytes());
    buf.extend_from_slice(tname);
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&16u64.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());

    let pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + pad + 64, 0);
    buf
}

/// Asserts that `raw` parses as a valid `glassbox.sysinfo/v1` snapshot envelope with sorted metrics.
///
/// Accepts stdout UTF-8 string `raw: &str`.
/// Returns the parsed [`Value`].
/// Panics if any required ADR-006 envelope or metric invariant is violated.
fn assert_valid_snapshot_envelope(raw: &str) -> Value {
    let value: Value = serde_json::from_str(raw)
        .unwrap_or_else(|err| panic!("expected valid JSON envelope: {err}\nraw:\n{raw}"));
    assert_eq!(value["schema"], "glassbox.sysinfo/v1");
    assert_eq!(value["schema_version"], 1);
    assert_eq!(value["kind"], "snapshot");
    assert_eq!(value["ok"], true);
    assert!(value["at"].as_str().is_some_and(|s| s.ends_with('Z')));
    assert!(value["warnings"].is_array());
    assert!(value["error"].is_null());
    assert!(value["alerts"].is_array());
    let hosts = value["hosts"].as_array().expect("hosts array");
    assert_eq!(hosts.len(), 1);
    let host = &hosts[0];
    assert_eq!(host["collector"], "local");
    let metrics = host["metrics"].as_array().expect("metrics array");

    let mut prev_key: Option<(String, String)> = None;
    for metric in metrics {
        let addr = metric["address"].as_str().expect("metric address");
        let field = metric["field"].as_str().expect("metric field");
        assert!(
            addr.starts_with("hw:"),
            "address must start with hw: {addr}"
        );
        let has_val = !metric["value"].is_null();
        let has_unavail = !metric["unavailable"].is_null();
        assert_ne!(
            has_val, has_unavail,
            "metric {addr}/{field} must have exactly one of value or unavailable"
        );
        let key = (addr.to_string(), field.to_string());
        if let Some(prev) = &prev_key {
            assert!(
                prev <= &key,
                "metrics must be sorted by (address, field): {prev:?} > {key:?}"
            );
        }
        prev_key = Some(key);
    }
    value
}

/// Asserts that `output` exited 64 with exactly one sanitized `glassbox.sysinfo/v1` error JSON line.
///
/// Accepts captured `output: &Output`, expected error `code: &str`, and forbidden secret substrings.
/// Returns the parsed error JSON [`Value`].
/// Panics on exit code mismatch, non-empty stderr, invalid JSON, or leaked forbidden text.
fn assert_machine_error_64(output: &Output, expected_code: &str, forbidden: &[&str]) -> Value {
    assert_eq!(
        output.status.code(),
        Some(64),
        "expected exit 64, got {:?}\nstdout: {}\nstderr: {}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.is_empty(),
        "machine error must not emit Clap or stderr diagnostics: {stderr}"
    );
    let stdout = String::from_utf8(output.stdout.clone()).expect("UTF-8 stdout");
    assert!(stdout.ends_with('\n'), "JSON error must end with LF");
    assert_eq!(
        stdout.lines().count(),
        1,
        "machine error must be exactly one compact JSON line: {stdout}"
    );
    for secret in forbidden {
        assert!(
            !stdout.contains(secret) && !stderr.contains(secret),
            "forbidden token `{secret}` leaked in output"
        );
    }
    let val: Value = serde_json::from_str(&stdout).expect("valid error JSON");
    assert_eq!(val["schema"], "glassbox.sysinfo/v1");
    assert_eq!(val["schema_version"], 1);
    assert_eq!(val["kind"], "error");
    assert_eq!(val["ok"], false);
    assert_eq!(val["health"], "unknown");
    assert_eq!(val["error"]["code"], expected_code);
    let msg = val["error"]["message"].as_str().expect("error message");
    assert!(
        msg.len() <= 256,
        "error message exceeded 256 bytes: {}",
        msg.len()
    );
    val
}

#[test]
/// Verifies `SI-V-01`: plain text and JSON snapshots ignore poisoned configs and write zero files on both `glassbox` and `litx`.
///
/// Accepts no arguments.
/// Seeds malformed `models.json`, `fleet.json`, and `sysinfo.json` across all config roots,
/// executes both binaries with `PATH=""`, and asserts exit `0`, valid stdout, empty stderr, and an
/// unchanged filesystem tree.
/// Panics if any assertion fails.
fn si_v_01_plain_snapshot_offline_hostile_config_and_both_aliases() {
    let sandbox = SandboxDir::new("si-v-01");
    seed_hostile_configs(&sandbox);
    let before = snapshot_tree(sandbox.path());

    for bin in [env!("CARGO_BIN_EXE_glassbox"), env!("CARGO_BIN_EXE_litx")] {
        let text_out = run_isolated(bin, &["sysinfo"], &sandbox);
        assert_eq!(
            text_out.status.code(),
            Some(0),
            "plain text snapshot failed for {bin}: stdout={}\nstderr={}",
            String::from_utf8_lossy(&text_out.stdout),
            String::from_utf8_lossy(&text_out.stderr)
        );
        assert!(
            text_out.stderr.is_empty(),
            "unexpected stderr for {bin}: {}",
            String::from_utf8_lossy(&text_out.stderr)
        );
        let text = String::from_utf8(text_out.stdout).expect("UTF-8 text stdout");
        assert!(text.contains("Host:"), "missing Host header:\n{text}");
        assert!(text.contains("Health:"), "missing Health header:\n{text}");

        let json_out = run_isolated(bin, &["sysinfo", "--format", "json"], &sandbox);
        assert_eq!(
            json_out.status.code(),
            Some(0),
            "JSON snapshot failed for {bin}: stdout={}\nstderr={}",
            String::from_utf8_lossy(&json_out.stdout),
            String::from_utf8_lossy(&json_out.stderr)
        );
        assert!(json_out.stderr.is_empty());
        let json_str = String::from_utf8(json_out.stdout).expect("UTF-8 JSON stdout");
        assert!(json_str.ends_with('\n'));
        assert_eq!(json_str.lines().count(), 1, "compact JSON must be one line");
        let parsed = assert_valid_snapshot_envelope(&json_str);
        assert!(
            !parsed["hosts"][0]["metrics"]
                .as_array()
                .expect("metrics")
                .is_empty()
        );
    }

    let after = snapshot_tree(sandbox.path());
    assert_eq!(
        before, after,
        "plain sysinfo must not create, modify, or remove any files"
    );
}

#[test]
/// Verifies `SI-V-04`: pre-Clap JSON error parity, zero raw argv leakage, help preservation, and `--` terminator.
///
/// Accepts no arguments.
/// Exercises split/equals formats, `--json`, `--export-profile`, `--output-dir` with bogus flags
/// carrying secret sentinels, plus `--help` and literal `--` cases.
/// Panics if any exit code, JSON shape, or redaction invariant fails.
fn si_v_04_pre_clap_machine_errors_help_and_double_dash() {
    let sandbox = SandboxDir::new("si-v-04-preclap");
    let bin = env!("CARGO_BIN_EXE_glassbox");
    let out_dir_str = sandbox.path().join("unused_out").display().to_string();

    let cases: Vec<Vec<&str>> = vec![
        vec!["sysinfo", "--json", "--bogus-flag=TOP_SECRET_SENTINEL_999"],
        vec![
            "sysinfo",
            "--format=json",
            "--bogus-flag=TOP_SECRET_SENTINEL_999",
        ],
        vec![
            "sysinfo",
            "--format",
            "json",
            "--bogus-flag=TOP_SECRET_SENTINEL_999",
        ],
        vec![
            "sysinfo",
            "--format",
            "json",
            "--bogus-flag=TOP_SECRET_SENTINEL_999",
            "--help",
        ],
        vec!["sysinfo", "--json", "--version"],
        vec![
            "sysinfo",
            "--export-profile",
            "--bogus-flag=TOP_SECRET_SENTINEL_999",
        ],
        vec![
            "sysinfo",
            "--export-profile",
            "--record",
            "/proc/glassbox-missing",
        ],
        vec![
            "sysinfo",
            "--hosts",
            "node1",
            "--export-profile",
            "--record",
            "/proc/glassbox-missing",
        ],
        vec![
            "sysinfo",
            "--output-dir",
            &out_dir_str,
            "--bogus-flag=TOP_SECRET_SENTINEL_999",
        ],
    ];
    for argv in &cases {
        let out = run_isolated(bin, argv, &sandbox);
        assert_machine_error_64(&out, "invalid_usage", &["TOP_SECRET_SENTINEL_999", "bogus"]);
    }
    assert!(
        !sandbox.path().join("unused_out").exists(),
        "failed pre-Clap invocation must not create --output-dir"
    );

    // Help must still exit 0 with human help text even when --json is present.
    for argv in [
        &["sysinfo", "--help"][..],
        &["sysinfo", "-h"][..],
        &["sysinfo", "--json", "--help"][..],
    ] {
        let out = run_isolated(bin, argv, &sandbox);
        assert_eq!(out.status.code(), Some(0), "help failed for {argv:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("--format") && stdout.contains("--select"));
    }

    // Literal `--` terminates option scanning: `--json` after `--` is NOT a machine switch.
    let after_dd = run_isolated(bin, &["sysinfo", "--", "--json"], &sandbox);
    assert_eq!(after_dd.status.code(), Some(64));
    assert!(
        after_dd.stdout.is_empty(),
        "flags after literal -- must not trigger machine JSON error envelope"
    );
    assert!(!after_dd.stderr.is_empty());
}

#[test]
/// Verifies `SI-V-04`: HwRAM selector filtering, disabled leaves, hidden dependencies, invalid selectors, and format conflicts.
///
/// Accepts no arguments.
/// Tests valid power selection, `L2:proc` and `L2:net:*:ports` `excluded_by_select`, hidden memory
/// dependency on `L4:mem:*:oom_slope`, empty valid match warning, 32 vs 33 globs, `user:`, `L3`,
/// reserved Slice 4 nouns, partial wildcards, and format conflict matrix.
/// Panics if any assertion fails.
fn si_v_04_selectors_disabled_leaves_dependencies_and_conflicts() {
    let sandbox = SandboxDir::new("si-v-04-select");
    let bin = env!("CARGO_BIN_EXE_glassbox");

    // Valid `--select hw:local:L2:power:* --json`: only L2 power metrics emitted.
    let power_out = run_isolated(
        bin,
        &["sysinfo", "--select", "hw:local:L2:power:*", "--json"],
        &sandbox,
    );
    assert_eq!(power_out.status.code(), Some(0));
    let power_json = assert_valid_snapshot_envelope(&String::from_utf8(power_out.stdout).unwrap());
    for m in power_json["hosts"][0]["metrics"].as_array().unwrap() {
        let addr = m["address"].as_str().unwrap();
        assert!(
            addr.starts_with("hw:local:L2:power:"),
            "unexpected non-power metric leaked: {addr}"
        );
    }

    // Disabled leaves emit `excluded_by_select` cleanly with exit 0.
    for selector in ["hw:local:L2:proc:*", "hw:local:L2:net:*:*:ports"] {
        let out = run_isolated(bin, &["sysinfo", "--select", selector, "--json"], &sandbox);
        assert_eq!(out.status.code(), Some(0), "failed for {selector}");
        let val = assert_valid_snapshot_envelope(&String::from_utf8(out.stdout).unwrap());
        let metrics = val["hosts"][0]["metrics"].as_array().unwrap();
        assert!(
            !metrics.is_empty()
                && metrics
                    .iter()
                    .all(|m| m["value"].is_null() && m["unavailable"] == "excluded_by_select"),
            "disabled leaf {selector} must emit excluded_by_select: {metrics:?}"
        );
    }

    // Hidden dependency: `L4:mem:*:*:oom_slope` emits `insufficient_samples` and hides raw L2 mem.
    let slope_out = run_isolated(
        bin,
        &[
            "sysinfo",
            "--select",
            "hw:local:L4:mem:*:*:oom_slope",
            "--format=json",
        ],
        &sandbox,
    );
    assert_eq!(slope_out.status.code(), Some(0));
    let slope_val = assert_valid_snapshot_envelope(&String::from_utf8(slope_out.stdout).unwrap());
    let slope_metrics = slope_val["hosts"][0]["metrics"].as_array().unwrap();
    assert_eq!(slope_metrics.len(), 1);
    assert_eq!(
        slope_metrics[0]["address"],
        "hw:local:L4:mem:local:agg:oom_slope"
    );
    assert_eq!(slope_metrics[0]["unavailable"], "insufficient_samples");

    // Empty valid match warns cleanly.
    let empty_out = run_isolated(
        bin,
        &[
            "sysinfo",
            "--select",
            "hw:local:L2:cpu:other-host",
            "--json",
        ],
        &sandbox,
    );
    assert_eq!(empty_out.status.code(), Some(0));
    let empty_val = assert_valid_snapshot_envelope(&String::from_utf8(empty_out.stdout).unwrap());
    assert!(
        empty_val["hosts"][0]["metrics"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    assert!(
        empty_val["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["code"] == "empty_selection")
    );

    // Exactly 32 globs succeeds; 33 globs fails with exit 64.
    let globs_32 = vec!["hw:local:L2:cpu:*"; 32].join(",");
    let ok_32 = run_isolated(bin, &["sysinfo", "--select", &globs_32, "--json"], &sandbox);
    assert_eq!(ok_32.status.code(), Some(0));

    let globs_33 = vec!["hw:local:L2:cpu:*"; 33].join(",");
    let bad_33 = run_isolated(bin, &["sysinfo", "--select", &globs_33, "--json"], &sandbox);
    assert_machine_error_64(&bad_33, "invalid_selector", &[]);

    // Invalid selectors: user:, L3, unknown noun, reserved Slice 4 nouns, partial star, >4096 B.
    let huge = format!("hw:local:L2:cpu:{}", "a".repeat(4100));
    for bad_sel in [
        "user:local:rules:host:key",
        "hw:local:L3:secret:local",
        "hw:local:L2:unknown_noun:*",
        "hw:local:L2:guest:*",
        "hw:local:L2:inference:*",
        "hw:local:L2:pow*:*",
        &huge,
    ] {
        let out = run_isolated(bin, &["sysinfo", "--select", bad_sel, "--json"], &sandbox);
        assert_machine_error_64(&out, "invalid_selector", &[]);
    }

    // Format and mode conflict matrix -> exit 64.
    let out_dir = sandbox.path().join("conflict_dir").display().to_string();
    let conflicts: Vec<(Vec<&str>, bool)> = vec![
        (vec!["sysinfo", "--json", "--format", "text"], true),
        (vec!["sysinfo", "--pretty"], false),
        (
            vec![
                "sysinfo",
                "--export-profile",
                "--select",
                "hw:local:L2:cpu:*",
            ],
            true,
        ),
        (
            vec!["sysinfo", "--export-profile", "--format", "text"],
            true,
        ),
        (
            vec!["sysinfo", "--output-dir", &out_dir, "--format", "text"],
            false,
        ),
    ];
    for (argv, expect_json) in &conflicts {
        let out = run_isolated(bin, argv, &sandbox);
        if *expect_json {
            assert_machine_error_64(&out, "invalid_usage", &[]);
        } else {
            assert_eq!(out.status.code(), Some(64), "expected 64 for {argv:?}");
            assert!(!out.stderr.is_empty());
        }
    }
}

#[test]
/// Verifies `SI-V-05`: `--export-profile`, `--output-dir` `0700`/`0600` no-overwrite, symlink rejection, and `calc modelfit --profile-file` round-trip.
///
/// Accepts no arguments.
/// Exports the live local hardware profile to stdout and `--output-dir`, validates exact bytes
/// through `glassbox_calc::parse_hardware_profiles_json`, runs `glassbox calc modelfit` with the
/// exported file, verifies retry refusal (`publication_failed`, exit `1`) with intact bytes, tests
/// symlink rejection, and tests snapshot `--output-dir` publication (`sysinfo.json`).
/// Panics if any assertion fails.
fn si_v_05_export_profile_private_output_dir_and_calc_modelfit_roundtrip() {
    let sandbox = SandboxDir::new("si-v-05");
    let bin = env!("CARGO_BIN_EXE_glassbox");

    // 1. Bare `--export-profile` to stdout parses via glassbox_calc::parse_hardware_profiles_json.
    let stdout_only = run_isolated(bin, &["sysinfo", "--export-profile"], &sandbox);
    assert_eq!(
        stdout_only.status.code(),
        Some(0),
        "export-profile failed: {}",
        String::from_utf8_lossy(&stdout_only.stderr)
    );
    let stdout_str = String::from_utf8(stdout_only.stdout).expect("UTF-8 profile JSON");
    let reg = glassbox_calc::parse_hardware_profiles_json(&stdout_str)
        .expect("exported profile must validate via glassbox_calc");
    assert_eq!(reg.schema_version, 1);
    assert_eq!(reg.profiles.len(), 1);

    // 2. `--export-profile --output-dir DIR --pretty` publishes private 0700/0600 file and keeps stdout.
    let export_dir = sandbox.path().join("export_private");
    let export_dir_arg = export_dir.display().to_string();
    let pub_out = run_isolated(
        bin,
        &[
            "sysinfo",
            "--export-profile",
            "--pretty",
            "--output-dir",
            &export_dir_arg,
        ],
        &sandbox,
    );
    assert_eq!(
        pub_out.status.code(),
        Some(0),
        "export-profile --output-dir failed: stdout={} stderr={}",
        String::from_utf8_lossy(&pub_out.stdout),
        String::from_utf8_lossy(&pub_out.stderr)
    );
    let profile_file = export_dir.join("hardware_profiles.json");
    assert!(profile_file.exists(), "hardware_profiles.json must exist");
    let file_bytes = fs::read(&profile_file).expect("read published profile");
    assert_eq!(
        file_bytes, pub_out.stdout,
        "published file bytes must exactly match stdout"
    );
    let file_str = String::from_utf8(file_bytes.clone()).expect("UTF-8 file");
    let file_reg = glassbox_calc::parse_hardware_profiles_json(&file_str)
        .expect("published profile validates");
    let profile_id = file_reg.profiles[0].profile_id.clone();

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let dir_mode = fs::symlink_metadata(&export_dir)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        let file_mode = fs::symlink_metadata(&profile_file)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(dir_mode, 0o700, "output-dir must be 0700");
        assert_eq!(file_mode, 0o600, "published profile must be 0600");
    }

    // 3. Round-trip directly into `glassbox calc modelfit TARGET --profile-file FILE --host ID`.
    let model_path = sandbox.write(
        "tiny-q4.gguf",
        &build_synthetic_gguf("Tiny-Test-7B", 32, 4096, 15),
    );
    let calc_out = run_isolated(
        bin,
        &[
            "calc",
            "modelfit",
            &model_path.display().to_string(),
            "--profile-file",
            &profile_file.display().to_string(),
            "--host",
            &profile_id,
            "--format",
            "json",
            "--offline",
        ],
        &sandbox,
    );
    assert_eq!(
        calc_out.status.code(),
        Some(0),
        "calc modelfit with exported profile failed: stdout={} stderr={}",
        String::from_utf8_lossy(&calc_out.stdout),
        String::from_utf8_lossy(&calc_out.stderr)
    );
    let calc_json: Value = serde_json::from_slice(&calc_out.stdout).expect("calc JSON");
    assert_eq!(calc_json["schema_version"], 1);
    assert_eq!(calc_json["hardware"]["profile_id"], profile_id);

    // 4. Retry into same directory must fail with exit 1 (`publication_failed`) and preserve bytes.
    let retry_out = run_isolated(
        bin,
        &[
            "sysinfo",
            "--export-profile",
            "--output-dir",
            &export_dir_arg,
        ],
        &sandbox,
    );
    assert_eq!(retry_out.status.code(), Some(1));
    let retry_val: Value = serde_json::from_slice(&retry_out.stdout).expect("error JSON");
    assert_eq!(retry_val["ok"], false);
    assert_eq!(retry_val["error"]["code"], "publication_failed");
    assert_eq!(
        fs::read(&profile_file).unwrap(),
        file_bytes,
        "retry must never overwrite existing profile"
    );

    // 5. Symlink parent rejection (Unix): no escape write permitted.
    #[cfg(unix)]
    {
        let real_target = sandbox.path().join("real_target");
        fs::create_dir_all(&real_target).unwrap();
        let link_parent = sandbox.path().join("symlink_parent");
        std::os::unix::fs::symlink(&real_target, &link_parent).unwrap();
        let escaped_dir = link_parent.join("nested_out");
        let sym_out = run_isolated(
            bin,
            &[
                "sysinfo",
                "--export-profile",
                "--output-dir",
                &escaped_dir.display().to_string(),
            ],
            &sandbox,
        );
        assert_eq!(sym_out.status.code(), Some(1));
        let sym_val: Value = serde_json::from_slice(&sym_out.stdout).expect("error JSON");
        assert_eq!(sym_val["ok"], false);
        assert_eq!(sym_val["error"]["code"], "publication_failed");
        assert!(
            !real_target.join("nested_out").exists(),
            "symlink parent must prevent any write into symlink target"
        );
    }

    // 6. Snapshot `--output-dir` implies JSON, publishes `sysinfo.json` 0700/0600, and refuses overwrite.
    let snap_dir = sandbox.path().join("snap_private");
    let snap_dir_arg = snap_dir.display().to_string();
    let snap_out = run_isolated(bin, &["sysinfo", "--output-dir", &snap_dir_arg], &sandbox);
    assert_eq!(
        snap_out.status.code(),
        Some(0),
        "snapshot --output-dir failed: stdout={}\nstderr={}",
        String::from_utf8_lossy(&snap_out.stdout),
        String::from_utf8_lossy(&snap_out.stderr)
    );
    let snap_file = snap_dir.join("sysinfo.json");
    assert!(snap_file.exists(), "sysinfo.json must exist");
    let snap_bytes = fs::read(&snap_file).unwrap();
    assert_eq!(snap_bytes, snap_out.stdout);
    let _ = assert_valid_snapshot_envelope(&String::from_utf8(snap_bytes.clone()).unwrap());

    let snap_retry = run_isolated(bin, &["sysinfo", "--output-dir", &snap_dir_arg], &sandbox);
    assert_eq!(snap_retry.status.code(), Some(1));
    let snap_retry_val: Value = serde_json::from_slice(&snap_retry.stdout).expect("error JSON");
    assert_eq!(snap_retry_val["error"]["code"], "publication_failed");
    assert_eq!(fs::read(&snap_file).unwrap(), snap_bytes);
}
