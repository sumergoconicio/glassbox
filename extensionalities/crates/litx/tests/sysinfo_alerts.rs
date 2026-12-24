//! Module: glassbox-cli `sysinfo` Slice 1D integration test suite (`SI-V-09`).
//! File: tests/sysinfo_alerts.rs.
//! Responsibility: Verify strict config precedence and `SI-AC-01` plain offline isolation, duplicate JSON key and 128/129 rule rejection, `invalid_token_name` exit 64, hidden rule dependencies under `--select`, stateless vs `--watch` vs `--state-file` lifetimes, private `0700`/`0600` `--alert-dir` transition publication, crash-safe byte-identical replay, collision and corruption refusal without overwrite, and lock contention across both `glassbox` and `litx`.

use serde_json::Value;
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// RAII isolated scratch directory under `extensionalities/sandbox/test-sysinfo-alerts-*`.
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
                "test-sysinfo-alerts-{label}-{}-{seq}",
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
    fn path(&self) -> &Path {
        &self.path
    }

    /// Writes a private `0600` file relative to the sandbox root, creating `0700` parent dirs.
    fn write_private(&self, rel: &str, bytes: &[u8]) -> PathBuf {
        let full = self.path.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(&full, bytes).expect("write fixture");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&full, fs::Permissions::from_mode(0o600)).expect("chmod 0600");
        }
        full
    }
}

impl Drop for SandboxDir {
    /// Cleans up the isolated sandbox directory best-effort on drop.
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Runs a binary with explicit `HOME`, `XDG_CONFIG_HOME`, and `GLASSBOX_CONFIG_DIR` environment roots.
fn run_with_env(
    bin: &str,
    args: &[&str],
    home: Option<&Path>,
    xdg: Option<&Path>,
    gb_cfg: Option<&Path>,
) -> Output {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .env("NO_COLOR", "1")
        .env_remove("CLICOLOR_FORCE")
        .env_remove("CLICOLOR")
        .env_remove("CARGO_TERM_COLOR");
    match home {
        Some(p) => {
            cmd.env("HOME", p);
        }
        None => {
            cmd.env_remove("HOME");
        }
    }
    match xdg {
        Some(p) => {
            cmd.env("XDG_CONFIG_HOME", p);
        }
        None => {
            cmd.env_remove("XDG_CONFIG_HOME");
        }
    }
    match gb_cfg {
        Some(p) => {
            cmd.env("GLASSBOX_CONFIG_DIR", p);
        }
        None => {
            cmd.env_remove("GLASSBOX_CONFIG_DIR");
        }
    }
    cmd.output().expect("binary executes")
}

/// Asserts that `output` exited with `expected_code` and emitted one structured `glassbox.sysinfo/v1` JSON error line.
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

/// Builds a `sysinfo.json` payload with one immediate rule guaranteed to fire on local `logical_threads >= 1`.
fn immediate_cpu_rule_json(rule_id: &str) -> String {
    format!(
        r#"{{"schema_version":1,"rules":[{{"id":"{rule_id}","name":"CPU threads present","select":"hw:local:L1:cpu:local:agg:meta","field":"logical_threads","kind":"threshold","op":"ge","value":1,"unit":"count","immediate":true,"cooldown":"15m"}}]}}"#
    )
}

/// Builds a `sysinfo.json` payload with one sustained rule targeting local `logical_threads >= 1`.
fn sustained_cpu_rule_json(rule_id: &str, for_dur: &str) -> String {
    format!(
        r#"{{"schema_version":1,"rules":[{{"id":"{rule_id}","name":"Sustained CPU threads","select":"hw:local:L1:cpu:local:agg:meta","field":"logical_threads","kind":"threshold","op":"ge","value":1,"unit":"count","for":"{for_dur}","cooldown":"15m"}}]}}"#
    )
}

/// Lists regular non-hidden `.json` files inside `dir`.
fn list_json_files(dir: &Path) -> Vec<PathBuf> {
    if !dir.exists() {
        return Vec::new();
    }
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .expect("read dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| !n.starts_with('.') && n.ends_with(".json"))
        })
        .collect();
    files.sort();
    files
}

/// Verifies `SI-AC-01` & `SI-V-09`: plain `glassbox sysinfo` NEVER reads poisoned configs,
/// while `--rules` strictly follows `GLASSBOX_CONFIG_DIR > XDG_CONFIG_HOME/glassbox > HOME/.config/glassbox`
/// and explicit `--rules=<PATH>` overrides all roots across both `glassbox` and `litx`.
#[test]
fn si_v09_config_precedence_and_plain_offline_isolation() {
    let sandbox = SandboxDir::new("precedence");
    let home = sandbox.path().join("home");
    let xdg = sandbox.path().join("xdg");
    let gb_cfg = sandbox.path().join("gb_cfg");

    // Poison models.json and fleet.json in every root; they must NEVER be read by plain or `--rules`.
    let poison = b"{INVALID_POISONED_JSON!!!";
    for rel in [
        "home/.config/glassbox/models.json",
        "home/.config/glassbox/fleet.json",
        "xdg/glassbox/models.json",
        "xdg/glassbox/fleet.json",
        "gb_cfg/models.json",
        "gb_cfg/fleet.json",
    ] {
        sandbox.write_private(rel, poison);
    }

    // Seed poisoned sysinfo.json first and confirm plain invocation completely ignores it.
    sandbox.write_private("gb_cfg/sysinfo.json", poison);
    sandbox.write_private("xdg/glassbox/sysinfo.json", poison);
    sandbox.write_private("home/.config/glassbox/sysinfo.json", poison);

    for bin in [env!("CARGO_BIN_EXE_glassbox"), env!("CARGO_BIN_EXE_litx")] {
        let plain = run_with_env(
            bin,
            &["sysinfo", "--json"],
            Some(&home),
            Some(&xdg),
            Some(&gb_cfg),
        );
        assert!(
            matches!(plain.status.code(), Some(0 | 2)),
            "plain sysinfo must ignore poisoned configs; got {:?}\nstdout: {}\nstderr: {}",
            plain.status.code(),
            String::from_utf8_lossy(&plain.stdout),
            String::from_utf8_lossy(&plain.stderr)
        );
    }

    // Now seed valid distinct rules in each config tier.
    sandbox.write_private(
        "home/.config/glassbox/sysinfo.json",
        immediate_cpu_rule_json("from-home").as_bytes(),
    );
    sandbox.write_private(
        "xdg/glassbox/sysinfo.json",
        immediate_cpu_rule_json("from-xdg").as_bytes(),
    );
    sandbox.write_private(
        "gb_cfg/sysinfo.json",
        immediate_cpu_rule_json("from-override").as_bytes(),
    );
    let explicit_path = sandbox.write_private(
        "explicit/custom_rules.json",
        immediate_cpu_rule_json("from-explicit").as_bytes(),
    );

    let bin = env!("CARGO_BIN_EXE_glassbox");

    // Tier 1: GLASSBOX_CONFIG_DIR wins.
    let out1 = run_with_env(
        bin,
        &["sysinfo", "--rules", "--json"],
        Some(&home),
        Some(&xdg),
        Some(&gb_cfg),
    );
    assert_eq!(out1.status.code(), Some(2));
    let v1: Value = serde_json::from_slice(&out1.stdout).expect("json");
    assert_eq!(v1["health"], "degraded");
    assert_eq!(v1["alerts"][0]["rule_id"], "from-override");

    // Tier 2: empty GLASSBOX_CONFIG_DIR falls back to XDG_CONFIG_HOME/glassbox.
    let out2 = run_with_env(
        bin,
        &["sysinfo", "--rules", "--json"],
        Some(&home),
        Some(&xdg),
        Some(Path::new("")),
    );
    assert_eq!(out2.status.code(), Some(2));
    let v2: Value = serde_json::from_slice(&out2.stdout).expect("json");
    assert_eq!(v2["alerts"][0]["rule_id"], "from-xdg");

    // Tier 3: HOME/.config/glassbox fallback when others unset.
    let out3 = run_with_env(
        bin,
        &["sysinfo", "--rules", "--json"],
        Some(&home),
        None,
        None,
    );
    assert_eq!(out3.status.code(), Some(2));
    let v3: Value = serde_json::from_slice(&out3.stdout).expect("json");
    assert_eq!(v3["alerts"][0]["rule_id"], "from-home");

    // Explicit `--rules=<PATH>` overrides all config directories.
    let rules_arg = format!("--rules={}", explicit_path.display());
    let out4 = run_with_env(
        bin,
        &["sysinfo", &rules_arg, "--json"],
        Some(&home),
        Some(&xdg),
        Some(&gb_cfg),
    );
    assert_eq!(out4.status.code(), Some(2));
    let v4: Value = serde_json::from_slice(&out4.stdout).expect("json");
    assert_eq!(v4["alerts"][0]["rule_id"], "from-explicit");
}

/// Verifies `SI-V-09`: duplicate JSON keys, 128 vs 129 rules, invalid token env name (exit 64),
/// unsafe permissions/symlinks, and reserved/conflicting CLI flags across `glassbox` and `litx`.
#[test]
fn si_v09_config_rejection_limits_and_cli_conflicts() {
    let sandbox = SandboxDir::new("validation");
    let home = sandbox.path().join("home");

    // Duplicate JSON key -> exit 1 (`invalid_config`).
    let dup = sandbox.write_private(
        "dup.json",
        br#"{"schema_version":1,"schema_version":1,"rules":[]}"#,
    );
    let dup_arg = format!("--rules={}", dup.display());

    // Invalid token env name -> exit 64 (`invalid_token_name`).
    let bad_tok = sandbox.write_private(
        "bad_tok.json",
        br#"{"schema_version":1,"webhook_token_env":"sk-raw-secret","rules":[]}"#,
    );
    let bad_tok_arg = format!("--rules={}", bad_tok.display());

    // 128 rules accepted vs 129 rules rejected.
    let mk_rules = |n: usize| -> String {
        let items: Vec<String> = (0..n)
            .map(|i| {
                format!(
                    r#"{{"id":"r-{i:03}","name":"R {i}","select":"hw:local:L2:temp:local:*:val","field":"temp_c","kind":"threshold","op":"gt","value":999.0,"unit":"C","immediate":true}}"#
                )
            })
            .collect();
        format!(r#"{{"schema_version":1,"rules":[{}]}}"#, items.join(","))
    };
    let r128 = sandbox.write_private("r128.json", mk_rules(128).as_bytes());
    let r129 = sandbox.write_private("r129.json", mk_rules(129).as_bytes());
    let r128_arg = format!("--rules={}", r128.display());
    let r129_arg = format!("--rules={}", r129.display());

    for bin in [env!("CARGO_BIN_EXE_glassbox"), env!("CARGO_BIN_EXE_litx")] {
        let out_dup = run_with_env(
            bin,
            &["sysinfo", &dup_arg, "--json"],
            Some(&home),
            None,
            None,
        );
        assert_json_error(&out_dup, 1, "invalid_config");

        let out_tok = run_with_env(
            bin,
            &["sysinfo", &bad_tok_arg, "--json"],
            Some(&home),
            None,
            None,
        );
        assert_json_error(&out_tok, 64, "invalid_token_name");

        let out_128 = run_with_env(
            bin,
            &["sysinfo", &r128_arg, "--json"],
            Some(&home),
            None,
            None,
        );
        assert!(matches!(out_128.status.code(), Some(0 | 2)));

        let out_129 = run_with_env(
            bin,
            &["sysinfo", &r129_arg, "--json"],
            Some(&home),
            None,
            None,
        );
        assert_json_error(&out_129, 1, "invalid_config");

        // Invalid Wave 5 external sink syntax (relative `--on-alert`, credentialed `--webhook-url`) rejected with exit 64.
        let out_on_alert = run_with_env(
            bin,
            &["sysinfo", "--on-alert", "relative/hook.sh", "--json"],
            Some(&home),
            None,
            None,
        );
        assert_json_error(&out_on_alert, 64, "invalid_usage");

        let out_webhook = run_with_env(
            bin,
            &[
                "sysinfo",
                "--webhook-url",
                "http://user:pass@127.0.0.1:9999/hook",
                "--json",
            ],
            Some(&home),
            None,
            None,
        );
        assert_json_error(&out_webhook, 64, "invalid_usage");

        // `--state-file` with `--watch` rejected with exit 64.
        let sf = sandbox.path().join("watch.state.json");
        let sf_str = sf.to_str().expect("utf8");
        let out_watch_sf = run_with_env(
            bin,
            &[
                "sysinfo",
                "--watch",
                "--format",
                "jsonl",
                "--state-file",
                sf_str,
            ],
            Some(&home),
            None,
            None,
        );
        assert_json_error(&out_watch_sf, 64, "invalid_usage");

        // `--rules` with `--export-profile` rejected with exit 64.
        let out_exp_rules = run_with_env(
            bin,
            &["sysinfo", "--export-profile", "--rules"],
            Some(&home),
            None,
            None,
        );
        assert_json_error(&out_exp_rules, 64, "invalid_usage");
    }

    // Broad permissions (`0644`) and symlink config file rejected on Unix.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let bin = env!("CARGO_BIN_EXE_glassbox");
        let wide = sandbox.write_private("wide.json", br#"{"schema_version":1,"rules":[]}"#);
        fs::set_permissions(&wide, fs::Permissions::from_mode(0o644)).expect("chmod 0644");
        let wide_arg = format!("--rules={}", wide.display());
        let out_wide = run_with_env(
            bin,
            &["sysinfo", &wide_arg, "--json"],
            Some(&home),
            None,
            None,
        );
        assert_json_error(&out_wide, 1, "invalid_config");

        let sym = sandbox.path().join("sym.json");
        std::os::unix::fs::symlink(&r128, &sym).expect("symlink");
        let sym_arg = format!("--rules={}", sym.display());
        let out_sym = run_with_env(
            bin,
            &["sysinfo", &sym_arg, "--json"],
            Some(&home),
            None,
            None,
        );
        assert_json_error(&out_sym, 1, "invalid_config");
    }
}

/// Verifies `SI-V-09`: rule selectors join hardware dependency closure WITHOUT exposing hidden
/// rule inputs when `--select` narrows stdout!
#[test]
fn si_v09_hidden_rule_inputs_stay_hidden_under_select() {
    let sandbox = SandboxDir::new("hidden-select");
    let home = sandbox.path().join("home");
    let rules_file = sandbox.write_private(
        "cpu_rule.json",
        immediate_cpu_rule_json("hidden-cpu-check").as_bytes(),
    );
    let rules_arg = format!("--rules={}", rules_file.display());

    let out = run_with_env(
        env!("CARGO_BIN_EXE_glassbox"),
        &[
            "sysinfo",
            "--select",
            "hw:local:L1:host:local:agg:meta",
            &rules_arg,
            "--json",
        ],
        Some(&home),
        None,
        None,
    );
    assert_eq!(
        out.status.code(),
        Some(2),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let val: Value = serde_json::from_slice(&out.stdout).expect("valid json");
    assert_eq!(val["health"], "degraded");
    assert_eq!(val["alerts"][0]["rule_id"], "hidden-cpu-check");

    let metrics = val["hosts"][0]["metrics"].as_array().expect("metrics");
    assert!(!metrics.is_empty());
    for m in metrics {
        let addr = m["address"].as_str().expect("address");
        assert!(
            addr.starts_with("hw:local:L1:host:"),
            "hidden CPU dependency leaked into --select stdout: {addr}"
        );
    }
}

/// Verifies `SI-V-09`: stateless sustained runs forget, scheduled `--state-file` persists across
/// runs to fire after `for: 1s`, publishes one private `0700`/`0600` transition file in `--alert-dir`,
/// handles crash-safe byte-identical replay, refuses collisions and corrupt state files untouched,
/// and rejects concurrent checkpoint lock contention.
#[cfg(unix)]
#[test]
fn si_v09_state_file_sustained_replay_collision_corruption_and_lock_contention() {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::PermissionsExt;

    let sandbox = SandboxDir::new("scheduled-state");
    let home = sandbox.path().join("home");
    let bin = env!("CARGO_BIN_EXE_glassbox");

    let rules_file = sandbox.write_private(
        "sustained.json",
        sustained_cpu_rule_json("sustained-cpu", "1s").as_bytes(),
    );
    let rules_arg = format!("--rules={}", rules_file.display());
    let state_path = sandbox.path().join("checkpoint.state.json");
    let state_str = state_path.to_str().expect("utf8");
    let alert_dir = sandbox.path().join("alerts");
    let alert_dir_str = alert_dir.to_str().expect("utf8");

    // 1. Stateless one-shot forgets sustained rules and labels `insufficient_samples` without creating files.
    let stateless = run_with_env(
        bin,
        &["sysinfo", &rules_arg, "--json"],
        Some(&home),
        None,
        None,
    );
    assert!(matches!(stateless.status.code(), Some(0 | 2)));
    let stateless_val: Value = serde_json::from_slice(&stateless.stdout).expect("json");
    assert!(
        stateless_val["alerts"]
            .as_array()
            .expect("alerts")
            .iter()
            .all(|a| a["rule_id"] != "sustained-cpu"),
        "stateless run must not fire sustained rule"
    );
    assert!(
        stateless_val["warnings"]
            .as_array()
            .expect("warnings")
            .iter()
            .any(|w| w["code"] == "insufficient_samples")
    );
    assert!(!state_path.exists());
    assert!(!alert_dir.exists());

    // 2. Scheduled run #1 with `--state-file` + `--alert-dir`: starts pending (does NOT fire yet).
    let run1 = run_with_env(
        bin,
        &[
            "sysinfo",
            &rules_arg,
            "--state-file",
            state_str,
            "--alert-dir",
            alert_dir_str,
            "--json",
        ],
        Some(&home),
        None,
        None,
    );
    assert!(matches!(run1.status.code(), Some(0 | 2)));
    let v1: Value = serde_json::from_slice(&run1.stdout).expect("json");
    assert!(
        v1["alerts"]
            .as_array()
            .expect("alerts")
            .iter()
            .all(|a| a["rule_id"] != "sustained-cpu"),
        "run 1 should be pending only"
    );
    assert!(state_path.exists());
    let st_mode = fs::metadata(&state_path)
        .expect("meta")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(st_mode, 0o600);
    assert!(list_json_files(&alert_dir).is_empty());

    // 3. Sleep > 1s and run scheduled run #2 -> sustained rule fires and publishes 1 private transition file!
    std::thread::sleep(Duration::from_millis(1_150));
    let run2 = run_with_env(
        bin,
        &[
            "sysinfo",
            &rules_arg,
            "--state-file",
            state_str,
            "--alert-dir",
            alert_dir_str,
            "--json",
        ],
        Some(&home),
        None,
        None,
    );
    assert_eq!(run2.status.code(), Some(2));
    let v2: Value = serde_json::from_slice(&run2.stdout).expect("json");
    assert_eq!(v2["health"], "degraded");
    let alert_entry = v2["alerts"]
        .as_array()
        .expect("alerts")
        .iter()
        .find(|a| a["rule_id"] == "sustained-cpu")
        .expect("sustained-cpu must fire on run 2");
    assert_eq!(alert_entry["state"], "firing");
    let event_id = alert_entry["id"].as_str().expect("event id").to_string();

    let dir_mode = fs::metadata(&alert_dir)
        .expect("dir meta")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(dir_mode, 0o700);
    let published_files = list_json_files(&alert_dir);
    assert_eq!(published_files.len(), 1);
    let alert_file = &published_files[0];
    assert_eq!(
        alert_file.file_name().and_then(|n| n.to_str()),
        Some(format!("{event_id}.json").as_str())
    );
    let file_mode = fs::metadata(alert_file)
        .expect("file meta")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(file_mode, 0o600);

    let alert_bytes = fs::read(alert_file).expect("read alert file");
    let alert_json: Value = serde_json::from_slice(&alert_bytes).expect("valid alert json");
    assert_eq!(alert_json["schema"], "glassbox.sysinfo/v1");
    assert_eq!(alert_json["kind"], "alert");
    assert_eq!(alert_json["alerts"][0]["id"], event_id);

    // State checkpoint should have acknowledged & cleared pending_deliveries.
    let st_json: Value =
        serde_json::from_slice(&fs::read(&state_path).expect("read state")).expect("state json");
    assert_eq!(st_json["schema_version"], 1);
    assert!(
        st_json["pending_deliveries"]
            .as_array()
            .expect("pending")
            .is_empty()
    );

    // 4. Run #3 while still firing -> stays active (exit 2), NO duplicate alert file written!
    let run3 = run_with_env(
        bin,
        &[
            "sysinfo",
            &rules_arg,
            "--state-file",
            state_str,
            "--alert-dir",
            alert_dir_str,
            "--json",
        ],
        Some(&home),
        None,
        None,
    );
    assert_eq!(run3.status.code(), Some(2));
    assert_eq!(list_json_files(&alert_dir).len(), 1);

    // 5. Simulate interrupted crash AFTER alert-dir publish BEFORE state ack:
    // re-inject the exact pending delivery into `--state-file` and re-run -> byte-identical replay succeeds & clears pending!
    let mut injected_state: Value =
        serde_json::from_slice(&fs::read(&state_path).expect("read state")).expect("json");
    let at_str = alert_json["alerts"][0]["at"]
        .as_str()
        .expect("at")
        .to_string();
    let fired_ms = injected_state["entries"][0]["firing_since_unix_ms"]
        .as_u64()
        .expect("firing_since_unix_ms");
    let pending_entry = serde_json::json!({
        "event_id": event_id,
        "transition": {
            "id": event_id,
            "rule_id": "sustained-cpu",
            "name": "Sustained CPU threads",
            "fleet": "local",
            "host": "local",
            "address": "hw:local:L1:cpu:local:agg:meta",
            "state": "firing",
            "at": at_str,
            "at_unix_ms": fired_ms,
            "observed": alert_json["alerts"][0]["observed"],
            "threshold": alert_json["alerts"][0]["threshold"],
            "unit": "count",
            "stale": false,
            "suppressed_by_cooldown": false
        },
        "attempts": 0
    });
    injected_state["pending_deliveries"] = serde_json::json!([pending_entry.clone()]);
    fs::write(
        &state_path,
        serde_json::to_vec(&injected_state).expect("encode injected"),
    )
    .expect("write injected");
    fs::set_permissions(&state_path, fs::Permissions::from_mode(0o600)).expect("chmod 0600");

    let replay_ok = run_with_env(
        bin,
        &[
            "sysinfo",
            &rules_arg,
            "--state-file",
            state_str,
            "--alert-dir",
            alert_dir_str,
            "--json",
        ],
        Some(&home),
        None,
        None,
    );
    assert_eq!(
        replay_ok.status.code(),
        Some(2),
        "byte-identical replay must succeed; stdout: {}",
        String::from_utf8_lossy(&replay_ok.stdout)
    );
    assert_eq!(
        fs::read(alert_file).expect("read after replay"),
        alert_bytes
    );
    let post_replay_state: Value =
        serde_json::from_slice(&fs::read(&state_path).expect("read state")).expect("json");
    assert!(
        post_replay_state["pending_deliveries"]
            .as_array()
            .expect("pending")
            .is_empty(),
        "idempotent replay must acknowledge and clear pending delivery"
    );

    // 6. Collision safety: tamper existing alert file with different bytes while pending delivery is replayed
    // -> must fail safely with exit 1 (`publication_failed`) and preserve conflicting bytes untouched!
    let conflicting_bytes = b"{\"schema\":\"glassbox.sysinfo/v1\",\"tampered\":true}\n";
    fs::write(alert_file, conflicting_bytes).expect("write conflicting");
    fs::set_permissions(alert_file, fs::Permissions::from_mode(0o600)).expect("chmod 0600");
    injected_state["pending_deliveries"] = serde_json::json!([pending_entry]);
    fs::write(
        &state_path,
        serde_json::to_vec(&injected_state).expect("encode"),
    )
    .expect("write");
    fs::set_permissions(&state_path, fs::Permissions::from_mode(0o600)).expect("chmod 0600");

    let collision = run_with_env(
        bin,
        &[
            "sysinfo",
            &rules_arg,
            "--state-file",
            state_str,
            "--alert-dir",
            alert_dir_str,
            "--json",
        ],
        Some(&home),
        None,
        None,
    );
    assert_json_error(&collision, 1, "publication_failed");
    assert_eq!(
        fs::read(alert_file).expect("read conflicting"),
        conflicting_bytes,
        "conflicting alert file must NEVER be overwritten"
    );

    // 7. Lock contention: hold exclusive sibling lock and confirm CLI fails fast with exit 1 (`state_conflict`).
    let lock_path = sandbox.path().join(".checkpoint.state.json.lock");
    let lock_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .expect("open sibling lock");
    fs::set_permissions(&lock_path, fs::Permissions::from_mode(0o600)).expect("chmod lock");
    assert_eq!(
        unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
        0
    );
    let contended = run_with_env(
        bin,
        &["sysinfo", "--state-file", state_str, "--json"],
        Some(&home),
        None,
        None,
    );
    assert_json_error(&contended, 1, "state_conflict");
    drop(lock_file);

    // 8. Corrupt state file fails with exit 1 (`invalid_config`) WITHOUT replacing corrupt bytes!
    let corrupt_bytes = b"{CORRUPT_STATE_DO_NOT_REPLACE";
    fs::write(&state_path, corrupt_bytes).expect("write corrupt");
    fs::set_permissions(&state_path, fs::Permissions::from_mode(0o600)).expect("chmod 0600");
    let corrupt_out = run_with_env(
        bin,
        &["sysinfo", "--state-file", state_str, "--json"],
        Some(&home),
        None,
        None,
    );
    assert_json_error(&corrupt_out, 1, "invalid_config");
    assert_eq!(
        fs::read(&state_path).expect("read corrupt"),
        corrupt_bytes,
        "corrupt state file must remain untouched"
    );
}

/// Verifies `SI-V-09`: `--watch` maintains monotonic rule continuity in memory (zero disk state),
/// promotes a sustained rule from pending to firing without exiting on degradation, and publishes
/// exactly one transition file to `--alert-dir`.
#[cfg(unix)]
#[test]
fn si_v09_watch_sustained_continuity_and_alert_dir_without_state_file() {
    let sandbox = SandboxDir::new("watch-rules");
    let home = sandbox.path().join("home");
    let bin = env!("CARGO_BIN_EXE_glassbox");

    let rules_file = sandbox.write_private(
        "watch_sustained.json",
        sustained_cpu_rule_json("watch-cpu-sustained", "300ms").as_bytes(),
    );
    let rules_arg = format!("--rules={}", rules_file.display());
    let alert_dir = sandbox.path().join("watch_alerts");
    let alert_dir_str = alert_dir.to_str().expect("utf8");

    let child = Command::new(bin)
        .args([
            "sysinfo",
            "--watch",
            "--format",
            "jsonl",
            "--interval",
            "150ms",
            "--select",
            "hw:local:L1:host:local:agg:meta",
            &rules_arg,
            "--alert-dir",
            alert_dir_str,
        ])
        .env("HOME", &home)
        .env_remove("XDG_CONFIG_HOME")
        .env_remove("GLASSBOX_CONFIG_DIR")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn watch");

    // Wait up to 4 seconds until the sustained alert file appears in `--alert-dir`, then wait one more tick.
    let deadline = Instant::now() + Duration::from_secs(4);
    while Instant::now() < deadline && list_json_files(&alert_dir).is_empty() {
        std::thread::sleep(Duration::from_millis(50));
    }
    std::thread::sleep(Duration::from_millis(250));

    // Cleanly cancel watch via SIGINT.
    unsafe {
        libc::kill(child.id() as libc::pid_t, libc::SIGINT);
    }
    let output = child.wait_with_output().expect("wait watch");
    assert_eq!(
        output.status.code(),
        Some(2),
        "watch last completed round was degraded (exit 2); stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8(output.stdout).expect("utf8");
    let frames: Vec<Value> = stdout
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid jsonl frame"))
        .collect();
    assert!(
        frames.len() >= 3,
        "expected >= 3 watch frames, got {}",
        frames.len()
    );
    // First frame must be pending (rule has not fired yet).
    assert!(
        frames[0]["alerts"]
            .as_array()
            .expect("alerts")
            .iter()
            .all(|a| a["rule_id"] != "watch-cpu-sustained"),
        "first watch tick must remain pending"
    );
    // Final frame must have the firing alert and degraded health.
    let last = frames.last().expect("last frame");
    assert_eq!(last["health"], "degraded");
    assert!(
        last["alerts"]
            .as_array()
            .expect("alerts")
            .iter()
            .any(|a| a["rule_id"] == "watch-cpu-sustained" && a["state"] == "firing")
    );
    // Exactly one transition file published (no duplicate firing files on subsequent ticks).
    assert_eq!(list_json_files(&alert_dir).len(), 1);
}
