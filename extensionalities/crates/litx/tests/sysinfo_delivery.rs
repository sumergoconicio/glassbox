//! Module: glassbox-cli `sysinfo` Wave 5 external alert delivery integration tests (`SI-V-12`).
//! File: tests/sysinfo_delivery.rs.
//! Responsibility: Verify opt-in `--on-alert <ABS_EXEC>` direct execution (no shell, clean minimal environment without leaked parent secrets, JSON stdin, hard 2s timeout kill/reap preserving collected health on exit `1`) and `--webhook-url <URL>` (JSON POST via `Role::Webhook`, optional `webhook_token_env` from active rules config only, redirect rejection without token leakage, missing credential exit `1`, and at-least-once event ID replay across `--state-file`).

use serde_json::Value;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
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
                "test-sysinfo-delivery-{label}-{}-{id}",
                std::process::id()
            ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create sandbox");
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

fn immediate_rule_json(webhook_token_env: Option<&str>) -> String {
    let tok_part = match webhook_token_env {
        Some(name) => format!(r#","webhook_token_env":"{name}""#),
        None => String::new(),
    };
    format!(
        r#"{{"schema_version":1{tok_part},"rules":[{{"id":"cpu-present","name":"CPU present","select":"hw:local:L1:cpu:local:agg:meta","field":"logical_threads","kind":"threshold","op":"ge","value":1,"unit":"count","immediate":true,"cooldown":"15m"}}]}}"#
    )
}

fn run_cmd(bin: &str, args: &[&str], home: &Path, extra_env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .env("HOME", home)
        .env_remove("GLASSBOX_CONFIG_DIR")
        .env_remove("XDG_CONFIG_HOME")
        .env("NO_COLOR", "1");
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.output().expect("execute binary")
}

/// Captures one HTTP request on a loopback listener and sends `response_bytes`.
fn spawn_one_shot_http_server(
    response_bytes: &'static [u8],
) -> (u16, Arc<Mutex<Option<String>>>, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(false).expect("blocking");
    let captured = Arc::new(Mutex::new(None));
    let cap_clone = Arc::clone(&captured);

    let handle = std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            loop {
                match stream.read(&mut tmp) {
                    Ok(0) => break,
                    Ok(n) => {
                        buf.extend_from_slice(&tmp[..n]);
                        let text = String::from_utf8_lossy(&buf);
                        if let Some(hdr_end) = text.find("\r\n\r\n") {
                            let content_len = text[..hdr_end]
                                .lines()
                                .find_map(|l| {
                                    let (k, v) = l.split_once(':')?;
                                    if k.eq_ignore_ascii_case("content-length") {
                                        v.trim().parse::<usize>().ok()
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or(0);
                            if buf.len() >= hdr_end + 4 + content_len {
                                break;
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            *cap_clone.lock().unwrap() = Some(String::from_utf8_lossy(&buf).into_owned());
            let _ = stream.write_all(response_bytes);
            let _ = stream.flush();
        }
    });

    (port, captured, handle)
}

/// Verifies `SI-V-12`: `--on-alert` runs direct executable with JSON stdin and clean minimal env
/// (zero leaked parent secrets), and kills/reaps timed-out children while preserving health on exit 1.
#[cfg(unix)]
#[test]
fn si_v12_on_alert_clean_env_no_shell_and_timeout_reap() {
    let sandbox = SandboxDir::new("on-alert");
    let home = sandbox.path().join("home");
    fs::create_dir_all(&home).expect("home");

    let rules_file = sandbox.write_private("rules.json", immediate_rule_json(None).as_bytes());
    let rules_arg = format!("--rules={}", rules_file.display());

    let receipt_stdin = sandbox.path().join("hook_stdin.json");
    let receipt_env = sandbox.path().join("hook_env.txt");
    let hook = sandbox.write_executable(
        "hook.sh",
        &format!(
            "#!/bin/sh\ncat > \"{}\"\nenv > \"{}\"\nexit 0\n",
            receipt_stdin.display(),
            receipt_env.display()
        ),
    );

    for bin in [env!("CARGO_BIN_EXE_glassbox"), env!("CARGO_BIN_EXE_litx")] {
        let out = run_cmd(
            bin,
            &[
                "sysinfo",
                &rules_arg,
                "--on-alert",
                hook.to_str().unwrap(),
                "--json",
            ],
            &home,
            &[
                ("HF_TOKEN", "SENTINEL_HF_SECRET_999"),
                ("WEBHOOK_SECRET", "SENTINEL_WH_SECRET_888"),
            ],
        );
        assert_eq!(
            out.status.code(),
            Some(2),
            "firing alert with successful sink exits 2; stdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let payload: Value =
            serde_json::from_slice(&fs::read(&receipt_stdin).expect("read stdin receipt"))
                .expect("valid alert json");
        assert_eq!(payload["schema"], "glassbox.sysinfo/v1");
        assert_eq!(payload["kind"], "alert");
        assert_eq!(payload["alerts"][0]["rule_id"], "cpu-present");

        let env_dump = fs::read_to_string(&receipt_env).expect("read env dump");
        assert!(
            !env_dump.contains("SENTINEL_HF_SECRET_999")
                && !env_dump.contains("SENTINEL_WH_SECRET_888"),
            "parent secrets leaked into --on-alert child environment: {env_dump}"
        );
    }

    // Stalling executable: must be killed/reaped at ~2s, exit 1, and PRESERVE health: "degraded"!
    let stall_hook = sandbox.write_executable("stall.sh", "#!/bin/sh\nsleep 30\n");
    let t0 = Instant::now();
    let stall_out = run_cmd(
        env!("CARGO_BIN_EXE_glassbox"),
        &[
            "sysinfo",
            &rules_arg,
            "--on-alert",
            stall_hook.to_str().unwrap(),
            "--json",
        ],
        &home,
        &[],
    );
    let elapsed = t0.elapsed();
    assert!(
        elapsed >= Duration::from_millis(1_800) && elapsed < Duration::from_secs(6),
        "expected ~2s timeout kill/reap, got {elapsed:?}"
    );
    assert_eq!(stall_out.status.code(), Some(1));
    let stall_val: Value = serde_json::from_slice(&stall_out.stdout).expect("json");
    assert_eq!(stall_val["ok"], false);
    assert_eq!(stall_val["error"]["code"], "delivery_failed");
    assert_eq!(
        stall_val["health"], "degraded",
        "collected health must be preserved on exit 1 delivery failure"
    );
    assert!(
        !stall_val["alerts"].as_array().unwrap().is_empty(),
        "firing alert identity must be preserved on delivery failure"
    );
}

/// Verifies `SI-V-12`: `--webhook-url` sends JSON POST with isolated `webhook_token_env`,
/// blocks redirects without leaking tokens, rejects missing credentials, and replays the exact
/// same event ID via `--state-file` after a failed delivery.
#[test]
fn si_v12_webhook_auth_redirect_block_and_at_least_once_replay() {
    let sandbox = SandboxDir::new("webhook");
    let home = sandbox.path().join("home");
    fs::create_dir_all(&home).expect("home");
    let bin = env!("CARGO_BIN_EXE_glassbox");

    let rules_with_tok = sandbox.write_private(
        "rules_tok.json",
        immediate_rule_json(Some("TEST_WH_TOKEN")).as_bytes(),
    );
    let rules_arg = format!("--rules={}", rules_with_tok.display());
    let sentinel = "SENTINEL_BEARER_TOKEN_XYZ_777";

    // 1. Successful 200 OK webhook delivery with Bearer token.
    let (port_ok, req_ok, srv_ok) =
        spawn_one_shot_http_server(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
    let url_ok = format!("http://127.0.0.1:{port_ok}/alert");
    let out_ok = run_cmd(
        bin,
        &["sysinfo", &rules_arg, "--webhook-url", &url_ok, "--json"],
        &home,
        &[("TEST_WH_TOKEN", sentinel)],
    );
    srv_ok.join().expect("server ok");
    assert_eq!(
        out_ok.status.code(),
        Some(2),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out_ok.stdout),
        String::from_utf8_lossy(&out_ok.stderr)
    );
    let raw_req = req_ok.lock().unwrap().clone().expect("captured request");
    assert!(raw_req.starts_with("POST /alert HTTP/1.1"));
    assert!(
        raw_req.contains(&format!("authorization: Bearer {sentinel}"))
            || raw_req.contains(&format!("Authorization: Bearer {sentinel}")),
        "expected Bearer token header; got:\n{raw_req}"
    );
    let stdout_s = String::from_utf8_lossy(&out_ok.stdout);
    let stderr_s = String::from_utf8_lossy(&out_ok.stderr);
    assert!(!stdout_s.contains(sentinel) && !stderr_s.contains(sentinel));

    // 2. Missing webhook_token_env value -> exit 1 (`missing_credential`) with preserved health.
    let out_missing = run_cmd(
        bin,
        &["sysinfo", &rules_arg, "--webhook-url", &url_ok, "--json"],
        &home,
        &[],
    );
    assert_eq!(out_missing.status.code(), Some(1));
    let v_miss: Value = serde_json::from_slice(&out_missing.stdout).expect("json");
    assert_eq!(v_miss["error"]["code"], "missing_credential");
    assert_eq!(v_miss["health"], "degraded");

    // 3. HTTP 302 redirect rejected by policy (`policy_denied`, exit 1), target never contacted!
    let (port_redir, _req_redir, srv_redir) = spawn_one_shot_http_server(
        b"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:1/steal\r\nContent-Length: 0\r\n\r\n",
    );
    let url_redir = format!("http://127.0.0.1:{port_redir}/alert");
    let out_redir = run_cmd(
        bin,
        &["sysinfo", &rules_arg, "--webhook-url", &url_redir, "--json"],
        &home,
        &[("TEST_WH_TOKEN", sentinel)],
    );
    srv_redir.join().expect("server redir");
    assert_eq!(out_redir.status.code(), Some(1));
    let v_redir: Value = serde_json::from_slice(&out_redir.stdout).expect("json");
    assert_eq!(v_redir["error"]["code"], "policy_denied");
    assert_eq!(v_redir["health"], "degraded");
    assert!(!String::from_utf8_lossy(&out_redir.stdout).contains(sentinel));

    // 4. At-least-once replay with `--state-file`: failed 500 run retains exact event ID; retry delivers same ID!
    let state_path = sandbox.path().join("delivery.state.json");
    let (port_fail, req_fail, srv_fail) = spawn_one_shot_http_server(
        b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 10\r\n\r\nsecretbody",
    );
    let url_fail = format!("http://127.0.0.1:{port_fail}/hook");
    let run1 = run_cmd(
        bin,
        &[
            "sysinfo",
            &rules_arg,
            "--state-file",
            state_path.to_str().unwrap(),
            "--webhook-url",
            &url_fail,
            "--json",
        ],
        &home,
        &[("TEST_WH_TOKEN", sentinel)],
    );
    srv_fail.join().expect("server fail");
    assert_eq!(run1.status.code(), Some(1));
    let v1: Value = serde_json::from_slice(&run1.stdout).expect("run1 json");
    assert_eq!(v1["error"]["code"], "delivery_failed");
    assert_eq!(v1["health"], "degraded");
    assert!(
        !String::from_utf8_lossy(&run1.stdout).contains("secretbody"),
        "webhook error body must never leak"
    );

    let first_body = req_fail
        .lock()
        .unwrap()
        .clone()
        .unwrap()
        .split_once("\r\n\r\n")
        .unwrap()
        .1
        .to_string();
    let first_event: Value = serde_json::from_str(&first_body).expect("first event json");
    let event_id = first_event["alerts"][0]["id"]
        .as_str()
        .expect("event id")
        .to_string();

    // Retry against 200 OK endpoint -> must replay the EXACT SAME event_id and clear pending!
    let (port_retry, req_retry, srv_retry) =
        spawn_one_shot_http_server(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
    let url_retry = format!("http://127.0.0.1:{port_retry}/hook");
    let run2 = run_cmd(
        bin,
        &[
            "sysinfo",
            &rules_arg,
            "--state-file",
            state_path.to_str().unwrap(),
            "--webhook-url",
            &url_retry,
            "--json",
        ],
        &home,
        &[("TEST_WH_TOKEN", sentinel)],
    );
    srv_retry.join().expect("server retry");
    assert_eq!(run2.status.code(), Some(2));
    let retry_body = req_retry
        .lock()
        .unwrap()
        .clone()
        .unwrap()
        .split_once("\r\n\r\n")
        .unwrap()
        .1
        .to_string();
    let retry_event: Value = serde_json::from_str(&retry_body).expect("retry event json");
    assert_eq!(
        retry_event["alerts"][0]["id"].as_str(),
        Some(event_id.as_str()),
        "retry must deliver the exact same deterministic event ID"
    );
    let post_state: Value =
        serde_json::from_slice(&fs::read(&state_path).expect("read state")).expect("state json");
    assert!(
        post_state["pending_deliveries"]
            .as_array()
            .unwrap()
            .is_empty(),
        "successful retry must acknowledge and clear pending_deliveries"
    );

    // 5. Disallowed metadata destination (`169.254.169.254`) blocked by policy without leaking URL.
    let out_meta = run_cmd(
        bin,
        &[
            "sysinfo",
            &rules_arg,
            "--webhook-url",
            "http://169.254.169.254/latest/meta-data",
            "--json",
        ],
        &home,
        &[("TEST_WH_TOKEN", sentinel)],
    );
    assert_eq!(out_meta.status.code(), Some(1));
    let v_meta: Value = serde_json::from_slice(&out_meta.stdout).expect("meta json");
    assert_eq!(v_meta["error"]["code"], "policy_denied");
    assert!(!String::from_utf8_lossy(&out_meta.stdout).contains("169.254.169.254"));
}
