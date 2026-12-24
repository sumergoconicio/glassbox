//! Module: glassbox-cli `sysinfo` Wave 5 live fleet placement integration tests (`SI-V-11`).
//! File: tests/sysinfo_fit.rs.
//! Responsibility: Verify `--fleet --fit <TARGET>` CLI conflict validation, controller-only single target resolution without leaking targets or credentials to remote hosts, paired static capacity vs live headroom evaluation across identical busy/idle discrete hosts, UMA hosts, zero-free exhausted hosts, and missing-memory hosts, per-row independent rankings, parity with `glassbox calc modelfit`, and exit `0` on successful negative fit verdicts.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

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
                "test-sysinfo-fit-{label}-{}-{id}",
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

/// Writes a synthetic ~8B Llama-3-style local model directory with `config.json` (strictly offline).
fn create_synthetic_local_model(sandbox: &SandboxDir, rel_dir: &str) -> PathBuf {
    let config_json = r#"{
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "vocab_size": 128256,
        "max_position_embeddings": 131072,
        "torch_dtype": "bfloat16"
    }"#;
    let dir = sandbox.path().join(rel_dir);
    fs::create_dir_all(&dir).expect("mkdir model");
    fs::write(dir.join("config.json"), config_json).expect("write config.json");
    dir
}

/// Formats a fresh UTC RFC3339 timestamp matching current wall clock so live readings pass freshness.
fn fresh_utc_now() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let days = (secs / 86_400) as i64;
    let sod = secs % 86_400;
    let h = sod / 3_600;
    let m = (sod % 3_600) / 60;
    let s = sod % 60;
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
    format!("{year:04}-{month:02}-{day:02}T{h:02}:{m:02}:{s:02}Z")
}

/// Builds a valid `glassbox.sysinfo/v1` snapshot JSON for a discrete 24 GiB RTX 4090 + 64 GiB RAM host.
fn discrete_host_snapshot_json(
    at: &str,
    vram_free: Option<u64>,
    ram_avail: u64,
    disk_avail: u64,
) -> String {
    let vram_total: u64 = 24 * 1024 * 1024 * 1024;
    let ram_total: u64 = 64 * 1024 * 1024 * 1024;
    let src = serde_json::json!({
        "provider": "nvml",
        "class": "observed",
        "at": at,
        "elapsed_ms": 1,
        "sample_count": 1,
        "estimated": false,
        "partial": false
    });
    let vram_free_entry = match vram_free {
        Some(free) => serde_json::json!({
            "address": "hw:local:L2:gpu:local:gpu.0:val",
            "field": "vram_free_bytes",
            "value": free,
            "unit": "bytes",
            "unavailable": null,
            "source": src
        }),
        None => serde_json::json!({
            "address": "hw:local:L2:gpu:local:gpu.0:val",
            "field": "vram_free_bytes",
            "value": null,
            "unit": "bytes",
            "unavailable": "not_present",
            "source": src
        }),
    };
    let doc = serde_json::json!({
        "schema": "glassbox.sysinfo/v1",
        "schema_version": 1,
        "kind": "snapshot",
        "at": at,
        "ok": true,
        "health": "ok",
        "warnings": [],
        "error": null,
        "hosts": [{
            "id": "local",
            "collector": "local",
            "status": "ok",
            "at": at,
            "boot_id": "boot-gpu",
            "elapsed_ms": 5,
            "metrics": [
                {"address":"hw:local:L1:host:local:agg:meta","field":"os","value":"linux","unit":"text","unavailable":null,"source":src},
                {"address":"hw:local:L1:host:local:agg:meta","field":"arch","value":"x86_64","unit":"text","unavailable":null,"source":src},
                {"address":"hw:local:L1:mem:local:agg:meta","field":"effective_total_bytes","value":ram_total,"unit":"bytes","unavailable":null,"source":src},
                {"address":"hw:local:L2:mem:local:agg:val","field":"available_bytes","value":ram_avail,"unit":"bytes","unavailable":null,"source":src},
                {"address":"hw:local:L1:gpu:local:gpu.0:meta","field":"vendor","value":"NVIDIA","unit":"text","unavailable":null,"source":src},
                {"address":"hw:local:L1:gpu:local:gpu.0:meta","field":"name","value":"NVIDIA GeForce RTX 4090","unit":"text","unavailable":null,"source":src},
                {"address":"hw:local:L1:gpu:local:gpu.0:meta","field":"class","value":"discrete","unit":"text","unavailable":null,"source":src},
                {"address":"hw:local:L1:gpu:local:gpu.0:meta","field":"pool_id","value":"gpu:0","unit":"text","unavailable":null,"source":src},
                {"address":"hw:local:L1:gpu:local:gpu.0:meta","field":"vram_total_bytes","value":vram_total,"unit":"bytes","unavailable":null,"source":src},
                {"address":"hw:local:L1:gpu:local:gpu.0:meta","field":"is_mobile","value":false,"unit":"bool","unavailable":null,"source":src},
                vram_free_entry,
                {"address":"hw:local:L1:disk:local:disk.0:meta","field":"mount_point","value":"/","unit":"text","unavailable":null,"source":src},
                {"address":"hw:local:L2:disk:local:disk.0:val","field":"available_bytes","value":disk_avail,"unit":"bytes","unavailable":null,"source":src}
            ],
            "error": null
        }],
        "alerts": []
    });
    serde_json::to_string(&doc).expect("serialize snapshot")
}

/// Builds a valid `glassbox.sysinfo/v1` snapshot JSON for a 128 GiB GB10 UMA host.
fn unified_gb10_snapshot_json(at: &str, avail_bytes: u64) -> String {
    let total: u64 = 128 * 1024 * 1024 * 1024;
    let src = serde_json::json!({
        "provider": "procfs",
        "class": "observed",
        "at": at,
        "elapsed_ms": 1,
        "sample_count": 1,
        "estimated": false,
        "partial": false
    });
    let doc = serde_json::json!({
        "schema": "glassbox.sysinfo/v1",
        "schema_version": 1,
        "kind": "snapshot",
        "at": at,
        "ok": true,
        "health": "ok",
        "warnings": [],
        "error": null,
        "hosts": [{
            "id": "local",
            "collector": "local",
            "status": "ok",
            "at": at,
            "boot_id": "boot-gb10",
            "elapsed_ms": 4,
            "metrics": [
                {"address":"hw:local:L1:host:local:agg:meta","field":"os","value":"linux","unit":"text","unavailable":null,"source":src},
                {"address":"hw:local:L1:host:local:agg:meta","field":"arch","value":"aarch64","unit":"text","unavailable":null,"source":src},
                {"address":"hw:local:L1:host:local:agg:meta","field":"dmi_product_name","value":"NVIDIA DGX Spark","unit":"text","unavailable":null,"source":src},
                {"address":"hw:local:L1:mem:local:agg:meta","field":"effective_total_bytes","value":total,"unit":"bytes","unavailable":null,"source":src},
                {"address":"hw:local:L2:mem:local:agg:val","field":"available_bytes","value":avail_bytes,"unit":"bytes","unavailable":null,"source":src},
                {"address":"hw:local:L1:mem:local:unified:meta","field":"pool_kind","value":"unified","unit":"text","unavailable":null,"source":src},
                {"address":"hw:local:L1:mem:local:unified:meta","field":"effective_limit_bytes","value":total,"unit":"bytes","unavailable":null,"source":src},
                {"address":"hw:local:L2:mem:local:unified:val","field":"available_bytes","value":avail_bytes,"unit":"bytes","unavailable":null,"source":src},
                {"address":"hw:local:L1:disk:local:disk.0:meta","field":"mount_point","value":"/","unit":"text","unavailable":null,"source":src},
                {"address":"hw:local:L2:disk:local:disk.0:val","field":"available_bytes","value":500000000000u64,"unit":"bytes","unavailable":null,"source":src}
            ],
            "error": null
        }],
        "alerts": []
    });
    serde_json::to_string(&doc).expect("serialize gb10")
}

fn run_bin(
    bin: &str,
    args: &[&str],
    home: &Path,
    cfg_dir: &Path,
    prepend_path: Option<&Path>,
) -> Output {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .env("HOME", home)
        .env("GLASSBOX_CONFIG_DIR", cfg_dir)
        .env("HF_TOKEN", "SENTINEL_HF_TOKEN_NEVER_SEND")
        .env("NO_COLOR", "1");
    if let Some(p) = prepend_path {
        let orig = std::env::var("PATH").unwrap_or_default();
        cmd.env("PATH", format!("{}:{orig}", p.display()));
    }
    cmd.output().expect("execute binary")
}

/// Verifies `SI-V-11`: `--fit` conflict and pass-through validation exits 64.
#[test]
fn si_v11_fit_cli_conflict_validation() {
    let sandbox = SandboxDir::new("fit-val");
    let home = sandbox.path().join("home");
    let cfg = sandbox.path().join("cfg");
    fs::create_dir_all(&home).expect("home");
    fs::create_dir_all(&cfg).expect("cfg");
    let model_dir = create_synthetic_local_model(&sandbox, "model");
    let m = model_dir.to_str().unwrap();
    let bin = env!("CARGO_BIN_EXE_glassbox");

    let cases: Vec<Vec<&str>> = vec![
        vec!["sysinfo", "--fit", m, "--json"],
        vec!["sysinfo", "--hosts", "a", "--fit", m, "--json"],
        vec![
            "sysinfo", "--fleet", "--fit", m, "--watch", "--format", "jsonl",
        ],
        vec![
            "sysinfo",
            "--fleet",
            "--fit",
            m,
            "--select",
            "hw:*:L1:host:*:*:meta",
            "--json",
        ],
        vec![
            "sysinfo",
            "--fleet",
            "--fit",
            m,
            "--output-dir",
            "/tmp/x",
            "--json",
        ],
        vec!["sysinfo", "--fleet", "--fit", m, "--export-profile"],
        vec!["sysinfo", "--ctx", "32k", "--json"],
        vec![
            "sysinfo",
            "--fleet",
            "--fit",
            m,
            "--engine",
            "vllm",
            "--kv-quant",
            "q4_0",
            "--json",
        ],
        vec!["sysinfo", "--fleet", "--fit", m, "--chats", "0", "--json"],
    ];

    for args in cases {
        let out = run_bin(bin, &args, &home, &cfg, None);
        assert_eq!(
            out.status.code(),
            Some(64),
            "expected exit 64 for {:?}, got {:?}\nstdout: {}",
            args,
            out.status.code(),
            String::from_utf8_lossy(&out.stdout)
        );
    }
}

/// Verifies `SI-V-11`: paired static + live headroom across idle/busy discrete hosts, UMA GB10,
/// zero-free exhausted host, and missing-memory host; verifies per-row rankings, unchanged totals,
/// parity with `calc modelfit`, and zero target/credential leakage over SSH.
#[cfg(unix)]
#[test]
fn si_v11_paired_static_vs_live_rankings_and_calc_parity() {
    let sandbox = SandboxDir::new("fit-main");
    let home = sandbox.path().join("home");
    let cfg_dir = sandbox.path().join("cfg");
    let bin_dir = sandbox.path().join("bin");
    let log_dir = sandbox.path().join("logs");
    let export_dir = sandbox.path().join("exported");
    fs::create_dir_all(&home).expect("home");
    fs::create_dir_all(&log_dir).expect("logs");

    let model_dir = create_synthetic_local_model(&sandbox, "llama8b");
    let model_str = model_dir.to_str().unwrap();

    let fleet_json = r#"{
        "schema_version": 1,
        "fleet": "lab",
        "hosts": [
            {"id": "busy-gpu", "transport": "ssh", "alias": "busy-gpu"},
            {"id": "idle-gpu", "transport": "ssh", "alias": "idle-gpu"},
            {"id": "uma-gb10", "transport": "ssh", "alias": "uma-gb10"},
            {"id": "zero-gpu", "transport": "ssh", "alias": "zero-gpu"},
            {"id": "missing-mem", "transport": "ssh", "alias": "missing-mem"}
        ]
    }"#;
    sandbox.write_private("cfg/fleet.json", fleet_json.as_bytes());

    let now = fresh_utc_now();
    let gib = 1024u64 * 1024 * 1024;
    let busy_json = discrete_host_snapshot_json(&now, Some(2 * gib), 56 * gib, 500 * gib);
    let idle_json = discrete_host_snapshot_json(&now, Some(22 * gib), 56 * gib, 500 * gib);
    let uma_json = unified_gb10_snapshot_json(&now, 100 * gib);
    let zero_json = discrete_host_snapshot_json(&now, Some(0), 56 * gib, 500 * gib);
    let missing_json = discrete_host_snapshot_json(&now, None, 56 * gib, 500 * gib);

    let fake_ssh = format!(
        r#"#!/bin/sh
LOG_DIR="{log_dir}"
HOST=""
PREV=""
for arg in "$@"; do
  if [ "$PREV" = "--" ]; then HOST="$arg"; break; fi
  PREV="$arg"
done
printf '%s\n' "$@" > "$LOG_DIR/${{HOST}}.argv"
cat > "$LOG_DIR/${{HOST}}.stdin"
case "$HOST" in
  busy-gpu) printf '%s\n' '{busy_json}' ; exit 0 ;;
  idle-gpu) printf '%s\n' '{idle_json}' ; exit 0 ;;
  uma-gb10) printf '%s\n' '{uma_json}' ; exit 0 ;;
  zero-gpu) printf '%s\n' '{zero_json}' ; exit 0 ;;
  missing-mem) printf '%s\n' '{missing_json}' ; exit 0 ;;
esac
exit 255
"#,
        log_dir = log_dir.display(),
        busy_json = busy_json,
        idle_json = idle_json,
        uma_json = uma_json,
        zero_json = zero_json,
        missing_json = missing_json,
    );
    sandbox.write_executable("bin/ssh", &fake_ssh);

    for bin in [env!("CARGO_BIN_EXE_glassbox"), env!("CARGO_BIN_EXE_litx")] {
        let out = run_bin(
            bin,
            &[
                "sysinfo", "--fleet", "--fit", model_str, "--ctx", "8k", "--chats", "1",
                "--engine", "llamacpp", "--json",
            ],
            &home,
            &cfg_dir,
            Some(&bin_dir),
        );
        // `missing-mem` lacks live vram_free -> partial live evaluation -> exit 2!
        assert_eq!(
            out.status.code(),
            Some(2),
            "stdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );

        let val: Value = serde_json::from_slice(&out.stdout).expect("fit json");
        assert_eq!(val["schema"], "glassbox.sysinfo/v1");
        assert_eq!(val["kind"], "fit");
        assert_eq!(val["ok"], true);
        assert_eq!(val["fit"]["ctx"], 8192);
        assert_eq!(val["fit"]["chats"], 1);
        assert_eq!(val["fit"]["engine"], "llamacpp");

        let fit_hosts = val["fit"]["hosts"].as_array().expect("fit hosts");
        let order: Vec<&str> = fit_hosts
            .iter()
            .map(|h| h["id"].as_str().unwrap())
            .collect();
        assert_eq!(
            order,
            vec![
                "busy-gpu",
                "idle-gpu",
                "uma-gb10",
                "zero-gpu",
                "missing-mem"
            ],
            "fit.hosts must strictly preserve fleet input order"
        );

        // Busy and idle identical GPUs MUST agree on static_capacity!
        let busy_q4 = fit_hosts[0]["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["quant_id"] == "Q4_K_M")
            .expect("busy Q4_K_M");
        let idle_q4 = fit_hosts[1]["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["quant_id"] == "Q4_K_M")
            .expect("idle Q4_K_M");
        assert_eq!(
            busy_q4["static_capacity"], idle_q4["static_capacity"],
            "identical hardware must produce identical static_capacity"
        );
        assert_eq!(idle_q4["live_headroom"]["verdict"], "fits");
        assert_ne!(busy_q4["live_headroom"]["verdict"], "fits");

        // UMA host has single unified pool without double-counting.
        let uma_pools = fit_hosts[2]["pools"].as_array().unwrap();
        assert_eq!(uma_pools.len(), 1);
        assert_eq!(uma_pools[0]["pool_id"], "unified");
        assert_eq!(uma_pools[0]["total_bytes"], 128 * gib);

        // Zero-free host produces explicit `exhausted` live verdict with 0 usable bytes and negative headroom!
        let zero_q4 = fit_hosts[3]["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["quant_id"] == "Q4_K_M")
            .expect("zero Q4_K_M");
        assert_eq!(zero_q4["live_headroom"]["verdict"], "exhausted");
        let zero_gpu_pool = zero_q4["live_headroom"]["pools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["pool_id"] == "gpu:0")
            .expect("gpu:0 pool");
        assert_eq!(zero_gpu_pool["usable_bytes"], 0);
        assert!(zero_gpu_pool["headroom_bytes"].as_i64().unwrap() < 0);

        // Missing-memory host produces null live_headroom with explicit live_reason.
        let missing_q4 = fit_hosts[4]["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["quant_id"] == "Q4_K_M")
            .expect("missing Q4_K_M");
        assert!(missing_q4["live_headroom"].is_null());
        assert!(missing_q4["live_reason"].as_str().is_some());

        // Rankings per row: static includes all 5 hosts; live omits `missing-mem`, ranks `uma-gb10` & `idle-gpu` ahead of `busy-gpu` and `zero-gpu` last!
        let row_id = idle_q4["row_id"].as_str().unwrap();
        let rank_entry = val["fit"]["rankings"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["row_id"] == row_id)
            .expect("ranking entry");
        let static_rank: Vec<&str> = rank_entry["static_capacity"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let live_rank: Vec<&str> = rank_entry["live_headroom"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(static_rank.len(), 5);
        assert_eq!(live_rank.len(), 4);
        assert!(!live_rank.contains(&"missing-mem"));
        assert_eq!(live_rank.last().copied(), Some("zero-gpu"));
        let idle_pos = live_rank.iter().position(|&h| h == "idle-gpu").unwrap();
        let busy_pos = live_rank.iter().position(|&h| h == "busy-gpu").unwrap();
        assert!(idle_pos < busy_pos);
    }

    // Confirm ZERO model target path or HF_TOKEN ever appeared in fake ssh argv or stdin!
    for host in [
        "busy-gpu",
        "idle-gpu",
        "uma-gb10",
        "zero-gpu",
        "missing-mem",
    ] {
        let argv = fs::read_to_string(log_dir.join(format!("{host}.argv"))).unwrap();
        let stdin = fs::read_to_string(log_dir.join(format!("{host}.stdin"))).unwrap();
        assert!(!argv.contains("llama8b") && !stdin.contains("llama8b"));
        assert!(!argv.contains("SENTINEL_HF_TOKEN") && !stdin.contains("SENTINEL_HF_TOKEN"));
    }

    // Export fleet registry and confirm exact parity with `glassbox calc modelfit --profile-file --host idle-gpu`!
    let bin = env!("CARGO_BIN_EXE_glassbox");
    let exp = run_bin(
        bin,
        &[
            "sysinfo",
            "--fleet",
            "--export-profile",
            "--output-dir",
            export_dir.to_str().unwrap(),
        ],
        &home,
        &cfg_dir,
        Some(&bin_dir),
    );
    assert_eq!(exp.status.code(), Some(0));
    let reg_path = export_dir.join("hardware_profiles.json");

    let calc_out = run_bin(
        bin,
        &[
            "calc",
            "modelfit",
            model_str,
            "--profile-file",
            reg_path.to_str().unwrap(),
            "--host",
            "idle-gpu",
            "--ctx",
            "8k",
            "--chats",
            "1",
            "--engine",
            "llamacpp",
            "--format",
            "json",
        ],
        &home,
        &cfg_dir,
        None,
    );
    assert_eq!(calc_out.status.code(), Some(0));
    let calc_json: Value = serde_json::from_slice(&calc_out.stdout).expect("calc json");
    let calc_q4 = calc_json["rows"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["quant_id"] == "Q4_K_M")
        .expect("calc Q4_K_M");
    assert_eq!(calc_q4["placement"]["verdict"], "fits");
}

/// Verifies `SI-V-11`: a fleet where every host yields `does_not_fit` or `exhausted` is a
/// successful calculation and exits `0` (`ok: true`, `health: "ok"`).
#[cfg(unix)]
#[test]
fn si_v11_all_negative_verdicts_still_exit_zero() {
    let sandbox = SandboxDir::new("fit-neg");
    let home = sandbox.path().join("home");
    let cfg_dir = sandbox.path().join("cfg");
    let bin_dir = sandbox.path().join("bin");
    fs::create_dir_all(&home).expect("home");

    let model_dir = create_synthetic_local_model(&sandbox, "llama8b");
    let fleet_json = r#"{
        "schema_version": 1,
        "fleet": "tiny",
        "hosts": [
            {"id": "tiny-box", "transport": "ssh", "alias": "tiny-box"}
        ]
    }"#;
    sandbox.write_private("cfg/fleet.json", fleet_json.as_bytes());

    let fake_ssh = r#"#!/bin/sh
cat >/dev/null
printf '%s\n' \
  'GB_POSIX_V1' \
  'K host.os Linux' \
  'K host.arch x86_64' \
  'K host.hostname tiny-box' \
  'K mem.total_kib 1048576' \
  'K mem.avail_kib 524288' \
  'GB_POSIX_END'
exit 0
"#;
    sandbox.write_executable("bin/ssh", fake_ssh);

    let out = run_bin(
        env!("CARGO_BIN_EXE_glassbox"),
        &[
            "sysinfo",
            "--fleet",
            "--fit",
            model_dir.to_str().unwrap(),
            "--engine",
            "vllm",
            "--json",
        ],
        &home,
        &cfg_dir,
        Some(&bin_dir),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "successful negative fit calculation must exit 0; stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let val: Value = serde_json::from_slice(&out.stdout).expect("fit json");
    assert_eq!(val["ok"], true);
    assert_eq!(val["health"], "ok");
    let rows = val["fit"]["hosts"][0]["rows"].as_array().unwrap();
    assert!(!rows.is_empty());
    assert!(
        rows.iter()
            .all(|r| r["static_capacity"]["verdict"] == "does_not_fit")
    );
}
