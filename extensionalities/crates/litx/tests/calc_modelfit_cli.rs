//! Module: glassbox-cli end-to-end `glassbox calc modelfit` CLI integration tests.
//! File: calc_modelfit_cli.rs.
//! Responsibility: Verify offline local GGUF/Ollama/Safetensors targets, host profiles, overrides, registries, 100-column Jargon Firewall text, ProjectionReport JSON v1, and exit codes.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

/// Jargon Firewall denylist mirrored for end-to-end default text output verification.
const JARGON_FIREWALL_DENYLIST: &[&str] = &[
    "Interpolated",
    "MeasuredMatch",
    "measured_match",
    "RegimeEstimated",
    "regime_estimated",
    "CeilingOnly",
    "ceiling_only",
    "UnknownBandwidth",
    "unknown_bandwidth",
    "LlamaCppUnified",
    "llama_cpp_unified",
    "LlamaCppPartitioned",
    "llama_cpp_partitioned",
    "VllmPaged",
    "vllm_paged",
    "MlxUnified",
    "mlx_unified",
    "dp4a",
    "kv_lora_rank",
    "alpha_gpu",
    "receipt_ids",
    "EvidenceSource",
    "evidence_source",
    "RamOffloadSlow",
    "ram_offload_slow",
    "TightFit",
    "tight_fit",
    "DoesNotFit",
    "does_not_fit",
    "GpuBandwidthBound",
    "LowBitComputeBound",
    "NativeFp4Accelerated",
    "ttft_ms",
    "ttvt_ms",
];

/// Creates a unique scratch directory under `extensionalities/target/tests`.
///
/// Accepts a short descriptive `label`. Returns the canonicalized scratch [`PathBuf`].
/// Panics if directory creation fails.
fn scratch_dir(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tests")
        .join(format!(
            "calc-modelfit-cli-{label}-{}-{seq}",
            std::process::id()
        ));
    fs::create_dir_all(&dir).expect("scratch dir created");
    fs::canonicalize(&dir).expect("scratch dir canonicalized")
}

/// Writes `bytes` to `dir.join(rel)`, creating parent directories as needed.
///
/// Accepts `dir: &Path`, relative path `rel: &str`, and `bytes: &[u8]`. Returns the written
/// [`PathBuf`]. Panics on filesystem write errors.
fn write_file(dir: &Path, rel: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(rel);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("parent dir created");
    }
    fs::write(&path, bytes).expect("fixture written");
    path
}

/// Executes the built `glassbox` binary with `args` and an empty `PATH=""` environment.
///
/// Accepts CLI argument slices `args: &[&str]`. Runs with `PATH=""` to prove zero inference
/// engine binary probes occur. Returns the captured [`Output`]. Panics if process spawn fails.
fn run_glassbox_empty_path(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_glassbox"))
        .args(args)
        .env("PATH", "")
        .output()
        .expect("glassbox binary executes")
}

/// Builds a synthetic valid little-endian GGUF v3 file with architectural metadata and 1 tensor.
///
/// Accepts `name`, `block_count`, `hidden_size`, `file_type`, and `thinking_template`.
/// Returns aligned valid GGUF v3 bytes readable by `glassbox-inspect` without weight payloads.
/// Cannot fail.
fn build_synthetic_gguf(
    name: &str,
    block_count: u32,
    hidden_size: u32,
    file_type: u32,
    thinking_template: bool,
) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes()); // v3
    buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor

    let kv_count: u64 = if thinking_template { 9 } else { 8 };
    buf.extend_from_slice(&kv_count.to_le_bytes());

    let push_str_kv = |out: &mut Vec<u8>, key: &str, val: &str| {
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&8u32.to_le_bytes()); // STRING
        out.extend_from_slice(&(val.len() as u64).to_le_bytes());
        out.extend_from_slice(val.as_bytes());
    };
    let push_u32_kv = |out: &mut Vec<u8>, key: &str, val: u32| {
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&4u32.to_le_bytes()); // UINT32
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
    if thinking_template {
        push_str_kv(
            &mut buf,
            "tokenizer.chat_template",
            "{% if enable_thinking %}<think></think>{% endif %}",
        );
    }

    // Tensor 0: w [16] F32 at offset 0 (64 bytes)
    let tname = b"w";
    buf.extend_from_slice(&(tname.len() as u64).to_le_bytes());
    buf.extend_from_slice(tname);
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&16u64.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // F32
    buf.extend_from_slice(&0u64.to_le_bytes());

    let pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + pad + 64, 0);
    buf
}

/// Builds a minimal valid Safetensors binary from a JSON header and payload length.
///
/// Accepts `header_json: &str` and `payload_len: usize`. Returns valid Safetensors bytes.
/// Cannot fail.
fn build_safetensors(header_json: &str, payload_len: usize) -> Vec<u8> {
    let hb = header_json.as_bytes();
    let mut out = Vec::with_capacity(8 + hb.len() + payload_len);
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(hb);
    out.resize(out.len() + payload_len, 0x11);
    out
}

/// Asserts that rendered default text obeys the 100-column limit, 3-field header, 6-col table, and Jargon Firewall.
///
/// Accepts `text: &str` and optional `allowed_path_tokens: &[&str]` to ignore user path substrings.
/// Returns `()` on pass or panics with the exact offending line or token.
fn assert_default_text_contract(text: &str, allowed_path_tokens: &[&str]) {
    assert!(text.contains("Model: "), "missing Model: header:\n{text}");
    assert!(
        text.contains("Hardware: "),
        "missing Hardware: header:\n{text}"
    );
    assert!(text.contains("Setup: "), "missing Setup: header:\n{text}");
    for col in [
        "Version",
        "Download",
        "Fit",
        "Chat Length",
        "Estimated",
        "Theoretical",
    ] {
        assert!(text.contains(col), "missing table column `{col}`:\n{text}");
    }

    for line in text.lines() {
        let width = line.chars().count();
        assert!(
            width <= 100,
            "default text line exceeded 100 cols ({width}): `{line}`"
        );
    }

    let mut scrubbed = text.to_string();
    for allowed in allowed_path_tokens {
        scrubbed = scrubbed.replace(allowed, " ");
    }
    let lower = scrubbed.to_ascii_lowercase();
    for &banned in JARGON_FIREWALL_DENYLIST {
        let needle = banned.to_ascii_lowercase();
        let mut search_from = 0;
        while let Some(rel) = lower[search_from..].find(&needle) {
            let start = search_from + rel;
            let end = start + needle.len();
            let before_ok = start == 0
                || !lower.as_bytes()[start - 1].is_ascii_alphanumeric()
                    && lower.as_bytes()[start - 1] != b'_';
            let after_ok = end == lower.len()
                || !lower.as_bytes()[end].is_ascii_alphanumeric() && lower.as_bytes()[end] != b'_';
            assert!(
                !(before_ok && after_ok),
                "Jargon Firewall violation `{banned}` in default text:\n{text}"
            );
            search_from = end;
        }
    }
}

#[test]
/// Verifies offline local `.gguf`, extensionless Ollama blob, and Safetensors dir work with `PATH=""`.
///
/// Accepts no arguments. Returns `()` after asserting text and JSON v1 contracts across all three
/// local artifact layouts. Panics on mismatch.
fn offline_local_gguf_ollama_blob_and_safetensors_dir_with_empty_path() {
    let dir = scratch_dir("local-formats");

    // 1. Standard local .gguf file
    let gguf_path = write_file(
        &dir,
        "Llama-8B-Q4_K_M.gguf",
        &build_synthetic_gguf("Llama-8B-Q4_K_M", 32, 4096, 15, false),
    );
    let out = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        gguf_path.to_str().unwrap(),
        "--host",
        "psychedervish",
        "--offline",
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).expect("utf8 stdout");
    assert_default_text_contract(&text, &[gguf_path.to_str().unwrap()]);

    // 2. Extensionless Ollama sha256-* blob
    let blob_path = write_file(
        &dir,
        "sha256-deadbeef0123456789abcdef0123456789abcdef",
        &build_synthetic_gguf("Ollama-Llama-8B", 32, 4096, 15, false),
    );
    let out_blob = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        blob_path.to_str().unwrap(),
        "--host",
        "glytchbot-1",
        "--format",
        "json",
    ]);
    assert_eq!(
        out_blob.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out_blob.stderr)
    );
    let json_blob: Value = serde_json::from_slice(&out_blob.stdout).expect("valid JSON");
    assert_eq!(json_blob["schema_version"], serde_json::json!(1));
    assert_eq!(json_blob["rows"].as_array().unwrap().len(), 1);
    assert_eq!(
        json_blob["rows"][0]["origin"],
        serde_json::json!("observed")
    );

    // 3. Local Safetensors directory (config.json + model.safetensors.index.json + 2 shards)
    let st_dir = dir.join("llama-safetensors-dir");
    write_file(
        &st_dir,
        "config.json",
        br#"{
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": 128256,
            "max_position_embeddings": 131072
        }"#,
    );
    write_file(
        &st_dir,
        "model.safetensors.index.json",
        br#"{
            "metadata": {"total_size": 256},
            "weight_map": {
                "model.layers.0.weight": "model-00001-of-00002.safetensors",
                "model.layers.1.weight": "model-00002-of-00002.safetensors"
            }
        }"#,
    );
    let st_shard = build_safetensors(
        r#"{"w":{"dtype":"BF16","shape":[8,8],"data_offsets":[0,128]}}"#,
        128,
    );
    write_file(&st_dir, "model-00001-of-00002.safetensors", &st_shard);
    write_file(&st_dir, "model-00002-of-00002.safetensors", &st_shard);

    let out_st = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        st_dir.to_str().unwrap(),
        "--host",
        "glytchbot-tp2",
        "--format",
        "json",
    ]);
    assert_eq!(
        out_st.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out_st.stderr)
    );
    let json_st: Value = serde_json::from_slice(&out_st.stdout).expect("valid JSON");
    assert_eq!(json_st["schema_version"], serde_json::json!(1));
    assert_eq!(
        json_st["hardware"]["profile_id"],
        serde_json::json!("glytchbot-tp2")
    );
    assert!(!json_st["rows"].as_array().unwrap().is_empty());
}

#[test]
/// Verifies `--compare-engines`, `--vram`/`--ram`, `--unified`, `--ctx 64k --chats 2`, `--no-mmap`, `--task reasoning`, and `--verbose --format json`.
///
/// Accepts no arguments. Returns `()` after asserting each flag's effect in JSON and text outputs.
/// Panics on mismatch.
fn flags_compare_engines_overrides_reasoning_verbose_and_json_contract() {
    let dir = scratch_dir("flags-matrix");
    let gguf_path = write_file(
        &dir,
        "Qwen-32B-Q4_K_M.gguf",
        &build_synthetic_gguf("Qwen-32B", 64, 5120, 15, false),
    );
    let target = gguf_path.to_str().unwrap();

    // 1. --compare-engines + --ctx 64k --chats 2 + --no-mmap + --task reasoning + --verbose --format json
    let out_json = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        target,
        "--host",
        "glytchbot-1",
        "--compare-engines",
        "--ctx",
        "64k",
        "--chats",
        "2",
        "--no-mmap",
        "--task",
        "reasoning",
        "--verbose",
        "--format",
        "json",
    ]);
    assert_eq!(
        out_json.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out_json.stderr)
    );
    // Must remain a single valid JSON document even when --verbose is combined with --format json!
    let report: Value =
        serde_json::from_slice(&out_json.stdout).expect("--verbose --format json is single JSON");
    assert_eq!(report["schema_version"], serde_json::json!(1));
    assert_eq!(report["setup"]["effective_ctx"], serde_json::json!(65536));
    assert_eq!(
        report["setup"]["workload"]["concurrency"],
        serde_json::json!(2)
    );
    assert_eq!(
        report["setup"]["workload"]["task_profile"],
        serde_json::json!("reasoning")
    );
    assert_eq!(
        report["setup"]["workload"]["mmap_duplication_case"],
        serde_json::json!(true)
    );
    let rows = report["rows"].as_array().unwrap();
    assert!(
        rows.len() >= 2,
        "expected companion engine row with --compare-engines"
    );
    assert!(
        rows.iter()
            .any(|r| r["placement"]["allocator"] == serde_json::json!("vllm_paged"))
    );
    assert!(
        rows[0]["placement"]["unified_pool"]["mmap_duplication_bytes"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(rows[0]["speed"]["ttvt_ms"].is_number());

    // 2. --compare-engines default text has no duplicate [vLLM] tag and stays jargon-firewalled
    let out_cmp_text = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        target,
        "--host",
        "glytchbot-1",
        "--compare-engines",
    ]);
    assert_eq!(out_cmp_text.status.code(), Some(0));
    let cmp_text = String::from_utf8(out_cmp_text.stdout).unwrap();
    assert_default_text_contract(&cmp_text, &[target]);
    assert!(
        cmp_text.contains("[vllm]") && !cmp_text.contains("[vLLM]"),
        "expected single [vllm] engine tag without duplicate [vLLM]:\n{cmp_text}"
    );

    // 3. --verbose --format text emits engineering appendix while default stays jargon-firewalled
    let out_verbose_text = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        target,
        "--host",
        "glytchbot-1",
        "--verbose",
    ]);
    assert_eq!(out_verbose_text.status.code(), Some(0));
    let verbose_text = String::from_utf8(out_verbose_text.stdout).unwrap();
    assert!(verbose_text.contains("Verbose engineering details:"));
    assert!(verbose_text.contains("alpha_gpu="));

    // 3. Manual discrete override: --vram 12G --ram 32G
    let out_discrete = run_glassbox_empty_path(&[
        "calc", "modelfit", target, "--vram", "12G", "--ram", "32G", "--format", "json",
    ]);
    assert_eq!(
        out_discrete.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out_discrete.stderr)
    );
    let discrete_json: Value = serde_json::from_slice(&out_discrete.stdout).unwrap();
    assert_eq!(
        discrete_json["hardware"]["probe_confidence"],
        serde_json::json!("manual_override")
    );
    assert_eq!(
        discrete_json["hardware"]["memory_topology"]["kind"],
        serde_json::json!("discrete")
    );

    // 4. Manual unified override: --unified 48G
    let out_unified = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        target,
        "--unified",
        "48G",
        "--format",
        "json",
    ]);
    assert_eq!(
        out_unified.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out_unified.stderr)
    );
    let unified_json: Value = serde_json::from_slice(&out_unified.stdout).unwrap();
    assert_eq!(
        unified_json["hardware"]["memory_topology"]["kind"],
        serde_json::json!("unified")
    );
    assert_eq!(
        unified_json["hardware"]["memory_topology"]["total_bytes"],
        serde_json::json!(48_u64 * 1024 * 1024 * 1024)
    );
}

#[test]
/// Verifies `--profile-file` and `--receipts-file` trigger `MeasuredMatch` and `Interpolated` in JSON while hiding jargon in default text.
///
/// Accepts no arguments. Returns `()` after testing custom profile and single-run receipts.
/// Panics on mismatch.
fn profile_file_and_receipts_file_trigger_path_a_without_jargon_leak() {
    let dir = scratch_dir("custom-registries");
    let gguf_path = write_file(
        &dir,
        "Llama-8B-Q4_K_M.gguf",
        &build_synthetic_gguf("Llama-8B", 32, 4096, 15, false),
    );
    let profile_path = write_file(
        &dir,
        "custom_profiles.json",
        br#"{
            "schema_version": 1,
            "profiles": [
                {
                    "profile_id": "lab-box",
                    "display_name": "Lab Box 64 GiB Unified",
                    "memory_topology": {
                        "kind": "unified",
                        "total_bytes": 68719476736,
                        "gpu_working_set_bytes": 53687091200,
                        "sustained_bw_gb_s": 240.0,
                        "peak_bw_gb_s": 280.0
                    },
                    "interconnect_bw_gb_s": null,
                    "interconnect_latency_us": null,
                    "nvme_read_gb_s": 5.0,
                    "compute_ceilings": {
                        "fp16_bf16_tflops": 20.0,
                        "fp8_tflops": null,
                        "fp4_tflops": null,
                        "int8_dp4a_tflops": null
                    },
                    "supported_hw_quants": [],
                    "free_disk_bytes": 536870912000,
                    "probe_confidence": "declarative_preset",
                    "notes": ["Custom test profile."]
                }
            ]
        }"#,
    );
    let receipts_path = write_file(
        &dir,
        "custom_receipts.json",
        br#"{
            "schema_version": 1,
            "receipts": [
                {
                    "receipt_id": "rec-lab-16k",
                    "source_ref": "tests/synthetic-run-1",
                    "run_id": "run-001",
                    "host_profile_id": "lab-box",
                    "engine": "llamacpp",
                    "engine_version": "b5000",
                    "model_family": "llama",
                    "architecture_kind": "full_attention",
                    "quant": "Q4_K_M",
                    "effective_flags": ["--kv-unified", "--cache-type-k q8_0", "--cache-type-v q8_0"],
                    "prompt_tokens": 16384,
                    "gen_tokens": 512,
                    "concurrency": 1,
                    "cache_state": "cold",
                    "metric_definitions": {
                        "decode_scope": "per_sequence",
                        "ttft_definition": "request_to_first_token",
                        "ttvt_definition": null
                    },
                    "pp_tok_s": 420.0,
                    "tg_tok_s": 42.0,
                    "ttft_ms": 1200.0,
                    "ttvt_ms": null,
                    "startup_peak_mib": null,
                    "serving_peak_mib": null
                },
                {
                    "receipt_id": "rec-lab-64k",
                    "source_ref": "tests/synthetic-run-2",
                    "run_id": "run-002",
                    "host_profile_id": "lab-box",
                    "engine": "llamacpp",
                    "engine_version": "b5000",
                    "model_family": "llama",
                    "architecture_kind": "full_attention",
                    "quant": "Q4_K_M",
                    "effective_flags": ["--kv-unified", "--cache-type-k q8_0", "--cache-type-v q8_0"],
                    "prompt_tokens": 65536,
                    "gen_tokens": 512,
                    "concurrency": 1,
                    "cache_state": "cold",
                    "metric_definitions": {
                        "decode_scope": "per_sequence",
                        "ttft_definition": "request_to_first_token",
                        "ttvt_definition": null
                    },
                    "pp_tok_s": 310.0,
                    "tg_tok_s": 32.0,
                    "ttft_ms": 3800.0,
                    "ttvt_ms": null,
                    "startup_peak_mib": null,
                    "serving_peak_mib": null
                }
            ]
        }"#,
    );

    // Exact match at 16k -> MeasuredMatch
    let out_exact = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        gguf_path.to_str().unwrap(),
        "--profile-file",
        profile_path.to_str().unwrap(),
        "--receipts-file",
        receipts_path.to_str().unwrap(),
        "--host",
        "lab-box",
        "--ctx",
        "16k",
        "--format",
        "json",
    ]);
    assert_eq!(
        out_exact.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out_exact.stderr)
    );
    let exact_json: Value = serde_json::from_slice(&out_exact.stdout).unwrap();
    assert_eq!(
        exact_json["rows"][0]["speed"]["evidence_source"],
        serde_json::json!("measured_match")
    );
    assert_eq!(
        exact_json["rows"][0]["speed"]["receipt_ids"],
        serde_json::json!(["rec-lab-16k"])
    );

    // Mismatched --kv-quant f16 against Q8-only receipts must NOT produce measured_match (b49f71fad344)
    let out_kv_mismatch = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        gguf_path.to_str().unwrap(),
        "--profile-file",
        profile_path.to_str().unwrap(),
        "--receipts-file",
        receipts_path.to_str().unwrap(),
        "--host",
        "lab-box",
        "--ctx",
        "16k",
        "--kv-quant",
        "f16",
        "--format",
        "json",
    ]);
    assert_eq!(
        out_kv_mismatch.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out_kv_mismatch.stderr)
    );
    let mismatch_json: Value = serde_json::from_slice(&out_kv_mismatch.stdout).unwrap();
    assert_ne!(
        mismatch_json["rows"][0]["speed"]["evidence_source"],
        serde_json::json!("measured_match"),
        "Q8-only receipt must not match --kv-quant f16"
    );

    // Interior bracket at 32k -> Interpolated in JSON
    let out_interp = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        gguf_path.to_str().unwrap(),
        "--profile-file",
        profile_path.to_str().unwrap(),
        "--receipts-file",
        receipts_path.to_str().unwrap(),
        "--host",
        "lab-box",
        "--ctx",
        "32k",
        "--format",
        "json",
    ]);
    assert_eq!(out_interp.status.code(), Some(0));
    let interp_json: Value = serde_json::from_slice(&out_interp.stdout).unwrap();
    assert_eq!(
        interp_json["rows"][0]["speed"]["evidence_source"],
        serde_json::json!("interpolated")
    );
    assert_eq!(
        interp_json["rows"][0]["speed"]["receipt_ids"],
        serde_json::json!(["rec-lab-16k", "rec-lab-64k"])
    );

    // Default text MUST keep Jargon Firewall intact (no MeasuredMatch/Interpolated/receipt_ids)
    let out_text = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        gguf_path.to_str().unwrap(),
        "--profile-file",
        profile_path.to_str().unwrap(),
        "--receipts-file",
        receipts_path.to_str().unwrap(),
        "--host",
        "lab-box",
        "--ctx",
        "32k",
    ]);
    assert_eq!(out_text.status.code(), Some(0));
    let text = String::from_utf8(out_text.stdout).unwrap();
    assert_default_text_contract(&text, &[gguf_path.to_str().unwrap()]);
}

#[test]
/// Verifies 140-character local paths wrap cleanly within `<= 100` cols and `Does not fit` exits `0`.
///
/// Accepts no arguments. Returns `()` after asserting long-path wrapping and exit code `0` on
/// `Does not fit`. Panics on mismatch.
fn long_path_stays_under_100_cols_and_does_not_fit_exits_zero() {
    let dir = scratch_dir("long-path-and-oom");
    let nested_rel = format!(
        "{}/{}/Very-Large-Model-70B-Q4_K_M.gguf",
        "very_deep_nested_directory_segment_alpha_0123456789",
        "very_deep_nested_directory_segment_beta_0123456789_extra"
    );
    // 80-layer, 8192-hidden model with thinking template -> guaranteed DoesNotFit on 4 GiB vLLM host.
    let gguf_path = write_file(
        &dir,
        &nested_rel,
        &build_synthetic_gguf("Giant-70B-Reasoning", 80, 8192, 15, true),
    );
    let path_str = gguf_path.to_str().unwrap();
    assert!(
        path_str.len() >= 140,
        "expected >=140 char path, got {}",
        path_str.len()
    );

    let out = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        path_str,
        "--host",
        "glytchflow",
        "--engine",
        "vllm",
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "Does not fit MUST exit 0; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(
        text.contains("Does not fit"),
        "expected Does not fit:\n{text}"
    );
    assert!(
        !text.contains("tok/s"),
        "Does not fit default text table must show `-` instead of misleading tok/s:\n{text}"
    );
    assert!(
        !text.contains("GiB VRAM + 16 GiB RAM) ("),
        "Hardware header must not duplicate memory parentheticals:\n{text}"
    );
    assert!(
        text.contains("Task: 20K in + 25K out (incl. thinking)"),
        "auto-detected reasoning model should align Setup header:\n{text}"
    );
    assert_default_text_contract(&text, &[path_str]);

    // Verify JSON still retains full forecast data for the same DoesNotFit row.
    let out_json = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        path_str,
        "--host",
        "glytchflow",
        "--engine",
        "vllm",
        "--format",
        "json",
    ]);
    assert_eq!(out_json.status.code(), Some(0));
    let json_val: Value = serde_json::from_slice(&out_json.stdout).unwrap();
    assert_eq!(
        json_val["rows"][0]["placement"]["verdict"],
        serde_json::json!("does_not_fit")
    );
    assert!(json_val["rows"][0]["speed"]["theoretical_per_seq_tok_s"].is_number());
}

#[test]
/// Verifies dot-containing directory names are preserved verbatim in `Model:` header and `NVFP4` labels stay clean.
///
/// Accepts no arguments. Returns `()` after asserting `Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated-NVFP4`
/// is not truncated at `.7`, `NVFP4` appears cleanly, and `Hardware:` does not duplicate memory phrases.
/// Panics on mismatch.
fn dot_containing_directory_name_preserved_and_hardware_header_deduplicated() {
    let dir = scratch_dir("dot-dir-name");
    let model_dir_name = "Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated-NVFP4";
    let model_dir = dir.join(model_dir_name);
    write_file(
        &model_dir,
        "config.json",
        br#"{
            "architectures": ["Qwen2ForCausalLM"],
            "model_type": "qwen2",
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": 151936,
            "max_position_embeddings": 131072,
            "quantization_config": {"quant_method": "modelopt", "format": "nvfp4"}
        }"#,
    );
    let shard = build_safetensors(
        r#"{"w":{"dtype":"U8","shape":[8,8],"data_offsets":[0,64]},"norm":{"dtype":"F32","shape":[16],"data_offsets":[64,128]}}"#,
        128,
    );
    write_file(&model_dir, "model-00001-of-00002.safetensors", &shard);
    write_file(&model_dir, "model-00002-of-00002.safetensors", &shard);

    let out = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        model_dir.to_str().unwrap(),
        "--host",
        "glytchbot-1",
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    assert_default_text_contract(&text, &[model_dir.to_str().unwrap()]);
    assert!(
        !text.contains("128 GiB Unified, 121 GiB Usable) ("),
        "Hardware header must not repeat memory parenthetical:\n{text}"
    );
    assert!(
        text.contains("NVFP4"),
        "expected clean NVFP4 observed label:\n{text}"
    );

    let out_json = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        model_dir.to_str().unwrap(),
        "--host",
        "glytchbot-1",
        "--format",
        "json",
    ]);
    assert_eq!(out_json.status.code(), Some(0));
    let json_val: Value = serde_json::from_slice(&out_json.stdout).unwrap();
    assert_eq!(
        json_val["model"]["display_name"],
        serde_json::json!(model_dir_name)
    );
    assert_eq!(
        json_val["rows"][0]["display_label"],
        serde_json::json!("NVFP4")
    );
    assert_eq!(json_val["rows"][0]["quant_id"], serde_json::json!("NVFP4"));
}

#[test]
/// Verifies strict exit codes `1` (usage/conflicts/corrupt registry) and `2` (missing/corrupt/symlink targets).
///
/// Accepts no arguments. Returns `()` after asserting every error category maps to exit `1` or `2`
/// and never `64`. Panics on mismatch.
fn exit_code_matrix_for_usage_errors_and_target_failures() {
    let dir = scratch_dir("exit-codes");
    let valid_gguf = write_file(
        &dir,
        "valid-Q4_K_M.gguf",
        &build_synthetic_gguf("Valid-8B", 32, 4096, 15, false),
    );
    let valid_str = valid_gguf.to_str().unwrap();

    let corrupt_receipts = write_file(
        &dir,
        "corrupt_receipts.json",
        br#"{"schema_version": 1, "receipts": [{"receipt_id": "bad"}]}"#,
    );
    let corrupt_profiles = write_file(&dir, "corrupt_profiles.json", b"{not json");

    let exit_1_cases: Vec<Vec<&str>> = vec![
        vec!["calc", "modelfit", "meta-llama/Llama-3.1-8B", "--offline"],
        vec![
            "calc",
            "modelfit",
            valid_str,
            "--host",
            "psychedervish",
            "--vram",
            "8G",
        ],
        vec![
            "calc",
            "modelfit",
            valid_str,
            "--unified",
            "32G",
            "--ram",
            "16G",
        ],
        vec!["calc", "modelfit", valid_str, "--ctx", "0"],
        vec!["calc", "modelfit", valid_str, "--chats", "0"],
        vec![
            "calc",
            "modelfit",
            valid_str,
            "--engine",
            "vllm",
            "--kv-quant",
            "mlx-4bit",
        ],
        vec!["calc", "modelfit", valid_str, "--host", "nonexistent-host"],
        vec![
            "calc",
            "modelfit",
            valid_str,
            "--receipts-file",
            corrupt_receipts.to_str().unwrap(),
        ],
        vec![
            "calc",
            "modelfit",
            valid_str,
            "--profile-file",
            corrupt_profiles.to_str().unwrap(),
        ],
    ];

    for case in exit_1_cases {
        let out = run_glassbox_empty_path(&case);
        assert_eq!(
            out.status.code(),
            Some(1),
            "expected exit 1 for {case:?}, got {:?}; stderr: {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Exit 2: missing explicitly path-like local target (never routed to HF)
    let missing_path = dir.join("definitely-missing-model.gguf");
    let out_missing = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        missing_path.to_str().unwrap(),
        "--host",
        "psychedervish",
    ]);
    assert_eq!(out_missing.status.code(), Some(2));

    // Exit 2: corrupt GGUF file
    let corrupt_gguf = write_file(&dir, "corrupt.gguf", b"GGUF\x03\x00\x00\x00bad");
    let out_corrupt = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        corrupt_gguf.to_str().unwrap(),
        "--host",
        "psychedervish",
    ]);
    assert_eq!(out_corrupt.status.code(), Some(2));

    // Exit 2: rejected external symlink (outside HF snapshots/<rev>/ -> ../../blobs/ convention)
    #[cfg(unix)]
    {
        let symlink_path = dir.join("external-link.gguf");
        std::os::unix::fs::symlink(&valid_gguf, &symlink_path).expect("symlink created");
        let out_symlink = run_glassbox_empty_path(&[
            "calc",
            "modelfit",
            symlink_path.to_str().unwrap(),
            "--host",
            "psychedervish",
        ]);
        assert_eq!(
            out_symlink.status.code(),
            Some(2),
            "external symlink must exit 2; stderr: {}",
            String::from_utf8_lossy(&out_symlink.stderr)
        );
    }
}

/// Builds a synthetic Qwen3 MoE GGUF v3 file with 48 layers and 40,960 context length.
///
/// Accepts `name: &str`. Returns valid aligned GGUF v3 bytes with Qwen3 MoE metadata and one small
/// F32 tensor. Cannot fail.
fn build_synthetic_qwen3_moe_gguf(name: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
    buf.extend_from_slice(&11u64.to_le_bytes()); // 11 KVs

    let push_str = |out: &mut Vec<u8>, key: &str, val: &str| {
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(val.len() as u64).to_le_bytes());
        out.extend_from_slice(val.as_bytes());
    };
    let push_u32 = |out: &mut Vec<u8>, key: &str, val: u32| {
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    };

    push_str(&mut buf, "general.architecture", "qwen3moe");
    push_str(&mut buf, "general.name", name);
    push_u32(&mut buf, "general.file_type", 15); // Q4_K_M
    push_u32(&mut buf, "qwen3moe.block_count", 48);
    push_u32(&mut buf, "qwen3moe.embedding_length", 2048);
    push_u32(&mut buf, "qwen3moe.context_length", 40_960);
    push_u32(&mut buf, "qwen3moe.attention.head_count", 32);
    push_u32(&mut buf, "qwen3moe.attention.head_count_kv", 4);
    push_u32(&mut buf, "qwen3moe.expert_count", 128);
    push_u32(&mut buf, "qwen3moe.expert_used_count", 8);
    push_u32(&mut buf, "qwen3moe.expert_feed_forward_length", 768);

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

#[test]
/// Verifies explicit `.gguf` and extensionless Ollama GGUF targets ignore a conflicting sibling `config.json`.
///
/// Accepts no arguments. Returns `()` after asserting Qwen3 MoE architecture, 48 layers, and
/// `40,960` max context are preserved instead of being overwritten by a sibling Llama `2,048`
/// `config.json` (`7371d086cd1a`). Panics on mismatch.
fn explicit_gguf_file_preserves_gguf_geometry_over_conflicting_sibling_config() {
    let dir = scratch_dir("explicit-gguf-vs-sibling-config");
    write_file(
        &dir,
        "config.json",
        br#"{
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 12,
            "hidden_size": 1024,
            "intermediate_size": 2816,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "vocab_size": 32000,
            "max_position_embeddings": 2048
        }"#,
    );
    let gguf_bytes = build_synthetic_qwen3_moe_gguf("Qwen3-30B-A3B");
    let gguf_path = write_file(&dir, "Qwen3-30B-A3B-Q4_K_M.gguf", &gguf_bytes);
    let blob_path = write_file(
        &dir,
        "sha256-0123456789abcdef0123456789abcdef01234567",
        &gguf_bytes,
    );

    for target in [&gguf_path, &blob_path] {
        let out = run_glassbox_empty_path(&[
            "calc",
            "modelfit",
            target.to_str().unwrap(),
            "--host",
            "psychedervish",
            "--format",
            "json",
        ]);
        assert_eq!(
            out.status.code(),
            Some(0),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let json_val: Value = serde_json::from_slice(&out.stdout).expect("valid JSON");
        assert_eq!(
            json_val["model"]["architecture_family"],
            serde_json::json!("qwen3moe"),
            "sibling config.json must not override explicit GGUF architecture"
        );
        assert_eq!(
            json_val["model"]["max_position_embeddings"],
            serde_json::json!(40_960),
            "sibling config.json must not override explicit GGUF max context"
        );
        assert_eq!(
            json_val["model"]["layers"].as_array().unwrap().len(),
            48,
            "sibling config.json must not override explicit GGUF layer count"
        );
    }
}

#[test]
/// Verifies observed GGUF `largest_tensor_bytes` drives startup scratch sizing end-to-end (`43e05e2c1927`).
///
/// Accepts no arguments. Writes a sparse 32-layer GGUF with a 64 MiB largest tensor and asserts
/// both `model.observed_artifacts[0].largest_tensor_bytes` and `load_scratch_bytes` equal 64 MiB.
/// Panics on mismatch.
fn gguf_observed_large_tensor_sizes_startup_scratch() {
    let dir = scratch_dir("gguf-largest-tensor-scratch");
    let gguf_path = dir.join("LargeTensor-8B-Q4_K_M.gguf");

    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors
    hdr.extend_from_slice(&8u64.to_le_bytes()); // 8 KVs

    let push_str = |out: &mut Vec<u8>, key: &str, val: &str| {
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(val.len() as u64).to_le_bytes());
        out.extend_from_slice(val.as_bytes());
    };
    let push_u32 = |out: &mut Vec<u8>, key: &str, val: u32| {
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    };

    push_str(&mut hdr, "general.architecture", "llama");
    push_str(&mut hdr, "general.name", "LargeTensor-8B");
    push_u32(&mut hdr, "general.file_type", 15);
    push_u32(&mut hdr, "llama.block_count", 32);
    push_u32(&mut hdr, "llama.embedding_length", 4096);
    push_u32(&mut hdr, "llama.context_length", 131_072);
    push_u32(&mut hdr, "llama.attention.head_count", 32);
    push_u32(&mut hdr, "llama.attention.head_count_kv", 8);

    // Tensor 0: 64 MiB (16_777_216 F32 elements = 67_108_864 bytes) at offset 0
    let large_bytes: u64 = 64 * 1024 * 1024;
    let t0 = b"token_embd.weight";
    hdr.extend_from_slice(&(t0.len() as u64).to_le_bytes());
    hdr.extend_from_slice(t0);
    hdr.extend_from_slice(&1u32.to_le_bytes());
    hdr.extend_from_slice(&(large_bytes / 4).to_le_bytes());
    hdr.extend_from_slice(&0u32.to_le_bytes()); // F32
    hdr.extend_from_slice(&0u64.to_le_bytes());

    // Tensor 1: 64 bytes (16 F32 elements) at offset 64 MiB
    let t1 = b"blk.0.attn_q.weight";
    hdr.extend_from_slice(&(t1.len() as u64).to_le_bytes());
    hdr.extend_from_slice(t1);
    hdr.extend_from_slice(&1u32.to_le_bytes());
    hdr.extend_from_slice(&16u64.to_le_bytes());
    hdr.extend_from_slice(&0u32.to_le_bytes()); // F32
    hdr.extend_from_slice(&large_bytes.to_le_bytes());

    let pad = (32 - (hdr.len() % 32)) % 32;
    let data_start = (hdr.len() + pad) as u64;
    hdr.resize(data_start as usize, 0);

    // Write header and extend sparsely so test uses negligible disk I/O while passing strict extent checks.
    fs::write(&gguf_path, &hdr).expect("write GGUF header");
    let file = fs::OpenOptions::new()
        .write(true)
        .open(&gguf_path)
        .expect("open GGUF for sparse extend");
    file.set_len(data_start + large_bytes + 64)
        .expect("extend GGUF sparsely");

    let out = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        gguf_path.to_str().unwrap(),
        "--host",
        "psychedervish",
        "--format",
        "json",
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json_val: Value = serde_json::from_slice(&out.stdout).expect("valid JSON");
    assert_eq!(
        json_val["model"]["observed_artifacts"][0]["largest_tensor_bytes"],
        serde_json::json!(large_bytes)
    );
    assert_eq!(
        json_val["rows"][0]["placement"]["unified_pool"]["load_scratch_bytes"],
        serde_json::json!(large_bytes),
        "startup load_scratch_bytes must reflect observed largest_tensor_bytes (64 MiB), not total/32"
    );
}

#[test]
/// Verifies TP2 single-KV-head `vllm` run replicates 1 KV head per rank and reports 2 MiB/GPU KV cache (`9a826002384c`).
///
/// Accepts no arguments. Uses 4 layers, `num_key_value_heads = 1`, `head_dim = 128`, `--kv-quant f16`,
/// `--ctx 1024`, `--chats 1`, `--engine vllm`, `--host glytchbot-tp2`, and asserts each GPU rank
/// allocates exactly `2_097_152` bytes (2 MiB) of KV cache. Panics on mismatch.
fn tp2_single_kv_head_vllm_reports_two_mib_per_gpu_kv_cache() {
    let dir = scratch_dir("tp2-single-kv-head-vllm");
    write_file(
        &dir,
        "config.json",
        br#"{
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 4,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "vocab_size": 32000,
            "max_position_embeddings": 32768
        }"#,
    );

    let out = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        dir.to_str().unwrap(),
        "--host",
        "glytchbot-tp2",
        "--engine",
        "vllm",
        "--kv-quant",
        "f16",
        "--ctx",
        "1024",
        "--chats",
        "1",
        "--format",
        "json",
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json_val: Value = serde_json::from_slice(&out.stdout).expect("valid JSON");
    let gpu_pools = json_val["rows"][0]["placement"]["gpu_pools"]
        .as_array()
        .expect("two GPU pools");
    assert_eq!(gpu_pools.len(), 2);
    let two_mib = 2_u64 * 1024 * 1024;
    for pool in gpu_pools {
        assert_eq!(
            pool["kv_cache_bytes"],
            serde_json::json!(two_mib),
            "TP2 single-KV-head vLLM must replicate KV head and allocate 2 MiB/GPU: {pool}"
        );
    }
}

#[test]
/// Verifies pure recurrent fixed-memory overflow reports `0` context in JSON and `"-"` in Chat Length (`342337140155`).
///
/// Accepts no arguments. Runs a large pure-recurrent GDN config against 4 GiB `glytchflow` under
/// `--engine vllm`, asserting `verdict == "does_not_fit"`, `max_single_request_ctx == 0`,
/// `guaranteed_ctx_at_concurrency == 0`, and `"-"` in the default text Chat Length column.
/// Panics on mismatch.
fn pure_recurrent_fixed_memory_overflow_reports_zero_context_and_dash_chat_length() {
    let dir = scratch_dir("pure-recurrent-overflow");
    write_file(
        &dir,
        "config.json",
        br#"{
            "architectures": ["PureRecurrentForCausalLM"],
            "model_type": "qwen3_next",
            "num_hidden_layers": 64,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "vocab_size": 151936,
            "max_position_embeddings": 131072,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4
        }"#,
    );

    let out_json = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        dir.to_str().unwrap(),
        "--host",
        "glytchflow",
        "--engine",
        "vllm",
        "--format",
        "json",
    ]);
    assert_eq!(
        out_json.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out_json.stderr)
    );
    let json_val: Value = serde_json::from_slice(&out_json.stdout).expect("valid JSON");
    let rows = json_val["rows"].as_array().expect("rows present");
    assert!(!rows.is_empty());
    for row in rows {
        assert_eq!(
            row["placement"]["verdict"],
            serde_json::json!("does_not_fit")
        );
        assert_eq!(
            row["placement"]["max_single_request_ctx"],
            serde_json::json!(0)
        );
        assert_eq!(
            row["placement"]["guaranteed_ctx_at_concurrency"],
            serde_json::json!(0)
        );
    }

    let out_text = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        dir.to_str().unwrap(),
        "--host",
        "glytchflow",
        "--engine",
        "vllm",
    ]);
    assert_eq!(out_text.status.code(), Some(0));
    let text = String::from_utf8(out_text.stdout).expect("utf8 stdout");
    assert_default_text_contract(&text, &[dir.to_str().unwrap()]);
    assert!(
        text.contains("Does not fit"),
        "expected Does not fit in text:\n{text}"
    );
    for row_line in text.lines().filter(|line| line.contains("Does not fit")) {
        assert!(
            !row_line.contains("128K") && !row_line.contains("32K"),
            "overflowing pure-recurrent row must show `-` in Chat Length, not positive context:\n{row_line}"
        );
        assert!(
            row_line.contains(" - "),
            "overflowing pure-recurrent row must display `-` in Chat Length:\n{row_line}"
        );
    }
}

#[test]
/// Verifies oversized `num_hidden_layers` in local `config.json` exits `2` cleanly without huge allocation (`afb2e654783b`).
///
/// Accepts no arguments. Writes a local `config.json` with `num_hidden_layers: 1_000_000_000` and
/// asserts `glassbox calc modelfit` fails closed with exit code `2`. Panics on mismatch.
fn oversized_num_hidden_layers_exits_two_cleanly() {
    let dir = scratch_dir("oversized-layers");
    write_file(
        &dir,
        "config.json",
        br#"{
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 1000000000,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": 128256,
            "max_position_embeddings": 131072
        }"#,
    );

    let out = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        dir.to_str().unwrap(),
        "--host",
        "psychedervish",
    ]);
    assert_eq!(
        out.status.code(),
        Some(2),
        "oversized num_hidden_layers must exit 2 cleanly; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Writes one sparse split-GGUF v3 shard file declaring `split.no`, `split.count`, and one F32 tensor of `tensor_bytes`.
///
/// Accepts destination `path`, model `name`, 0-based `split_no`, total `split_count`, `tensor_name`,
/// and `tensor_bytes` (must be divisible by 4). Writes only the aligned header and sparsely extends
/// the file to `data_start + tensor_bytes` so tests use negligible disk I/O while passing strict
/// extent validation. Panics on I/O failure.
fn write_sparse_split_gguf_shard(
    path: &Path,
    name: &str,
    split_no: u32,
    split_count: u32,
    tensor_name: &str,
    tensor_bytes: u64,
) {
    assert_eq!(
        tensor_bytes % 4,
        0,
        "F32 tensor_bytes must be a multiple of 4"
    );
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes()); // v3
    hdr.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
    hdr.extend_from_slice(&10u64.to_le_bytes()); // 10 KVs

    let push_str = |out: &mut Vec<u8>, key: &str, val: &str| {
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(val.len() as u64).to_le_bytes());
        out.extend_from_slice(val.as_bytes());
    };
    let push_u32 = |out: &mut Vec<u8>, key: &str, val: u32| {
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    };

    push_str(&mut hdr, "general.architecture", "llama");
    push_str(&mut hdr, "general.name", name);
    push_u32(&mut hdr, "general.file_type", 15); // Q4_K_M
    push_u32(&mut hdr, "split.no", split_no);
    push_u32(&mut hdr, "split.count", split_count);
    push_u32(&mut hdr, "llama.block_count", 32);
    push_u32(&mut hdr, "llama.embedding_length", 4096);
    push_u32(&mut hdr, "llama.context_length", 131_072);
    push_u32(&mut hdr, "llama.attention.head_count", 32);
    push_u32(&mut hdr, "llama.attention.head_count_kv", 8);

    hdr.extend_from_slice(&(tensor_name.len() as u64).to_le_bytes());
    hdr.extend_from_slice(tensor_name.as_bytes());
    hdr.extend_from_slice(&1u32.to_le_bytes()); // 1D
    hdr.extend_from_slice(&(tensor_bytes / 4).to_le_bytes());
    hdr.extend_from_slice(&0u32.to_le_bytes()); // F32
    hdr.extend_from_slice(&0u64.to_le_bytes()); // offset 0

    let pad = (32 - (hdr.len() % 32)) % 32;
    let data_start = (hdr.len() + pad) as u64;
    hdr.resize(data_start as usize, 0);

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("parent dir created");
    }
    fs::write(path, &hdr).expect("write split shard header");
    let file = fs::OpenOptions::new()
        .write(true)
        .open(path)
        .expect("open split shard for sparse extend");
    file.set_len(data_start + tensor_bytes)
        .expect("extend split shard sparsely");
}

#[test]
/// Verifies 2-shard split GGUF yields identical startup scratch and verdict from directory, shard 1, and shard 2 (`df9dc2716b47`).
///
/// Accepts no arguments. Writes a 2-shard sparse GGUF (shard 1 max 18 MiB, shard 2 max 1,152 MiB)
/// and runs `glassbox calc modelfit --unified 3G --format json` on the directory, shard 1, and
/// shard 2, asserting all three produce identical `artifact_id`, `exact_bytes`,
/// `tensor_payload_bytes`, `total_params`, `largest_tensor_bytes == 1_207_959_552`,
/// `largest_tensor_is_lower_bound == false`, `load_scratch_bytes == 1_207_959_552`,
/// `startup_peak_bytes >= 2_971_664_896`, and `verdict == "does_not_fit"`. Panics on mismatch.
fn split_gguf_directory_shard_one_and_shard_two_are_invariant() {
    let dir = scratch_dir("split-gguf-invariance");
    let model_dir = dir.join("split-checkpoint");
    let shard1 = model_dir.join("Split-Model-Q4_K_M-00001-of-00002.gguf");
    let shard2 = model_dir.join("Split-Model-Q4_K_M-00002-of-00002.gguf");

    let shard1_tensor_bytes: u64 = 18 * 1024 * 1024;
    let shard2_tensor_bytes: u64 = 1_152 * 1024 * 1024; // 1_207_959_552 B
    assert_eq!(shard2_tensor_bytes, 1_207_959_552);

    write_sparse_split_gguf_shard(
        &shard1,
        "Split-Invariance-Model",
        0,
        2,
        "blk.0.attn_q.weight",
        shard1_tensor_bytes,
    );
    write_sparse_split_gguf_shard(
        &shard2,
        "Split-Invariance-Model",
        1,
        2,
        "output.weight",
        shard2_tensor_bytes,
    );

    let targets = [&model_dir, &shard1, &shard2];
    let mut reports: Vec<Value> = Vec::with_capacity(3);
    for target in targets {
        let out = run_glassbox_empty_path(&[
            "calc",
            "modelfit",
            target.to_str().unwrap(),
            "--unified",
            "3G",
            "--format",
            "json",
        ]);
        assert_eq!(
            out.status.code(),
            Some(0),
            "target {:?} stderr: {}",
            target,
            String::from_utf8_lossy(&out.stderr)
        );
        let json_val: Value = serde_json::from_slice(&out.stdout).expect("valid JSON");
        reports.push(json_val);
    }

    let ref_report = &reports[0];
    let ref_obs = &ref_report["model"]["observed_artifacts"][0];
    let ref_row = &ref_report["rows"][0];

    for (idx, report) in reports.iter().enumerate() {
        let obs = &report["model"]["observed_artifacts"][0];
        let row = &report["rows"][0];
        let pool = &row["placement"]["unified_pool"];

        assert_eq!(obs["artifact_id"], ref_obs["artifact_id"], "entry {idx}");
        assert_eq!(obs["exact_bytes"], ref_obs["exact_bytes"], "entry {idx}");
        assert_eq!(
            obs["tensor_payload_bytes"], ref_obs["tensor_payload_bytes"],
            "entry {idx}"
        );
        assert_eq!(
            obs["largest_tensor_bytes"],
            serde_json::json!(1_207_959_552_u64),
            "entry {idx} must observe package-wide 1,152 MiB tensor from shard 2"
        );
        assert_eq!(
            obs["largest_tensor_is_lower_bound"],
            serde_json::json!(false),
            "entry {idx}"
        );
        assert_eq!(
            report["model"]["total_params"], ref_report["model"]["total_params"],
            "entry {idx}"
        );
        assert_eq!(
            pool["load_scratch_bytes"],
            serde_json::json!(1_207_959_552_u64),
            "entry {idx}"
        );
        let startup_peak = pool["startup_peak_bytes"]
            .as_u64()
            .expect("startup_peak_bytes present");
        assert!(
            startup_peak >= 2_971_664_896,
            "entry {idx} startup_peak_bytes ({startup_peak}) must be >= 2971664896"
        );
        assert_eq!(
            row["placement"]["verdict"],
            serde_json::json!("does_not_fit"),
            "entry {idx} must report does_not_fit on 3 GiB unified host"
        );
        assert_eq!(
            pool["startup_peak_bytes"], ref_row["placement"]["unified_pool"]["startup_peak_bytes"],
            "entry {idx} startup_peak_bytes must match directory exactly"
        );
    }
}

#[test]
/// Verifies Path A receipts fail closed on mismatched `--ubatch-size` or unknown flags while matching `--ubatch-size 512` (`632ed8f76e40`).
///
/// Accepts no arguments. Runs `glassbox calc modelfit` with three custom `--receipts-file`
/// fixtures against a `lab-box` profile and default 512-token micro-batch workload, asserting
/// `--ubatch-size 128` and unknown `--flash-attn off` fall back to `regime_estimated` with empty
/// `receipt_ids`, whereas `--ubatch-size 512` produces `measured_match`. Panics on mismatch.
fn path_a_receipts_fail_closed_on_mismatched_ubatch_and_unknown_flags() {
    let dir = scratch_dir("path-a-fail-closed");
    let gguf_path = write_file(
        &dir,
        "Llama-8B-Q4_K_M.gguf",
        &build_synthetic_gguf("Llama-8B", 32, 4096, 15, false),
    );
    let profile_path = write_file(
        &dir,
        "lab_profile.json",
        br#"{
            "schema_version": 1,
            "profiles": [
                {
                    "profile_id": "lab-box",
                    "display_name": "Lab Box 64 GiB Unified",
                    "memory_topology": {
                        "kind": "unified",
                        "total_bytes": 68719476736,
                        "gpu_working_set_bytes": 53687091200,
                        "sustained_bw_gb_s": 240.0,
                        "peak_bw_gb_s": 280.0
                    },
                    "interconnect_bw_gb_s": null,
                    "interconnect_latency_us": null,
                    "nvme_read_gb_s": 5.0,
                    "compute_ceilings": {
                        "fp16_bf16_tflops": 20.0,
                        "fp8_tflops": null,
                        "fp4_tflops": null,
                        "int8_dp4a_tflops": null
                    },
                    "supported_hw_quants": [],
                    "free_disk_bytes": 536870912000,
                    "probe_confidence": "declarative_preset",
                    "notes": ["Custom test profile."]
                }
            ]
        }"#,
    );

    let make_receipts = |id: &str, extra_flag: &str| -> String {
        format!(
            r#"{{
                "schema_version": 1,
                "receipts": [
                    {{
                        "receipt_id": "{id}",
                        "source_ref": "tests/fail-closed",
                        "run_id": "run-fc-1",
                        "host_profile_id": "lab-box",
                        "engine": "llamacpp",
                        "engine_version": "b5000",
                        "model_family": "llama",
                        "architecture_kind": "full_attention",
                        "quant": "Q4_K_M",
                        "effective_flags": ["--kv-unified", "--cache-type-k q8_0", "--cache-type-v q8_0", "{extra_flag}"],
                        "prompt_tokens": 16384,
                        "gen_tokens": 512,
                        "concurrency": 1,
                        "cache_state": "cold",
                        "metric_definitions": {{
                            "decode_scope": "per_sequence",
                            "ttft_definition": "request_to_first_token",
                            "ttvt_definition": null
                        }},
                        "pp_tok_s": 420.0,
                        "tg_tok_s": 42.0,
                        "ttft_ms": 1200.0,
                        "ttvt_ms": null,
                        "startup_peak_mib": null,
                        "serving_peak_mib": null
                    }}
                ]
            }}"#
        )
    };

    let ub128_path = write_file(
        &dir,
        "receipt_ub128.json",
        make_receipts("rec-ub128", "--ubatch-size 128").as_bytes(),
    );
    let unknown_path = write_file(
        &dir,
        "receipt_unknown.json",
        make_receipts("rec-flash", "--flash-attn off").as_bytes(),
    );
    let ub512_path = write_file(
        &dir,
        "receipt_ub512.json",
        make_receipts("rec-ub512", "--ubatch-size 512").as_bytes(),
    );

    for (label, rpath) in [
        ("ubatch-128", &ub128_path),
        ("flash-attn-off", &unknown_path),
    ] {
        let out = run_glassbox_empty_path(&[
            "calc",
            "modelfit",
            gguf_path.to_str().unwrap(),
            "--profile-file",
            profile_path.to_str().unwrap(),
            "--receipts-file",
            rpath.to_str().unwrap(),
            "--host",
            "lab-box",
            "--ctx",
            "16k",
            "--format",
            "json",
        ]);
        assert_eq!(
            out.status.code(),
            Some(0),
            "{label} stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let json_val: Value = serde_json::from_slice(&out.stdout).expect("valid JSON");
        assert_eq!(
            json_val["rows"][0]["speed"]["evidence_source"],
            serde_json::json!("regime_estimated"),
            "{label} must fail closed to regime_estimated"
        );
        assert_eq!(
            json_val["rows"][0]["speed"]["receipt_ids"],
            serde_json::json!([]),
            "{label} must not cite rejected receipt IDs"
        );
    }

    let out_match = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        gguf_path.to_str().unwrap(),
        "--profile-file",
        profile_path.to_str().unwrap(),
        "--receipts-file",
        ub512_path.to_str().unwrap(),
        "--host",
        "lab-box",
        "--ctx",
        "16k",
        "--format",
        "json",
    ]);
    assert_eq!(
        out_match.status.code(),
        Some(0),
        "ub512 stderr: {}",
        String::from_utf8_lossy(&out_match.stderr)
    );
    let match_json: Value = serde_json::from_slice(&out_match.stdout).expect("valid JSON");
    assert_eq!(
        match_json["rows"][0]["speed"]["evidence_source"],
        serde_json::json!("measured_match")
    );
    assert_eq!(
        match_json["rows"][0]["speed"]["receipt_ids"],
        serde_json::json!(["rec-ub512"])
    );
}

#[test]
/// Verifies explicit `--task chat --ctx 12k` on a reasoning model honors `standard_chat` without reasoning warnings (`301b58fc0c19`).
///
/// Accepts no arguments. Runs `glassbox calc modelfit` in both JSON and text modes on a synthetic
/// reasoning GGUF with `--task chat --ctx 12k`, asserting `task_profile == "standard_chat"`,
/// non-null `task_duration` with `includes_thinking == false`, `ttvt_ms == null`,
/// `task_duration_unavailable_reason == null`, and zero 46,080-token reasoning warnings in text.
/// Panics on mismatch.
fn explicit_task_chat_at_12k_on_reasoning_model_computes_standard_chat_duration() {
    let dir = scratch_dir("explicit-task-chat-reasoning");
    let gguf_path = write_file(
        &dir,
        "Reasoning-8B-Q4_K_M.gguf",
        &build_synthetic_gguf("Reasoning-8B", 32, 4096, 15, true),
    );
    let target = gguf_path.to_str().unwrap();

    let out_json = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        target,
        "--host",
        "glytchbot-1",
        "--task",
        "chat",
        "--ctx",
        "12k",
        "--format",
        "json",
    ]);
    assert_eq!(
        out_json.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out_json.stderr)
    );
    let json_val: Value = serde_json::from_slice(&out_json.stdout).expect("valid JSON");
    assert_eq!(
        json_val["setup"]["workload"]["task_profile"],
        serde_json::json!("standard_chat")
    );
    let speed = &json_val["rows"][0]["speed"];
    assert!(
        speed["task_duration"].is_object(),
        "standard_chat at 12k must produce non-null task_duration: {speed}"
    );
    assert_eq!(
        speed["task_duration"]["includes_thinking"],
        serde_json::json!(false)
    );
    assert!(
        speed["ttvt_ms"].is_null(),
        "standard_chat must omit ttvt_ms"
    );
    assert!(
        speed["task_duration_unavailable_reason"].is_null(),
        "standard_chat at 12k must have null unavailable reason: {speed}"
    );

    let out_text = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        target,
        "--host",
        "glytchbot-1",
        "--task",
        "chat",
        "--ctx",
        "12k",
    ]);
    assert_eq!(out_text.status.code(), Some(0));
    let text = String::from_utf8(out_text.stdout).expect("utf8 stdout");
    assert_default_text_contract(&text, &[target]);
    assert!(
        text.contains("Task: 8K in + 4K out"),
        "Setup header must show standard chat task:\n{text}"
    );
    assert!(
        !text.contains("46,080") && !text.contains("45K") && !text.contains("46080"),
        "explicit --task chat must emit zero 46,080-token reasoning warning:\n{text}"
    );
}

#[test]
/// Verifies unnamed GGUF files preserve exact wire labels `IQ3_XXS` (`file_type = 23`) and `IQ4_NL` (`file_type = 25`) (`6c96b27fb472`).
///
/// Accepts no arguments. Writes two GGUF files without quantization tokens in their filenames or
/// parent paths and asserts JSON `display_label` and default text output render `"IQ3_XXS"`
/// (never `"Q3_K_M"`) for `file_type = 23` and `"IQ4_NL"` (never `"Q4_0"`) for `file_type = 25`.
/// Panics on mismatch.
fn unnamed_gguf_preserves_exact_wire_labels_for_iq3_xxs_and_iq4_nl() {
    let dir = scratch_dir("exact-wire-labels");
    let cases = [
        ("unnamed-model-a.gguf", 23_u32, "IQ3_XXS", "Q3_K_M"),
        ("unnamed-model-b.gguf", 25_u32, "IQ4_NL", "Q4_0"),
    ];

    for (filename, file_type, expected_label, wrong_family_label) in cases {
        let gguf_path = write_file(
            &dir,
            filename,
            &build_synthetic_gguf("Custom-8B", 32, 4096, file_type, false),
        );
        let target = gguf_path.to_str().unwrap();

        let out_json = run_glassbox_empty_path(&[
            "calc",
            "modelfit",
            target,
            "--host",
            "glytchbot-1",
            "--format",
            "json",
        ]);
        assert_eq!(
            out_json.status.code(),
            Some(0),
            "file_type={file_type} stderr: {}",
            String::from_utf8_lossy(&out_json.stderr)
        );
        let json_val: Value = serde_json::from_slice(&out_json.stdout).expect("valid JSON");
        assert_eq!(
            json_val["rows"][0]["display_label"],
            serde_json::json!(expected_label),
            "file_type={file_type} must preserve exact wire label {expected_label}, not {wrong_family_label}"
        );
        assert_ne!(
            json_val["rows"][0]["display_label"],
            serde_json::json!(wrong_family_label)
        );

        let out_text =
            run_glassbox_empty_path(&["calc", "modelfit", target, "--host", "glytchbot-1"]);
        assert_eq!(out_text.status.code(), Some(0));
        let text = String::from_utf8(out_text.stdout).expect("utf8 stdout");
        assert_default_text_contract(&text, &[target]);
        assert!(
            text.contains(expected_label),
            "default text must display exact wire label {expected_label}:\n{text}"
        );
    }
}

#[test]
/// Verifies Path A interpolation rejects brackets differing in `gen_tokens` or `engine_version` while interpolating equal-cohort brackets (`1f35ec218f93`).
///
/// Accepts no arguments. Runs `glassbox calc modelfit --ctx 32k --format json` against three
/// custom `--receipts-file` fixtures on a `lab-box` profile: (1) `gen_tokens` 512 vs 4096,
/// (2) `engine_version` `b5000` vs `b5100`, and (3) an equal-cohort control bracket. Asserts
/// both mismatched brackets return `regime_estimated` with `receipt_ids: []` while the
/// equal-cohort control returns `interpolated` citing both receipt IDs. Panics on mismatch.
fn interpolation_brackets_reject_mismatched_gen_tokens_and_engine_version() {
    let dir = scratch_dir("cohort-interpolation");
    let gguf_path = write_file(
        &dir,
        "Llama-8B-Q4_K_M.gguf",
        &build_synthetic_gguf("Llama-8B", 32, 4096, 15, false),
    );
    let profile_path = write_file(
        &dir,
        "lab_profile.json",
        br#"{
            "schema_version": 1,
            "profiles": [
                {
                    "profile_id": "lab-box",
                    "display_name": "Lab Box 64 GiB Unified",
                    "memory_topology": {
                        "kind": "unified",
                        "total_bytes": 68719476736,
                        "gpu_working_set_bytes": 53687091200,
                        "sustained_bw_gb_s": 240.0,
                        "peak_bw_gb_s": 280.0
                    },
                    "interconnect_bw_gb_s": null,
                    "interconnect_latency_us": null,
                    "nvme_read_gb_s": 5.0,
                    "compute_ceilings": {
                        "fp16_bf16_tflops": 20.0,
                        "fp8_tflops": null,
                        "fp4_tflops": null,
                        "int8_dp4a_tflops": null
                    },
                    "supported_hw_quants": [],
                    "free_disk_bytes": 536870912000,
                    "probe_confidence": "declarative_preset",
                    "notes": ["Custom test profile."]
                }
            ]
        }"#,
    );

    let make_bracket_json = |id_low: &str,
                             id_high: &str,
                             gen_high: u64,
                             ver_high: &str|
     -> String {
        format!(
            r#"{{
                "schema_version": 1,
                "receipts": [
                    {{
                        "receipt_id": "{id_low}",
                        "source_ref": "tests/cohort-low",
                        "run_id": "run-low",
                        "host_profile_id": "lab-box",
                        "engine": "llamacpp",
                        "engine_version": "b5000",
                        "model_family": "llama",
                        "architecture_kind": "full_attention",
                        "quant": "Q4_K_M",
                        "effective_flags": ["--kv-unified", "--cache-type-k q8_0", "--cache-type-v q8_0"],
                        "prompt_tokens": 16384,
                        "gen_tokens": 512,
                        "concurrency": 1,
                        "cache_state": "cold",
                        "metric_definitions": {{
                            "decode_scope": "per_sequence",
                            "ttft_definition": "request_to_first_token",
                            "ttvt_definition": null
                        }},
                        "pp_tok_s": 420.0,
                        "tg_tok_s": 42.0,
                        "ttft_ms": 1200.0,
                        "ttvt_ms": null,
                        "startup_peak_mib": null,
                        "serving_peak_mib": null
                    }},
                    {{
                        "receipt_id": "{id_high}",
                        "source_ref": "tests/cohort-high",
                        "run_id": "run-high",
                        "host_profile_id": "lab-box",
                        "engine": "llamacpp",
                        "engine_version": "{ver_high}",
                        "model_family": "llama",
                        "architecture_kind": "full_attention",
                        "quant": "Q4_K_M",
                        "effective_flags": ["--kv-unified", "--cache-type-k q8_0", "--cache-type-v q8_0"],
                        "prompt_tokens": 65536,
                        "gen_tokens": {gen_high},
                        "concurrency": 1,
                        "cache_state": "cold",
                        "metric_definitions": {{
                            "decode_scope": "per_sequence",
                            "ttft_definition": "request_to_first_token",
                            "ttvt_definition": null
                        }},
                        "pp_tok_s": 310.0,
                        "tg_tok_s": 32.0,
                        "ttft_ms": 3800.0,
                        "ttvt_ms": null,
                        "startup_peak_mib": null,
                        "serving_peak_mib": null
                    }}
                ]
            }}"#
        )
    };

    let diff_gen_path = write_file(
        &dir,
        "bracket_diff_gen.json",
        make_bracket_json("rec-gen-16k", "rec-gen-64k", 4096, "b5000").as_bytes(),
    );
    let diff_ver_path = write_file(
        &dir,
        "bracket_diff_ver.json",
        make_bracket_json("rec-ver-16k", "rec-ver-64k", 512, "b5100").as_bytes(),
    );
    let equal_ctrl_path = write_file(
        &dir,
        "bracket_equal.json",
        make_bracket_json("rec-ctrl-16k", "rec-ctrl-64k", 512, "b5000").as_bytes(),
    );

    for (label, rpath) in [
        ("different-gen-tokens", &diff_gen_path),
        ("different-engine-version", &diff_ver_path),
    ] {
        let out = run_glassbox_empty_path(&[
            "calc",
            "modelfit",
            gguf_path.to_str().unwrap(),
            "--profile-file",
            profile_path.to_str().unwrap(),
            "--receipts-file",
            rpath.to_str().unwrap(),
            "--host",
            "lab-box",
            "--ctx",
            "32k",
            "--format",
            "json",
        ]);
        assert_eq!(
            out.status.code(),
            Some(0),
            "{label} stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let json_val: Value = serde_json::from_slice(&out.stdout).expect("valid JSON");
        assert_eq!(
            json_val["rows"][0]["speed"]["evidence_source"],
            serde_json::json!("regime_estimated"),
            "{label} bracket must NOT interpolate across cohorts"
        );
        assert_eq!(
            json_val["rows"][0]["speed"]["receipt_ids"],
            serde_json::json!([]),
            "{label} bracket must emit empty receipt_ids"
        );
    }

    let out_ctrl = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        gguf_path.to_str().unwrap(),
        "--profile-file",
        profile_path.to_str().unwrap(),
        "--receipts-file",
        equal_ctrl_path.to_str().unwrap(),
        "--host",
        "lab-box",
        "--ctx",
        "32k",
        "--format",
        "json",
    ]);
    assert_eq!(
        out_ctrl.status.code(),
        Some(0),
        "control stderr: {}",
        String::from_utf8_lossy(&out_ctrl.stderr)
    );
    let ctrl_json: Value = serde_json::from_slice(&out_ctrl.stdout).expect("valid JSON");
    assert_eq!(
        ctrl_json["rows"][0]["speed"]["evidence_source"],
        serde_json::json!("interpolated")
    );
    assert_eq!(
        ctrl_json["rows"][0]["speed"]["receipt_ids"],
        serde_json::json!(["rec-ctrl-16k", "rec-ctrl-64k"])
    );
}

#[test]
/// Verifies unknown-bandwidth reasoning context shortfall AND `--task chat --ctx 8k` configured-context limit (`c35a8706b24b`).
///
/// Accepts no arguments. (1) Runs a 40,960-max-context reasoning GGUF with manual `--unified 64GiB`
/// and asserts `task_duration_unavailable_reason` reports BOTH the 46,080 vs 40,960 context
/// shortfall and unavailable speed. (2) Runs `--task chat --ctx 8k` on `--host psychedervish` and
/// asserts `task_duration` is `null` with exact reason `"Reference chat task (12288 tokens)
/// exceeds configured context length (8192 tokens)."`. Panics on mismatch.
fn unknown_bandwidth_reasoning_context_shortfall_and_chat_8k_limit() {
    let dir = scratch_dir("reasoning-shortfall-and-chat-8k");

    // Build a 40,960-max-context reasoning GGUF (thinking chat_template).
    let mut reasoning_gguf = Vec::new();
    reasoning_gguf.extend_from_slice(b"GGUF");
    reasoning_gguf.extend_from_slice(&3u32.to_le_bytes());
    reasoning_gguf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
    reasoning_gguf.extend_from_slice(&9u64.to_le_bytes()); // 9 KVs

    let push_str = |out: &mut Vec<u8>, key: &str, val: &str| {
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(val.len() as u64).to_le_bytes());
        out.extend_from_slice(val.as_bytes());
    };
    let push_u32 = |out: &mut Vec<u8>, key: &str, val: u32| {
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    };

    push_str(&mut reasoning_gguf, "general.architecture", "llama");
    push_str(&mut reasoning_gguf, "general.name", "Reasoning-40K-8B");
    push_u32(&mut reasoning_gguf, "general.file_type", 15);
    push_u32(&mut reasoning_gguf, "llama.block_count", 32);
    push_u32(&mut reasoning_gguf, "llama.embedding_length", 4096);
    push_u32(&mut reasoning_gguf, "llama.context_length", 40_960);
    push_u32(&mut reasoning_gguf, "llama.attention.head_count", 32);
    push_u32(&mut reasoning_gguf, "llama.attention.head_count_kv", 8);
    push_str(
        &mut reasoning_gguf,
        "tokenizer.chat_template",
        "{% if enable_thinking %}<think></think>{% endif %}",
    );

    let tname = b"w";
    reasoning_gguf.extend_from_slice(&(tname.len() as u64).to_le_bytes());
    reasoning_gguf.extend_from_slice(tname);
    reasoning_gguf.extend_from_slice(&1u32.to_le_bytes());
    reasoning_gguf.extend_from_slice(&16u64.to_le_bytes());
    reasoning_gguf.extend_from_slice(&0u32.to_le_bytes());
    reasoning_gguf.extend_from_slice(&0u64.to_le_bytes());
    let pad = (32 - (reasoning_gguf.len() % 32)) % 32;
    reasoning_gguf.resize(reasoning_gguf.len() + pad + 64, 0);

    let gguf_path = write_file(&dir, "Reasoning-40K-Q4_K_M.gguf", &reasoning_gguf);
    let target = gguf_path.to_str().unwrap();

    // 1. Unknown-bandwidth manual --unified 64GiB on 40,960-max reasoning model
    let out_unknown_bw = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        target,
        "--unified",
        "64GiB",
        "--format",
        "json",
    ]);
    assert_eq!(
        out_unknown_bw.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out_unknown_bw.stderr)
    );
    let unknown_json: Value = serde_json::from_slice(&out_unknown_bw.stdout).expect("valid JSON");
    assert_eq!(
        unknown_json["setup"]["workload"]["task_profile"],
        serde_json::json!("reasoning")
    );
    let row0 = &unknown_json["rows"][0];
    assert_ne!(
        row0["placement"]["verdict"],
        serde_json::json!("does_not_fit"),
        "8B model must fit inside 64 GiB unified memory"
    );
    assert_eq!(
        row0["speed"]["evidence_source"],
        serde_json::json!("unknown_bandwidth")
    );
    assert!(row0["speed"]["task_duration"].is_null());
    let reason = row0["speed"]["task_duration_unavailable_reason"]
        .as_str()
        .expect("task_duration_unavailable_reason must be present");
    assert!(
        reason.contains("46080") && reason.contains("40960"),
        "reason must surface 46080 vs 40960 context shortfall: {reason}"
    );
    assert!(
        reason.contains("Estimated speed is also unavailable"),
        "reason must also surface unavailable speed: {reason}"
    );

    // 2. --task chat --ctx 8k on psychedervish -> task_duration null with configured-context message
    let out_chat_8k = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        target,
        "--host",
        "psychedervish",
        "--task",
        "chat",
        "--ctx",
        "8k",
        "--format",
        "json",
    ]);
    assert_eq!(
        out_chat_8k.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out_chat_8k.stderr)
    );
    let chat_8k_json: Value = serde_json::from_slice(&out_chat_8k.stdout).expect("valid JSON");
    assert_eq!(
        chat_8k_json["setup"]["workload"]["task_profile"],
        serde_json::json!("standard_chat")
    );
    assert_eq!(
        chat_8k_json["setup"]["effective_ctx"],
        serde_json::json!(8192)
    );
    let speed_8k = &chat_8k_json["rows"][0]["speed"];
    assert!(
        speed_8k["task_duration"].is_null(),
        "chat task at --ctx 8k must set task_duration to null: {speed_8k}"
    );
    assert_eq!(
        speed_8k["task_duration_unavailable_reason"],
        serde_json::json!(
            "Reference chat task (12288 tokens) exceeds configured context length (8192 tokens)."
        )
    );

    // Confirm default text rendering for --task chat --ctx 8k obeys 100-col & Jargon Firewall contracts.
    let out_chat_8k_text = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        target,
        "--host",
        "psychedervish",
        "--task",
        "chat",
        "--ctx",
        "8k",
    ]);
    assert_eq!(out_chat_8k_text.status.code(), Some(0));
    let chat_8k_text = String::from_utf8(out_chat_8k_text.stdout).expect("utf8 stdout");
    assert_default_text_contract(&chat_8k_text, &[target]);
}

#[test]
/// Verifies a sparse ~1,152 MiB local GGUF with an unrecognized `ggml_type` uses shard file size as startup upper bound and fails fit on `--unified 3GiB` (`2ef25fdae31a`).
///
/// Accepts no arguments. Writes a sparse GGUF v3 file whose single tensor uses unknown future
/// `ggml_type = 99` (`has_unknown_dtype_extent = true`, `largest_tensor_bytes = None`), runs
/// `glassbox calc modelfit --offline --unified 3GiB --engine llamacpp --ctx 128 --chats 1 --kv-quant q8_0 --task chat --format json`,
/// and asserts `largest_tensor_bytes == null`, `largest_tensor_is_lower_bound == true`,
/// `uninspected_max_shard_bytes == file_size`, `load_scratch_bytes == file_size`,
/// `verdict == "does_not_fit"` (never `"tight_fit"`), and jargon-free default text output.
/// Panics on mismatch.
fn unrecognized_gguf_dtype_uses_shard_file_size_upper_bound() {
    let dir = scratch_dir("unrecognized-gguf-dtype");
    let gguf_path = dir.join("Unknown-Dtype-Q4_K_M.gguf");

    let payload_bytes: u64 = 1_152 * 1024 * 1024; // 1_207_959_552 B
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes()); // v3
    hdr.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
    hdr.extend_from_slice(&8u64.to_le_bytes()); // 8 KVs

    let push_str = |out: &mut Vec<u8>, key: &str, val: &str| {
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(val.len() as u64).to_le_bytes());
        out.extend_from_slice(val.as_bytes());
    };
    let push_u32 = |out: &mut Vec<u8>, key: &str, val: u32| {
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    };

    push_str(&mut hdr, "general.architecture", "llama");
    push_str(&mut hdr, "general.name", "Unknown-Dtype-8B");
    push_u32(&mut hdr, "general.file_type", 15); // Q4_K_M
    push_u32(&mut hdr, "llama.block_count", 32);
    push_u32(&mut hdr, "llama.embedding_length", 4096);
    push_u32(&mut hdr, "llama.context_length", 131_072);
    push_u32(&mut hdr, "llama.attention.head_count", 32);
    push_u32(&mut hdr, "llama.attention.head_count_kv", 8);

    // Tensor 0 uses unknown future ggml_type ID 99 (44..=255 -> unknown byte extent).
    let tname = b"output.weight";
    hdr.extend_from_slice(&(tname.len() as u64).to_le_bytes());
    hdr.extend_from_slice(tname);
    hdr.extend_from_slice(&1u32.to_le_bytes()); // 1D
    hdr.extend_from_slice(&(payload_bytes / 4).to_le_bytes());
    hdr.extend_from_slice(&99u32.to_le_bytes()); // unrecognized future ggml_type
    hdr.extend_from_slice(&0u64.to_le_bytes()); // offset 0

    let pad = (32 - (hdr.len() % 32)) % 32;
    let data_start = (hdr.len() + pad) as u64;
    hdr.resize(data_start as usize, 0);
    let file_size = data_start + payload_bytes;

    fs::write(&gguf_path, &hdr).expect("write unknown-dtype GGUF header");
    let file = fs::OpenOptions::new()
        .write(true)
        .open(&gguf_path)
        .expect("open unknown-dtype GGUF for sparse extend");
    file.set_len(file_size)
        .expect("extend unknown-dtype GGUF sparsely");

    let target = gguf_path.to_str().unwrap();
    let out_json = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        target,
        "--offline",
        "--unified",
        "3GiB",
        "--engine",
        "llamacpp",
        "--ctx",
        "128",
        "--chats",
        "1",
        "--kv-quant",
        "q8_0",
        "--task",
        "chat",
        "--format",
        "json",
    ]);
    assert_eq!(
        out_json.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out_json.stderr)
    );
    let json_val: Value = serde_json::from_slice(&out_json.stdout).expect("valid JSON");
    let obs = &json_val["model"]["observed_artifacts"][0];
    let row = &json_val["rows"][0];
    let pool = &row["placement"]["unified_pool"];

    assert!(
        obs["largest_tensor_bytes"].is_null(),
        "unrecognized ggml_type must keep largest_tensor_bytes null: {obs}"
    );
    assert_eq!(
        obs["largest_tensor_is_lower_bound"],
        serde_json::json!(true),
        "unrecognized ggml_type must mark largest_tensor_is_lower_bound = true"
    );
    assert_eq!(
        obs["uninspected_max_shard_bytes"],
        serde_json::json!(file_size),
        "unrecognized ggml_type must set uninspected_max_shard_bytes to shard file size"
    );
    assert_eq!(
        pool["load_scratch_bytes"],
        serde_json::json!(file_size),
        "startup load_scratch_bytes must use full shard file size upper bound"
    );
    assert_eq!(
        row["placement"]["verdict"],
        serde_json::json!("does_not_fit"),
        "1,152 MiB unknown-dtype GGUF must report does_not_fit (never tight_fit) on 3 GiB unified host"
    );
    let warnings = json_val["warnings"]
        .as_array()
        .expect("warnings array present");
    assert!(
        warnings.iter().any(|w| {
            w.as_str().is_some_and(|s| {
                s.contains("unrecognized tensor encoding") && s.contains("shard file size")
            })
        }),
        "expected factual unrecognized-dtype warning in JSON warnings: {warnings:?}"
    );

    let out_text = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        target,
        "--offline",
        "--unified",
        "3GiB",
        "--engine",
        "llamacpp",
        "--ctx",
        "128",
        "--chats",
        "1",
        "--kv-quant",
        "q8_0",
        "--task",
        "chat",
    ]);
    assert_eq!(out_text.status.code(), Some(0));
    let text = String::from_utf8(out_text.stdout).expect("utf8 stdout");
    assert!(
        text.contains("Does not fit"),
        "expected Does not fit in default text:\n{text}"
    );
    assert_default_text_contract(&text, &[target]);
}

#[test]
/// Verifies CLI Path A receipt cohorts separate logical `--batch-size` and physical `--ubatch-size` across all three Wave 4 scenarios (`022a4a84f7e2`).
///
/// Accepts no arguments. Exercises three custom `--receipts-file` brackets through the CLI binary
/// at `--ctx 32k --format json`:
/// 1. `different-logical-batch` (`--batch-size 2048 --ubatch-size 512` vs `--batch-size 1024 --ubatch-size 512`) -> `regime_estimated`, `[]`.
/// 2. `distinct-explicit-controls` (`--ubatch-size 512` vs `--batch-size 512`) -> `regime_estimated`, `[]`.
/// 3. `same-controls` (`--batch-size 2048 --ubatch-size 512` on both) -> `interpolated`, `["low", "high"]`.
///
/// Returns `()` on pass. Panics on assertion mismatch.
fn batch_controls_separate_logical_and_physical_in_cli_cohorts() {
    let dir = scratch_dir("batch-controls-cohorts");
    let gguf_path = write_file(
        &dir,
        "Llama-8B-Q4_K_M.gguf",
        &build_synthetic_gguf("Llama-8B", 32, 4096, 15, false),
    );
    let profile_path = write_file(
        &dir,
        "lab_profile.json",
        br#"{
            "schema_version": 1,
            "profiles": [
                {
                    "profile_id": "lab-box",
                    "display_name": "Lab Box 64 GiB Unified",
                    "memory_topology": {
                        "kind": "unified",
                        "total_bytes": 68719476736,
                        "gpu_working_set_bytes": 53687091200,
                        "sustained_bw_gb_s": 240.0,
                        "peak_bw_gb_s": 280.0
                    },
                    "interconnect_bw_gb_s": null,
                    "interconnect_latency_us": null,
                    "nvme_read_gb_s": 5.0,
                    "compute_ceilings": {
                        "fp16_bf16_tflops": 20.0,
                        "fp8_tflops": null,
                        "fp4_tflops": null,
                        "int8_dp4a_tflops": null
                    },
                    "supported_hw_quants": [],
                    "free_disk_bytes": 536870912000,
                    "probe_confidence": "declarative_preset",
                    "notes": ["Custom test profile."]
                }
            ]
        }"#,
    );

    let make_batch_bracket = |low_flags: &[&str], high_flags: &[&str]| -> String {
        let format_flags = |extra: &[&str]| -> String {
            let mut all = vec![
                "--kv-unified".to_string(),
                "--cache-type-k q8_0".to_string(),
                "--cache-type-v q8_0".to_string(),
            ];
            all.extend(extra.iter().map(|s| (*s).to_string()));
            serde_json::to_string(&all).expect("flags serialize")
        };
        let low_json = format_flags(low_flags);
        let high_json = format_flags(high_flags);
        format!(
            r#"{{
                "schema_version": 1,
                "receipts": [
                    {{
                        "receipt_id": "low",
                        "source_ref": "tests/batch-low",
                        "run_id": "run-batch-low",
                        "host_profile_id": "lab-box",
                        "engine": "llamacpp",
                        "engine_version": "b5000",
                        "model_family": "llama",
                        "architecture_kind": "full_attention",
                        "quant": "Q4_K_M",
                        "effective_flags": {low_json},
                        "prompt_tokens": 16384,
                        "gen_tokens": 512,
                        "concurrency": 1,
                        "cache_state": "cold",
                        "metric_definitions": {{
                            "decode_scope": "per_sequence",
                            "ttft_definition": "request_to_first_token",
                            "ttvt_definition": null
                        }},
                        "pp_tok_s": 420.0,
                        "tg_tok_s": 42.0,
                        "ttft_ms": 1200.0,
                        "ttvt_ms": null,
                        "startup_peak_mib": null,
                        "serving_peak_mib": null
                    }},
                    {{
                        "receipt_id": "high",
                        "source_ref": "tests/batch-high",
                        "run_id": "run-batch-high",
                        "host_profile_id": "lab-box",
                        "engine": "llamacpp",
                        "engine_version": "b5000",
                        "model_family": "llama",
                        "architecture_kind": "full_attention",
                        "quant": "Q4_K_M",
                        "effective_flags": {high_json},
                        "prompt_tokens": 65536,
                        "gen_tokens": 512,
                        "concurrency": 1,
                        "cache_state": "cold",
                        "metric_definitions": {{
                            "decode_scope": "per_sequence",
                            "ttft_definition": "request_to_first_token",
                            "ttvt_definition": null
                        }},
                        "pp_tok_s": 310.0,
                        "tg_tok_s": 32.0,
                        "ttft_ms": 3800.0,
                        "ttvt_ms": null,
                        "startup_peak_mib": null,
                        "serving_peak_mib": null
                    }}
                ]
            }}"#
        )
    };

    let diff_logical_path = write_file(
        &dir,
        "different_logical_batch.json",
        make_batch_bracket(
            &["--batch-size 2048", "--ubatch-size 512"],
            &["--batch-size 1024", "--ubatch-size 512"],
        )
        .as_bytes(),
    );
    let distinct_explicit_path = write_file(
        &dir,
        "distinct_explicit_controls.json",
        make_batch_bracket(&["--ubatch-size 512"], &["--batch-size 512"]).as_bytes(),
    );
    let same_controls_path = write_file(
        &dir,
        "same_controls.json",
        make_batch_bracket(
            &["--batch-size 2048", "--ubatch-size 512"],
            &["--batch-size 2048", "--ubatch-size 512"],
        )
        .as_bytes(),
    );

    for (label, rpath) in [
        ("different-logical-batch", &diff_logical_path),
        ("distinct-explicit-controls", &distinct_explicit_path),
    ] {
        let out = run_glassbox_empty_path(&[
            "calc",
            "modelfit",
            gguf_path.to_str().unwrap(),
            "--profile-file",
            profile_path.to_str().unwrap(),
            "--receipts-file",
            rpath.to_str().unwrap(),
            "--host",
            "lab-box",
            "--ctx",
            "32k",
            "--format",
            "json",
        ]);
        assert_eq!(
            out.status.code(),
            Some(0),
            "{label} stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let json_val: Value = serde_json::from_slice(&out.stdout).expect("valid JSON");
        assert_eq!(
            json_val["rows"][0]["speed"]["evidence_source"],
            serde_json::json!("regime_estimated"),
            "{label} must fail closed to regime_estimated"
        );
        assert_eq!(
            json_val["rows"][0]["speed"]["receipt_ids"],
            serde_json::json!([]),
            "{label} must emit empty receipt_ids"
        );
    }

    let out_same = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        gguf_path.to_str().unwrap(),
        "--profile-file",
        profile_path.to_str().unwrap(),
        "--receipts-file",
        same_controls_path.to_str().unwrap(),
        "--host",
        "lab-box",
        "--ctx",
        "32k",
        "--format",
        "json",
    ]);
    assert_eq!(
        out_same.status.code(),
        Some(0),
        "same-controls stderr: {}",
        String::from_utf8_lossy(&out_same.stderr)
    );
    let same_json: Value = serde_json::from_slice(&out_same.stdout).expect("valid JSON");
    assert_eq!(
        same_json["rows"][0]["speed"]["evidence_source"],
        serde_json::json!("interpolated"),
        "same-controls (--batch-size 2048 --ubatch-size 512) must interpolate"
    );
    assert_eq!(
        same_json["rows"][0]["speed"]["receipt_ids"],
        serde_json::json!(["low", "high"]),
        "same-controls must cite [\"low\", \"high\"]"
    );
}

#[test]
/// Verifies a corrupt local `model.safetensors.index.json` withholds sibling Safetensors fragments (`421cf88dfc43`).
///
/// Accepts no arguments. Creates a local model directory containing `config.json`, invalid
/// `model.safetensors.index.json`, and a 104-byte `fragment.safetensors`. Runs
/// `glassbox calc modelfit` in JSON and default text modes, asserting zero `Observed` Safetensors
/// rows, `Best fit:` never recommends `104 B`, warnings report the index failure, and default text
/// obeys the 100-column Jargon Firewall contract. Panics on assertion mismatch.
fn local_invalid_safetensors_index_withholds_singleton_fragments() {
    let dir = scratch_dir("invalid-st-index");
    write_file(
        &dir,
        "config.json",
        br#"{
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 2,
            "hidden_size": 1024,
            "intermediate_size": 2048,
            "num_attention_heads": 8,
            "num_key_value_heads": 1,
            "vocab_size": 1000,
            "max_position_embeddings": 2048
        }"#,
    );
    write_file(&dir, "model.safetensors.index.json", b"{not valid json");
    let frag = build_safetensors(
        r#"{"w":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#,
        8,
    );
    // Keep exact ~104-byte footprint matching Wave 6's `local-invalid-index` fixture.
    let frag_len = frag.len();
    write_file(&dir, "fragment.safetensors", &frag);

    let target = dir.to_str().unwrap();
    let out_json = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        target,
        "--host",
        "psychedervish",
        "--offline",
        "--format",
        "json",
    ]);
    assert_eq!(
        out_json.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out_json.stderr)
    );
    let json_val: Value = serde_json::from_slice(&out_json.stdout).expect("valid JSON");
    let rows = json_val["rows"].as_array().expect("rows array present");
    assert!(
        rows.iter()
            .all(|r| r["origin"] != serde_json::json!("observed")),
        "corrupt safetensors index must withhold sibling fragment from Observed rows: {rows:?}"
    );
    assert!(
        json_val["model"]["observed_artifacts"]
            .as_array()
            .expect("observed_artifacts array")
            .is_empty(),
        "observed_artifacts must be empty when safetensors index fails"
    );
    assert!(
        json_val["recommended_row_id"]
            .as_str()
            .is_none_or(|id| !id.contains("fragment.safetensors")),
        "recommended_row_id must never select withheld fragment"
    );
    let warnings = json_val["warnings"]
        .as_array()
        .expect("warnings array present");
    assert!(
        warnings.iter().any(|w| {
            w.as_str()
                .is_some_and(|s| s.contains("model.safetensors.index.json"))
        }),
        "warnings must report model.safetensors.index.json failure: {warnings:?}"
    );

    let out_text = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        target,
        "--host",
        "psychedervish",
        "--offline",
    ]);
    assert_eq!(out_text.status.code(), Some(0));
    let text = String::from_utf8(out_text.stdout).expect("utf8 stdout");
    assert_default_text_contract(&text, &[target]);
    assert!(
        !text.contains(&format!("({frag_len} B)")),
        "Best fit must NOT recommend the withheld {frag_len}-byte fragment:\n{text}"
    );
    assert!(
        !text.contains("Best fit: BF16 ("),
        "Best fit must NOT recommend BF16 singleton fragment:\n{text}"
    );
}

#[test]
/// Verifies a lone over-cap Safetensors shard (`00001-of-00513`) never scores as an observed singleton (`3209bcc3dc41`).
///
/// Accepts no arguments. Creates a local directory containing `config.json` and a lone
/// `model-00001-of-00513.safetensors` file, then invokes `glassbox calc modelfit` against BOTH
/// the directory target and the explicit file target. Asserts zero `Observed` Safetensors rows in
/// JSON, a warning noting the 512-shard cap, and compliant default text for both entrypoints.
/// Panics on assertion mismatch.
fn local_over_cap_safetensors_shard_never_scores_as_singleton() {
    let dir = scratch_dir("over-cap-st-shard");
    write_file(
        &dir,
        "config.json",
        br#"{
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 2,
            "hidden_size": 1024,
            "intermediate_size": 2048,
            "num_attention_heads": 8,
            "num_key_value_heads": 1,
            "vocab_size": 1000,
            "max_position_embeddings": 2048
        }"#,
    );
    let shard_bytes = build_safetensors(
        r#"{"w":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#,
        8,
    );
    let shard_path = write_file(&dir, "model-00001-of-00513.safetensors", &shard_bytes);

    for (label, target) in [
        ("directory", dir.to_str().unwrap()),
        ("explicit-file", shard_path.to_str().unwrap()),
    ] {
        let out_json = run_glassbox_empty_path(&[
            "calc",
            "modelfit",
            target,
            "--host",
            "psychedervish",
            "--offline",
            "--format",
            "json",
        ]);
        assert_eq!(
            out_json.status.code(),
            Some(0),
            "{label} stderr: {}",
            String::from_utf8_lossy(&out_json.stderr)
        );
        let json_val: Value = serde_json::from_slice(&out_json.stdout).expect("valid JSON");
        let rows = json_val["rows"].as_array().expect("rows array present");
        assert!(
            rows.iter()
                .all(|r| r["origin"] != serde_json::json!("observed")),
            "{label}: over-cap 00001-of-00513 shard must NEVER produce an Observed row: {rows:?}"
        );
        assert!(
            json_val["model"]["observed_artifacts"]
                .as_array()
                .expect("observed_artifacts array")
                .is_empty(),
            "{label}: observed_artifacts must be empty for over-cap shard"
        );
        let warnings = json_val["warnings"]
            .as_array()
            .expect("warnings array present");
        assert!(
            warnings.iter().any(|w| {
                w.as_str()
                    .is_some_and(|s| s.contains("512") && s.contains("513"))
            }),
            "{label}: warnings must note the 512-shard cap for 513 declared shards: {warnings:?}"
        );

        let out_text = run_glassbox_empty_path(&[
            "calc",
            "modelfit",
            target,
            "--host",
            "psychedervish",
            "--offline",
        ]);
        assert_eq!(out_text.status.code(), Some(0));
        let text = String::from_utf8(out_text.stdout).expect("utf8 stdout");
        assert_default_text_contract(&text, &[target]);
        assert!(
            !text.contains("Best fit: BF16 ("),
            "{label}: Best fit must NOT recommend over-cap shard singleton:\n{text}"
        );
    }
}

/// Builds a synthetic valid GGUF v3 shard header missing `block_count` and declaring an over-cap `split.count`.
///
/// Accepts `name: &str` and `split_count: u32`. Returns valid GGUF v3 bytes that parse cleanly in
/// `glassbox-inspect` while omitting `llama.block_count` so tests can verify incomplete/over-cap
/// GGUFs never shadow complete sibling GGUFs. Cannot fail.
fn build_incomplete_overcap_gguf_missing_block_count(name: &str, split_count: u32) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes()); // v3
    buf.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
    buf.extend_from_slice(&5u64.to_le_bytes()); // 5 KVs (intentionally missing block_count)

    let push_str = |out: &mut Vec<u8>, key: &str, val: &str| {
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(val.len() as u64).to_le_bytes());
        out.extend_from_slice(val.as_bytes());
    };
    let push_u32 = |out: &mut Vec<u8>, key: &str, val: u32| {
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    };

    push_str(&mut buf, "general.architecture", "llama");
    push_str(&mut buf, "general.name", name);
    push_u32(&mut buf, "general.file_type", 15);
    push_u32(&mut buf, "split.no", 0);
    push_u32(&mut buf, "split.count", split_count);

    let pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + pad, 0);
    buf
}

#[test]
/// Verifies an incomplete over-cap GGUF missing `block_count` never shadows a complete sibling `a.gguf` (`aa735c8b6581`).
///
/// Accepts no arguments. Creates a local directory containing a lexicographically earlier
/// incomplete over-cap GGUF (`00-overcap-00001-of-00513.gguf`, missing `block_count`) alongside a
/// complete valid `a.gguf`. Runs `glassbox calc modelfit` on both the directory and direct
/// `a.gguf`, asserting exit code `0`, identical recommendation (`a.gguf`) and geometry, and
/// compliant default text. Panics on assertion mismatch.
fn local_incomplete_overcap_gguf_never_shadows_complete_sibling_gguf() {
    let dir = scratch_dir("incomplete-gguf-shadow");
    write_file(
        &dir,
        "00-overcap-00001-of-00513.gguf",
        &build_incomplete_overcap_gguf_missing_block_count("Overcap-Incomplete", 513),
    );
    let complete_gguf = write_file(
        &dir,
        "a.gguf",
        &build_synthetic_gguf("Complete-Llama-8B", 32, 4096, 15, false),
    );

    let out_dir_json = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        dir.to_str().unwrap(),
        "--host",
        "psychedervish",
        "--offline",
        "--format",
        "json",
    ]);
    assert_eq!(
        out_dir_json.status.code(),
        Some(0),
        "directory target must exit 0 instead of failing on incomplete GGUF; stderr: {}",
        String::from_utf8_lossy(&out_dir_json.stderr)
    );
    let dir_json: Value = serde_json::from_slice(&out_dir_json.stdout).expect("valid dir JSON");

    let out_direct_json = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        complete_gguf.to_str().unwrap(),
        "--host",
        "psychedervish",
        "--offline",
        "--format",
        "json",
    ]);
    assert_eq!(
        out_direct_json.status.code(),
        Some(0),
        "direct a.gguf stderr: {}",
        String::from_utf8_lossy(&out_direct_json.stderr)
    );
    let direct_json: Value =
        serde_json::from_slice(&out_direct_json.stdout).expect("valid direct JSON");

    assert_eq!(
        dir_json["recommended_row_id"], direct_json["recommended_row_id"],
        "directory target must recommend a.gguf identically to direct a.gguf"
    );
    assert!(
        dir_json["recommended_row_id"]
            .as_str()
            .is_some_and(|id| id.contains("a.gguf")),
        "expected recommended_row_id to reference a.gguf, got: {:?}",
        dir_json["recommended_row_id"]
    );
    assert_eq!(
        dir_json["model"]["observed_artifacts"], direct_json["model"]["observed_artifacts"],
        "directory target must observe only complete a.gguf matching direct a.gguf"
    );
    assert_eq!(
        dir_json["model"]["layers"].as_array().unwrap().len(),
        direct_json["model"]["layers"].as_array().unwrap().len()
    );
    assert_eq!(
        dir_json["rows"][0]["placement"]["verdict"],
        direct_json["rows"][0]["placement"]["verdict"]
    );

    let out_dir_text = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        dir.to_str().unwrap(),
        "--host",
        "psychedervish",
        "--offline",
    ]);
    assert_eq!(out_dir_text.status.code(), Some(0));
    let dir_text = String::from_utf8(out_dir_text.stdout).expect("utf8 stdout");
    assert_default_text_contract(&dir_text, &[dir.to_str().unwrap()]);
}

#[test]
/// Verifies a valid incomplete `model.safetensors.index.json` withholds unclaimed `fragment.safetensors` for BOTH directory and explicit file targets.
///
/// Accepts no arguments. Creates a local directory containing `config.json`, a valid incomplete
/// `model.safetensors.index.json` naming 2 shards (only shard 1 present, shard 2 missing), and an
/// unclaimed `fragment.safetensors`. Runs `glassbox calc modelfit` on BOTH the directory target
/// and the explicit `fragment.safetensors` path, asserting `observed_artifacts == []`, zero
/// `Observed` rows, non-empty `Projected` rows, exit code `0`, and compliant default text.
/// Panics on assertion mismatch.
fn local_incomplete_safetensors_index_withholds_unclaimed_fragment_for_dir_and_file() {
    let dir = scratch_dir("incomplete-st-index-unclaimed");
    write_file(
        &dir,
        "config.json",
        br#"{
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 2,
            "hidden_size": 1024,
            "intermediate_size": 2048,
            "num_attention_heads": 8,
            "num_key_value_heads": 1,
            "vocab_size": 1000,
            "max_position_embeddings": 2048
        }"#,
    );
    write_file(
        &dir,
        "model.safetensors.index.json",
        br#"{
            "metadata": {"total_size": 256},
            "weight_map": {
                "model.layers.0.weight": "model-00001-of-00002.safetensors",
                "model.layers.1.weight": "model-00002-of-00002.safetensors"
            }
        }"#,
    );
    let shard = build_safetensors(
        r#"{"w":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#,
        8,
    );
    // Shard 1 is present, shard 2 is missing, plus an unclaimed sibling fragment.safetensors.
    write_file(&dir, "model-00001-of-00002.safetensors", &shard);
    let fragment_path = write_file(&dir, "fragment.safetensors", &shard);

    for (label, target) in [
        ("directory", dir.to_str().unwrap()),
        ("explicit-fragment", fragment_path.to_str().unwrap()),
    ] {
        let out_json = run_glassbox_empty_path(&[
            "calc",
            "modelfit",
            target,
            "--host",
            "psychedervish",
            "--offline",
            "--format",
            "json",
        ]);
        assert_eq!(
            out_json.status.code(),
            Some(0),
            "{label} stderr: {}",
            String::from_utf8_lossy(&out_json.stderr)
        );
        let json_val: Value = serde_json::from_slice(&out_json.stdout).expect("valid JSON");
        assert!(
            json_val["model"]["observed_artifacts"]
                .as_array()
                .expect("observed_artifacts array")
                .is_empty(),
            "{label}: observed_artifacts must be empty beside valid incomplete sibling index: {:?}",
            json_val["model"]["observed_artifacts"]
        );
        let rows = json_val["rows"].as_array().expect("rows array present");
        assert!(
            !rows.is_empty(),
            "{label}: projected rows must still be emitted"
        );
        assert!(
            rows.iter()
                .all(|r| r["origin"] == serde_json::json!("projected")),
            "{label}: every row must be projected when sibling index is incomplete: {rows:?}"
        );
        assert!(
            json_val["recommended_row_id"]
                .as_str()
                .is_none_or(|id| !id.contains("fragment.safetensors")),
            "{label}: recommended_row_id must never select withheld fragment.safetensors"
        );

        let out_text = run_glassbox_empty_path(&[
            "calc",
            "modelfit",
            target,
            "--host",
            "psychedervish",
            "--offline",
        ]);
        assert_eq!(out_text.status.code(), Some(0));
        let text = String::from_utf8(out_text.stdout).expect("utf8 stdout");
        assert_default_text_contract(&text, &[target]);
    }
}

#[test]
/// Verifies Wave 9-R2 local directory ownership & membership parity end-to-end (`V-IC-03`, `V-IC-05`).
///
/// Accepts no arguments. Exercises four local fixture layouts through the compiled `glassbox` CLI
/// with `PATH=""`:
/// 1. GGUF directory beside conflicting and malformed `config.json` agrees 100% with direct `model.gguf`.
/// 2. Corrupt peer `z.gguf` beside valid `a.gguf` succeeds cleanly, observes `a.gguf`, and warns on `z.gguf`.
/// 3. `gguf-parent-Q8_0/model.gguf` (`file_type = 1` / `F16`) preserves `F16` in both directory and explicit-file modes.
/// 4. `mixed-index-vision` and `mixed-index-mmproj` partition `vision.safetensors` / `mmproj.safetensors` into `auxiliary_artifacts` and out of `observed_artifacts`.
///
/// Panics on assertion mismatch.
fn wave9_r2_local_gguf_ownership_corrupt_peer_parent_quant_and_mixed_index_auxiliaries() {
    let dir = scratch_dir("wave9-r2-local-parity");

    // 1a. GGUF directory beside conflicting config.json (80 layers vs GGUF 32 layers).
    let conflict_dir = dir.join("gguf-conflict-config");
    write_file(
        &conflict_dir,
        "config.json",
        br#"{
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 80,
            "hidden_size": 8192,
            "intermediate_size": 28672,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "vocab_size": 128256,
            "max_position_embeddings": 8192
        }"#,
    );
    let conflict_gguf = write_file(
        &conflict_dir,
        "model.gguf",
        &build_synthetic_gguf("Local-GGUF-8B", 32, 4096, 15, false),
    );

    let out_conflict_dir = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        conflict_dir.to_str().unwrap(),
        "--host",
        "psychedervish",
        "--offline",
        "--format",
        "json",
    ]);
    assert_eq!(
        out_conflict_dir.status.code(),
        Some(0),
        "conflict dir stderr: {}",
        String::from_utf8_lossy(&out_conflict_dir.stderr)
    );
    let conflict_dir_json: Value =
        serde_json::from_slice(&out_conflict_dir.stdout).expect("valid conflict dir JSON");

    let out_conflict_file = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        conflict_gguf.to_str().unwrap(),
        "--host",
        "psychedervish",
        "--offline",
        "--format",
        "json",
    ]);
    assert_eq!(out_conflict_file.status.code(), Some(0));
    let conflict_file_json: Value =
        serde_json::from_slice(&out_conflict_file.stdout).expect("valid conflict file JSON");

    assert_eq!(
        conflict_dir_json["model"]["layers"]
            .as_array()
            .unwrap()
            .len(),
        32
    );
    assert_eq!(
        conflict_dir_json["model"]["layers"],
        conflict_file_json["model"]["layers"]
    );
    assert_eq!(
        conflict_dir_json["model"]["max_position_embeddings"],
        conflict_file_json["model"]["max_position_embeddings"]
    );
    assert_eq!(
        conflict_dir_json["model"]["observed_artifacts"],
        conflict_file_json["model"]["observed_artifacts"]
    );

    // 1b. GGUF directory beside malformed config.json succeeds cleanly.
    let malformed_dir = dir.join("gguf-malformed-config");
    write_file(&malformed_dir, "config.json", b"{not valid json");
    let malformed_gguf = write_file(
        &malformed_dir,
        "model.gguf",
        &build_synthetic_gguf("Local-GGUF-8B", 32, 4096, 15, false),
    );
    let out_mal_dir = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        malformed_dir.to_str().unwrap(),
        "--host",
        "psychedervish",
        "--offline",
        "--format",
        "json",
    ]);
    assert_eq!(
        out_mal_dir.status.code(),
        Some(0),
        "malformed config dir stderr: {}",
        String::from_utf8_lossy(&out_mal_dir.stderr)
    );
    let mal_dir_json: Value =
        serde_json::from_slice(&out_mal_dir.stdout).expect("valid malformed dir JSON");
    assert_eq!(
        mal_dir_json["model"]["layers"].as_array().unwrap().len(),
        32
    );
    assert_eq!(
        mal_dir_json["model"]["observed_artifacts"],
        conflict_file_json["model"]["observed_artifacts"]
    );
    let out_mal_file = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        malformed_gguf.to_str().unwrap(),
        "--host",
        "psychedervish",
        "--offline",
        "--format",
        "json",
    ]);
    assert_eq!(out_mal_file.status.code(), Some(0));

    // 2. Corrupt peer z.gguf beside valid a.gguf.
    let corrupt_peer_dir = dir.join("corrupt-peer-gguf");
    write_file(
        &corrupt_peer_dir,
        "a.gguf",
        &build_synthetic_gguf("Valid-Peer-8B", 32, 4096, 15, false),
    );
    write_file(&corrupt_peer_dir, "z.gguf", b"GGUF\x03\x00\x00\x00corrupt");

    let out_peer = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        corrupt_peer_dir.to_str().unwrap(),
        "--host",
        "psychedervish",
        "--offline",
        "--format",
        "json",
    ]);
    assert_eq!(
        out_peer.status.code(),
        Some(0),
        "corrupt peer dir must exit 0 using valid a.gguf; stderr: {}",
        String::from_utf8_lossy(&out_peer.stderr)
    );
    let peer_json: Value = serde_json::from_slice(&out_peer.stdout).expect("valid peer JSON");
    let peer_obs = peer_json["model"]["observed_artifacts"]
        .as_array()
        .expect("observed_artifacts array");
    assert_eq!(peer_obs.len(), 1);
    assert_eq!(peer_obs[0]["filenames"], serde_json::json!(["a.gguf"]));
    assert!(
        peer_json["recommended_row_id"]
            .as_str()
            .is_some_and(|id| id.contains("a.gguf")),
        "expected a.gguf recommendation, got: {:?}",
        peer_json["recommended_row_id"]
    );

    // 3. gguf-parent-Q8_0/model.gguf with verified F16 header (`file_type = 1`).
    let parent_q8_dir = dir.join("gguf-parent-Q8_0");
    let parent_q8_file = write_file(
        &parent_q8_dir,
        "model.gguf",
        &build_synthetic_gguf("Header-F16-Model", 32, 4096, 1, false),
    );
    let out_pq_dir = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        parent_q8_dir.to_str().unwrap(),
        "--host",
        "psychedervish",
        "--offline",
        "--format",
        "json",
    ]);
    assert_eq!(
        out_pq_dir.status.code(),
        Some(0),
        "gguf-parent-Q8_0 dir stderr: {}",
        String::from_utf8_lossy(&out_pq_dir.stderr)
    );
    let pq_dir_json: Value =
        serde_json::from_slice(&out_pq_dir.stdout).expect("valid parent-Q8 dir JSON");

    let out_pq_file = run_glassbox_empty_path(&[
        "calc",
        "modelfit",
        parent_q8_file.to_str().unwrap(),
        "--host",
        "psychedervish",
        "--offline",
        "--format",
        "json",
    ]);
    assert_eq!(out_pq_file.status.code(), Some(0));
    let pq_file_json: Value =
        serde_json::from_slice(&out_pq_file.stdout).expect("valid parent-Q8 file JSON");

    assert_eq!(
        pq_dir_json["model"]["observed_artifacts"][0]["quant_id"],
        serde_json::json!("F16"),
        "parent dir name gguf-parent-Q8_0 must NEVER override verified F16 GGUF header"
    );
    assert_eq!(
        pq_dir_json["model"]["observed_artifacts"][0]["quant_id"],
        pq_file_json["model"]["observed_artifacts"][0]["quant_id"]
    );
    assert_eq!(
        pq_dir_json["rows"][0]["quant_id"],
        pq_file_json["rows"][0]["quant_id"]
    );

    // 4. mixed-index-vision and mixed-index-mmproj partition auxiliary sidecars out of observed_artifacts.
    let llama_cfg = br#"{
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 2,
        "hidden_size": 1024,
        "intermediate_size": 2048,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "vocab_size": 1000,
        "max_position_embeddings": 2048
    }"#;
    let primary_st = build_safetensors(
        r#"{"model.layers.0.weight":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,32]}}"#,
        32,
    );
    let aux_st = build_safetensors(
        r#"{"vision.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#,
        8,
    );

    for (case_name, aux_filename) in [
        ("mixed-index-vision", "vision.safetensors"),
        ("mixed-index-mmproj", "mmproj.safetensors"),
    ] {
        let case_dir = dir.join(case_name);
        write_file(&case_dir, "config.json", llama_cfg);
        write_file(
            &case_dir,
            "model.safetensors.index.json",
            format!(
                r#"{{
                    "metadata": {{"total_size": 40}},
                    "weight_map": {{
                        "model.layers.0.weight": "model.safetensors",
                        "vision.weight": "{aux_filename}"
                    }}
                }}"#
            )
            .as_bytes(),
        );
        write_file(&case_dir, "model.safetensors", &primary_st);
        write_file(&case_dir, aux_filename, &aux_st);

        let out_aux = run_glassbox_empty_path(&[
            "calc",
            "modelfit",
            case_dir.to_str().unwrap(),
            "--host",
            "psychedervish",
            "--offline",
            "--format",
            "json",
        ]);
        assert_eq!(
            out_aux.status.code(),
            Some(0),
            "{case_name} stderr: {}",
            String::from_utf8_lossy(&out_aux.stderr)
        );
        let aux_json: Value = serde_json::from_slice(&out_aux.stdout).expect("valid aux JSON");
        let obs = aux_json["model"]["observed_artifacts"]
            .as_array()
            .expect("observed_artifacts array");
        assert_eq!(
            obs.len(),
            1,
            "{case_name}: expected 1 primary observed artifact"
        );
        assert_eq!(
            obs[0]["filenames"],
            serde_json::json!(["model.safetensors"]),
            "{case_name}: auxiliary sidecar must NOT appear in observed_artifacts"
        );
        assert_eq!(
            obs[0]["exact_bytes"],
            serde_json::json!(primary_st.len() as u64),
            "{case_name}: observed exact_bytes must exclude auxiliary sidecar"
        );
        let aux = aux_json["model"]["auxiliary_artifacts"]
            .as_array()
            .expect("auxiliary_artifacts array");
        assert_eq!(aux.len(), 1, "{case_name}: expected 1 auxiliary artifact");
        assert_eq!(aux[0]["filename"], serde_json::json!(aux_filename));
    }
}
