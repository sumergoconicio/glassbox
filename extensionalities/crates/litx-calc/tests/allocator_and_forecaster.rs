//! Module: glassbox-calc integration tests for normalization, grouping, allocator, and forecaster.
//! File: tests/allocator_and_forecaster.rs.
//! Responsibility: Verify V-IC-04, V-IC-05, V-IC-06, and V-IC-07 invariants across dense, windowed, MoE, hybrid GDN/Mamba-2, MLA, TP2, and receipt-backed forecasts.

use glassbox_calc::{
    AllocatorModel, ArchitectureKind, ArtifactFormat, AttentionKind, AuxiliaryArtifact, CacheState,
    CalcError, CalibrationReceipt, CalibrationReceiptRegistry, ComputeCeilings, DecodeScope,
    EvidenceSource, FfnKind, ForecastInput, GeometryCompleteness, GpuRank, HardwareProfile,
    KV_BLOCK_TOKENS, KernelRegime, KvQuantFormat, LayerGeometry, MemoryTopology, ModelGeometry,
    NormalizeConfigRequest, ObservedArtifact, PROJECTION_REPORT_SCHEMA_VERSION, PlacementInput,
    ProbeConfidence, QuantSpec, RawFileEntry, RawGgufInput, ReceiptMetricDefinitions,
    ReportRequest, RowOrigin, TaskProfile, Verdict, WorkloadSpec, active_decode_weight_bytes,
    build_candidate_variants, build_projection_report, estimate_projected_weight_bytes,
    evaluate_placement, forecast_speed, forward_kv_bytes, group_file_tree,
    invert_context_piecewise, load_embedded_calibration_receipts, load_embedded_hardware_profiles,
    load_embedded_quant_catalog, moe_expected_unique_experts, normalize_from_gguf,
    normalize_from_hf_config, select_recommended_row,
};

const GIB: u64 = 1024 * 1024 * 1024;

/// Builds a compact dense GQA [`ModelGeometry`] (~8B class) via HF config normalization for reuse.
///
/// Accepts no arguments. Returns a validated dense [`ModelGeometry`]. Panics if normalization fails.
fn sample_dense_gqa_geometry() -> ModelGeometry {
    let cfg = serde_json::json!({
        "model_type": "llama",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "max_position_embeddings": 131072,
        "vocab_size": 128256,
        "tie_word_embeddings": false
    });
    normalize_from_hf_config(NormalizeConfigRequest {
        source_ref: "meta-llama/Llama-3.1-8B-Instruct",
        display_name: "Llama-3.1-8B-Instruct",
        config_json: cfg.to_string().as_bytes(),
        tokenizer_config_json: None,
        config_is_target_owned: true,
        observed_artifacts: Vec::new(),
        auxiliary_artifacts: Vec::new(),
    })
    .expect("dense GQA config normalizes cleanly")
}

/// Builds a Gemma 3/4 style VLM [`ModelGeometry`] with unwrapped `text_config` and windowed schedule.
///
/// Accepts no arguments. Returns a validated windowed [`ModelGeometry`]. Panics if normalization fails.
fn sample_gemma_windowed_geometry() -> ModelGeometry {
    let mut layer_types = Vec::new();
    for i in 0..36 {
        if (i + 1) % 6 == 0 {
            layer_types.push("full_attention");
        } else {
            layer_types.push("sliding_attention");
        }
    }
    let cfg = serde_json::json!({
        "model_type": "gemma3",
        "vision_config": { "hidden_size": 1152 },
        "text_config": {
            "model_type": "gemma3_text",
            "num_hidden_layers": 36,
            "hidden_size": 3840,
            "intermediate_size": 15360,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 256,
            "global_head_dim": 512,
            "sliding_window": 1024,
            "layer_types": layer_types,
            "max_position_embeddings": 131072,
            "vocab_size": 262144,
            "tie_word_embeddings": true
        }
    });
    normalize_from_hf_config(NormalizeConfigRequest {
        source_ref: "google/gemma-3-12b-it",
        display_name: "Gemma-3-12B-IT",
        config_json: cfg.to_string().as_bytes(),
        tokenizer_config_json: None,
        config_is_target_owned: true,
        observed_artifacts: Vec::new(),
        auxiliary_artifacts: Vec::new(),
    })
    .expect("Gemma VLM config normalizes cleanly")
}

/// Builds a Qwen-style MoE [`ModelGeometry`] (`E=128, K=8, shared=1`) via HF config normalization.
///
/// Accepts no arguments. Returns a validated MoE [`ModelGeometry`]. Panics if normalization fails.
fn sample_qwen_moe_geometry() -> ModelGeometry {
    let cfg = serde_json::json!({
        "model_type": "qwen3_moe",
        "num_hidden_layers": 48,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "moe_intermediate_size": 768,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "n_shared_experts": 1,
        "max_position_embeddings": 131072,
        "vocab_size": 151936
    });
    normalize_from_hf_config(NormalizeConfigRequest {
        source_ref: "Qwen/Qwen3-30B-A3B",
        display_name: "Qwen3-30B-A3B",
        config_json: cfg.to_string().as_bytes(),
        tokenizer_config_json: None,
        config_is_target_owned: true,
        observed_artifacts: Vec::new(),
        auxiliary_artifacts: Vec::new(),
    })
    .expect("Qwen MoE config normalizes cleanly")
}

/// Builds a Qwen hybrid GDN [`ModelGeometry`] with 3:1 linear GDN to full attention layers.
///
/// Accepts no arguments. Returns a validated hybrid GDN [`ModelGeometry`]. Panics on error.
fn sample_qwen_hybrid_gdn_geometry() -> ModelGeometry {
    let cfg = serde_json::json!({
        "model_type": "qwen3_next",
        "num_hidden_layers": 32,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "max_position_embeddings": 262144,
        "vocab_size": 151936
    });
    normalize_from_hf_config(NormalizeConfigRequest {
        source_ref: "Qwen/Qwen3-Next-Hybrid",
        display_name: "Qwen3-Next-Hybrid",
        config_json: cfg.to_string().as_bytes(),
        tokenizer_config_json: None,
        config_is_target_owned: true,
        observed_artifacts: Vec::new(),
        auxiliary_artifacts: Vec::new(),
    })
    .expect("Qwen hybrid GDN config normalizes cleanly")
}

/// Builds a DeepSeek MLA [`ModelGeometry`] (`kv_lora_rank=512`, `qk_rope_head_dim=64`).
///
/// Accepts no arguments. Returns a validated MLA [`ModelGeometry`]. Panics on error.
fn sample_deepseek_mla_geometry() -> ModelGeometry {
    let cfg = serde_json::json!({
        "model_type": "deepseek_v3",
        "num_hidden_layers": 61,
        "hidden_size": 7168,
        "intermediate_size": 18432,
        "moe_intermediate_size": 2048,
        "num_attention_heads": 128,
        "kv_lora_rank": 512,
        "q_lora_rank": 1536,
        "qk_rope_head_dim": 64,
        "qk_nope_head_dim": 128,
        "v_head_dim": 128,
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "n_shared_experts": 1,
        "first_k_dense_replace": 3,
        "max_position_embeddings": 163840,
        "vocab_size": 129280
    });
    normalize_from_hf_config(NormalizeConfigRequest {
        source_ref: "deepseek-ai/DeepSeek-V3",
        display_name: "DeepSeek-V3",
        config_json: cfg.to_string().as_bytes(),
        tokenizer_config_json: None,
        config_is_target_owned: true,
        observed_artifacts: Vec::new(),
        auxiliary_artifacts: Vec::new(),
    })
    .expect("DeepSeek MLA config normalizes cleanly")
}

/// Builds a Mamba-2 hybrid [`ModelGeometry`] with explicit `ssm_cfg` and `hybrid_override_pattern`.
///
/// Accepts no arguments. Returns a validated hybrid Mamba-2 [`ModelGeometry`]. Panics on error.
fn sample_mamba2_hybrid_geometry() -> ModelGeometry {
    let cfg = serde_json::json!({
        "model_type": "nemotron_h",
        "num_hidden_layers": 8,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "hybrid_override_pattern": "MMM*MMM*",
        "ssm_cfg": {
            "d_inner": 8192,
            "d_state": 128,
            "d_conv": 4,
            "ngroups": 8
        },
        "max_position_embeddings": 131072,
        "vocab_size": 131072
    });
    normalize_from_hf_config(NormalizeConfigRequest {
        source_ref: "nvidia/Nemotron-H-Test",
        display_name: "Nemotron-H-Test",
        config_json: cfg.to_string().as_bytes(),
        tokenizer_config_json: None,
        config_is_target_owned: true,
        observed_artifacts: Vec::new(),
        auxiliary_artifacts: Vec::new(),
    })
    .expect("Mamba-2 hybrid config normalizes cleanly")
}

#[test]
/// Verifies HF config and GGUF normalization across dense, Gemma VLM, Qwen MoE, Qwen GDN, MLA, Mamba-2, and reasoning markers.
///
/// Accepts no arguments. Returns `()` after asserting layer counts, exact GDN/Mamba state formulas,
/// reasoning marker provenance, and error handling on incomplete configs. Panics on mismatch.
fn normalize_architectures_and_reasoning_markers() {
    // 1. Dense GQA & GGUF parity
    let dense_hf = sample_dense_gqa_geometry();
    assert_eq!(dense_hf.num_layers(), 32);
    assert_eq!(dense_hf.full_attention_layers(), 32);
    assert_eq!(
        dense_hf.architecture_kind(),
        ArchitectureKind::FullAttention
    );
    assert_eq!(dense_hf.fit_completeness, GeometryCompleteness::Exact);
    assert_eq!(dense_hf.is_reasoning_model, None);

    let gguf_input = RawGgufInput {
        architecture: Some("llama".to_string()),
        name: Some("Llama-3.1-8B-Thinking-FakeName".to_string()),
        file_type: Some(15),
        vocab_size: Some(128_256),
        chat_template_has_thinking: false,
        block_count: Some(32),
        embedding_length: Some(4096),
        context_length: Some(131_072),
        feed_forward_length: Some(14_336),
        attention_head_count: Some(32),
        attention_head_count_kv: Some(8),
        attention_key_length: Some(128),
        attention_value_length: Some(128),
        total_elements: Some(8_030_261_248),
        ..RawGgufInput::default()
    };
    let dense_gguf = normalize_from_gguf(
        "/models/Llama-3.1-8B-R1-Thinking.gguf",
        "Llama-3.1-8B-R1-Thinking",
        &gguf_input,
        Vec::new(),
        Vec::new(),
    )
    .expect("GGUF dense normalizes cleanly");
    assert_eq!(dense_gguf.layers, dense_hf.layers);
    assert_eq!(dense_gguf.total_params, 8_030_261_248);
    // Filename substring "Thinking"/"R1" must NEVER mark a model as reasoning without explicit metadata.
    assert_eq!(dense_gguf.is_reasoning_model, None);

    // 2. Gemma VLM text_config unwrap & global_head_dim
    let gemma = sample_gemma_windowed_geometry();
    assert_eq!(gemma.full_attention_layers(), 6);
    assert_eq!(gemma.sliding_window_layers(), 30);
    assert!(matches!(
        gemma.layers[0].attention,
        AttentionKind::SlidingWindow {
            head_dim_k: 256,
            window_size: 1024,
            ..
        }
    ));
    assert!(matches!(
        gemma.layers[5].attention,
        AttentionKind::FullGqa {
            head_dim_k: 512,
            head_dim_v: 512,
            ..
        }
    ));

    // 3. Qwen MoE
    let qwen_moe = sample_qwen_moe_geometry();
    assert!(qwen_moe.is_moe());
    assert!(qwen_moe.active_params.expect("MoE active_params") < qwen_moe.total_params);

    // 4. Qwen hybrid GDN: conv = 2*16*128 + 32*128 = 8192, state = 32*128*128 = 524288
    let gdn = sample_qwen_hybrid_gdn_geometry();
    assert_eq!(gdn.full_attention_layers(), 8);
    assert_eq!(gdn.recurrent_ssm_layers(), 24);
    assert_eq!(gdn.architecture_kind(), ArchitectureKind::HybridSsm);
    assert_eq!(
        gdn.layers[0].attention,
        AttentionKind::Recurrent {
            conv_channels: 8_192,
            conv_kernel: 4,
            state_elements: 524_288,
            state_dtype_bytes: 4,
        }
    );

    // 5. DeepSeek MLA
    let mla = sample_deepseek_mla_geometry();
    assert_eq!(mla.mla_layers(), 61);
    assert_eq!(mla.architecture_kind(), ArchitectureKind::Mla);
    assert!(matches!(mla.layers[0].ffn, FfnKind::Dense));
    assert!(matches!(
        mla.layers[3].ffn,
        FfnKind::MoE {
            num_experts: 256,
            top_k: 8,
            shared_experts: 1,
            ..
        }
    ));

    // 6. Mamba-2 hybrid: conv = 8192 + 2*8*128 = 10240, state = 8192*128 = 1048576
    let mamba = sample_mamba2_hybrid_geometry();
    assert_eq!(mamba.recurrent_ssm_layers(), 6);
    assert_eq!(mamba.full_attention_layers(), 2);
    assert_eq!(
        mamba.layers[0].attention,
        AttentionKind::Recurrent {
            conv_channels: 10_240,
            conv_kernel: 4,
            state_elements: 1_048_576,
            state_dtype_bytes: 4,
        }
    );

    // 7. Explicit reasoning marker in tokenizer_config.json
    let cfg = serde_json::json!({
        "model_type": "qwen3",
        "num_hidden_layers": 28,
        "hidden_size": 3072,
        "intermediate_size": 9216,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "max_position_embeddings": 65536
    });
    let tok_cfg = serde_json::json!({
        "chat_template": "{% if enable_thinking %}<think>\n{% endif %}"
    });
    let reasoning = normalize_from_hf_config(NormalizeConfigRequest {
        source_ref: "org/plain-name-model",
        display_name: "Plain Name",
        config_json: cfg.to_string().as_bytes(),
        tokenizer_config_json: Some(tok_cfg.to_string().as_bytes()),
        config_is_target_owned: true,
        observed_artifacts: Vec::new(),
        auxiliary_artifacts: Vec::new(),
    })
    .expect("reasoning config normalizes");
    assert_eq!(reasoning.is_reasoning_model, Some(true));
    assert!(reasoning.reasoning_evidence.is_some());

    // 8. Missing mandatory geometry fails cleanly with InsufficientGeometry
    let broken = normalize_from_hf_config(NormalizeConfigRequest {
        source_ref: "org/broken",
        display_name: "Broken",
        config_json: br#"{"model_type":"llama"}"#,
        tokenizer_config_json: None,
        config_is_target_owned: true,
        observed_artifacts: Vec::new(),
        auxiliary_artifacts: Vec::new(),
    });
    assert!(matches!(
        broken,
        Err(CalcError::InsufficientGeometry { .. })
    ));
}

#[test]
/// Verifies auxiliary separation, complete vs. incomplete shard grouping, single-counted scales, and row recommendation (`V-IC-05`).
///
/// Accepts no arguments. Returns `()` after checking shard completeness, aux exclusion, scale
/// single-counting, and recommendation ranking. Panics on mismatch.
fn variants_grouping_single_counted_scales_and_recommendation() {
    let files = vec![
        RawFileEntry {
            filename: "mmproj-model-f16.gguf".to_string(),
            bytes: 800_000_000,
        },
        RawFileEntry {
            filename: "draft-mtp-head.gguf".to_string(),
            bytes: 300_000_000,
        },
        RawFileEntry {
            filename: "lora-adapter.safetensors".to_string(),
            bytes: 50_000_000,
        },
        // Complete 2-shard GGUF group
        RawFileEntry {
            filename: "model-Q4_K_M-00001-of-00002.gguf".to_string(),
            bytes: 2_500_000_000,
        },
        RawFileEntry {
            filename: "model-Q4_K_M-00002-of-00002.gguf".to_string(),
            bytes: 2_300_000_000,
        },
        // Incomplete 3-shard GGUF group (missing shard 2)
        RawFileEntry {
            filename: "model-Q8_0-00001-of-00003.gguf".to_string(),
            bytes: 3_000_000_000,
        },
        RawFileEntry {
            filename: "model-Q8_0-00003-of-00003.gguf".to_string(),
            bytes: 3_000_000_000,
        },
        // Non-weight metadata ignored
        RawFileEntry {
            filename: "README.md".to_string(),
            bytes: 4096,
        },
    ];

    let grouped = group_file_tree(&files, None);
    assert_eq!(grouped.auxiliaries.len(), 3);
    assert!(grouped.auxiliaries.iter().any(|a| a.kind == "mmproj"));
    assert!(grouped.auxiliaries.iter().any(|a| a.kind == "draft"));
    assert!(grouped.auxiliaries.iter().any(|a| a.kind == "lora"));
    // Only the complete Q4_K_M shard group appears in observed primary rows.
    assert_eq!(grouped.observed.len(), 1);
    assert_eq!(grouped.observed[0].quant_id.as_deref(), Some("Q4_K_M"));
    assert_eq!(grouped.observed[0].exact_bytes, 4_800_000_000);
    assert_eq!(grouped.observed[0].shard_count, 2);
    assert!(grouped.observed[0].is_sharded);
    assert!(
        grouped
            .warnings
            .iter()
            .any(|w| w.contains("Incomplete gguf shard group")),
        "missing shard warning must be emitted"
    );

    // Single-counted scales: includes_scales == true must NOT add external scale overhead.
    let geom = sample_dense_gqa_geometry();
    let included_spec = QuantSpec {
        quant_id: "Q8_0".to_string(),
        display_name: "Q8_0".to_string(),
        effective_bits_per_weight: 8.5,
        includes_scales: true,
        external_scale_overhead_fraction: 0.0,
        kernel_regime: KernelRegime::GpuBandwidthBound,
        unquantized_keep_bf16_fraction: None,
        priority_rank: 35,
        hardware_requirement: None,
        trade_off_note: "8-bit block quantization.".to_string(),
    };
    let external_spec = QuantSpec {
        quant_id: "FP8".to_string(),
        display_name: "FP8".to_string(),
        effective_bits_per_weight: 8.0,
        includes_scales: false,
        external_scale_overhead_fraction: 0.02,
        kernel_regime: KernelRegime::GpuBandwidthBound,
        unquantized_keep_bf16_fraction: None,
        priority_rank: 20,
        hardware_requirement: Some("FP8".to_string()),
        trade_off_note: "8-bit float with external scales.".to_string(),
    };
    let bytes_incl = estimate_projected_weight_bytes(&geom, &included_spec).unwrap();
    let bytes_ext = estimate_projected_weight_bytes(&geom, &external_spec).unwrap();
    let expected_incl = ((geom.total_params as f64) * 8.5 / 8.0).ceil() as u64;
    let expected_ext = ((geom.total_params as f64) * 8.16 / 8.0).ceil() as u64;
    assert_eq!(bytes_incl, expected_incl);
    assert_eq!(bytes_ext, expected_ext);

    // Projected tiers on a Blackwell FP8/NVFP4 host include FP8 and NVFP4; Apple Silicon skips them.
    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let gb1 = hosts.find("glytchbot-1").unwrap();
    let mac = hosts.find("psychedervish").unwrap();
    let gb1_variants = build_candidate_variants(&geom, &catalog, gb1, false);
    let mac_variants = build_candidate_variants(&geom, &catalog, mac, false);
    assert!(gb1_variants.iter().any(|v| v.quant.quant_id == "NVFP4"));
    assert!(gb1_variants.iter().any(|v| v.quant.quant_id == "FP8"));
    assert!(!mac_variants.iter().any(|v| v.quant.quant_id == "NVFP4"));
    assert!(!mac_variants.iter().any(|v| v.quant.quant_id == "FP8"));
}

#[test]
/// Verifies Gemma windowed KV scaling (`Q=1, 4`), unified vs. partitioned slots, vLLM no-offload, MLX 36/64 KV, and piecewise-linear inversion (`V-IC-04`).
///
/// Accepts no arguments. Returns `()` after testing all four allocators and inversion accuracy to
/// within 1 block (`16` tokens). Panics on mismatch.
fn allocator_matrix_windowed_partitioned_vllm_mlx_and_piecewise_inversion() {
    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let q4 = catalog.find("Q4_K_M").unwrap();

    // 1. Gemma 3/4 sliding-window KV scales by Q * min(ctx, S_win)
    let gemma = sample_gemma_windowed_geometry();
    let kv_q1_short = forward_kv_bytes(&gemma.layers, KvQuantFormat::Q8_0, 512, 1).unwrap();
    let kv_q1_long = forward_kv_bytes(&gemma.layers, KvQuantFormat::Q8_0, 32_768, 1).unwrap();
    let kv_q4_long = forward_kv_bytes(&gemma.layers, KvQuantFormat::Q8_0, 32_768, 4).unwrap();
    assert_eq!(kv_q4_long, kv_q1_long * 4);
    // Sliding layers cap at window=1024, so 32K KV is much smaller than 64x 512-token KV!
    assert!(kv_q1_long < kv_q1_short * 32);

    // 2. Exact piecewise-linear context inversion matches forward KV check within 1 block (16 tokens)
    for &budget_mib in &[64_u64, 256, 1024, 4096] {
        let budget = budget_mib * 1024 * 1024;
        for &q in &[1_u32, 4] {
            let inv_ctx = invert_context_piecewise(
                &gemma.layers,
                KvQuantFormat::Q8_0,
                budget,
                q,
                gemma.max_position_embeddings,
            )
            .unwrap();
            let used = forward_kv_bytes(&gemma.layers, KvQuantFormat::Q8_0, inv_ctx, q).unwrap();
            assert!(
                used <= budget,
                "inverted ctx ({inv_ctx}) exceeded budget ({used} > {budget})"
            );
            if inv_ctx < gemma.max_position_embeddings {
                let next_block_ctx = inv_ctx + KV_BLOCK_TOKENS;
                let next_used =
                    forward_kv_bytes(&gemma.layers, KvQuantFormat::Q8_0, next_block_ctx, q)
                        .unwrap();
                assert!(
                    next_used > budget,
                    "inverted ctx ({inv_ctx}) left more than 1 block unused ({next_used} <= {budget})"
                );
            }
        }
    }

    // 3. LlamaCppUnified vs LlamaCppPartitioned at Q = 4 on Psychedervish
    let mac = hosts.find("psychedervish").unwrap();
    let dense = sample_dense_gqa_geometry();
    let w_bytes = 5 * GIB;
    let wl_q4 = WorkloadSpec {
        target_ctx: 16_384,
        concurrency: 4,
        kv_quant: KvQuantFormat::Q8_0,
        ..WorkloadSpec::default()
    };
    let unified_plan = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &wl_q4,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let part_plan = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &wl_q4,
        host: mac,
        allocator: AllocatorModel::LlamaCppPartitioned,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    assert!(
        unified_plan.max_single_request_ctx > unified_plan.guaranteed_ctx_at_concurrency,
        "shared unified KV pool allows 1 request to exceed per-slot Q=4 guarantee"
    );
    assert_eq!(
        part_plan.max_single_request_ctx, part_plan.guaranteed_ctx_at_concurrency,
        "partitioned KV pool strictly bounds single request to 1/Q slot"
    );

    // 4. VllmPaged: 0.90 ceiling applied once, container/graph headroom charged, ZERO RAM offload -> DoesNotFit
    let rtx4060 = hosts.find("rtx-4060-8g").unwrap();
    let big_w = 12 * GIB; // Exceeds 8 GiB VRAM, fits in 32 GiB host RAM
    let wl_q1 = WorkloadSpec {
        target_ctx: 8_192,
        concurrency: 1,
        kv_quant: KvQuantFormat::Fp8,
        ..WorkloadSpec::default()
    };
    let vllm_overflow = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &wl_q1,
        host: rtx4060,
        allocator: AllocatorModel::VllmPaged,
        resident_weight_bytes: big_w,
        aux_bytes: 0,
        disk_footprint_bytes: big_w,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    assert_eq!(vllm_overflow.verdict, Verdict::DoesNotFit);
    assert!(vllm_overflow.gpu_pools[0].graph_bytes >= GIB);
    assert!(vllm_overflow.gpu_pools[0].capture_scratch_bytes > 0);
    // rtx-4060-8g vram_usable_bytes is already 90% of 8 GiB; must NOT be double-cut to 81%!
    assert_eq!(
        vllm_overflow.gpu_pools[0].usable_bytes,
        rtx4060.total_gpu_usable_bytes().unwrap()
    );

    // 5. MlxUnified uses 36/64 affine KV bytes (smaller KV than F16 and Q8_0)
    let mlx_wl = WorkloadSpec {
        target_ctx: 32_768,
        concurrency: 1,
        kv_quant: KvQuantFormat::MlxAffine4BitG64,
        ..WorkloadSpec::default()
    };
    let mlx_plan = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &mlx_wl,
        host: mac,
        allocator: AllocatorModel::MlxUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    assert_eq!(mlx_plan.verdict, Verdict::Fits);
    let f16_kv = forward_kv_bytes(&dense.layers, KvQuantFormat::F16, 32_768, 1).unwrap();
    let mlx_kv = mlx_plan.unified_pool.as_ref().unwrap().kv_cache_bytes;
    assert!(mlx_kv < f16_kv / 3);

    // 6. Pure recurrent/SSM layers saturate to max_position_embeddings & separate speculative/checkpoint copies
    let pure_ssm = ModelGeometry {
        layers: (0..8)
            .map(|i| LayerGeometry {
                layer_index: i,
                attention: AttentionKind::Recurrent {
                    conv_channels: 4096,
                    conv_kernel: 4,
                    state_elements: 262_144,
                    state_dtype_bytes: 4,
                },
                ffn: FfnKind::Dense,
            })
            .collect(),
        ..dense.clone()
    };
    let ssm_base_wl = WorkloadSpec {
        target_ctx: 200_000, // exceeds 131_072 max -> capped cleanly
        concurrency: 2,
        kv_quant: KvQuantFormat::Q8_0,
        ..WorkloadSpec::default()
    };
    let ssm_branch_wl = WorkloadSpec {
        enable_speculative: true,
        speculative_extra_state_copies: 2,
        retained_checkpoints_per_seq: 1,
        ..ssm_base_wl.clone()
    };
    let ssm_base = evaluate_placement(&PlacementInput {
        geometry: &pure_ssm,
        quant: q4,
        workload: &ssm_base_wl,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let ssm_branch = evaluate_placement(&PlacementInput {
        geometry: &pure_ssm,
        quant: q4,
        workload: &ssm_branch_wl,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    assert_eq!(
        ssm_base.max_single_request_ctx,
        pure_ssm.max_position_embeddings
    );
    assert_eq!(
        ssm_base.guaranteed_ctx_at_concurrency,
        pure_ssm.max_position_embeddings
    );
    // Live=2 vs Live=2 + Spec=4 + Checkpoints=2 = 8 copies (4x recurrent state bytes)
    assert_eq!(
        ssm_branch
            .unified_pool
            .as_ref()
            .unwrap()
            .recurrent_state_bytes,
        ssm_base
            .unified_pool
            .as_ref()
            .unwrap()
            .recurrent_state_bytes
            * 4
    );
}

#[test]
/// Verifies discrete suffix-layer RAM offload, `--no-mmap` opt-in duplication, NVMe disk vs. fetch separation, and TP2 placement (`V-IC-05`).
///
/// Accepts no arguments. Returns `()` after asserting offload ratio, mmap zero-by-default vs. opt-in,
/// disk/fetch separation, and TP2 replicated embeddings. Panics on mismatch.
fn discrete_offload_no_mmap_nvme_separation_and_tp2() {
    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let q4 = catalog.find("Q4_K_M").unwrap();
    let dense = sample_dense_gqa_geometry();
    let rtx4060 = hosts.find("rtx-4060-8g").unwrap();

    // 12 GiB weights on 8 GiB VRAM + 32 GiB host RAM -> LlamaCppUnified offloads suffix layers cleanly
    let w_bytes = 12 * GIB;
    let wl = WorkloadSpec {
        target_ctx: 8_192,
        concurrency: 1,
        kv_quant: KvQuantFormat::Q8_0,
        ..WorkloadSpec::default()
    };
    let offload = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &wl,
        host: rtx4060,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    assert_eq!(offload.verdict, Verdict::RamOffloadSlow);
    assert!(offload.gpu_layers_offloaded > 0 && offload.gpu_layers_offloaded < dense.num_layers());
    assert!(offload.alpha_gpu > 0.0 && offload.alpha_gpu < 1.0);
    assert!(offload.gpu_pools[0].headroom_bytes >= 0);
    assert!(offload.host_ram.as_ref().unwrap().headroom_bytes >= 0);
    assert_eq!(offload.nvme_disk_footprint_bytes, w_bytes);
    assert_eq!(offload.nvme_inference_fetch_bytes_per_step, 0);

    // --no-mmap opt-in duplication: 0 by default, charged strictly when enabled
    let mac = hosts.find("psychedervish").unwrap();
    let small_w = 18 * GIB;
    let default_plan = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &wl,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: small_w,
        aux_bytes: 0,
        disk_footprint_bytes: small_w,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    assert_eq!(
        default_plan
            .unified_pool
            .as_ref()
            .unwrap()
            .mmap_duplication_bytes,
        0
    );
    assert_eq!(default_plan.verdict, Verdict::Fits);

    let no_mmap_wl = WorkloadSpec {
        mmap_duplication_case: true,
        ..wl.clone()
    };
    let no_mmap_plan = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &no_mmap_wl,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: small_w,
        aux_bytes: 0,
        disk_footprint_bytes: small_w,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let no_mmap_pool = no_mmap_plan.unified_pool.as_ref().unwrap();
    assert_eq!(no_mmap_pool.mmap_duplication_bytes, small_w);
    assert!(no_mmap_pool.startup_peak_bytes > no_mmap_pool.serving_peak_bytes);

    // TP2 placement on glytchbot-tp2 shards weights across 2 ranks and tracks replicated embeddings + comm
    let tp2 = hosts.find("glytchbot-tp2").unwrap();
    let mla = sample_deepseek_mla_geometry();
    let tp2_w = 150 * GIB;
    let tp2_plan = evaluate_placement(&PlacementInput {
        geometry: &mla,
        quant: catalog.find("NVFP4").unwrap(),
        workload: &WorkloadSpec {
            target_ctx: 32_768,
            concurrency: 2,
            kv_quant: KvQuantFormat::Fp8,
            ..WorkloadSpec::default()
        },
        host: tp2,
        allocator: AllocatorModel::VllmPaged,
        resident_weight_bytes: tp2_w,
        aux_bytes: 0,
        disk_footprint_bytes: tp2_w,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    assert_eq!(tp2_plan.gpu_pools.len(), 2);
    assert!(tp2_plan.host_ram.is_none());
    assert!(tp2_plan.gpu_pools[0].replicated_tensor_bytes > 0);
    assert!(tp2_plan.gpu_pools[0].comm_bytes > 0);
    assert_eq!(tp2_plan.verdict, Verdict::Fits);
}

#[test]
/// Verifies MoE `U(Q)` scaling, Path A receipt exact & log-linear interpolation, Path B regimes, and reasoning TTVT (`V-IC-06`, `V-IC-07`).
///
/// Accepts no arguments. Returns `()` after asserting coupon-collector scaling, Path A exact/bracket
/// accuracy and Theoretical cap, Path B no-double-derating, Q1_0 low-bit compute bound, NVMe cap,
/// unknown bandwidth degradation, and reasoning `ttft_ms < ttvt_ms`. Panics on mismatch.
fn forecaster_moe_path_a_path_b_and_reasoning() {
    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let empty_receipts = load_embedded_calibration_receipts().unwrap();
    assert!(empty_receipts.receipts.is_empty());

    // 1. MoE coupon-collector scaling U(Q) = E * (1 - (1 - K/E)^Q)
    let u1 = moe_expected_unique_experts(128, 8, 1);
    let u4 = moe_expected_unique_experts(128, 8, 4);
    let u16 = moe_expected_unique_experts(128, 8, 16);
    assert!((u1 - 8.0).abs() < 1e-9);
    assert!(u4 > u1 && u4 < 32.0);
    assert!(u16 > u4 && u16 < 128.0);

    let qwen_moe = sample_qwen_moe_geometry();
    let moe_bytes = 18 * GIB;
    let w_q1 = active_decode_weight_bytes(&qwen_moe, moe_bytes, 1);
    let w_q8 = active_decode_weight_bytes(&qwen_moe, moe_bytes, 8);
    assert!(w_q1 < (moe_bytes as f64) * 0.25);
    assert!(w_q8 > w_q1 && w_q8 < (moe_bytes as f64));

    // 2. Path A synthetic receipt exact match (with Aggregate decode normalization) & log-linear bracket
    let mac = hosts.find("psychedervish").unwrap();
    let dense = sample_dense_gqa_geometry();
    let q4 = catalog.find("Q4_K_M").unwrap();
    let w_bytes = 5 * GIB;

    let synth_receipts = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![
            CalibrationReceipt {
                receipt_id: "rcpt-4k".to_string(),
                source_ref: "bench/synth-4k.json".to_string(),
                run_id: "run-4k".to_string(),
                pp_run_id: None,
                tg_run_id: None,
                host_profile_id: "psychedervish".to_string(),
                engine: "llamacpp".to_string(),
                engine_version: "b5000".to_string(),
                model_family: "llama".to_string(),
                architecture_kind: ArchitectureKind::FullAttention,
                quant: "Q4_K_M".to_string(),
                effective_flags: vec![
                    "--kv-unified".to_string(),
                    "--cache-type-k q8_0".to_string(),
                    "--cache-type-v q8_0".to_string(),
                ],
                prompt_tokens: 4_096,
                gen_tokens: 512,
                concurrency: 2,
                cache_state: CacheState::Cold,
                metric_definitions: ReceiptMetricDefinitions {
                    decode_scope: DecodeScope::Aggregate,
                    ttft_definition: "prompt_eval_ms + first_decode_ms".to_string(),
                    ttvt_definition: None,
                },
                pp_tok_s: 500.0,
                tg_tok_s: 60.0, // Aggregate across Q=2 -> 30.0 per-seq!
                ttft_ms: Some(8200.0),
                ttvt_ms: None,
                startup_peak_mib: None,
                serving_peak_mib: None,
            },
            CalibrationReceipt {
                receipt_id: "rcpt-16k".to_string(),
                source_ref: "bench/synth-16k.json".to_string(),
                run_id: "run-16k".to_string(),
                pp_run_id: None,
                tg_run_id: None,
                host_profile_id: "psychedervish".to_string(),
                engine: "llamacpp".to_string(),
                engine_version: "b5000".to_string(),
                model_family: "llama".to_string(),
                architecture_kind: ArchitectureKind::FullAttention,
                quant: "Q4_K_M".to_string(),
                effective_flags: vec![
                    "--kv-unified".to_string(),
                    "--cache-type-k q8_0".to_string(),
                    "--cache-type-v q8_0".to_string(),
                ],
                prompt_tokens: 16_384,
                gen_tokens: 512,
                concurrency: 2,
                cache_state: CacheState::Cold,
                metric_definitions: ReceiptMetricDefinitions {
                    decode_scope: DecodeScope::Aggregate,
                    ttft_definition: "prompt_eval_ms + first_decode_ms".to_string(),
                    ttvt_definition: None,
                },
                pp_tok_s: 400.0,
                tg_tok_s: 40.0, // Aggregate across Q=2 -> 20.0 per-seq (same comparable cohort)
                ttft_ms: None,
                ttvt_ms: None,
                startup_peak_mib: None,
                serving_peak_mib: None,
            },
        ],
    };

    // Exact match at 4096, Q=2
    let wl_exact = WorkloadSpec {
        target_ctx: 4_096,
        concurrency: 2,
        kv_quant: KvQuantFormat::Q8_0,
        ..WorkloadSpec::default()
    };
    let exact_place = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &wl_exact,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let exact_fc = forecast_speed(&ForecastInput {
        geometry: &dense,
        quant: q4,
        workload: &wl_exact,
        host: mac,
        placement: &exact_place,
        receipts: &synth_receipts,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(exact_fc.evidence_source, EvidenceSource::MeasuredMatch);
    assert_eq!(exact_fc.receipt_ids, vec!["rcpt-4k".to_string()]);
    let exact_est = exact_fc.estimated_per_seq_tok_s.unwrap();
    let exact_theo = exact_fc.theoretical_per_seq_tok_s.unwrap();
    assert!(exact_est.low_tok_s <= 30.0 && exact_est.high_tok_s >= 30.0);
    assert!(exact_est.high_tok_s <= exact_theo);

    // Midpoint log-linear bracket at 10_240 (t = 0.5 between 4_096 and 16_384 -> sqrt(30*20) = 24.4949)
    let wl_mid = WorkloadSpec {
        target_ctx: 10_240,
        concurrency: 2,
        kv_quant: KvQuantFormat::Q8_0,
        ..WorkloadSpec::default()
    };
    let mid_place = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &wl_mid,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let mid_fc = forecast_speed(&ForecastInput {
        geometry: &dense,
        quant: q4,
        workload: &wl_mid,
        host: mac,
        placement: &mid_place,
        receipts: &synth_receipts,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(mid_fc.evidence_source, EvidenceSource::Interpolated);
    assert_eq!(
        mid_fc.receipt_ids,
        vec!["rcpt-4k".to_string(), "rcpt-16k".to_string()]
    );
    let expected_mid = (30.0_f64 * 20.0_f64).sqrt();
    let mid_est = mid_fc.estimated_per_seq_tok_s.unwrap();
    assert!(mid_est.low_tok_s <= expected_mid && mid_est.high_tok_s >= expected_mid);
    assert!(mid_est.high_tok_s <= mid_fc.theoretical_per_seq_tok_s.unwrap());

    // Extrapolation outside bracket (32_768 > 16_384) must fall back to Path B RegimeEstimated!
    let wl_extrap = WorkloadSpec {
        target_ctx: 32_768,
        concurrency: 2,
        kv_quant: KvQuantFormat::Q8_0,
        ..WorkloadSpec::default()
    };
    let extrap_place = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &wl_extrap,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let extrap_fc = forecast_speed(&ForecastInput {
        geometry: &dense,
        quant: q4,
        workload: &wl_extrap,
        host: mac,
        placement: &extrap_place,
        receipts: &synth_receipts,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(extrap_fc.evidence_source, EvidenceSource::RegimeEstimated);
    assert!(extrap_fc.receipt_ids.is_empty());

    // 3. Path B no-double-derating when sustained_bw_gb_s is provided vs peak-only host
    let mut peak_only_mac = mac.clone();
    if let MemoryTopology::Unified {
        ref mut sustained_bw_gb_s,
        ..
    } = peak_only_mac.memory_topology
    {
        *sustained_bw_gb_s = None;
    }
    let sust_fc = forecast_speed(&ForecastInput {
        geometry: &dense,
        quant: q4,
        workload: &wl_extrap,
        host: mac,
        placement: &extrap_place,
        receipts: &empty_receipts,
        resident_weight_bytes: w_bytes,
    });
    let peak_only_fc = forecast_speed(&ForecastInput {
        geometry: &dense,
        quant: q4,
        workload: &wl_extrap,
        host: &peak_only_mac,
        placement: &extrap_place,
        receipts: &empty_receipts,
        resident_weight_bytes: w_bytes,
    });
    assert!(
        !sust_fc
            .regime_bounds_used
            .iter()
            .any(|r| r.contains("peak_to_sustained")),
        "sustained_bw_gb_s host must skip peak->sustained factor"
    );
    assert!(
        peak_only_fc
            .regime_bounds_used
            .iter()
            .any(|r| r.contains("peak_to_sustained")),
        "peak-only host must include peak->sustained factor"
    );
    let sust_est = sust_fc.estimated_per_seq_tok_s.unwrap();
    let peak_est = peak_only_fc.estimated_per_seq_tok_s.unwrap();
    assert!(
        sust_est.low_tok_s > peak_est.low_tok_s,
        "sustained_bw_gb_s skips 0.65 peak->sustained lower penalty ({} > {})",
        sust_est.low_tok_s,
        peak_est.low_tok_s
    );
    // Double-derating sustained (232 * 0.85 * 0.95) would push high_tok_s below 0.72 * theoretical.
    let sust_theo = sust_fc.theoretical_per_seq_tok_s.unwrap();
    assert!(
        sust_est.high_tok_s > sust_theo * 0.78,
        "sustained_bw_gb_s must not be double-derated by peak->sustained ({} vs theo {})",
        sust_est.high_tok_s,
        sust_theo
    );

    // 4. Q1_0 hits LowBitComputeBound regime and NVMe streaming caps at <= 3.0 tok/s
    let q1 = catalog.find("Q1_0").unwrap();
    let q1_bytes = 2 * GIB;
    let q1_place = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q1,
        workload: &WorkloadSpec::default(),
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: q1_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: q1_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let q1_fc = forecast_speed(&ForecastInput {
        geometry: &dense,
        quant: q1,
        workload: &WorkloadSpec::default(),
        host: mac,
        placement: &q1_place,
        receipts: &empty_receipts,
        resident_weight_bytes: q1_bytes,
    });
    assert!(
        q1_fc
            .regime_bounds_used
            .iter()
            .any(|r| r.contains("low_bit_compute_bound"))
    );
    assert!(
        q1_fc.estimated_per_seq_tok_s.unwrap().high_tok_s
            <= q1_fc.theoretical_per_seq_tok_s.unwrap()
    );

    let mut nvme_place = q1_place.clone();
    nvme_place.nvme_inference_fetch_bytes_per_step = 4 * GIB;
    let nvme_fc = forecast_speed(&ForecastInput {
        geometry: &dense,
        quant: q4,
        workload: &WorkloadSpec::default(),
        host: mac,
        placement: &nvme_place,
        receipts: &empty_receipts,
        resident_weight_bytes: w_bytes,
    });
    assert!(nvme_fc.estimated_per_seq_tok_s.unwrap().high_tok_s <= 3.0);

    // 5. Unknown bandwidth degrades cleanly to UnknownBandwidth
    let unknown_host = HardwareProfile {
        profile_id: "unknown-gpu".to_string(),
        display_name: "Unknown GPU".to_string(),
        memory_topology: MemoryTopology::Discrete {
            gpu_ranks: vec![GpuRank {
                rank_index: 0,
                name: "Unknown".to_string(),
                vram_total_bytes: 16 * GIB,
                vram_usable_bytes: 14 * GIB,
                sustained_bw_gb_s: None,
                peak_bw_gb_s: None,
            }],
            host_ram_total_bytes: 32 * GIB,
            host_ram_usable_bytes: 24 * GIB,
            host_ram_bw_gb_s: None,
            pcie_bw_gb_s: None,
        },
        interconnect_bw_gb_s: None,
        interconnect_latency_us: None,
        nvme_read_gb_s: None,
        compute_ceilings: ComputeCeilings::default(),
        supported_hw_quants: Vec::new(),
        free_disk_bytes: None,
        probe_confidence: ProbeConfidence::Partial,
        notes: Vec::new(),
    };
    let unk_place = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &WorkloadSpec::default(),
        host: &unknown_host,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let unk_fc = forecast_speed(&ForecastInput {
        geometry: &dense,
        quant: q4,
        workload: &WorkloadSpec::default(),
        host: &unknown_host,
        placement: &unk_place,
        receipts: &empty_receipts,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(unk_fc.evidence_source, EvidenceSource::UnknownBandwidth);
    assert!(unk_fc.estimated_per_seq_tok_s.is_none());
    assert!(unk_fc.unknown_reason.is_some());

    // 6. Reasoning workload: ttft_ms < ttvt_ms and includes_thinking == true; omitted if guaranteed_ctx too small
    let reasoning_wl = WorkloadSpec {
        target_ctx: 65_536,
        concurrency: 1,
        kv_quant: KvQuantFormat::Q8_0,
        task_profile: TaskProfile::Reasoning,
        ..WorkloadSpec::default()
    };
    let r_place = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &reasoning_wl,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let r_fc = forecast_speed(&ForecastInput {
        geometry: &dense,
        quant: q4,
        workload: &reasoning_wl,
        host: mac,
        placement: &r_place,
        receipts: &empty_receipts,
        resident_weight_bytes: w_bytes,
    });
    let ttft = r_fc.ttft_ms.expect("ttft_ms present");
    let ttvt = r_fc.ttvt_ms.expect("ttvt_ms present for reasoning");
    assert!(
        ttft < ttvt,
        "ttft_ms ({ttft}) must be strictly < ttvt_ms ({ttvt})"
    );
    let dur = r_fc
        .task_duration
        .expect("reasoning task fits in guaranteed ctx");
    assert!(dur.includes_thinking);
    assert_eq!(dur.input_tokens, 20_480);
    assert_eq!(dur.output_tokens, 25_600);
    assert_eq!(dur.thinking_tokens, Some(20_480));
    assert_eq!(dur.visible_tokens, Some(5_120));
    assert!(dur.minutes_low > 0.0 && dur.minutes_low <= dur.minutes_high);

    let mut tiny_ctx_place = r_place;
    tiny_ctx_place.guaranteed_ctx_at_concurrency = 16_384; // < 20_480 + 25_600
    let omitted_fc = forecast_speed(&ForecastInput {
        geometry: &dense,
        quant: q4,
        workload: &reasoning_wl,
        host: mac,
        placement: &tiny_ctx_place,
        receipts: &empty_receipts,
        resident_weight_bytes: w_bytes,
    });
    assert!(
        omitted_fc.task_duration.is_none(),
        "task_duration must be omitted when reference workload exceeds guaranteed_ctx_at_concurrency"
    );
}

#[test]
/// Verifies top-level `build_projection_report` with `--compare-engines`, disk limits, recommendation, and JSON round-trip.
///
/// Accepts no arguments. Returns `()` after asserting schema v1, comparison rows, context capping
/// warnings, recommendation selection, and serde JSON round-trip fidelity. Panics on mismatch.
fn top_level_projection_report_compare_engines_and_recommendation() {
    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let receipts = load_embedded_calibration_receipts().unwrap();

    let mut geom = sample_dense_gqa_geometry();
    geom.observed_artifacts.push(ObservedArtifact {
        artifact_id: "safetensors:bf16".to_string(),
        display_label: "BF16".to_string(),
        filenames: vec![
            "model-00001-of-00002.safetensors".to_string(),
            "model-00002-of-00002.safetensors".to_string(),
        ],
        quant_id: Some("BF16".to_string()),
        exact_bytes: 16 * GIB,
        format: ArtifactFormat::Safetensors,
        is_sharded: true,
        shard_count: 2,
        membership_source: "safetensors_index_weight_map".to_string(),
        tensor_payload_bytes: None,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    });
    geom.auxiliary_artifacts.push(AuxiliaryArtifact {
        kind: "mmproj".to_string(),
        filename: "mmproj-f16.gguf".to_string(),
        bytes: 500_000_000,
        required_for_workload: false,
    });

    let mut host = hosts.find("glytchbot-1").unwrap().clone();
    host.free_disk_bytes = Some(10 * GIB); // Too small for 16 GiB BF16, enough for Q8_0 / NVFP4 / Q4_K_M

    let workload = WorkloadSpec {
        target_ctx: 200_000, // Exceeds 131_072 -> capped with warning
        concurrency: 2,
        kv_quant: KvQuantFormat::Q8_0,
        ..WorkloadSpec::default()
    };

    let report = build_projection_report(&ReportRequest {
        geometry: &geom,
        host: &host,
        workload: &workload,
        primary_allocator: AllocatorModel::LlamaCppUnified,
        compare_engines: true,
        catalog: &catalog,
        receipts: &receipts,
        is_local_source: false,
    })
    .expect("projection report builds cleanly");

    assert_eq!(report.schema_version, PROJECTION_REPORT_SCHEMA_VERSION);
    assert!(report.setup.ctx_capped_to_model_max);
    assert_eq!(report.setup.effective_ctx, geom.max_position_embeddings);
    assert!(report.setup.compare_engines);
    // Observed BF16 + projected FP8, NVFP4, Q8_0, Q4_K_M, Q4_0 = 6 variants x 2 engines = 12 rows
    assert_eq!(report.rows.len(), 12);
    assert!(report.rows.iter().any(|r| r.origin == RowOrigin::Observed));
    assert!(report.rows.iter().any(|r| r.origin == RowOrigin::Projected));
    assert!(
        report
            .rows
            .iter()
            .any(|r| r.placement.allocator == AllocatorModel::VllmPaged)
    );
    // BF16 exceeds 10 GiB free disk -> disk_fits == Some(false) and must NOT be recommended!
    let bf16_row = report
        .rows
        .iter()
        .find(|r| r.row_id == "safetensors:bf16")
        .unwrap();
    assert_eq!(bf16_row.disk_fits, Some(false));
    assert!(!bf16_row.warnings.is_empty());

    let rec_id = report
        .recommended_row_id
        .as_deref()
        .expect("recommended row selected");
    assert_ne!(rec_id, "safetensors:bf16");
    // Recommended row must fit both memory and disk; on GB10 with 10 GiB free, FP8/NVFP4/Q8_0 beat Q4_K_M
    let rec_row = report.rows.iter().find(|r| r.row_id == rec_id).unwrap();
    assert_eq!(rec_row.disk_fits, Some(true));
    assert_eq!(rec_row.placement.verdict, Verdict::Fits);
    assert_eq!(
        select_recommended_row(
            std::slice::from_ref(bf16_row),
            host.free_disk_bytes,
            &catalog
        ),
        None
    );

    // JSON serialization round-trip preserves report cleanly
    let json = serde_json::to_string(&report).expect("serialize ProjectionReport");
    let decoded: glassbox_calc::ProjectionReport =
        serde_json::from_str(&json).expect("deserialize ProjectionReport");
    assert_eq!(decoded.schema_version, 1);
    assert_eq!(decoded.rows.len(), report.rows.len());
}

#[test]
/// Verifies DF-IC-01: infix `-mmproj-`/`_mmproj_`, `dflash`/`draft`, and `*_head`/`*-head` safetensors are excluded as auxiliaries.
///
/// Accepts no arguments. Returns `()` after testing both `group_file_tree` and defense-in-depth
/// filtering inside `build_candidate_variants`. Panics on mismatch.
fn df_ic_01_defense_in_depth_auxiliary_filtering() {
    let files = vec![
        RawFileEntry {
            filename: "gemma-4-mmproj-BF16.gguf".to_string(),
            bytes: 900_000_000,
        },
        RawFileEntry {
            filename: "qwen_mmproj_f16.gguf".to_string(),
            bytes: 850_000_000,
        },
        RawFileEntry {
            filename: "qwen3-dflash-Q8_0.gguf".to_string(),
            bytes: 600_000_000,
        },
        RawFileEntry {
            filename: "eagle-draft-model.gguf".to_string(),
            bytes: 400_000_000,
        },
        RawFileEntry {
            filename: "mtp_head.safetensors".to_string(),
            bytes: 250_000_000,
        },
        RawFileEntry {
            filename: "speculative-head.safetensors".to_string(),
            bytes: 200_000_000,
        },
        RawFileEntry {
            filename: "Gemma-4-26B-Q4_K_M.gguf".to_string(),
            bytes: 16_000_000_000,
        },
    ];

    let grouped = group_file_tree(&files, None);
    assert_eq!(grouped.observed.len(), 1);
    assert_eq!(
        grouped.observed[0].filenames,
        vec!["Gemma-4-26B-Q4_K_M.gguf"]
    );
    assert_eq!(grouped.auxiliaries.len(), 6);

    // Defense-in-depth: even if a caller injects auxiliary files directly into observed_artifacts,
    // build_candidate_variants must filter them out from standalone LLM rows.
    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let gb1 = hosts.find("glytchbot-1").unwrap();
    let mut geom = sample_dense_gqa_geometry();
    geom.observed_artifacts.push(ObservedArtifact {
        artifact_id: "file:gemma-4-mmproj-BF16.gguf".to_string(),
        display_label: "BF16".to_string(),
        filenames: vec!["gemma-4-mmproj-BF16.gguf".to_string()],
        quant_id: Some("BF16".to_string()),
        exact_bytes: 900_000_000,
        format: ArtifactFormat::Gguf,
        is_sharded: false,
        shard_count: 1,
        membership_source: "single_file".to_string(),
        tensor_payload_bytes: None,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    });
    geom.observed_artifacts.push(ObservedArtifact {
        artifact_id: "file:qwen3-dflash-Q8_0.gguf".to_string(),
        display_label: "Q8_0".to_string(),
        filenames: vec!["qwen3-dflash-Q8_0.gguf".to_string()],
        quant_id: Some("Q8_0".to_string()),
        exact_bytes: 600_000_000,
        format: ArtifactFormat::Gguf,
        is_sharded: false,
        shard_count: 1,
        membership_source: "single_file".to_string(),
        tensor_payload_bytes: None,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    });
    geom.observed_artifacts.push(ObservedArtifact {
        artifact_id: "file:vision_head.safetensors".to_string(),
        display_label: "BF16".to_string(),
        filenames: vec!["vision_head.safetensors".to_string()],
        quant_id: Some("BF16".to_string()),
        exact_bytes: 200_000_000,
        format: ArtifactFormat::Safetensors,
        is_sharded: false,
        shard_count: 1,
        membership_source: "single_file".to_string(),
        tensor_payload_bytes: None,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    });
    geom.observed_artifacts.push(ObservedArtifact {
        artifact_id: "file:Gemma-4-26B-Q4_K_M.gguf".to_string(),
        display_label: "Q4_K_M".to_string(),
        filenames: vec!["Gemma-4-26B-Q4_K_M.gguf".to_string()],
        quant_id: Some("Q4_K_M".to_string()),
        exact_bytes: 16_000_000_000,
        format: ArtifactFormat::Gguf,
        is_sharded: false,
        shard_count: 1,
        membership_source: "single_file".to_string(),
        tensor_payload_bytes: None,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    });

    let candidates = build_candidate_variants(&geom, &catalog, gb1, true);
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].row_id, "file:Gemma-4-26B-Q4_K_M.gguf");
}

#[test]
/// Verifies DF-IC-02: local quantized Safetensors checkpoints emit zero spurious projected rows while unquantized/remote repos still project cleanly.
///
/// Accepts no arguments. Returns `()` after testing local NVFP4/FP8/AWQ vs. local BF16 and remote
/// NVFP4 recommendation priority. Panics on mismatch.
fn df_ic_02_local_quantized_safetensors_do_not_emit_projected_rows() {
    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let receipts = load_embedded_calibration_receipts().unwrap();
    let gb1 = hosts.find("glytchbot-1").unwrap();

    for quant_tag in ["NVFP4", "MXFP4", "FP8", "AWQ", "GPTQ", "INT4"] {
        let mut geom = sample_dense_gqa_geometry();
        geom.observed_artifacts.push(ObservedArtifact {
            artifact_id: format!("safetensors:{}", quant_tag.to_ascii_lowercase()),
            display_label: quant_tag.to_string(),
            filenames: vec![
                "model-00001-of-00002.safetensors".to_string(),
                "model-00002-of-00002.safetensors".to_string(),
            ],
            quant_id: Some(quant_tag.to_string()),
            exact_bytes: 5 * GIB,
            format: ArtifactFormat::Safetensors,
            is_sharded: true,
            shard_count: 2,
            membership_source: "safetensors_index_weight_map".to_string(),
            tensor_payload_bytes: None,
            largest_tensor_bytes: None,
            largest_tensor_is_lower_bound: false,
            uninspected_max_shard_bytes: None,
        });

        let local_variants = build_candidate_variants(&geom, &catalog, gb1, true);
        assert_eq!(
            local_variants.len(),
            1,
            "local quantized Safetensors ({quant_tag}) must not emit projected rows"
        );
        assert_eq!(local_variants[0].origin, RowOrigin::Observed);
        assert_eq!(local_variants[0].display_label, quant_tag);
    }

    // Remote NVFP4 Safetensors repo keeps NVFP4 cleanly ranked and never mislabels it F32.
    let mut remote_nvfp4 = sample_dense_gqa_geometry();
    remote_nvfp4.observed_artifacts.push(ObservedArtifact {
        artifact_id: "safetensors:nvfp4".to_string(),
        display_label: "F32".to_string(),
        filenames: vec!["model-00001-of-00002.safetensors".to_string()],
        quant_id: Some("NVFP4".to_string()),
        exact_bytes: 5 * GIB,
        format: ArtifactFormat::Safetensors,
        is_sharded: true,
        shard_count: 2,
        membership_source: "safetensors_index_weight_map".to_string(),
        tensor_payload_bytes: None,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    });
    let report = build_projection_report(&ReportRequest {
        geometry: &remote_nvfp4,
        host: gb1,
        workload: &WorkloadSpec::default(),
        primary_allocator: AllocatorModel::LlamaCppUnified,
        compare_engines: false,
        catalog: &catalog,
        receipts: &receipts,
        is_local_source: false,
    })
    .unwrap();
    let obs_row = report
        .rows
        .iter()
        .find(|r| r.row_id == "safetensors:nvfp4")
        .unwrap();
    assert_eq!(obs_row.display_label, "NVFP4");
    assert_eq!(
        report.recommended_row_id.as_deref(),
        Some("safetensors:nvfp4"),
        "fitting observed NVFP4 row must be recommended over projected tiers"
    );

    // Local unquantized BF16 Safetensors repo still emits projected quant tiers.
    let mut local_bf16 = sample_dense_gqa_geometry();
    local_bf16.observed_artifacts.push(ObservedArtifact {
        artifact_id: "safetensors:bf16".to_string(),
        display_label: "BF16".to_string(),
        filenames: vec!["model.safetensors".to_string()],
        quant_id: Some("BF16".to_string()),
        exact_bytes: 16 * GIB,
        format: ArtifactFormat::Safetensors,
        is_sharded: false,
        shard_count: 1,
        membership_source: "single_file".to_string(),
        tensor_payload_bytes: None,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    });
    let bf16_variants = build_candidate_variants(&local_bf16, &catalog, gb1, true);
    assert!(
        bf16_variants
            .iter()
            .any(|v| v.origin == RowOrigin::Projected),
        "unquantized local BF16 base checkpoint should still project quant tiers"
    );
}

#[test]
/// Verifies DF-IC-03: per-layer `attention_head_count_kv_per_layer` avoids false MHA warnings and maps `0`-KV layers to `Recurrent`.
///
/// Accepts no arguments. Returns `()` after asserting Gemma 4 GGUF stays `Exact` with zero MHA
/// assumption and LFM3-VL-2B's 13 zero-KV conv layers become `AttentionKind::Recurrent`. Panics on mismatch.
fn df_ic_03_per_layer_kv_zero_and_no_false_mha_warning() {
    // 1. LFM3-VL-2B style GGUF: 16 layers, 13 short-conv layers with head_count_kv = 0 and 3 GQA layers with kv = 8
    let kv_per_layer = vec![0, 0, 0, 8, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 8, 0];
    let lfm_gguf = RawGgufInput {
        architecture: Some("lfm2".to_string()),
        name: Some("LFM3-VL-2B".to_string()),
        file_type: Some(7),
        vocab_size: Some(65_536),
        block_count: Some(16),
        embedding_length: Some(2048),
        context_length: Some(32_768),
        feed_forward_length: Some(8192),
        attention_head_count: Some(32),
        attention_head_count_kv: None,
        attention_head_count_kv_per_layer: Some(kv_per_layer),
        attention_key_length: Some(64),
        attention_value_length: Some(64),
        ssm_conv_kernel: Some(3),
        total_elements: Some(2_000_000_000),
        ..RawGgufInput::default()
    };

    let lfm = normalize_from_gguf(
        "/models/LFM3-VL-2B-Q8_0.gguf",
        "LFM3-VL-2B",
        &lfm_gguf,
        Vec::new(),
        Vec::new(),
    )
    .expect("LFM3-VL-2B GGUF normalizes cleanly");
    assert_eq!(lfm.fit_completeness, GeometryCompleteness::Exact);
    assert!(
        !lfm.assumptions.iter().any(|a| a.contains("assumed MHA")),
        "per-layer KV array must not emit false MHA assumption: {:?}",
        lfm.assumptions
    );
    assert_eq!(lfm.recurrent_ssm_layers(), 13);
    assert_eq!(lfm.full_attention_layers(), 3);
    assert_eq!(
        lfm.layers[0].attention,
        AttentionKind::Recurrent {
            conv_channels: 2048,
            conv_kernel: 3,
            state_elements: 0,
            state_dtype_bytes: 4,
        }
    );
    assert_eq!(
        lfm.layers[3].attention,
        AttentionKind::FullGqa {
            num_kv_heads: 8,
            head_dim_k: 64,
            head_dim_v: 64,
        }
    );

    // 2. Gemma 4 style GGUF with non-zero per-layer KV counts (8 sliding, 2 global) and scalar KV omitted
    let gemma4_kv: Vec<u64> = (0..30)
        .map(|i| if (i + 1) % 6 == 0 { 2 } else { 8 })
        .collect();
    let gemma4_sw_flags: Vec<u64> = (0..30)
        .map(|i| if (i + 1) % 6 == 0 { 0 } else { 1 })
        .collect();
    let gemma4_gguf = RawGgufInput {
        architecture: Some("gemma4".to_string()),
        name: Some("Gemma-4-26B-A4B".to_string()),
        block_count: Some(30),
        embedding_length: Some(2816),
        context_length: Some(131_072),
        feed_forward_length: Some(2112),
        attention_head_count: Some(16),
        attention_head_count_kv: None,
        attention_head_count_kv_per_layer: Some(gemma4_kv),
        attention_key_length: Some(512),
        attention_value_length: Some(512),
        attention_sliding_window: Some(1024),
        attention_sliding_window_pattern: Some(gemma4_sw_flags),
        total_elements: Some(26_000_000_000),
        ..RawGgufInput::default()
    };
    let g4 = normalize_from_gguf(
        "/models/Gemma-4-26B-A4B.gguf",
        "Gemma-4-26B-A4B",
        &gemma4_gguf,
        Vec::new(),
        Vec::new(),
    )
    .expect("Gemma 4 GGUF normalizes cleanly");
    assert_eq!(g4.fit_completeness, GeometryCompleteness::Exact);
    assert!(!g4.assumptions.iter().any(|a| a.contains("assumed MHA")));
    assert_eq!(g4.full_attention_layers(), 5);
    assert_eq!(g4.sliding_window_layers(), 25);
}

#[test]
/// Verifies DF-IC-04: `gpt-oss-120b` MoE uses `intermediate_size` when `moe_intermediate_size` is absent.
///
/// Accepts no arguments. Returns `()` after asserting analytical `total_params` matches ~116.8B
/// rather than the halved 59.5B fallback. Panics on mismatch.
fn df_ic_04_gpt_oss_120b_moe_intermediate_size_fallback() {
    let cfg = serde_json::json!({
        "model_type": "gpt_oss",
        "num_hidden_layers": 36,
        "hidden_size": 2880,
        "intermediate_size": 2880,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 64,
        "num_local_experts": 128,
        "num_experts_per_tok": 4,
        "max_position_embeddings": 131072,
        "vocab_size": 201088,
        "tie_word_embeddings": false
    });

    let geom = normalize_from_hf_config(NormalizeConfigRequest {
        source_ref: "openai/gpt-oss-120b",
        display_name: "gpt-oss-120b",
        config_json: cfg.to_string().as_bytes(),
        tokenizer_config_json: None,
        config_is_target_owned: true,
        observed_artifacts: Vec::new(),
        auxiliary_artifacts: Vec::new(),
    })
    .expect("gpt-oss-120b config normalizes cleanly");

    assert!(geom.is_moe());
    assert_eq!(geom.speed_completeness, GeometryCompleteness::Exact);
    // 36 * 128 * (3 * 2880 * 2880) + attention + untied embeddings ~= 116.8B params
    assert!(
        geom.total_params > 115_000_000_000 && geom.total_params < 119_000_000_000,
        "expected ~116.8B total_params, got {}",
        geom.total_params
    );
    assert!(
        matches!(
            geom.layers[0].ffn,
            FfnKind::MoE {
                params_per_routed_expert: Some(24_883_200),
                ..
            }
        ),
        "per-expert params must use intermediate_size=2880 (3*2880*2880 = 24,883,200)"
    );
}

#[test]
/// Verifies DF-IC-05: `PQ2_0` overrides placeholder `F32`, and `UD-Q4_K_XL`/`MXFP4_MOE` preserve observed display labels.
///
/// Accepts no arguments. Returns `()` after verifying `QuantSpec` catalog resolution and display
/// label preservation across `PQ2_0`, `UD-Q4_K_XL`, and `MXFP4_MOE`. Panics on mismatch.
fn df_ic_05_pq2_fallback_and_observed_display_label_preservation() {
    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let gb1 = hosts.find("glytchbot-1").unwrap();

    // Verify group_file_tree preserves specific display labels directly.
    let grouped = group_file_tree(
        &[
            RawFileEntry {
                filename: "Qwen3-32B-UD-Q4_K_XL.gguf".to_string(),
                bytes: 19 * GIB,
            },
            RawFileEntry {
                filename: "gpt-oss-120b-MXFP4_MOE-00001-of-00002.gguf".to_string(),
                bytes: 32 * GIB,
            },
            RawFileEntry {
                filename: "gpt-oss-120b-MXFP4_MOE-00002-of-00002.gguf".to_string(),
                bytes: 31 * GIB,
            },
            RawFileEntry {
                filename: "Bonsai-8B-PQ2_0.gguf".to_string(),
                bytes: 2 * GIB,
            },
        ],
        None,
    );
    assert_eq!(grouped.observed.len(), 3);
    assert!(
        grouped
            .observed
            .iter()
            .any(|a| a.display_label == "UD-Q4_K_XL")
    );
    assert!(
        grouped
            .observed
            .iter()
            .any(|a| a.display_label == "MXFP4_MOE")
    );
    assert!(grouped.observed.iter().any(|a| a.display_label == "PQ2_0"));

    // Verify build_candidate_variants overrides misleading `F32` on PQ2_0 and preserves UD-Q4_K_XL & MXFP4_MOE labels.
    let mut geom = sample_dense_gqa_geometry();
    geom.observed_artifacts = vec![
        ObservedArtifact {
            artifact_id: "file:Bonsai-8B-PQ2_0.gguf".to_string(),
            display_label: "F32".to_string(),
            filenames: vec!["Bonsai-8B-PQ2_0.gguf".to_string()],
            quant_id: Some("F32".to_string()),
            exact_bytes: 2 * GIB,
            format: ArtifactFormat::Gguf,
            is_sharded: false,
            shard_count: 1,
            membership_source: "single_file".to_string(),
            tensor_payload_bytes: None,
            largest_tensor_bytes: None,
            largest_tensor_is_lower_bound: false,
            uninspected_max_shard_bytes: None,
        },
        ObservedArtifact {
            artifact_id: "file:Qwen3-32B-UD-Q4_K_XL.gguf".to_string(),
            display_label: "Q4_K_M".to_string(),
            filenames: vec!["Qwen3-32B-UD-Q4_K_XL.gguf".to_string()],
            quant_id: Some("Q4_K_M".to_string()),
            exact_bytes: 19 * GIB,
            format: ArtifactFormat::Gguf,
            is_sharded: false,
            shard_count: 1,
            membership_source: "single_file".to_string(),
            tensor_payload_bytes: None,
            largest_tensor_bytes: None,
            largest_tensor_is_lower_bound: false,
            uninspected_max_shard_bytes: None,
        },
        ObservedArtifact {
            artifact_id: "file:gpt-oss-120b-MXFP4_MOE.gguf".to_string(),
            display_label: "Q5_K_M".to_string(),
            filenames: vec!["gpt-oss-120b-MXFP4_MOE.gguf".to_string()],
            quant_id: Some("Q5_K_M".to_string()),
            exact_bytes: 63 * GIB,
            format: ArtifactFormat::Gguf,
            is_sharded: false,
            shard_count: 1,
            membership_source: "single_file".to_string(),
            tensor_payload_bytes: None,
            largest_tensor_bytes: None,
            largest_tensor_is_lower_bound: false,
            uninspected_max_shard_bytes: None,
        },
    ];

    let candidates = build_candidate_variants(&geom, &catalog, gb1, true);
    let pq2 = candidates
        .iter()
        .find(|c| c.row_id == "file:Bonsai-8B-PQ2_0.gguf")
        .unwrap();
    assert_eq!(pq2.display_label, "PQ2_0");
    assert_eq!(pq2.quant.quant_id, "PQ2_0");
    assert_eq!(pq2.quant.kernel_regime, KernelRegime::LowBitComputeBound);

    let ud_q4 = candidates
        .iter()
        .find(|c| c.row_id == "file:Qwen3-32B-UD-Q4_K_XL.gguf")
        .unwrap();
    assert_eq!(ud_q4.display_label, "UD-Q4_K_XL");
    assert_eq!(ud_q4.quant.quant_id, "Q4_K_M");

    let mxfp4_moe = candidates
        .iter()
        .find(|c| c.row_id == "file:gpt-oss-120b-MXFP4_MOE.gguf")
        .unwrap();
    assert_eq!(mxfp4_moe.display_label, "MXFP4_MOE");
    assert_eq!(mxfp4_moe.quant.quant_id, "MXFP4");
    assert_eq!(
        mxfp4_moe.quant.kernel_regime,
        KernelRegime::NativeFp4Accelerated
    );
}

#[test]
/// Verifies DF-IC-06: Gemma 4 Safetensors `num_global_key_value_heads` + `global_head_dim` matches Gemma 4 GGUF KV sizing (`10,880 B/tok` at Q8_0).
///
/// Accepts no arguments. Returns `()` after comparing normalized HF Safetensors geometry against
/// the corresponding Gemma 4 GGUF geometry under `evaluate_placement`. Panics on mismatch.
fn df_ic_06_gemma4_num_global_key_value_heads_matches_gguf() {
    let mut layer_types = Vec::new();
    for i in 0..30 {
        if (i + 1) % 6 == 0 {
            layer_types.push("full_attention");
        } else {
            layer_types.push("sliding_attention");
        }
    }
    let cfg = serde_json::json!({
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "num_hidden_layers": 30,
            "hidden_size": 2816,
            "intermediate_size": 2112,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 2,
            "head_dim": 256,
            "global_head_dim": 512,
            "sliding_window": 1024,
            "layer_types": layer_types,
            "max_position_embeddings": 131072,
            "vocab_size": 262144
        }
    });

    let g4_hf = normalize_from_hf_config(NormalizeConfigRequest {
        source_ref: "nvidia/Gemma-4-26B-A4B-NVFP4",
        display_name: "Gemma-4-26B-A4B-NVFP4",
        config_json: cfg.to_string().as_bytes(),
        tokenizer_config_json: None,
        config_is_target_owned: true,
        observed_artifacts: Vec::new(),
        auxiliary_artifacts: Vec::new(),
    })
    .expect("Gemma 4 HF config normalizes cleanly");

    assert_eq!(g4_hf.full_attention_layers(), 5);
    assert_eq!(g4_hf.sliding_window_layers(), 25);
    assert_eq!(
        g4_hf.layers[0].attention,
        AttentionKind::SlidingWindow {
            num_kv_heads: 8,
            head_dim_k: 256,
            head_dim_v: 256,
            window_size: 1024,
        }
    );
    assert_eq!(
        g4_hf.layers[5].attention,
        AttentionKind::FullGqa {
            num_kv_heads: 2,
            head_dim_k: 512,
            head_dim_v: 512,
        }
    );

    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let gb1 = hosts.find("glytchbot-1").unwrap();
    let nvfp4 = catalog.find("NVFP4").unwrap();
    let plan = evaluate_placement(&PlacementInput {
        geometry: &g4_hf,
        quant: nvfp4,
        workload: &WorkloadSpec {
            target_ctx: 32_768,
            concurrency: 1,
            kv_quant: KvQuantFormat::Q8_0,
            ..WorkloadSpec::default()
        },
        host: gb1,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: 16 * GIB,
        aux_bytes: 0,
        disk_footprint_bytes: 16 * GIB,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    // 5 global layers * ceil(2 * (512 + 512) * 34 / 32) = 5 * 2176 = 10,880 B/tok
    assert_eq!(plan.kv_bytes_per_token_full, 10_880);
}

#[test]
/// Verifies DF-IC-05b: primary LLM checkpoints with an embedded `-mtp.gguf` suffix (such as `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf`) are kept as observed rows while standalone MTP sidecars remain auxiliaries.
///
/// Accepts no arguments. Returns `()` after asserting `group_file_tree` and `build_candidate_variants`
/// preserve the observed `PQ2_0` row with zero spurious `(projected)` rows while still filtering
/// standalone `mtp_head` / `mtp-draft` / `mtp-predictor` sidecars. Panics on mismatch.
fn df_ic_05b_embedded_mtp_suffix_kept_as_primary_observed_pq2() {
    let bonsai_bytes = 7_492_338_944_u64;
    let grouped = group_file_tree(
        &[
            RawFileEntry {
                filename: "Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf".to_string(),
                bytes: bonsai_bytes,
            },
            RawFileEntry {
                filename: "mtp-head-F16.gguf".to_string(),
                bytes: 400_000_000,
            },
            RawFileEntry {
                filename: "qwen3-mtp-predictor.gguf".to_string(),
                bytes: 350_000_000,
            },
        ],
        None,
    );

    assert_eq!(grouped.observed.len(), 1);
    assert_eq!(grouped.auxiliaries.len(), 2);
    assert_eq!(
        grouped.observed[0].filenames,
        vec!["Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf"]
    );
    assert_eq!(grouped.observed[0].quant_id.as_deref(), Some("PQ2_0"));
    assert_eq!(grouped.observed[0].display_label, "PQ2_0");
    assert_eq!(grouped.observed[0].exact_bytes, bonsai_bytes);

    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let gb1 = hosts.find("glytchbot-1").unwrap();
    let mut geom = sample_dense_gqa_geometry();
    geom.observed_artifacts = vec![ObservedArtifact {
        artifact_id: "file:Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf".to_string(),
        display_label: "F32".to_string(),
        filenames: vec!["Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf".to_string()],
        quant_id: Some("F32".to_string()),
        exact_bytes: bonsai_bytes,
        format: ArtifactFormat::Gguf,
        is_sharded: false,
        shard_count: 1,
        membership_source: "single_file".to_string(),
        tensor_payload_bytes: None,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    }];

    let candidates = build_candidate_variants(&geom, &catalog, gb1, true);
    assert_eq!(
        candidates.len(),
        1,
        "local PQ2_0-mtp GGUF must emit only the observed PQ2_0 row and zero projected rows"
    );
    assert_eq!(candidates[0].origin, RowOrigin::Observed);
    assert_eq!(candidates[0].display_label, "PQ2_0");
    assert_eq!(candidates[0].quant.quant_id, "PQ2_0");
    assert_eq!(
        candidates[0].quant.kernel_regime,
        KernelRegime::LowBitComputeBound
    );
    assert_eq!(candidates[0].download_bytes, bonsai_bytes);
}

#[test]
/// Verifies BLOCKER `43e05e2c1927`: `ObservedArtifact.largest_tensor_bytes` propagates into startup `load_scratch` (`V-IC-05`).
///
/// Accepts no arguments. Returns `()` after evaluating the 1,152 MiB Q4_0 tensor fixture against
/// 2,304 MiB usable unified memory and asserting startup peak `>= 2,816 MiB` and `DoesNotFit`.
/// Panics on mismatch.
fn rem_43e05e2c_startup_scratch_largest_tensor_bytes_propagated() {
    const MIB: u64 = 1024 * 1024;
    let catalog = load_embedded_quant_catalog().unwrap();
    let receipts = load_embedded_calibration_receipts().unwrap();

    let host = HardwareProfile {
        profile_id: "tight-uma-2304m".to_string(),
        display_name: "Tight UMA 2304 MiB".to_string(),
        memory_topology: MemoryTopology::Unified {
            total_bytes: 4096 * MIB,
            gpu_working_set_bytes: 2_304 * MIB,
            sustained_bw_gb_s: Some(100.0),
            peak_bw_gb_s: Some(120.0),
        },
        interconnect_bw_gb_s: None,
        interconnect_latency_us: None,
        nvme_read_gb_s: Some(3.0),
        compute_ceilings: ComputeCeilings::default(),
        supported_hw_quants: Vec::new(),
        free_disk_bytes: Some(50 * GIB),
        probe_confidence: ProbeConfidence::ManualOverride,
        notes: Vec::new(),
    };

    let mut geom = sample_dense_gqa_geometry();
    let tensor_bytes = 1_152 * MIB;
    geom.observed_artifacts = vec![ObservedArtifact {
        artifact_id: "file:giant-single-tensor-Q4_0.gguf".to_string(),
        display_label: "Q4_0".to_string(),
        filenames: vec!["giant-single-tensor-Q4_0.gguf".to_string()],
        quant_id: Some("Q4_0".to_string()),
        exact_bytes: tensor_bytes,
        format: ArtifactFormat::Gguf,
        is_sharded: false,
        shard_count: 1,
        membership_source: "single_file".to_string(),
        tensor_payload_bytes: Some(tensor_bytes),
        largest_tensor_bytes: Some(tensor_bytes),
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    }];

    let candidates = build_candidate_variants(&geom, &catalog, &host, true);
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].largest_tensor_bytes, Some(tensor_bytes));

    let workload = WorkloadSpec {
        target_ctx: 512,
        concurrency: 1,
        kv_quant: KvQuantFormat::Q8_0,
        ..WorkloadSpec::default()
    };
    let report = build_projection_report(&ReportRequest {
        geometry: &geom,
        host: &host,
        workload: &workload,
        primary_allocator: AllocatorModel::LlamaCppUnified,
        compare_engines: false,
        catalog: &catalog,
        receipts: &receipts,
        is_local_source: true,
    })
    .unwrap();

    assert_eq!(report.rows.len(), 1);
    let plan = &report.rows[0].placement;
    let pool = plan.unified_pool.as_ref().unwrap();
    // W (1152 MiB) + R (512 MiB) + load_scratch (1152 MiB) = 2816 MiB > 2304 MiB usable -> DoesNotFit.
    assert_eq!(pool.load_scratch_bytes, tensor_bytes);
    assert!(
        pool.startup_peak_bytes >= 2_816 * MIB,
        "expected startup_peak >= 2816 MiB, got {} MiB",
        pool.startup_peak_bytes / MIB
    );
    assert_eq!(plan.verdict, Verdict::DoesNotFit);
    assert_eq!(plan.max_single_request_ctx, 0);
    assert_eq!(plan.guaranteed_ctx_at_concurrency, 0);
}

#[test]
/// Verifies BLOCKER `9a826002384c`: TP2 replicates KV heads when `num_kv_heads < ranks` and replicates MLA KV cache (`V-IC-04`, `V-IC-05`).
///
/// Accepts no arguments. Returns `()` after asserting the exact 2 MiB per-rank TP2 fixture,
/// MLA per-rank replication, and forward/inverse parity within 1 KV block. Panics on mismatch.
fn rem_9a826002_tp_replicated_kv_heads_and_mla() {
    use glassbox_calc::allocator::{
        forward_per_rank_kv_bytes, invert_context_piecewise_per_rank,
        layer_per_rank_kv_bytes_per_token,
    };

    let catalog = load_embedded_quant_catalog().unwrap();
    let q4 = catalog.find("Q4_K_M").unwrap();

    // 1. Exact Wave 1 fixture: TP2 (ranks=2), F16 KV, 2 layers, num_kv_heads=1, head_dim=128, ctx=2048 -> 2_097_152 B per GPU.
    let tp2_mqa_geom = ModelGeometry {
        display_name: "MQA-TP2-Test".to_string(),
        source_ref: "org/mqa-tp2".to_string(),
        architecture_family: "llama".to_string(),
        is_reasoning_model: None,
        reasoning_evidence: None,
        total_params: 1_000_000_000,
        active_params: None,
        embedding_params: Some(10_000_000),
        hidden_size: 1024,
        vocab_size: Some(32_000),
        vision_or_aux_bytes: 0,
        layers: vec![
            LayerGeometry {
                layer_index: 0,
                attention: AttentionKind::FullGqa {
                    num_kv_heads: 1,
                    head_dim_k: 128,
                    head_dim_v: 128,
                },
                ffn: FfnKind::Dense,
            },
            LayerGeometry {
                layer_index: 1,
                attention: AttentionKind::FullGqa {
                    num_kv_heads: 1,
                    head_dim_k: 128,
                    head_dim_v: 128,
                },
                ffn: FfnKind::Dense,
            },
        ],
        max_position_embeddings: 32_768,
        fit_completeness: GeometryCompleteness::Exact,
        speed_completeness: GeometryCompleteness::Exact,
        assumptions: Vec::new(),
        observed_artifacts: Vec::new(),
        auxiliary_artifacts: Vec::new(),
    };

    let tp2_host = HardwareProfile {
        profile_id: "tp2-test".to_string(),
        display_name: "2x Test GPU".to_string(),
        memory_topology: MemoryTopology::Discrete {
            gpu_ranks: vec![
                GpuRank {
                    rank_index: 0,
                    name: "GPU0".to_string(),
                    vram_total_bytes: 16 * GIB,
                    vram_usable_bytes: 14 * GIB,
                    sustained_bw_gb_s: Some(500.0),
                    peak_bw_gb_s: Some(600.0),
                },
                GpuRank {
                    rank_index: 1,
                    name: "GPU1".to_string(),
                    vram_total_bytes: 16 * GIB,
                    vram_usable_bytes: 14 * GIB,
                    sustained_bw_gb_s: Some(500.0),
                    peak_bw_gb_s: Some(600.0),
                },
            ],
            host_ram_total_bytes: 0,
            host_ram_usable_bytes: 0,
            host_ram_bw_gb_s: None,
            pcie_bw_gb_s: None,
        },
        interconnect_bw_gb_s: Some(50.0),
        interconnect_latency_us: Some(5.0),
        nvme_read_gb_s: Some(5.0),
        compute_ceilings: ComputeCeilings::default(),
        supported_hw_quants: vec!["FP8".to_string()],
        free_disk_bytes: Some(100 * GIB),
        probe_confidence: ProbeConfidence::DeclarativePreset,
        notes: Vec::new(),
    };

    let wl = WorkloadSpec {
        target_ctx: 2_048,
        concurrency: 1,
        kv_quant: KvQuantFormat::F16,
        ..WorkloadSpec::default()
    };
    let plan = evaluate_placement(&PlacementInput {
        geometry: &tp2_mqa_geom,
        quant: q4,
        workload: &wl,
        host: &tp2_host,
        allocator: AllocatorModel::VllmPaged,
        resident_weight_bytes: 2 * GIB,
        aux_bytes: 0,
        disk_footprint_bytes: 2 * GIB,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();

    assert_eq!(plan.gpu_pools.len(), 2);
    assert_eq!(
        plan.gpu_pools[0].kv_cache_bytes, 2_097_152,
        "TP2 with 1 KV head must replicate 1 KV head per rank (2 MiB, NOT 1 MiB)"
    );
    assert_eq!(plan.gpu_pools[1].kv_cache_bytes, 2_097_152);

    // Verify inverse context matches forward per-rank placement within 1 KV block (16 tokens)
    let per_rank_budget = 6 * 1024 * 1024; // 6 MiB per rank -> exact 6144 tokens at 1024 B/tok across 2 layers
    let inv_ctx = invert_context_piecewise_per_rank(
        &tp2_mqa_geom.layers,
        KvQuantFormat::F16,
        Some(per_rank_budget),
        1,
        tp2_mqa_geom.max_position_embeddings,
        2,
    )
    .unwrap();
    let fwd_used =
        forward_per_rank_kv_bytes(&tp2_mqa_geom.layers, KvQuantFormat::F16, inv_ctx, 1, 2).unwrap();
    assert!(fwd_used <= per_rank_budget);
    let next_used = forward_per_rank_kv_bytes(
        &tp2_mqa_geom.layers,
        KvQuantFormat::F16,
        inv_ctx + KV_BLOCK_TOKENS,
        1,
        2,
    )
    .unwrap();
    assert!(next_used > per_rank_budget);

    // End-to-end tight VRAM check: inverse context on PlacementPlan must also stay within 1 block of forward fit
    let base_pool = &plan.gpu_pools[0];
    let fixed_with_capture =
        (base_pool.serving_peak_bytes - base_pool.kv_cache_bytes) + base_pool.capture_scratch_bytes;
    let tight_usable = fixed_with_capture + 3 * 1024 * 1024; // Exact 3 MiB per rank for KV -> 3072 tokens
    let tight_total = tight_usable * 2; // Ensure vLLM 90% cap does not undercut tight_usable
    let tight_tp2_host = HardwareProfile {
        memory_topology: MemoryTopology::Discrete {
            gpu_ranks: vec![
                GpuRank {
                    rank_index: 0,
                    name: "GPU0".to_string(),
                    vram_total_bytes: tight_total,
                    vram_usable_bytes: tight_usable,
                    sustained_bw_gb_s: Some(500.0),
                    peak_bw_gb_s: Some(600.0),
                },
                GpuRank {
                    rank_index: 1,
                    name: "GPU1".to_string(),
                    vram_total_bytes: tight_total,
                    vram_usable_bytes: tight_usable,
                    sustained_bw_gb_s: Some(500.0),
                    peak_bw_gb_s: Some(600.0),
                },
            ],
            host_ram_total_bytes: 0,
            host_ram_usable_bytes: 0,
            host_ram_bw_gb_s: None,
            pcie_bw_gb_s: None,
        },
        ..tp2_host.clone()
    };
    let tight_plan = evaluate_placement(&PlacementInput {
        geometry: &tp2_mqa_geom,
        quant: q4,
        workload: &wl,
        host: &tight_tp2_host,
        allocator: AllocatorModel::VllmPaged,
        resident_weight_bytes: 2 * GIB,
        aux_bytes: 0,
        disk_footprint_bytes: 2 * GIB,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let max_ctx = tight_plan.max_single_request_ctx;
    assert!(max_ctx > 0 && max_ctx < tp2_mqa_geom.max_position_embeddings);
    let plan_at_max = evaluate_placement(&PlacementInput {
        geometry: &tp2_mqa_geom,
        quant: q4,
        workload: &WorkloadSpec {
            target_ctx: max_ctx,
            ..wl.clone()
        },
        host: &tight_tp2_host,
        allocator: AllocatorModel::VllmPaged,
        resident_weight_bytes: 2 * GIB,
        aux_bytes: 0,
        disk_footprint_bytes: 2 * GIB,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    assert_ne!(plan_at_max.verdict, Verdict::DoesNotFit);
    let plan_over_one_block = evaluate_placement(&PlacementInput {
        geometry: &tp2_mqa_geom,
        quant: q4,
        workload: &WorkloadSpec {
            target_ctx: max_ctx + KV_BLOCK_TOKENS,
            ..wl.clone()
        },
        host: &tight_tp2_host,
        allocator: AllocatorModel::VllmPaged,
        resident_weight_bytes: 2 * GIB,
        aux_bytes: 0,
        disk_footprint_bytes: 2 * GIB,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    assert_eq!(plan_over_one_block.verdict, Verdict::DoesNotFit);

    // 2. MLA compressed KV cache is replicated per TP rank (NOT divided by ranks)
    let mla_geom = sample_deepseek_mla_geometry();
    let mla_bpt_r1 =
        layer_per_rank_kv_bytes_per_token(&mla_geom.layers[0].attention, KvQuantFormat::Fp8, 1)
            .unwrap();
    let mla_bpt_r2 =
        layer_per_rank_kv_bytes_per_token(&mla_geom.layers[0].attention, KvQuantFormat::Fp8, 2)
            .unwrap();
    assert_eq!(
        mla_bpt_r2, mla_bpt_r1,
        "MLA compressed latent KV cache must replicate per rank without dividing by TP size"
    );
    let mla_fwd_r1 = forward_kv_bytes(&mla_geom.layers, KvQuantFormat::Fp8, 4_096, 1).unwrap();
    let mla_fwd_r2 =
        forward_per_rank_kv_bytes(&mla_geom.layers, KvQuantFormat::Fp8, 4_096, 1, 2).unwrap();
    assert_eq!(mla_fwd_r2, mla_fwd_r1);
}

#[test]
/// Verifies BLOCKER `342337140155`: pure recurrent/SSM models report `0` context on fixed-memory overflow and full context on exact `Some(0)` KV fit (`V-IC-04`).
///
/// Accepts no arguments. Returns `()` after testing fixed-memory overflow (`DoesNotFit`, `ctx == 0`)
/// and exact zero-remaining-KV boundary (`TightFit`, `ctx == max_position_embeddings`). Panics on mismatch.
fn rem_34233714_zero_slope_recurrent_capacity_feasibility() {
    let catalog = load_embedded_quant_catalog().unwrap();
    let q4 = catalog.find("Q4_K_M").unwrap();

    let pure_ssm = ModelGeometry {
        display_name: "Pure-SSM-Test".to_string(),
        source_ref: "org/pure-ssm".to_string(),
        architecture_family: "mamba2".to_string(),
        is_reasoning_model: None,
        reasoning_evidence: None,
        total_params: 8_000_000_000,
        active_params: None,
        embedding_params: None,
        hidden_size: 2048,
        vocab_size: Some(65_536),
        vision_or_aux_bytes: 0,
        layers: (0..8)
            .map(|i| LayerGeometry {
                layer_index: i,
                attention: AttentionKind::Recurrent {
                    conv_channels: 4096,
                    conv_kernel: 4,
                    state_elements: 262_144,
                    state_dtype_bytes: 4,
                },
                ffn: FfnKind::Dense,
            })
            .collect(),
        max_position_embeddings: 131_072,
        fit_completeness: GeometryCompleteness::Exact,
        speed_completeness: GeometryCompleteness::Exact,
        assumptions: Vec::new(),
        observed_artifacts: Vec::new(),
        auxiliary_artifacts: Vec::new(),
    };

    let wl = WorkloadSpec {
        target_ctx: 32_768,
        concurrency: 2,
        kv_quant: KvQuantFormat::Q8_0,
        ..WorkloadSpec::default()
    };

    // (a) Fixed memory > usable -> DoesNotFit, max_single_request_ctx == 0, guaranteed_ctx_at_concurrency == 0
    let small_uma = HardwareProfile {
        profile_id: "small-uma".to_string(),
        display_name: "Small UMA 4 GiB".to_string(),
        memory_topology: MemoryTopology::Unified {
            total_bytes: 4 * GIB,
            gpu_working_set_bytes: 3 * GIB,
            sustained_bw_gb_s: Some(100.0),
            peak_bw_gb_s: Some(120.0),
        },
        interconnect_bw_gb_s: None,
        interconnect_latency_us: None,
        nvme_read_gb_s: None,
        compute_ceilings: ComputeCeilings::default(),
        supported_hw_quants: Vec::new(),
        free_disk_bytes: None,
        probe_confidence: ProbeConfidence::ManualOverride,
        notes: Vec::new(),
    };
    let overflow_plan = evaluate_placement(&PlacementInput {
        geometry: &pure_ssm,
        quant: q4,
        workload: &wl,
        host: &small_uma,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: 5 * GIB,
        aux_bytes: 0,
        disk_footprint_bytes: 5 * GIB,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    assert_eq!(overflow_plan.verdict, Verdict::DoesNotFit);
    assert_eq!(
        overflow_plan.max_single_request_ctx, 0,
        "overflowing pure recurrent model must report 0 max_single_request_ctx"
    );
    assert_eq!(
        overflow_plan.guaranteed_ctx_at_concurrency, 0,
        "overflowing pure recurrent model must report 0 guaranteed_ctx_at_concurrency"
    );

    // (b) Exact boundary: fixed memory == usable (`Some(0)` available KV bytes) -> fits with full max_position_embeddings
    let exact_peak = overflow_plan
        .unified_pool
        .as_ref()
        .unwrap()
        .binding_peak_bytes;
    let exact_uma = HardwareProfile {
        profile_id: "exact-uma".to_string(),
        display_name: "Exact UMA".to_string(),
        memory_topology: MemoryTopology::Unified {
            total_bytes: exact_peak + GIB,
            gpu_working_set_bytes: exact_peak,
            sustained_bw_gb_s: Some(100.0),
            peak_bw_gb_s: Some(120.0),
        },
        ..small_uma
    };
    let exact_plan = evaluate_placement(&PlacementInput {
        geometry: &pure_ssm,
        quant: q4,
        workload: &wl,
        host: &exact_uma,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: 5 * GIB,
        aux_bytes: 0,
        disk_footprint_bytes: 5 * GIB,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    assert_eq!(exact_plan.verdict, Verdict::TightFit);
    assert_eq!(exact_plan.headroom_bytes, 0);
    assert_eq!(
        exact_plan.max_single_request_ctx,
        pure_ssm.max_position_embeddings
    );
    assert_eq!(
        exact_plan.guaranteed_ctx_at_concurrency,
        pure_ssm.max_position_embeddings
    );
}

#[test]
/// Verifies BLOCKER `b49f71fad344`: Path A receipt matching enforces `effective_flags` (KV quant, `--no-mmap`, `--kv-unified`, `-tp`) and `model_family` (`V-IC-06`).
///
/// Accepts no arguments. Returns `()` after asserting exact Q8_0 match, F16 rejection, omitted-KV
/// F16 default, asymmetric K/V rejection, `--no-mmap` mismatch rejection, and `model_family`
/// mismatch rejection. Panics on mismatch.
fn rem_b49f71fa_receipt_effective_flags_and_family_matching() {
    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let mac = hosts.find("psychedervish").unwrap();
    let q4 = catalog.find("Q4_K_M").unwrap();
    let llama = sample_dense_gqa_geometry();
    let w_bytes = 5 * GIB;

    let make_receipt = |id: &str, family: &str, flags: Vec<&str>| CalibrationReceipt {
        receipt_id: id.to_string(),
        source_ref: "bench/flags-test.json".to_string(),
        run_id: format!("run-{id}"),
        pp_run_id: None,
        tg_run_id: None,
        host_profile_id: "psychedervish".to_string(),
        engine: "llamacpp".to_string(),
        engine_version: "b5000".to_string(),
        model_family: family.to_string(),
        architecture_kind: ArchitectureKind::FullAttention,
        quant: "Q4_K_M".to_string(),
        effective_flags: flags.into_iter().map(String::from).collect(),
        prompt_tokens: 4_096,
        gen_tokens: 512,
        concurrency: 1,
        cache_state: CacheState::Cold,
        metric_definitions: ReceiptMetricDefinitions {
            decode_scope: DecodeScope::PerSequence,
            ttft_definition: "prompt_eval_ms + first_decode_ms".to_string(),
            ttvt_definition: None,
        },
        pp_tok_s: 500.0,
        tg_tok_s: 35.0,
        ttft_ms: Some(8200.0),
        ttvt_ms: None,
        startup_peak_mib: None,
        serving_peak_mib: None,
    };

    let q8_only = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![make_receipt(
            "q8-only",
            "llama",
            vec!["--cache-type-k q8_0", "--cache-type-v q8_0"],
        )],
    };

    // (a) q8-only receipt matches KvQuantFormat::Q8_0 -> MeasuredMatch
    let wl_q8 = WorkloadSpec {
        target_ctx: 4_096,
        concurrency: 1,
        kv_quant: KvQuantFormat::Q8_0,
        ..WorkloadSpec::default()
    };
    let place_q8 = evaluate_placement(&PlacementInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_q8,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let fc_q8 = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_q8,
        host: mac,
        placement: &place_q8,
        receipts: &q8_only,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(fc_q8.evidence_source, EvidenceSource::MeasuredMatch);
    assert_eq!(fc_q8.receipt_ids, vec!["q8-only".to_string()]);

    // (b) Same q8-only receipt with KvQuantFormat::F16 MUST fall back to Path B (RegimeEstimated)
    let wl_f16 = WorkloadSpec {
        kv_quant: KvQuantFormat::F16,
        ..wl_q8.clone()
    };
    let place_f16 = evaluate_placement(&PlacementInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_f16,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let fc_f16 = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_f16,
        host: mac,
        placement: &place_f16,
        receipts: &q8_only,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(fc_f16.evidence_source, EvidenceSource::RegimeEstimated);
    assert!(fc_f16.receipt_ids.is_empty());

    // (c) Receipt omitting KV flags represents engine's real default (F16): matches F16, rejects Q8_0
    let default_kv_receipt = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![make_receipt("f16-default", "llama", vec![])],
    };
    let fc_default_f16 = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_f16,
        host: mac,
        placement: &place_f16,
        receipts: &default_kv_receipt,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(
        fc_default_f16.evidence_source,
        EvidenceSource::MeasuredMatch
    );
    let fc_default_q8 = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_q8,
        host: mac,
        placement: &place_q8,
        receipts: &default_kv_receipt,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(
        fc_default_q8.evidence_source,
        EvidenceSource::RegimeEstimated
    );

    // (d) --no-mmap mismatch falls back to Path B
    let wl_no_mmap = WorkloadSpec {
        mmap_duplication_case: true,
        ..wl_q8.clone()
    };
    let place_no_mmap = evaluate_placement(&PlacementInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_no_mmap,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let fc_no_mmap = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_no_mmap,
        host: mac,
        placement: &place_no_mmap,
        receipts: &q8_only,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(fc_no_mmap.evidence_source, EvidenceSource::RegimeEstimated);

    // (e) Asymmetric K/V or wrong TP rank or partitioned flag rejected
    let bad_flag_receipts = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![
            make_receipt("asym-kv", "llama", vec!["-ctk q8_0", "-ctv q4_0"]),
            make_receipt("wrong-tp", "llama", vec!["-ctk q8_0", "-ctv q8_0", "-tp 2"]),
            make_receipt(
                "wrong-pool",
                "llama",
                vec!["-ctk q8_0", "-ctv q8_0", "--no-kv-unified"],
            ),
        ],
    };
    let fc_bad = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_q8,
        host: mac,
        placement: &place_q8,
        receipts: &bad_flag_receipts,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(fc_bad.evidence_source, EvidenceSource::RegimeEstimated);

    // (f) Wrong model_family falls back to Path B (Llama receipt never matches Qwen3 MoE)
    let qwen_moe = sample_qwen_moe_geometry();
    let place_qwen = evaluate_placement(&PlacementInput {
        geometry: &qwen_moe,
        quant: q4,
        workload: &wl_q8,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let fc_wrong_family = forecast_speed(&ForecastInput {
        geometry: &qwen_moe,
        quant: q4,
        workload: &wl_q8,
        host: mac,
        placement: &place_qwen,
        receipts: &q8_only,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(
        fc_wrong_family.evidence_source,
        EvidenceSource::RegimeEstimated
    );
}

#[test]
/// Verifies BLOCKER `afb2e654783b`: oversized `num_hidden_layers`, `block_count`, `layer_types`, and `kv_heads_per_layer` fail cleanly without OOM (`V-IC-03`, `V-IC-09`).
///
/// Accepts no arguments. Returns `()` after testing bounded rejection across HF JSON and GGUF inputs.
/// Panics on mismatch.
fn rem_afb2e654_bounded_layer_expansion_rejects_oversized_headers() {
    use glassbox_calc::normalize::MAX_NORMALIZED_LAYERS;

    // 1. HF config.json with 1,000,000,000 layers
    let giant_hf = serde_json::json!({
        "model_type": "llama",
        "num_hidden_layers": 1_000_000_000_u64,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "max_position_embeddings": 8192
    });
    let err_hf = normalize_from_hf_config(NormalizeConfigRequest {
        source_ref: "org/giant-layers",
        display_name: "Giant Layers",
        config_json: giant_hf.to_string().as_bytes(),
        tokenizer_config_json: None,
        config_is_target_owned: true,
        observed_artifacts: Vec::new(),
        auxiliary_artifacts: Vec::new(),
    });
    assert!(matches!(
        err_hf,
        Err(CalcError::InsufficientGeometry { .. })
    ));

    // 2. HF config.json with u32::MAX layers
    let max_u32_hf = serde_json::json!({
        "model_type": "llama",
        "num_hidden_layers": u32::MAX,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "max_position_embeddings": 8192
    });
    let err_max_hf = normalize_from_hf_config(NormalizeConfigRequest {
        source_ref: "org/u32max-layers",
        display_name: "U32Max Layers",
        config_json: max_u32_hf.to_string().as_bytes(),
        tokenizer_config_json: None,
        config_is_target_owned: true,
        observed_artifacts: Vec::new(),
        auxiliary_artifacts: Vec::new(),
    });
    assert!(matches!(
        err_max_hf,
        Err(CalcError::InsufficientGeometry { .. })
    ));

    // 3. HF config.json with oversized layer_types array
    let oversized_types: Vec<&str> = vec!["full_attention"; (MAX_NORMALIZED_LAYERS as usize) + 1];
    let bad_types_hf = serde_json::json!({
        "model_type": "llama",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "layer_types": oversized_types,
        "max_position_embeddings": 8192
    });
    let err_types = normalize_from_hf_config(NormalizeConfigRequest {
        source_ref: "org/oversized-layer-types",
        display_name: "Oversized Layer Types",
        config_json: bad_types_hf.to_string().as_bytes(),
        tokenizer_config_json: None,
        config_is_target_owned: true,
        observed_artifacts: Vec::new(),
        auxiliary_artifacts: Vec::new(),
    });
    assert!(matches!(
        err_types,
        Err(CalcError::InsufficientGeometry { .. })
    ));

    // 4. GGUF with block_count = u32::MAX
    let giant_gguf = RawGgufInput {
        architecture: Some("llama".to_string()),
        block_count: Some(u64::from(u32::MAX)),
        embedding_length: Some(4096),
        context_length: Some(8192),
        attention_head_count: Some(32),
        attention_head_count_kv: Some(8),
        ..RawGgufInput::default()
    };
    let err_gguf = normalize_from_gguf(
        "/models/giant.gguf",
        "Giant GGUF",
        &giant_gguf,
        Vec::new(),
        Vec::new(),
    );
    assert!(matches!(
        err_gguf,
        Err(CalcError::InsufficientGeometry { .. })
    ));

    // 5. GGUF with oversized kv_heads_per_layer vector
    let bad_kv_gguf = RawGgufInput {
        architecture: Some("llama".to_string()),
        block_count: Some(32),
        embedding_length: Some(4096),
        context_length: Some(8192),
        attention_head_count: Some(32),
        attention_head_count_kv_per_layer: Some(vec![8; (MAX_NORMALIZED_LAYERS as usize) + 1]),
        ..RawGgufInput::default()
    };
    let err_kv_gguf = normalize_from_gguf(
        "/models/bad-kv.gguf",
        "Bad KV GGUF",
        &bad_kv_gguf,
        Vec::new(),
        Vec::new(),
    );
    assert!(matches!(
        err_kv_gguf,
        Err(CalcError::InsufficientGeometry { .. })
    ));
}

#[test]
/// Verifies CONDITIONAL `4f5df1854c7d`: `quant_id_from_gguf_file_type` aligns with `gguf.rs` and maps strictly to valid `quant_catalog.json` IDs (`V-IC-05`).
///
/// Accepts no arguments. Returns `()` after checking `10, 23, 25, 30, 32, 36, 37, 38, 39, 40, 41, 42`
/// and verifying every returned `Some(id)` across `0..=1050` exists in the embedded catalog. Panics on mismatch.
fn rem_4f5df185_gguf_file_type_map_aligned_with_catalog() {
    use glassbox_calc::quant_id_from_gguf_file_type;

    let catalog = load_embedded_quant_catalog().unwrap();

    assert_eq!(quant_id_from_gguf_file_type(10), Some("Q2_0")); // Q2_K -> 2-bit family
    assert_eq!(quant_id_from_gguf_file_type(23), Some("Q3_K_M")); // IQ3_XXS -> 3-bit family, NOT IQ4_XS
    assert_ne!(quant_id_from_gguf_file_type(23), Some("IQ4_XS"));
    assert_eq!(quant_id_from_gguf_file_type(25), Some("Q4_0")); // IQ4_NL -> 4.5 bpw block quant, NOT IQ4_XS
    assert_ne!(quant_id_from_gguf_file_type(25), Some("IQ4_XS"));
    assert_eq!(quant_id_from_gguf_file_type(30), Some("IQ4_XS")); // IQ4_XS
    assert_eq!(quant_id_from_gguf_file_type(32), Some("BF16")); // BF16
    assert_eq!(quant_id_from_gguf_file_type(36), Some("Q1_0")); // TQ1_0
    assert_eq!(quant_id_from_gguf_file_type(37), Some("Q2_0")); // TQ2_0
    assert_eq!(quant_id_from_gguf_file_type(38), Some("MXFP4")); // MXFP4_MOE
    assert_eq!(quant_id_from_gguf_file_type(39), Some("NVFP4")); // NVFP4
    assert_eq!(quant_id_from_gguf_file_type(40), Some("Q1_0")); // Q1_0
    assert_eq!(quant_id_from_gguf_file_type(41), Some("Q2_0")); // Q2_0
    assert_eq!(quant_id_from_gguf_file_type(42), Some("FP8")); // F8_E4M3
    assert_eq!(quant_id_from_gguf_file_type(0), None); // F32 not in quant catalog
    assert_eq!(quant_id_from_gguf_file_type(1024), None); // LLAMA_FTYPE_GUESSED sentinel

    for ft in 0..=1050_u32 {
        if let Some(id) = quant_id_from_gguf_file_type(ft) {
            assert!(
                catalog.find(id).is_some(),
                "quant_id_from_gguf_file_type({ft}) returned '{id}' which is absent from quant_catalog.json"
            );
        }
    }
}

#[test]
/// Verifies CONDITIONAL `afe5469a669e` (domain half): `task_duration_unavailable_reason` explains context shortfalls on fitting rows (`V-IC-02`, `V-IC-10`).
///
/// Accepts no arguments. Returns `()` after testing a 40,960-token reasoning model against the
/// 46,080-token reference reasoning workload, fitting task, unknown bandwidth, and `DoesNotFit`.
/// Panics on mismatch.
fn rem_afe5469a_reasoning_task_duration_unavailable_reason() {
    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let receipts = load_embedded_calibration_receipts().unwrap();
    let mac = hosts.find("psychedervish").unwrap();
    let q4 = catalog.find("Q4_K_M").unwrap();

    // 1. Reasoning model with max_position_embeddings = 40,960 (< 20,480 + 25,600 = 46,080 tokens)
    let mut reasoning_40k = sample_dense_gqa_geometry();
    reasoning_40k.max_position_embeddings = 40_960;
    reasoning_40k.is_reasoning_model = Some(true);
    let w_bytes = 5 * GIB;
    let wl = WorkloadSpec {
        target_ctx: 32_768,
        concurrency: 1,
        kv_quant: KvQuantFormat::Q8_0,
        task_profile: TaskProfile::Reasoning,
        ..WorkloadSpec::default()
    };
    let place = evaluate_placement(&PlacementInput {
        geometry: &reasoning_40k,
        quant: q4,
        workload: &wl,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    assert_eq!(place.verdict, Verdict::Fits);
    assert_eq!(place.guaranteed_ctx_at_concurrency, 40_960);

    let fc = forecast_speed(&ForecastInput {
        geometry: &reasoning_40k,
        quant: q4,
        workload: &wl,
        host: mac,
        placement: &place,
        receipts: &receipts,
        resident_weight_bytes: w_bytes,
    });
    assert!(fc.task_duration.is_none());
    let reason = fc
        .task_duration_unavailable_reason
        .as_deref()
        .expect("fitting row with omitted task_duration must populate reason");
    assert!(reason.contains("46080"), "expected 46080 in: {reason}");
    assert!(reason.contains("40960"), "expected 40960 in: {reason}");
    assert!(
        reason.contains("reasoning"),
        "expected 'reasoning' in: {reason}"
    );
    // Jargon Firewall guard: no internal tokens in reason string
    for banned in [
        "RegimeEstimated",
        "MeasuredMatch",
        "LlamaCpp",
        "alpha_gpu",
        "DoesNotFit",
        "ttft_ms",
    ] {
        assert!(!reason.contains(banned), "jargon leaked: {reason}");
    }

    // 2. When task fits (configured >= 46,080 and supported >= 46,080), task_duration is Some and reason is None
    let dense_128k = sample_dense_gqa_geometry();
    let wl_64k = WorkloadSpec {
        target_ctx: 65_536,
        ..wl.clone()
    };
    let place_ok = evaluate_placement(&PlacementInput {
        geometry: &dense_128k,
        quant: q4,
        workload: &wl_64k,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let fc_ok = forecast_speed(&ForecastInput {
        geometry: &dense_128k,
        quant: q4,
        workload: &wl_64k,
        host: mac,
        placement: &place_ok,
        receipts: &receipts,
        resident_weight_bytes: w_bytes,
    });
    assert!(fc_ok.task_duration.is_some());
    assert!(fc_ok.task_duration_unavailable_reason.is_none());

    // 3. Unknown bandwidth on a fitting row (where reference context fits) populates task_duration_unavailable_reason
    let mut unknown_bw_mac = mac.clone();
    if let MemoryTopology::Unified {
        ref mut sustained_bw_gb_s,
        ref mut peak_bw_gb_s,
        ..
    } = unknown_bw_mac.memory_topology
    {
        *sustained_bw_gb_s = None;
        *peak_bw_gb_s = None;
    }
    let fc_unk = forecast_speed(&ForecastInput {
        geometry: &dense_128k,
        quant: q4,
        workload: &wl_64k,
        host: &unknown_bw_mac,
        placement: &place_ok,
        receipts: &receipts,
        resident_weight_bytes: w_bytes,
    });
    assert!(fc_unk.task_duration.is_none());
    assert_eq!(
        fc_unk.task_duration_unavailable_reason.as_deref(),
        Some("Estimated speed unavailable for this hardware profile.")
    );

    // 4. DoesNotFit row keeps task_duration and reason both None
    let mut oom_place = place_ok;
    oom_place.verdict = Verdict::DoesNotFit;
    let fc_oom = forecast_speed(&ForecastInput {
        geometry: &dense_128k,
        quant: q4,
        workload: &wl_64k,
        host: mac,
        placement: &oom_place,
        receipts: &receipts,
        resident_weight_bytes: w_bytes,
    });
    assert!(fc_oom.task_duration.is_none());
    assert!(fc_oom.task_duration_unavailable_reason.is_none());
}

#[test]
/// Verifies BLOCKER `632ed8f76e40`: Path A receipt matching is strictly fail-closed over canonical workload flags (`V-IC-06`).
///
/// Accepts no arguments. Returns `()` after asserting micro-batch mismatch rejection/acceptance,
/// unmodeled flag rejection across both exact match and bracket interpolation, speculative flag
/// matching, and mandatory explicit `-tp N` matching on TP2 hosts. Panics on mismatch.
fn rem_632ed8f7_fail_closed_receipt_canonical_workload_identity() {
    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let mac = hosts.find("psychedervish").unwrap();
    let tp2 = hosts.find("glytchbot-tp2").unwrap();
    let q4 = catalog.find("Q4_K_M").unwrap();
    let llama = sample_dense_gqa_geometry();
    let w_bytes = 5 * GIB;

    let make_receipt =
        |id: &str, host_id: &str, engine: &str, prompt: u64, flags: Vec<&str>| CalibrationReceipt {
            receipt_id: id.to_string(),
            source_ref: "bench/fail-closed.json".to_string(),
            run_id: format!("run-{id}"),
            pp_run_id: None,
            tg_run_id: None,
            host_profile_id: host_id.to_string(),
            engine: engine.to_string(),
            engine_version: "b5000".to_string(),
            model_family: "llama".to_string(),
            architecture_kind: ArchitectureKind::FullAttention,
            quant: "Q4_K_M".to_string(),
            effective_flags: flags.into_iter().map(String::from).collect(),
            prompt_tokens: prompt,
            gen_tokens: 512,
            concurrency: 1,
            cache_state: CacheState::Cold,
            metric_definitions: ReceiptMetricDefinitions {
                decode_scope: DecodeScope::PerSequence,
                ttft_definition: "prompt_eval_ms + first_decode_ms".to_string(),
                ttvt_definition: None,
            },
            pp_tok_s: 500.0,
            tg_tok_s: 35.0,
            ttft_ms: Some(8200.0),
            ttvt_ms: None,
            startup_peak_mib: None,
            serving_peak_mib: None,
        };

    let wl_512 = WorkloadSpec {
        target_ctx: 4_096,
        concurrency: 1,
        kv_quant: KvQuantFormat::Q8_0,
        micro_batch_tokens: 512,
        ..WorkloadSpec::default()
    };
    let place_512 = evaluate_placement(&PlacementInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_512,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();

    // 1. Micro-batch 128 variants MUST be rejected for a 512-token workload.
    for (idx, flag) in [
        "--ubatch-size 128",
        "--ubatch-size=128",
        "-ub 128",
        "micro_batch_tokens=128",
        "--batch-size 128",
        "-b 128",
        "--max-num-batched-tokens 128",
    ]
    .iter()
    .enumerate()
    {
        let reg = CalibrationReceiptRegistry {
            schema_version: 1,
            receipts: vec![make_receipt(
                &format!("ub128-{idx}"),
                "psychedervish",
                "llamacpp",
                4_096,
                vec!["--cache-type-k q8_0", "--cache-type-v q8_0", flag],
            )],
        };
        let fc = forecast_speed(&ForecastInput {
            geometry: &llama,
            quant: q4,
            workload: &wl_512,
            host: mac,
            placement: &place_512,
            receipts: &reg,
            resident_weight_bytes: w_bytes,
        });
        assert_eq!(
            fc.evidence_source,
            EvidenceSource::RegimeEstimated,
            "128-token microbatch flag '{flag}' must not match 512-token workload"
        );
    }

    // 2. Matching micro-batch 512 flags MUST be accepted for a 512-token workload.
    for (idx, flag) in ["--ubatch-size 512", "-ub 512", "micro_batch_tokens=512"]
        .iter()
        .enumerate()
    {
        let reg = CalibrationReceiptRegistry {
            schema_version: 1,
            receipts: vec![make_receipt(
                &format!("ub512-{idx}"),
                "psychedervish",
                "llamacpp",
                4_096,
                vec!["--cache-type-k q8_0", "--cache-type-v q8_0", flag],
            )],
        };
        let fc = forecast_speed(&ForecastInput {
            geometry: &llama,
            quant: q4,
            workload: &wl_512,
            host: mac,
            placement: &place_512,
            receipts: &reg,
            resident_weight_bytes: w_bytes,
        });
        assert_eq!(
            fc.evidence_source,
            EvidenceSource::MeasuredMatch,
            "matching 512-token microbatch flag '{flag}' must match"
        );
    }

    // 3. Unmodeled / unrecognized flags and conflicting duplicates MUST fail closed (Path B).
    for (idx, bad_flags) in [
        vec!["-ctk q8_0", "-ctv q8_0", "--flash-attn off"],
        vec!["-ctk q8_0", "-ctv q8_0", "-fa off"],
        vec!["-ctk q8_0", "-ctv q8_0", "--threads 4"],
        vec!["-ctk q8_0", "-ctv q8_0", "--draft-max 8"],
        vec!["-ctk q8_0", "-ctv q8_0", "--unknown-flag"],
        vec!["-ctk q8_0", "-ctv q8_0", "stray-positional"],
        vec!["-ctk q8_0", "-ctv q8_0", "-ub 512", "-ub 128"],
        vec!["-ctk q8_0", "-ctv q8_0", "--speculative"],
    ]
    .into_iter()
    .enumerate()
    {
        let reg = CalibrationReceiptRegistry {
            schema_version: 1,
            receipts: vec![make_receipt(
                &format!("unmodeled-{idx}"),
                "psychedervish",
                "llamacpp",
                4_096,
                bad_flags.clone(),
            )],
        };
        let fc = forecast_speed(&ForecastInput {
            geometry: &llama,
            quant: q4,
            workload: &wl_512,
            host: mac,
            placement: &place_512,
            receipts: &reg,
            resident_weight_bytes: w_bytes,
        });
        assert_eq!(
            fc.evidence_source,
            EvidenceSource::RegimeEstimated,
            "unmodeled or conflicting flags {:?} must fail closed",
            bad_flags
        );
    }

    // 4. Interpolation MUST also fail closed if either bracket endpoint carries an unmodeled flag.
    let wl_mid = WorkloadSpec {
        target_ctx: 8_192,
        ..wl_512.clone()
    };
    let place_mid = evaluate_placement(&PlacementInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_mid,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let tainted_bracket = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![
            make_receipt(
                "clean-4k",
                "psychedervish",
                "llamacpp",
                4_096,
                vec!["-ctk q8_0", "-ctv q8_0", "-ub 512"],
            ),
            make_receipt(
                "dirty-16k",
                "psychedervish",
                "llamacpp",
                16_384,
                vec!["-ctk q8_0", "-ctv q8_0", "-ub 128"],
            ),
        ],
    };
    let fc_tainted_mid = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_mid,
        host: mac,
        placement: &place_mid,
        receipts: &tainted_bracket,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(
        fc_tainted_mid.evidence_source,
        EvidenceSource::RegimeEstimated,
        "bracket interpolation must reject mismatched upper endpoint"
    );

    // 5. Speculative flag matches when workload enables speculative decoding.
    let wl_spec = WorkloadSpec {
        enable_speculative: true,
        ..wl_512.clone()
    };
    let place_spec = evaluate_placement(&PlacementInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_spec,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let spec_reg = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![make_receipt(
            "spec-match",
            "psychedervish",
            "llamacpp",
            4_096,
            vec!["-ctk q8_0", "-ctv q8_0", "--speculative"],
        )],
    };
    let fc_spec = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_spec,
        host: mac,
        placement: &place_spec,
        receipts: &spec_reg,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(fc_spec.evidence_source, EvidenceSource::MeasuredMatch);

    // 6. TP2 run MUST reject receipts omitting `-tp 2` and accept receipts explicitly declaring `-tp 2`.
    let wl_tp2 = WorkloadSpec {
        target_ctx: 4_096,
        concurrency: 1,
        kv_quant: KvQuantFormat::Fp8,
        micro_batch_tokens: 512,
        ..WorkloadSpec::default()
    };
    let place_tp2 = evaluate_placement(&PlacementInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_tp2,
        host: tp2,
        allocator: AllocatorModel::VllmPaged,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    assert_eq!(place_tp2.gpu_pools.len(), 2);

    let tp2_missing_flag = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![make_receipt(
            "tp2-omitted",
            "glytchbot-tp2",
            "vllm",
            4_096,
            vec!["--kv-cache-dtype fp8"],
        )],
    };
    let fc_tp2_missing = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_tp2,
        host: tp2,
        placement: &place_tp2,
        receipts: &tp2_missing_flag,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(
        fc_tp2_missing.evidence_source,
        EvidenceSource::RegimeEstimated,
        "TP2 run must reject receipt omitting explicit -tp 2"
    );

    let tp2_with_flag = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![make_receipt(
            "tp2-explicit",
            "glytchbot-tp2",
            "vllm",
            4_096,
            vec!["--kv-cache-dtype fp8", "-tp 2"],
        )],
    };
    let fc_tp2_match = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_tp2,
        host: tp2,
        placement: &place_tp2,
        receipts: &tp2_with_flag,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(
        fc_tp2_match.evidence_source,
        EvidenceSource::MeasuredMatch,
        "TP2 run must accept receipt with explicit -tp 2"
    );
}

#[test]
/// Verifies CONDITIONAL `301b58fc0c19`: explicit `TaskProfile::StandardChat` on a reasoning model never forces the 46,080-token reasoning profile (`V-IC-02`, `V-IC-10`, `V-IC-12`).
///
/// Accepts no arguments. Returns `()` after asserting `StandardChat` at 12,288 yields `Some(task_duration)`
/// with `includes_thinking == false` and `ttvt_ms == None`, while `TaskProfile::Reasoning` at 40,960
/// still omits `task_duration` with the 46,080 reasoning explanation. Panics on mismatch.
fn rem_301b58fc_explicit_standard_chat_respected_on_reasoning_model() {
    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let receipts = load_embedded_calibration_receipts().unwrap();
    let mac = hosts.find("psychedervish").unwrap();
    let q4 = catalog.find("Q4_K_M").unwrap();

    let mut reasoning_40k = sample_dense_gqa_geometry();
    reasoning_40k.max_position_embeddings = 40_960;
    reasoning_40k.is_reasoning_model = Some(true);
    let w_bytes = 5 * GIB;

    // 1. Explicit StandardChat at 12,288 on a reasoning model must compute 8K+4K chat duration, no TTVT, no reasoning warning.
    let chat_wl = WorkloadSpec {
        target_ctx: 12_288,
        concurrency: 1,
        kv_quant: KvQuantFormat::Q8_0,
        task_profile: TaskProfile::StandardChat,
        ..WorkloadSpec::default()
    };
    let chat_place = evaluate_placement(&PlacementInput {
        geometry: &reasoning_40k,
        quant: q4,
        workload: &chat_wl,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let chat_fc = forecast_speed(&ForecastInput {
        geometry: &reasoning_40k,
        quant: q4,
        workload: &chat_wl,
        host: mac,
        placement: &chat_place,
        receipts: &receipts,
        resident_weight_bytes: w_bytes,
    });
    let chat_dur = chat_fc
        .task_duration
        .expect("explicit StandardChat fits in 40,960 supported context");
    assert!(!chat_dur.includes_thinking);
    assert_eq!(chat_dur.input_tokens, 8_192);
    assert_eq!(chat_dur.output_tokens, 4_096);
    assert_eq!(chat_dur.thinking_tokens, None);
    assert_eq!(chat_dur.visible_tokens, None);
    assert_eq!(chat_fc.ttvt_ms, None);
    assert_eq!(chat_fc.task_duration_unavailable_reason, None);

    // 2. Explicit StandardChat when supported chat length is only 8,192 emits a standard chat reason (never reasoning).
    let mut short_ctx_place = chat_place.clone();
    short_ctx_place.guaranteed_ctx_at_concurrency = 8_192;
    let short_chat_fc = forecast_speed(&ForecastInput {
        geometry: &reasoning_40k,
        quant: q4,
        workload: &chat_wl,
        host: mac,
        placement: &short_ctx_place,
        receipts: &receipts,
        resident_weight_bytes: w_bytes,
    });
    assert!(short_chat_fc.task_duration.is_none());
    assert_eq!(short_chat_fc.ttvt_ms, None);
    let short_reason = short_chat_fc
        .task_duration_unavailable_reason
        .as_deref()
        .expect("standard chat shortfall populates reason");
    assert!(short_reason.contains("chat task"), "{short_reason}");
    assert!(short_reason.contains("12288"), "{short_reason}");
    assert!(!short_reason.contains("reasoning"), "{short_reason}");

    // 3. TaskProfile::Reasoning on the same 40,960 model produces None duration + 46,080 reasoning reason.
    let reasoning_wl = WorkloadSpec {
        target_ctx: 40_960,
        task_profile: TaskProfile::Reasoning,
        ..chat_wl
    };
    let reasoning_fc = forecast_speed(&ForecastInput {
        geometry: &reasoning_40k,
        quant: q4,
        workload: &reasoning_wl,
        host: mac,
        placement: &chat_place,
        receipts: &receipts,
        resident_weight_bytes: w_bytes,
    });
    assert!(reasoning_fc.task_duration.is_none());
    assert!(reasoning_fc.ttvt_ms.is_some());
    let reasoning_reason = reasoning_fc
        .task_duration_unavailable_reason
        .as_deref()
        .expect("reasoning shortfall populates reason");
    assert!(reasoning_reason.contains("reasoning"), "{reasoning_reason}");
    assert!(reasoning_reason.contains("46080"), "{reasoning_reason}");
    assert!(reasoning_reason.contains("40960"), "{reasoning_reason}");
}

#[test]
/// Verifies BLOCKER `078725218f01`: bounded `O(N)` shard grouping, capped warnings, and zero-diagnostic GGUF selector (`V-IC-09`).
///
/// Accepts no arguments. Returns `()` after testing adversarial 99,999-shard filenames and 200
/// incomplete shard groups through both `group_file_tree` and `select_primary_gguf_shard_one`.
/// Panics on mismatch.
fn rem_07872521_bounded_shard_diagnostics_and_zero_diag_gguf_selector() {
    use glassbox_calc::variants::{MAX_SHARD_GROUP_COUNT, select_primary_gguf_shard_one};

    assert_eq!(MAX_SHARD_GROUP_COUNT, 512);

    let mut files = vec![
        // Adversarial 99,999-shard declarations (must reject in O(1) without enumerating 1..=99999)
        RawFileEntry {
            filename: "adversarial-a-00001-of-99999.gguf".to_string(),
            bytes: 1_000_000,
        },
        RawFileEntry {
            filename: "adversarial-b-00001-of-99999.safetensors".to_string(),
            bytes: 1_000_000,
        },
        // Auxiliaries that must be ignored
        RawFileEntry {
            filename: "mmproj-model-f16.gguf".to_string(),
            bytes: 500_000,
        },
        RawFileEntry {
            filename: "draft-model-Q4_0.gguf".to_string(),
            bytes: 400_000,
        },
        // Valid complete 2-shard primary GGUF (3 GiB total)
        RawFileEntry {
            filename: "primary-Q4_K_M-00002-of-00002.gguf".to_string(),
            bytes: 1_500_000_000,
        },
        RawFileEntry {
            filename: "primary-Q4_K_M-00001-of-00002.gguf".to_string(),
            bytes: 1_500_000_000,
        },
        // Larger complete unsharded primary GGUF (5 GiB)
        RawFileEntry {
            filename: "primary-Q8_0.gguf".to_string(),
            bytes: 5_000_000_000,
        },
        // Complete safetensors file (must be ignored by GGUF-only selector)
        RawFileEntry {
            filename: "model.safetensors".to_string(),
            bytes: 100_000,
        },
    ];

    // Add 200 distinct incomplete shard groups.
    for i in 0..200_u32 {
        files.push(RawFileEntry {
            filename: format!("incomplete-{i:03}-00001-of-00010.gguf"),
            bytes: 10_000_000,
        });
    }

    let grouped = group_file_tree(&files, None);
    assert!(
        grouped.warnings.len() <= 33,
        "warnings must be capped at <= 33 (32 + 1 overflow summary), got {}",
        grouped.warnings.len()
    );
    assert!(
        grouped
            .warnings
            .last()
            .is_some_and(|w| w.contains("Suppressed")),
        "expected overflow summary warning when >32 groups warn"
    );
    // All warnings must stay concise (never enumerating thousands of missing shard indices).
    for w in &grouped.warnings {
        assert!(w.len() < 256, "warning string unexpectedly bloated: {w}");
    }
    // Valid complete GGUFs + safetensors are still preserved.
    assert_eq!(grouped.observed.len(), 3);

    // Zero-diagnostic GGUF selector picks shard 1 of the smallest non-zero complete primary GGUF.
    let selected = select_primary_gguf_shard_one(&files);
    assert_eq!(
        selected.as_deref(),
        Some("primary-Q4_K_M-00001-of-00002.gguf")
    );

    // Tie-breaking by path and zero-byte deprioritization.
    let tie_files = vec![
        RawFileEntry {
            filename: "a-zero.gguf".to_string(),
            bytes: 0,
        },
        RawFileEntry {
            filename: "z-same-size.gguf".to_string(),
            bytes: 1000,
        },
        RawFileEntry {
            filename: "b-same-size.gguf".to_string(),
            bytes: 1000,
        },
    ];
    assert_eq!(
        select_primary_gguf_shard_one(&tie_files).as_deref(),
        Some("b-same-size.gguf")
    );

    // Only oversized/incomplete/auxiliary files -> None.
    let no_complete = vec![
        RawFileEntry {
            filename: "only-giant-00001-of-99999.gguf".to_string(),
            bytes: 1000,
        },
        RawFileEntry {
            filename: "mmproj-f16.gguf".to_string(),
            bytes: 1000,
        },
    ];
    assert_eq!(select_primary_gguf_shard_one(&no_complete), None);
}

#[test]
/// Verifies CONDITIONAL `6c96b27fb472`: exact GGUF wire labels are preserved separately from catalog sizing families (`V-IC-05`).
///
/// Accepts no arguments. Returns `()` after checking `exact_gguf_file_type_label` 1-to-1 parity,
/// `catalog_quant_id_for_label` alignment, and `CandidateVariant.display_label` preservation for
/// `"IQ3_XXS"`, `"IQ4_NL"`, `"Q2_K"`, and `"F8_E4M3"` on generic filenames. Panics on mismatch.
fn rem_6c96b27f_preserve_exact_gguf_wire_labels_and_catalog_aliases() {
    use glassbox_calc::variants::{
        catalog_quant_id_for_label, exact_gguf_file_type_label, quant_id_from_gguf_file_type,
    };

    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let gb1 = hosts.find("glytchbot-1").unwrap();

    // 1. Exact wire labels match llama.cpp `enum llama_ftype` 1-to-1.
    assert_eq!(exact_gguf_file_type_label(0), Some("F32"));
    assert_eq!(exact_gguf_file_type_label(10), Some("Q2_K"));
    assert_eq!(exact_gguf_file_type_label(23), Some("IQ3_XXS"));
    assert_eq!(exact_gguf_file_type_label(25), Some("IQ4_NL"));
    assert_eq!(exact_gguf_file_type_label(30), Some("IQ4_XS"));
    assert_eq!(exact_gguf_file_type_label(32), Some("BF16"));
    assert_eq!(exact_gguf_file_type_label(38), Some("MXFP4_MOE"));
    assert_eq!(exact_gguf_file_type_label(42), Some("F8_E4M3"));
    assert_eq!(exact_gguf_file_type_label(1024), None);

    // 2. Composed catalog mapping matches `quant_id_from_gguf_file_type` across 0..=1050.
    for ft in 0..=1050_u32 {
        assert_eq!(
            exact_gguf_file_type_label(ft).and_then(catalog_quant_id_for_label),
            quant_id_from_gguf_file_type(ft),
            "drift detected for llama_ftype {ft}"
        );
    }

    // 3. ObservedArtifact with generic filename `"model.gguf"` preserves exact wire label in display_label
    //    while resolving the valid catalog QuantSpec for sizing/speed math.
    for (wire_label, expected_catalog_id, initial_display) in [
        ("IQ3_XXS", "Q3_K_M", "model.gguf"),
        ("IQ4_NL", "Q4_0", "model.gguf"),
        ("Q2_K", "Q2_0", "model.gguf"),
        ("F8_E4M3", "FP8", "model.gguf"),
        ("IQ3_XXS", "Q3_K_M", "Q3_K_M"),
        ("IQ4_NL", "Q4_0", ""),
    ] {
        let mut geom = sample_dense_gqa_geometry();
        geom.observed_artifacts = vec![ObservedArtifact {
            artifact_id: format!("file:{wire_label}"),
            display_label: initial_display.to_string(),
            filenames: vec!["model.gguf".to_string()],
            quant_id: Some(wire_label.to_string()),
            exact_bytes: 4 * GIB,
            format: ArtifactFormat::Gguf,
            is_sharded: false,
            shard_count: 1,
            membership_source: "single_file".to_string(),
            tensor_payload_bytes: None,
            largest_tensor_bytes: None,
            largest_tensor_is_lower_bound: false,
            uninspected_max_shard_bytes: None,
        }];
        let candidates = build_candidate_variants(&geom, &catalog, gb1, true);
        assert_eq!(candidates.len(), 1);
        assert_eq!(
            candidates[0].display_label, wire_label,
            "exact wire label '{wire_label}' must be preserved on display_label (initial: '{initial_display}')"
        );
        assert_eq!(
            candidates[0].quant.quant_id, expected_catalog_id,
            "exact wire label '{wire_label}' must resolve to catalog sizing spec '{expected_catalog_id}'"
        );
        assert!(catalog.find(&candidates[0].quant.quant_id).is_some());
    }

    // 4. Sharded generic filename (`model-00001-of-00002.gguf`, display_label == stem `"model"`) preserves wire label too.
    let mut sharded_geom = sample_dense_gqa_geometry();
    sharded_geom.observed_artifacts = vec![ObservedArtifact {
        artifact_id: "shards:model:2".to_string(),
        display_label: "model".to_string(),
        filenames: vec![
            "model-00001-of-00002.gguf".to_string(),
            "model-00002-of-00002.gguf".to_string(),
        ],
        quant_id: Some("IQ3_XXS".to_string()),
        exact_bytes: 4 * GIB,
        format: ArtifactFormat::Gguf,
        is_sharded: true,
        shard_count: 2,
        membership_source: "gguf_shard_pattern".to_string(),
        tensor_payload_bytes: None,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    }];
    let sharded_candidates = build_candidate_variants(&sharded_geom, &catalog, gb1, false);
    assert_eq!(sharded_candidates.len(), 1);
    assert_eq!(sharded_candidates[0].display_label, "IQ3_XXS");
    assert_eq!(sharded_candidates[0].quant.quant_id, "Q3_K_M");
}

#[test]
/// Verifies BLOCKER `df9dc2716b47` / `ee1d32f6816d`: partial shard `largest_tensor_is_lower_bound: true` without shard sizes bounds conservatively at `max(observed, resident_weight_bytes)` (`V-IC-05`).
///
/// Accepts no arguments. Returns `()` after asserting defensive package-wide upper bounds when
/// `uninspected_max_shard_bytes` is `None`, exact observed bytes when `!largest_tensor_is_lower_bound`,
/// and end-to-end propagation through `ObservedArtifact` -> `CandidateVariant` -> `build_projection_report`.
/// Panics on mismatch.
fn rem_df9dc271_partial_lower_bound_startup_scratch() {
    const MIB: u64 = 1024 * 1024;
    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let receipts = load_embedded_calibration_receipts().unwrap();
    let mac = hosts.find("psychedervish").unwrap();
    let q4 = catalog.find("Q4_K_M").unwrap();
    let dense = sample_dense_gqa_geometry(); // 32 layers
    let w_bytes = 8 * GIB;
    let tiny_shard_one = MIB; // 1 MiB
    let huge_shard_one = 10 * GIB;

    // 1. Partial lower bound without uninspected_max_shard_bytes -> defensive max(observed, resident_weight_bytes).
    let partial_tiny = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &WorkloadSpec::default(),
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: Some(tiny_shard_one),
        largest_tensor_is_lower_bound: true,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    assert_eq!(
        partial_tiny
            .unified_pool
            .as_ref()
            .unwrap()
            .load_scratch_bytes,
        w_bytes,
        "partial lower bound without uninspected shard size must conservatively bound at resident_weight_bytes"
    );

    // 2. Partial lower bound with observed larger than resident_weight_bytes keeps observed.
    let partial_huge = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &WorkloadSpec::default(),
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: Some(huge_shard_one),
        largest_tensor_is_lower_bound: true,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    assert_eq!(
        partial_huge
            .unified_pool
            .as_ref()
            .unwrap()
            .load_scratch_bytes,
        huge_shard_one
    );

    // 3. Complete package observation (`largest_tensor_is_lower_bound: false`) with 1 MiB -> exact 1 MiB.
    let complete_exact = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &WorkloadSpec::default(),
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: Some(tiny_shard_one),
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    assert_eq!(
        complete_exact
            .unified_pool
            .as_ref()
            .unwrap()
            .load_scratch_bytes,
        tiny_shard_one
    );

    // 4. End-to-end propagation through ObservedArtifact -> CandidateVariant -> build_projection_report.
    let mut geom = dense;
    let shard_two_bytes = 4 * GIB;
    geom.observed_artifacts = vec![ObservedArtifact {
        artifact_id: "shards:remote-q4:2".to_string(),
        display_label: "Q4_K_M".to_string(),
        filenames: vec![
            "remote-Q4_K_M-00001-of-00002.gguf".to_string(),
            "remote-Q4_K_M-00002-of-00002.gguf".to_string(),
        ],
        quant_id: Some("Q4_K_M".to_string()),
        exact_bytes: w_bytes,
        format: ArtifactFormat::Gguf,
        is_sharded: true,
        shard_count: 2,
        membership_source: "gguf_shard_pattern".to_string(),
        tensor_payload_bytes: None,
        largest_tensor_bytes: Some(tiny_shard_one),
        largest_tensor_is_lower_bound: true,
        uninspected_max_shard_bytes: Some(shard_two_bytes),
    }];
    let candidates = build_candidate_variants(&geom, &catalog, mac, false);
    assert_eq!(candidates.len(), 1);
    assert!(candidates[0].largest_tensor_is_lower_bound);
    assert_eq!(
        candidates[0].uninspected_max_shard_bytes,
        Some(shard_two_bytes)
    );

    let report = build_projection_report(&ReportRequest {
        geometry: &geom,
        host: mac,
        workload: &WorkloadSpec::default(),
        primary_allocator: AllocatorModel::LlamaCppUnified,
        compare_engines: false,
        catalog: &catalog,
        receipts: &receipts,
        is_local_source: false,
    })
    .unwrap();
    assert_eq!(
        report.rows[0]
            .placement
            .unified_pool
            .as_ref()
            .unwrap()
            .load_scratch_bytes,
        shard_two_bytes
    );
}

#[test]
/// Verifies BLOCKER `ee1d32f6816d`: provable package-wide startup scratch upper bound from uninspected shard file sizes (`V-IC-05`, `V-IC-12`).
///
/// Accepts no arguments. Returns `()` after asserting:
/// (a) 18 MiB inspected shard 1 + 1,152 MiB uninspected shard 2 on 2,304 MiB usable -> `load_scratch == 1,152 MiB`, `startup_peak == 2,834 MiB`, `DoesNotFit`;
/// (b) local capped GGUF (`largest_tensor_bytes: None`, `uninspected_max_shard_bytes: Some(1,152 MiB)`) -> `load_scratch == 1,152 MiB`, `startup_peak == 2,834 MiB`, `DoesNotFit`;
/// (c) complete local GGUF (`largest_tensor_bytes: Some(18 MiB)`, `uninspected_max_shard_bytes: None`, `!largest_tensor_is_lower_bound`) -> exact `18 MiB`;
/// (d) end-to-end propagation through `ObservedArtifact -> CandidateVariant -> build_projection_report`.
/// Panics on mismatch.
fn rem_ee1d32f6_provable_uninspected_shard_startup_bound() {
    const MIB: u64 = 1024 * 1024;
    let catalog = load_embedded_quant_catalog().unwrap();
    let receipts = load_embedded_calibration_receipts().unwrap();
    let q4 = catalog.find("Q4_0").unwrap();
    let dense = sample_dense_gqa_geometry();

    let host = HardwareProfile {
        profile_id: "tight-uma-2304m".to_string(),
        display_name: "Tight UMA 2304 MiB".to_string(),
        memory_topology: MemoryTopology::Unified {
            total_bytes: 4096 * MIB,
            gpu_working_set_bytes: 2_304 * MIB,
            sustained_bw_gb_s: Some(100.0),
            peak_bw_gb_s: Some(120.0),
        },
        interconnect_bw_gb_s: None,
        interconnect_latency_us: None,
        nvme_read_gb_s: Some(3.0),
        compute_ceilings: ComputeCeilings::default(),
        supported_hw_quants: Vec::new(),
        free_disk_bytes: Some(50 * GIB),
        probe_confidence: ProbeConfidence::ManualOverride,
        notes: Vec::new(),
    };

    let shard_one_tensor = 18 * MIB;
    let shard_two_size = 1_152 * MIB;
    let total_weights = 1_170 * MIB;
    let wl = WorkloadSpec {
        target_ctx: 512,
        concurrency: 1,
        kv_quant: KvQuantFormat::Q8_0,
        ..WorkloadSpec::default()
    };

    // (a) 18 MiB inspected shard 1 + 1,152 MiB uninspected shard 2 -> load_scratch = 1,152 MiB, startup_peak = 2,834 MiB, DoesNotFit.
    let remote_partial = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &wl,
        host: &host,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: total_weights,
        aux_bytes: 0,
        disk_footprint_bytes: total_weights,
        largest_tensor_bytes: Some(shard_one_tensor),
        largest_tensor_is_lower_bound: true,
        uninspected_max_shard_bytes: Some(shard_two_size),
    })
    .unwrap();
    let remote_pool = remote_partial.unified_pool.as_ref().unwrap();
    assert_eq!(remote_pool.load_scratch_bytes, shard_two_size);
    assert_eq!(remote_pool.startup_peak_bytes, 2_834 * MIB);
    assert_eq!(remote_partial.verdict, Verdict::DoesNotFit);
    assert_eq!(remote_partial.max_single_request_ctx, 0);
    assert_eq!(remote_partial.guaranteed_ctx_at_concurrency, 0);

    // (b) Local capped GGUF (`largest_tensor_bytes: None`, `uninspected_max_shard_bytes: Some(1,152 MiB)`) -> 1,152 MiB, DoesNotFit.
    let local_capped = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &wl,
        host: &host,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: total_weights,
        aux_bytes: 0,
        disk_footprint_bytes: total_weights,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: true,
        uninspected_max_shard_bytes: Some(shard_two_size),
    })
    .unwrap();
    let capped_pool = local_capped.unified_pool.as_ref().unwrap();
    assert_eq!(capped_pool.load_scratch_bytes, shard_two_size);
    assert_eq!(capped_pool.startup_peak_bytes, 2_834 * MIB);
    assert_eq!(local_capped.verdict, Verdict::DoesNotFit);

    // (c) Complete local GGUF (`largest_tensor_bytes: Some(18 MiB)`, `uninspected_max_shard_bytes: None`, `!is_lower_bound`) -> exact 18 MiB.
    let local_complete = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &wl,
        host: &host,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: total_weights,
        aux_bytes: 0,
        disk_footprint_bytes: total_weights,
        largest_tensor_bytes: Some(shard_one_tensor),
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let complete_pool = local_complete.unified_pool.as_ref().unwrap();
    assert_eq!(complete_pool.load_scratch_bytes, shard_one_tensor);

    // (d) End-to-end propagation via ObservedArtifact -> CandidateVariant -> build_projection_report.
    let mut geom = dense;
    geom.observed_artifacts = vec![ObservedArtifact {
        artifact_id: "shards:split-q4:2".to_string(),
        display_label: "Q4_0".to_string(),
        filenames: vec![
            "split-Q4_0-00001-of-00002.gguf".to_string(),
            "split-Q4_0-00002-of-00002.gguf".to_string(),
        ],
        quant_id: Some("Q4_0".to_string()),
        exact_bytes: total_weights,
        format: ArtifactFormat::Gguf,
        is_sharded: true,
        shard_count: 2,
        membership_source: "gguf_shard_pattern".to_string(),
        tensor_payload_bytes: Some(total_weights),
        largest_tensor_bytes: Some(shard_one_tensor),
        largest_tensor_is_lower_bound: false, // build_candidate_variants must set true when uninspected_max_shard_bytes is Some
        uninspected_max_shard_bytes: Some(shard_two_size),
    }];
    let candidates = build_candidate_variants(&geom, &catalog, &host, false);
    assert_eq!(candidates.len(), 1);
    assert!(candidates[0].largest_tensor_is_lower_bound);
    assert_eq!(
        candidates[0].uninspected_max_shard_bytes,
        Some(shard_two_size)
    );

    let report = build_projection_report(&ReportRequest {
        geometry: &geom,
        host: &host,
        workload: &wl,
        primary_allocator: AllocatorModel::LlamaCppUnified,
        compare_engines: false,
        catalog: &catalog,
        receipts: &receipts,
        is_local_source: false,
    })
    .unwrap();
    let row_pool = report.rows[0].placement.unified_pool.as_ref().unwrap();
    assert_eq!(row_pool.load_scratch_bytes, shard_two_size);
    assert_eq!(row_pool.startup_peak_bytes, 2_834 * MIB);
    assert_eq!(report.rows[0].placement.verdict, Verdict::DoesNotFit);
}

#[test]
/// Verifies BLOCKER `1f35ec218f93`: Path A interpolation requires bracket endpoints in ONE comparable cohort (`V-IC-06`).
///
/// Accepts no arguments. Returns `()` after asserting:
/// - two receipts differing only in `gen_tokens` (`512` vs `4,096`) do NOT interpolate (`RegimeEstimated`, empty `receipt_ids`);
/// - two receipts differing only in `engine_version` (`"b5000"` vs `"b5100"`) do NOT interpolate (`RegimeEstimated`, empty `receipt_ids`);
/// - two receipts differing only in `decode_scope` do NOT interpolate (`RegimeEstimated`);
/// - two receipts with identical `engine_version`, `gen_tokens`, `metric_definitions`, and canonical flags DO interpolate (`Interpolated`).
///
/// Panics on mismatch.
fn rem_1f35ec21_receipt_interpolation_requires_single_comparable_cohort() {
    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let mac = hosts.find("psychedervish").unwrap();
    let q4 = catalog.find("Q4_K_M").unwrap();
    let llama = sample_dense_gqa_geometry();
    let w_bytes = 5 * GIB;

    let make_receipt = |id: &str,
                        prompt_tokens: u64,
                        gen_tokens: u64,
                        engine_version: &str,
                        decode_scope: DecodeScope,
                        tg_tok_s: f64| CalibrationReceipt {
        receipt_id: id.to_string(),
        source_ref: "bench/cohort-test.json".to_string(),
        run_id: format!("run-{id}"),
        pp_run_id: None,
        tg_run_id: None,
        host_profile_id: "psychedervish".to_string(),
        engine: "llamacpp".to_string(),
        engine_version: engine_version.to_string(),
        model_family: "llama".to_string(),
        architecture_kind: ArchitectureKind::FullAttention,
        quant: "Q4_K_M".to_string(),
        effective_flags: vec![
            "--kv-unified".to_string(),
            "--cache-type-k q8_0".to_string(),
            "--cache-type-v q8_0".to_string(),
        ],
        prompt_tokens,
        gen_tokens,
        concurrency: 1,
        cache_state: CacheState::Cold,
        metric_definitions: ReceiptMetricDefinitions {
            decode_scope,
            ttft_definition: "prompt_eval_ms + first_decode_ms".to_string(),
            ttvt_definition: None,
        },
        pp_tok_s: 500.0,
        tg_tok_s,
        ttft_ms: None,
        ttvt_ms: None,
        startup_peak_mib: None,
        serving_peak_mib: None,
    };

    let wl_mid = WorkloadSpec {
        target_ctx: 8_192,
        concurrency: 1,
        kv_quant: KvQuantFormat::Q8_0,
        ..WorkloadSpec::default()
    };
    let place_mid = evaluate_placement(&PlacementInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_mid,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();

    // 1. Differing ONLY in gen_tokens (512 vs 4096) -> must NOT interpolate.
    let diff_gen = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![
            make_receipt(
                "r-4k-g512",
                4_096,
                512,
                "b5000",
                DecodeScope::PerSequence,
                36.0,
            ),
            make_receipt(
                "r-16k-g4096",
                16_384,
                4_096,
                "b5000",
                DecodeScope::PerSequence,
                24.0,
            ),
        ],
    };
    let fc_diff_gen = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_mid,
        host: mac,
        placement: &place_mid,
        receipts: &diff_gen,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(fc_diff_gen.evidence_source, EvidenceSource::RegimeEstimated);
    assert!(fc_diff_gen.receipt_ids.is_empty());

    // 2. Differing ONLY in engine_version ("b5000" vs "b5100") -> must NOT interpolate.
    let diff_ver = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![
            make_receipt(
                "r-4k-b5000",
                4_096,
                512,
                "b5000",
                DecodeScope::PerSequence,
                36.0,
            ),
            make_receipt(
                "r-16k-b5100",
                16_384,
                512,
                "b5100",
                DecodeScope::PerSequence,
                24.0,
            ),
        ],
    };
    let fc_diff_ver = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_mid,
        host: mac,
        placement: &place_mid,
        receipts: &diff_ver,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(fc_diff_ver.evidence_source, EvidenceSource::RegimeEstimated);
    assert!(fc_diff_ver.receipt_ids.is_empty());

    // 3. Differing ONLY in decode_scope (Aggregate vs PerSequence) -> must NOT interpolate.
    let diff_scope = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![
            make_receipt(
                "r-4k-agg",
                4_096,
                512,
                "b5000",
                DecodeScope::Aggregate,
                36.0,
            ),
            make_receipt(
                "r-16k-ps",
                16_384,
                512,
                "b5000",
                DecodeScope::PerSequence,
                24.0,
            ),
        ],
    };
    let fc_diff_scope = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_mid,
        host: mac,
        placement: &place_mid,
        receipts: &diff_scope,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(
        fc_diff_scope.evidence_source,
        EvidenceSource::RegimeEstimated
    );
    assert!(fc_diff_scope.receipt_ids.is_empty());

    // 4. Matching cohort (same engine_version, gen_tokens, metric_definitions, and canonical flags) -> Interpolated!
    let same_cohort = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![
            make_receipt(
                "r-4k-ok",
                4_096,
                512,
                "b5000",
                DecodeScope::PerSequence,
                36.0,
            ),
            make_receipt(
                "r-16k-ok",
                16_384,
                512,
                "b5000",
                DecodeScope::PerSequence,
                24.0,
            ),
        ],
    };
    let fc_ok = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_mid,
        host: mac,
        placement: &place_mid,
        receipts: &same_cohort,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(fc_ok.evidence_source, EvidenceSource::Interpolated);
    assert_eq!(
        fc_ok.receipt_ids,
        vec!["r-4k-ok".to_string(), "r-16k-ok".to_string()]
    );

    // 5. Exact prompt match with two different engine versions selects ONE deterministic cohort without mixing them.
    let wl_exact = WorkloadSpec {
        target_ctx: 4_096,
        concurrency: 1,
        kv_quant: KvQuantFormat::Q8_0,
        ..WorkloadSpec::default()
    };
    let place_exact = evaluate_placement(&PlacementInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_exact,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let multi_cohort_exact = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![
            make_receipt(
                "r-b5000",
                4_096,
                512,
                "b5000",
                DecodeScope::PerSequence,
                30.0,
            ),
            make_receipt(
                "r-b5100",
                4_096,
                512,
                "b5100",
                DecodeScope::PerSequence,
                40.0,
            ),
        ],
    };
    let fc_exact = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_exact,
        host: mac,
        placement: &place_exact,
        receipts: &multi_cohort_exact,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(fc_exact.evidence_source, EvidenceSource::MeasuredMatch);
    assert_eq!(
        fc_exact.receipt_ids,
        vec!["r-b5000".to_string()],
        "exact match must select one deterministic cohort instead of mixing engine versions"
    );
}

#[test]
/// Verifies BLOCKER `2f7a6ffabbd0`: speculative TTFT never uses steady-state speculative decode throughput (`V-IC-06`).
///
/// Accepts no arguments. Returns `()` after calling `forecast_speed` with `enable_speculative: true`
/// against two speculative receipts (`ttft_ms: None`, identical `pp_tok_s: 500.0`) having distinct,
/// uncapped `tg_tok_s` of `80.0` vs `800.0` and asserting `forecast_a.ttft_ms == forecast_b.ttft_ms`,
/// plus asserting an exact speculative receipt with `ttft_ms: Some(42.0)` still returns `Some(42.0)`.
/// Panics on mismatch.
fn rem_2f7a6ffa_speculative_ttft_independent_of_speculative_decode_rate() {
    let catalog = load_embedded_quant_catalog().unwrap();
    let q4 = catalog.find("Q4_K_M").unwrap();
    let llama = sample_dense_gqa_geometry();
    let w_bytes = 2 * GIB;

    // High-bandwidth host so Theoretical > 1,000 tok/s and neither 80.0 nor 800.0 is capped.
    let fast_host = HardwareProfile {
        profile_id: "fast-spec-host".to_string(),
        display_name: "Fast Speculative Test Host".to_string(),
        memory_topology: MemoryTopology::Unified {
            total_bytes: 64 * GIB,
            gpu_working_set_bytes: 48 * GIB,
            sustained_bw_gb_s: Some(2_400.0),
            peak_bw_gb_s: Some(3_000.0),
        },
        interconnect_bw_gb_s: None,
        interconnect_latency_us: None,
        nvme_read_gb_s: Some(5.0),
        compute_ceilings: ComputeCeilings {
            fp16_bf16_tflops: Some(500.0),
            fp8_tflops: None,
            fp4_tflops: None,
            int8_dp4a_tflops: None,
        },
        supported_hw_quants: Vec::new(),
        free_disk_bytes: Some(100 * GIB),
        probe_confidence: ProbeConfidence::DeclarativePreset,
        notes: Vec::new(),
    };

    let wl_spec = WorkloadSpec {
        target_ctx: 4_096,
        concurrency: 1,
        kv_quant: KvQuantFormat::Q8_0,
        enable_speculative: true,
        ..WorkloadSpec::default()
    };
    let place_spec = evaluate_placement(&PlacementInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_spec,
        host: &fast_host,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();

    let make_spec_receipt = |id: &str, tg_tok_s: f64, ttft_ms: Option<f64>| CalibrationReceipt {
        receipt_id: id.to_string(),
        source_ref: "bench/spec-ttft.json".to_string(),
        run_id: format!("run-{id}"),
        pp_run_id: None,
        tg_run_id: None,
        host_profile_id: "fast-spec-host".to_string(),
        engine: "llamacpp".to_string(),
        engine_version: "b5000".to_string(),
        model_family: "llama".to_string(),
        architecture_kind: ArchitectureKind::FullAttention,
        quant: "Q4_K_M".to_string(),
        effective_flags: vec![
            "--cache-type-k q8_0".to_string(),
            "--cache-type-v q8_0".to_string(),
            "--speculative".to_string(),
        ],
        prompt_tokens: 4_096,
        gen_tokens: 512,
        concurrency: 1,
        cache_state: CacheState::Cold,
        metric_definitions: ReceiptMetricDefinitions {
            decode_scope: DecodeScope::PerSequence,
            ttft_definition: "prompt_eval_ms + first_decode_ms".to_string(),
            ttvt_definition: None,
        },
        pp_tok_s: 500.0,
        tg_tok_s,
        ttft_ms,
        ttvt_ms: None,
        startup_peak_mib: None,
        serving_peak_mib: None,
    };

    let reg_a = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![make_spec_receipt("spec-80", 80.0, None)],
    };
    let reg_b = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![make_spec_receipt("spec-800", 800.0, None)],
    };

    let forecast_a = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_spec,
        host: &fast_host,
        placement: &place_spec,
        receipts: &reg_a,
        resident_weight_bytes: w_bytes,
    });
    let forecast_b = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_spec,
        host: &fast_host,
        placement: &place_spec,
        receipts: &reg_b,
        resident_weight_bytes: w_bytes,
    });

    assert_eq!(forecast_a.evidence_source, EvidenceSource::MeasuredMatch);
    assert_eq!(forecast_b.evidence_source, EvidenceSource::MeasuredMatch);
    assert!(
        forecast_b.estimated_per_seq_tok_s.unwrap().low_tok_s
            > forecast_a.estimated_per_seq_tok_s.unwrap().high_tok_s * 5.0,
        "speculative decode rates must be genuinely distinct and uncapped"
    );
    assert!(forecast_a.ttft_ms.is_some());
    assert_eq!(
        forecast_a.ttft_ms, forecast_b.ttft_ms,
        "speculative TTFT must be strictly independent of steady-state speculative tg_tok_s"
    );

    // Explicit measured TTFT on an exact speculative receipt is still honored directly.
    let reg_explicit = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![make_spec_receipt("spec-measured-ttft", 800.0, Some(42.0))],
    };
    let forecast_explicit = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_spec,
        host: &fast_host,
        placement: &place_spec,
        receipts: &reg_explicit,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(
        forecast_explicit.evidence_source,
        EvidenceSource::MeasuredMatch
    );
    assert_eq!(forecast_explicit.ttft_ms, Some(42.0));
}

#[test]
/// Verifies CONDITIONAL `c35a8706b24b`: reference-task context limits are enforced on both unknown-bandwidth and configured-context paths (`V-IC-02`, `V-IC-10`).
///
/// Accepts no arguments. Returns `()` after asserting:
/// - unknown bandwidth + reasoning model (`max_position_embeddings = 40,960`) reports BOTH the 46,080 vs 40,960 context shortfall AND unavailable speed;
/// - known bandwidth + `--task chat --ctx 8k` (`effective_ctx = 8,192`, `max_single_request_ctx = 40,960`) omits `task_duration` with `"Reference chat task (12288 tokens) exceeds configured context length (8192 tokens)."`;
/// - known bandwidth + `--task chat --ctx 12k` (`effective_ctx = 12,288`) returns `Some(task_duration)` and `task_duration_unavailable_reason: None`.
///
/// Panics on mismatch.
fn rem_c35a8706_reference_task_context_limit_and_unknown_bandwidth() {
    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let receipts = load_embedded_calibration_receipts().unwrap();
    let mac = hosts.find("psychedervish").unwrap();
    let q4 = catalog.find("Q4_K_M").unwrap();
    let w_bytes = 5 * GIB;

    let mut reasoning_40k = sample_dense_gqa_geometry();
    reasoning_40k.max_position_embeddings = 40_960;
    reasoning_40k.is_reasoning_model = Some(true);

    // 1. Unknown bandwidth + reasoning model (40,960 cap < 46,080 reasoning task) -> mentions BOTH context shortfall AND unavailable speed.
    let mut unknown_bw_mac = mac.clone();
    if let MemoryTopology::Unified {
        ref mut sustained_bw_gb_s,
        ref mut peak_bw_gb_s,
        ..
    } = unknown_bw_mac.memory_topology
    {
        *sustained_bw_gb_s = None;
        *peak_bw_gb_s = None;
    }
    let reasoning_wl = WorkloadSpec {
        target_ctx: 40_960,
        concurrency: 1,
        kv_quant: KvQuantFormat::Q8_0,
        task_profile: TaskProfile::Reasoning,
        ..WorkloadSpec::default()
    };
    let place_reasoning = evaluate_placement(&PlacementInput {
        geometry: &reasoning_40k,
        quant: q4,
        workload: &reasoning_wl,
        host: &unknown_bw_mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    assert_eq!(place_reasoning.verdict, Verdict::Fits);
    let fc_unk_reasoning = forecast_speed(&ForecastInput {
        geometry: &reasoning_40k,
        quant: q4,
        workload: &reasoning_wl,
        host: &unknown_bw_mac,
        placement: &place_reasoning,
        receipts: &receipts,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(
        fc_unk_reasoning.evidence_source,
        EvidenceSource::UnknownBandwidth
    );
    assert!(fc_unk_reasoning.task_duration.is_none());
    let unk_reason = fc_unk_reasoning
        .task_duration_unavailable_reason
        .as_deref()
        .expect("unknown bandwidth reasoning shortfall must populate reason");
    assert!(unk_reason.contains("46080"), "{unk_reason}");
    assert!(unk_reason.contains("40960"), "{unk_reason}");
    assert!(
        unk_reason.contains("Estimated speed is also unavailable for this hardware profile."),
        "{unk_reason}"
    );

    // 2. Known bandwidth + --task chat --ctx 8k (effective_ctx = 8,192, supported = 40,960) -> None + configured context shortfall.
    let chat_8k_wl = WorkloadSpec {
        target_ctx: 8_192,
        concurrency: 1,
        kv_quant: KvQuantFormat::Q8_0,
        task_profile: TaskProfile::StandardChat,
        ..WorkloadSpec::default()
    };
    let place_chat_8k = evaluate_placement(&PlacementInput {
        geometry: &reasoning_40k,
        quant: q4,
        workload: &chat_8k_wl,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    assert_eq!(place_chat_8k.max_single_request_ctx, 40_960);
    let fc_chat_8k = forecast_speed(&ForecastInput {
        geometry: &reasoning_40k,
        quant: q4,
        workload: &chat_8k_wl,
        host: mac,
        placement: &place_chat_8k,
        receipts: &receipts,
        resident_weight_bytes: w_bytes,
    });
    assert!(fc_chat_8k.task_duration.is_none());
    assert_eq!(
        fc_chat_8k.task_duration_unavailable_reason.as_deref(),
        Some("Reference chat task (12288 tokens) exceeds configured context length (8192 tokens).")
    );

    // 3. Known bandwidth + --task chat --ctx 12k (effective_ctx = 12,288) -> Some(task_duration) + None reason.
    let chat_12k_wl = WorkloadSpec {
        target_ctx: 12_288,
        ..chat_8k_wl
    };
    let place_chat_12k = evaluate_placement(&PlacementInput {
        geometry: &reasoning_40k,
        quant: q4,
        workload: &chat_12k_wl,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let fc_chat_12k = forecast_speed(&ForecastInput {
        geometry: &reasoning_40k,
        quant: q4,
        workload: &chat_12k_wl,
        host: mac,
        placement: &place_chat_12k,
        receipts: &receipts,
        resident_weight_bytes: w_bytes,
    });
    assert!(fc_chat_12k.task_duration.is_some());
    assert_eq!(fc_chat_12k.task_duration_unavailable_reason, None);
}

#[test]
/// Verifies BLOCKER `2ef25fdae31a`: multi-GPU TP2 startup scratch charges full `load_scratch_total` per active GPU rank (`V-IC-05`).
///
/// Accepts no arguments. Returns `()` after asserting that a 2-rank discrete placement charges
/// the full `2 GiB` startup scratch on BOTH `gpu:0` and `gpu:1` (never `1 GiB`) for both an
/// uninspected shard bound (`uninspected_max_shard_bytes = Some(2 GiB)`) and an exact largest
/// tensor (`largest_tensor_bytes = Some(2 GiB)`), and rejects fit when per-rank startup peak
/// overflows VRAM. Panics on mismatch.
fn rem_2ef25fda_tp2_per_rank_startup_scratch_not_divided() {
    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let tp2 = hosts.find("glytchbot-tp2").unwrap();
    let q4 = catalog.find("Q4_K_M").unwrap();
    let dense = sample_dense_gqa_geometry();
    let scratch_bytes = 2 * GIB;
    let w_bytes = 8 * GIB;
    let wl = WorkloadSpec {
        target_ctx: 4_096,
        concurrency: 1,
        kv_quant: KvQuantFormat::Fp8,
        ..WorkloadSpec::default()
    };

    // 1. Uninspected shard file bound (2 GiB): both gpu:0 and gpu:1 must charge full 2 GiB (NOT 1 GiB).
    let plan_shard_bound = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &wl,
        host: tp2,
        allocator: AllocatorModel::VllmPaged,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: true,
        uninspected_max_shard_bytes: Some(scratch_bytes),
    })
    .unwrap();
    assert_eq!(plan_shard_bound.gpu_pools.len(), 2);
    assert_eq!(plan_shard_bound.gpu_pools[0].pool_id, "gpu:0");
    assert_eq!(plan_shard_bound.gpu_pools[1].pool_id, "gpu:1");
    assert_eq!(
        plan_shard_bound.gpu_pools[0].load_scratch_bytes, scratch_bytes,
        "gpu:0 must charge full 2 GiB uninspected shard scratch without dividing by TP ranks"
    );
    assert_eq!(
        plan_shard_bound.gpu_pools[1].load_scratch_bytes, scratch_bytes,
        "gpu:1 must charge full 2 GiB uninspected shard scratch without dividing by TP ranks"
    );

    // 2. Exact largest_tensor_bytes (2 GiB): both gpu:0 and gpu:1 must charge full 2 GiB (NOT 1 GiB).
    let plan_exact_tensor = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &wl,
        host: tp2,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: Some(scratch_bytes),
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    assert_eq!(plan_exact_tensor.gpu_pools.len(), 2);
    assert_eq!(
        plan_exact_tensor.gpu_pools[0].load_scratch_bytes, scratch_bytes,
        "gpu:0 must charge full 2 GiB largest-tensor scratch without dividing by TP ranks"
    );
    assert_eq!(
        plan_exact_tensor.gpu_pools[1].load_scratch_bytes, scratch_bytes,
        "gpu:1 must charge full 2 GiB largest-tensor scratch without dividing by TP ranks"
    );

    // 3. Tight TP2 VRAM where full 2 GiB per-rank startup scratch exceeds usable VRAM, whereas a
    //    buggy halved 1 GiB scratch would have falsely fit.
    let mut tight_tp2 = tp2.clone();
    if let MemoryTopology::Discrete {
        ref mut gpu_ranks,
        ref mut host_ram_total_bytes,
        ref mut host_ram_usable_bytes,
        ..
    } = tight_tp2.memory_topology
    {
        for rank in gpu_ranks.iter_mut() {
            rank.vram_total_bytes = 8 * GIB;
            rank.vram_usable_bytes = 6 * GIB;
        }
        *host_ram_total_bytes = 0;
        *host_ram_usable_bytes = 0;
    }
    let tight_plan = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &wl,
        host: &tight_tp2,
        allocator: AllocatorModel::VllmPaged,
        resident_weight_bytes: 6 * GIB,
        aux_bytes: 0,
        disk_footprint_bytes: 6 * GIB,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: true,
        uninspected_max_shard_bytes: Some(3 * GIB),
    })
    .unwrap();
    assert_eq!(tight_plan.gpu_pools[0].load_scratch_bytes, 3 * GIB);
    assert_eq!(tight_plan.gpu_pools[1].load_scratch_bytes, 3 * GIB);
    assert_eq!(tight_plan.verdict, Verdict::DoesNotFit);
}

#[test]
/// Verifies BLOCKER `022a4a84f7e2`: logical vs physical batch controls and engine-scoped receipt flags are strictly separated (`V-IC-06`).
///
/// Accepts no arguments. Returns `()` after reproducing all three Wave 4 sandbox scenarios
/// (`different-logical-batch`, `distinct-explicit-controls`, `same-controls`) plus non-default
/// logical batch rejection and cross-engine flag rejection (`llamacpp`, `vllm`, `mlx`). Panics
/// on mismatch.
fn rem_022a4a84_separate_logical_and_physical_batch_controls() {
    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let mac = hosts.find("psychedervish").unwrap();
    let tp2 = hosts.find("glytchbot-tp2").unwrap();
    let q4 = catalog.find("Q4_K_M").unwrap();
    let llama = sample_dense_gqa_geometry();
    let w_bytes = 5 * GIB;

    let make_receipt =
        |id: &str, host_id: &str, engine: &str, prompt: u64, flags: Vec<&str>| CalibrationReceipt {
            receipt_id: id.to_string(),
            source_ref: "bench/wave4-batch-controls.json".to_string(),
            run_id: format!("run-{id}"),
            pp_run_id: None,
            tg_run_id: None,
            host_profile_id: host_id.to_string(),
            engine: engine.to_string(),
            engine_version: "b5000".to_string(),
            model_family: "llama".to_string(),
            architecture_kind: ArchitectureKind::FullAttention,
            quant: "Q4_K_M".to_string(),
            effective_flags: flags.into_iter().map(String::from).collect(),
            prompt_tokens: prompt,
            gen_tokens: 512,
            concurrency: 1,
            cache_state: CacheState::Cold,
            metric_definitions: ReceiptMetricDefinitions {
                decode_scope: DecodeScope::PerSequence,
                ttft_definition: "request_to_first_token".to_string(),
                ttvt_definition: None,
            },
            pp_tok_s: 420.0,
            tg_tok_s: 42.0,
            ttft_ms: None,
            ttvt_ms: None,
            startup_peak_mib: None,
            serving_peak_mib: None,
        };

    let wl_mid = WorkloadSpec {
        target_ctx: 16_384,
        concurrency: 1,
        kv_quant: KvQuantFormat::Q8_0,
        micro_batch_tokens: 512,
        ..WorkloadSpec::default()
    };
    let place_mid = evaluate_placement(&PlacementInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_mid,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();

    // 1. Wave 4 `different-logical-batch`: omitted `-b` vs `--batch-size 512` -> RegimeEstimated ([]).
    let diff_logical = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![
            make_receipt(
                "low",
                "psychedervish",
                "llamacpp",
                8_192,
                vec!["--cache-type-k q8_0", "--cache-type-v q8_0"],
            ),
            make_receipt(
                "high",
                "psychedervish",
                "llamacpp",
                32_768,
                vec![
                    "--cache-type-k q8_0",
                    "--cache-type-v q8_0",
                    "--batch-size 512",
                ],
            ),
        ],
    };
    let fc_diff_logical = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_mid,
        host: mac,
        placement: &place_mid,
        receipts: &diff_logical,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(
        fc_diff_logical.evidence_source,
        EvidenceSource::RegimeEstimated
    );
    assert!(fc_diff_logical.receipt_ids.is_empty());

    // 2. Wave 4 `distinct-explicit-controls`: `--ubatch-size 512` vs `--batch-size 512` -> RegimeEstimated ([]).
    let distinct_controls = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![
            make_receipt(
                "low",
                "psychedervish",
                "llamacpp",
                8_192,
                vec![
                    "--cache-type-k q8_0",
                    "--cache-type-v q8_0",
                    "--ubatch-size 512",
                ],
            ),
            make_receipt(
                "high",
                "psychedervish",
                "llamacpp",
                32_768,
                vec![
                    "--cache-type-k q8_0",
                    "--cache-type-v q8_0",
                    "--batch-size 512",
                ],
            ),
        ],
    };
    let fc_distinct = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_mid,
        host: mac,
        placement: &place_mid,
        receipts: &distinct_controls,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(fc_distinct.evidence_source, EvidenceSource::RegimeEstimated);
    assert!(fc_distinct.receipt_ids.is_empty());

    // 3. Wave 4 `same-controls`: BOTH endpoints `--batch-size 2048 --ubatch-size 512` -> Interpolated (["low", "high"]).
    let same_controls = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![
            make_receipt(
                "low",
                "psychedervish",
                "llamacpp",
                8_192,
                vec![
                    "--cache-type-k q8_0",
                    "--cache-type-v q8_0",
                    "--batch-size 2048",
                    "--ubatch-size 512",
                ],
            ),
            make_receipt(
                "high",
                "psychedervish",
                "llamacpp",
                32_768,
                vec![
                    "--cache-type-k q8_0",
                    "--cache-type-v q8_0",
                    "--batch-size 2048",
                    "--ubatch-size 512",
                ],
            ),
        ],
    };
    let fc_same = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_mid,
        host: mac,
        placement: &place_mid,
        receipts: &same_controls,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(fc_same.evidence_source, EvidenceSource::Interpolated);
    assert_eq!(
        fc_same.receipt_ids,
        vec!["low".to_string(), "high".to_string()]
    );

    // 4. Non-default logical batch (`--batch-size 4096`) or invalid `logical < physical` (`-b 256 -ub 512`) rejected.
    for (idx, flags) in [
        vec![
            "--cache-type-k q8_0",
            "--cache-type-v q8_0",
            "--batch-size 4096",
            "--ubatch-size 512",
        ],
        vec![
            "--cache-type-k q8_0",
            "--cache-type-v q8_0",
            "-b 256",
            "-ub 512",
        ],
        vec![
            "--cache-type-k q8_0",
            "--cache-type-v q8_0",
            "--max-num-batched-tokens 512",
        ],
        vec!["--kv-cache-dtype fp8"],
        vec!["--kv-bits 4"],
    ]
    .into_iter()
    .enumerate()
    {
        let reg = CalibrationReceiptRegistry {
            schema_version: 1,
            receipts: vec![make_receipt(
                &format!("llamacpp-reject-{idx}"),
                "psychedervish",
                "llamacpp",
                16_384,
                flags.clone(),
            )],
        };
        let fc = forecast_speed(&ForecastInput {
            geometry: &llama,
            quant: q4,
            workload: &wl_mid,
            host: mac,
            placement: &place_mid,
            receipts: &reg,
            resident_weight_bytes: w_bytes,
        });
        assert_eq!(
            fc.evidence_source,
            EvidenceSource::RegimeEstimated,
            "llamacpp must reject flags {:?}",
            flags
        );
    }

    // 5. Cross-engine rejection on vLLM (`--batch-size`, `--ubatch-size`, `-ctk`, `--kv-unified`, `--no-mmap`, `--kv-bits`)
    //    plus positive vLLM `--max-num-batched-tokens 512` and cohort separation vs omitted.
    let wl_vllm = WorkloadSpec {
        target_ctx: 16_384,
        concurrency: 1,
        kv_quant: KvQuantFormat::Fp8,
        micro_batch_tokens: 512,
        ..WorkloadSpec::default()
    };
    let place_vllm = evaluate_placement(&PlacementInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_vllm,
        host: tp2,
        allocator: AllocatorModel::VllmPaged,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();

    for (idx, flags) in [
        vec!["--kv-cache-dtype fp8", "-tp 2", "--batch-size 2048"],
        vec!["--kv-cache-dtype fp8", "-tp 2", "--ubatch-size 512"],
        vec!["--cache-type-k fp8", "--cache-type-v fp8", "-tp 2"],
        vec!["--kv-cache-dtype fp8", "-tp 2", "--kv-unified"],
        vec!["--kv-cache-dtype fp8", "-tp 2", "--no-mmap"],
        vec!["--kv-bits 4", "-tp 2"],
        vec![
            "--kv-cache-dtype fp8",
            "-tp 2",
            "--max-num-batched-tokens 1024",
        ],
    ]
    .into_iter()
    .enumerate()
    {
        let reg = CalibrationReceiptRegistry {
            schema_version: 1,
            receipts: vec![make_receipt(
                &format!("vllm-reject-{idx}"),
                "glytchbot-tp2",
                "vllm",
                16_384,
                flags.clone(),
            )],
        };
        let fc = forecast_speed(&ForecastInput {
            geometry: &llama,
            quant: q4,
            workload: &wl_vllm,
            host: tp2,
            placement: &place_vllm,
            receipts: &reg,
            resident_weight_bytes: w_bytes,
        });
        assert_eq!(
            fc.evidence_source,
            EvidenceSource::RegimeEstimated,
            "vLLM must reject cross-engine or mismatched flags {:?}",
            flags
        );
    }

    // Matching `--max-num-batched-tokens 512` on vLLM matches exact prompt, while mixing omitted vs explicit does not interpolate.
    let vllm_exact = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![make_receipt(
            "vllm-ok",
            "glytchbot-tp2",
            "vllm",
            16_384,
            vec![
                "--kv-cache-dtype fp8",
                "-tp 2",
                "--max-num-batched-tokens 512",
            ],
        )],
    };
    let fc_vllm_ok = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_vllm,
        host: tp2,
        placement: &place_vllm,
        receipts: &vllm_exact,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(fc_vllm_ok.evidence_source, EvidenceSource::MeasuredMatch);
    assert_eq!(fc_vllm_ok.receipt_ids, vec!["vllm-ok".to_string()]);

    let vllm_mixed_batched = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![
            make_receipt(
                "vllm-low-omitted",
                "glytchbot-tp2",
                "vllm",
                8_192,
                vec!["--kv-cache-dtype fp8", "-tp 2"],
            ),
            make_receipt(
                "vllm-high-explicit",
                "glytchbot-tp2",
                "vllm",
                32_768,
                vec![
                    "--kv-cache-dtype fp8",
                    "-tp 2",
                    "--max-num-batched-tokens 512",
                ],
            ),
        ],
    };
    let fc_vllm_mixed = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_vllm,
        host: tp2,
        placement: &place_vllm,
        receipts: &vllm_mixed_batched,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(
        fc_vllm_mixed.evidence_source,
        EvidenceSource::RegimeEstimated
    );
    assert!(fc_vllm_mixed.receipt_ids.is_empty());

    // 6. MLX accepts `--kv-bits 4` and rejects llama.cpp/vLLM-specific flags.
    let wl_mlx = WorkloadSpec {
        target_ctx: 16_384,
        concurrency: 1,
        kv_quant: KvQuantFormat::MlxAffine4BitG64,
        micro_batch_tokens: 512,
        ..WorkloadSpec::default()
    };
    let place_mlx = evaluate_placement(&PlacementInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_mlx,
        host: mac,
        allocator: AllocatorModel::MlxUnified,
        resident_weight_bytes: w_bytes,
        aux_bytes: 0,
        disk_footprint_bytes: w_bytes,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let mlx_ok = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: vec![make_receipt(
            "mlx-kv4",
            "psychedervish",
            "mlx",
            16_384,
            vec!["--kv-bits 4"],
        )],
    };
    let fc_mlx_ok = forecast_speed(&ForecastInput {
        geometry: &llama,
        quant: q4,
        workload: &wl_mlx,
        host: mac,
        placement: &place_mlx,
        receipts: &mlx_ok,
        resident_weight_bytes: w_bytes,
    });
    assert_eq!(fc_mlx_ok.evidence_source, EvidenceSource::MeasuredMatch);
    assert_eq!(fc_mlx_ok.receipt_ids, vec!["mlx-kv4".to_string()]);
}

#[test]
/// Verifies BLOCKER `cb5df5be6283`: `variants::is_gguf_shard_path` detects filename-split GGUF shards using the single canonical parser (`V-IC-05`, `V-IC-09`).
///
/// Accepts no arguments. Returns `()` after asserting `true` for canonical multi-shard `.gguf`
/// paths (including subdirectories and uppercase extensions) and `false` for unsharded GGUFs,
/// `00001-of-00001`, out-of-range shard indices, and Safetensors shard paths. Panics on mismatch.
fn rem_cb5df5be_is_gguf_shard_path_single_source_of_truth() {
    use glassbox_calc::variants::is_gguf_shard_path;

    assert!(is_gguf_shard_path("dir/model-Q4_K_M-00001-of-00004.gguf"));
    assert!(is_gguf_shard_path("model-Q4_K_M-00004-of-00004.GGUF"));
    assert!(!is_gguf_shard_path("model-Q4_K_M.gguf"));
    assert!(!is_gguf_shard_path("model-00001-of-00001.gguf"));
    assert!(!is_gguf_shard_path("model-00005-of-00004.gguf"));
    assert!(!is_gguf_shard_path("model-00000-of-00004.gguf"));
    assert!(!is_gguf_shard_path("model-00001-of-00004.safetensors"));
}

#[test]
/// Verifies Wave 6 `87ac04d40b3b`: generic remote Safetensors filenames defer quant resolution to `config.json` instead of hardcoding `BF16` (`V-IC-05`).
///
/// Accepts no arguments. Returns `()` after asserting that `group_file_tree` leaves `quant_id: None`
/// on generic Safetensors files, `normalize_from_hf_config` populates `quant_id` and generic
/// `display_label` from `quantization_config` (FP8, NVFP4, MXFP4, AWQ, GPTQ, compressed-tensors)
/// ahead of `torch_dtype` (F16, F32, FP8), preserves explicit artifact quant tags and GGUF entries,
/// and still falls back to `BF16` at candidate-scoring time when `config.json` omits both fields.
/// Panics on mismatch.
fn rem_87ac04d4_remote_safetensors_quant_provenance_from_config_json() {
    let shards = vec![
        RawFileEntry {
            filename: "model-00001-of-00002.safetensors".to_string(),
            bytes: 4_200_000_000,
        },
        RawFileEntry {
            filename: "model-00002-of-00002.safetensors".to_string(),
            bytes: 4_100_000_000,
        },
    ];

    // Both filename-derived shard grouping and explicit index weight_map grouping must leave
    // `quant_id` as `None` when filenames carry no explicit quantization token.
    let grouped_sharded = group_file_tree(&shards, None);
    assert_eq!(grouped_sharded.observed.len(), 1);
    assert_eq!(grouped_sharded.observed[0].quant_id, None);

    let grouped_indexed = group_file_tree(&[], Some(&shards));
    assert_eq!(grouped_indexed.observed.len(), 1);
    assert_eq!(grouped_indexed.observed[0].quant_id, None);
    assert_eq!(grouped_indexed.observed[0].display_label, "Safetensors");

    let single_st = group_file_tree(
        &[RawFileEntry {
            filename: "model.safetensors".to_string(),
            bytes: 8_000_000_000,
        }],
        None,
    );
    assert_eq!(single_st.observed.len(), 1);
    assert_eq!(single_st.observed[0].quant_id, None);

    // 1. Generic sharded Safetensors + config.json `quantization_config.quant_method = "fp8"`
    //    (alongside compute `torch_dtype = "bfloat16"`) must resolve to `FP8`, NOT `BF16`.
    let fp8_cfg = serde_json::json!({
        "model_type": "llama",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "max_position_embeddings": 131072,
        "vocab_size": 128256,
        "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "fp8"
        }
    });
    for observed in [
        grouped_sharded.observed.clone(),
        grouped_indexed.observed.clone(),
    ] {
        let geom = normalize_from_hf_config(NormalizeConfigRequest {
            source_ref: "org/Llama-3.1-8B-FP8",
            display_name: "Llama-3.1-8B-FP8",
            config_json: fp8_cfg.to_string().as_bytes(),
            tokenizer_config_json: None,
            config_is_target_owned: true,
            observed_artifacts: observed,
            auxiliary_artifacts: Vec::new(),
        })
        .expect("FP8 config normalizes cleanly");
        assert_eq!(geom.observed_artifacts.len(), 1);
        assert_eq!(geom.observed_artifacts[0].quant_id.as_deref(), Some("FP8"));
        assert_eq!(geom.observed_artifacts[0].display_label, "FP8");

        let catalog = load_embedded_quant_catalog().unwrap();
        let hosts = load_embedded_hardware_profiles().unwrap();
        let gb1 = hosts.find("glytchbot-1").unwrap();
        let variants = build_candidate_variants(&geom, &catalog, gb1, false);
        let obs_variant = variants
            .iter()
            .find(|v| v.origin == RowOrigin::Observed)
            .expect("observed FP8 variant present");
        assert_eq!(obs_variant.quant.quant_id, "FP8");
        assert_eq!(obs_variant.display_label, "FP8");
    }

    // 2. Verify additional quantization_config methods and torch_dtype fallbacks.
    let cases: Vec<(serde_json::Value, &str)> = vec![
        (
            serde_json::json!({ "quantization_config": { "quant_method": "nvfp4" } }),
            "NVFP4",
        ),
        (
            serde_json::json!({ "quantization_config": { "quant_method": "mxfp4" } }),
            "MXFP4",
        ),
        (
            serde_json::json!({ "quantization_config": { "quant_method": "awq", "bits": 4 } }),
            "AWQ",
        ),
        (
            serde_json::json!({ "quantization_config": { "quant_method": "gptq", "bits": 4 } }),
            "GPTQ",
        ),
        (
            serde_json::json!({
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "format": "float-quantized",
                    "config_groups": {
                        "group_0": { "weights": { "num_bits": 8, "type": "float" } }
                    }
                }
            }),
            "FP8",
        ),
        (serde_json::json!({ "torch_dtype": "float16" }), "F16"),
        (serde_json::json!({ "torch_dtype": "float32" }), "F32"),
        (serde_json::json!({ "torch_dtype": "float8_e4m3fn" }), "FP8"),
    ];
    for (extra, expected_quant) in cases {
        let mut cfg = serde_json::json!({
            "model_type": "llama",
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "max_position_embeddings": 131072,
            "vocab_size": 128256
        });
        let obj = cfg.as_object_mut().unwrap();
        for (k, v) in extra.as_object().unwrap() {
            obj.insert(k.clone(), v.clone());
        }
        let geom = normalize_from_hf_config(NormalizeConfigRequest {
            source_ref: "org/test-quant",
            display_name: "test-quant",
            config_json: cfg.to_string().as_bytes(),
            tokenizer_config_json: None,
            config_is_target_owned: true,
            observed_artifacts: single_st.observed.clone(),
            auxiliary_artifacts: Vec::new(),
        })
        .expect("config normalizes cleanly");
        assert_eq!(
            geom.observed_artifacts[0].quant_id.as_deref(),
            Some(expected_quant),
            "extra config {extra} should map to {expected_quant}"
        );
        assert_eq!(geom.observed_artifacts[0].display_label, expected_quant);
    }

    // 3. Explicit artifact quant_id and GGUF artifacts must NOT be overwritten by config.json.
    let explicit_fp8_st = ObservedArtifact {
        artifact_id: "safetensors:fp8/model.safetensors.index.json".to_string(),
        display_label: "FP8".to_string(),
        filenames: vec!["fp8/model-00001-of-00002.safetensors".to_string()],
        quant_id: Some("FP8".to_string()),
        exact_bytes: 8_000_000_000,
        format: ArtifactFormat::Safetensors,
        is_sharded: false,
        shard_count: 1,
        membership_source: "safetensors_index_weight_map".to_string(),
        tensor_payload_bytes: None,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    };
    let untagged_gguf = ObservedArtifact {
        artifact_id: "file:custom-model.gguf".to_string(),
        display_label: "custom-model.gguf".to_string(),
        filenames: vec!["custom-model.gguf".to_string()],
        quant_id: None,
        exact_bytes: 5_000_000_000,
        format: ArtifactFormat::Gguf,
        is_sharded: false,
        shard_count: 1,
        membership_source: "single_file".to_string(),
        tensor_payload_bytes: None,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    };
    let bf16_cfg = serde_json::json!({
        "model_type": "llama",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "max_position_embeddings": 131072,
        "vocab_size": 128256,
        "torch_dtype": "bfloat16"
    });
    let preserved = normalize_from_hf_config(NormalizeConfigRequest {
        source_ref: "org/mixed-repo",
        display_name: "mixed-repo",
        config_json: bf16_cfg.to_string().as_bytes(),
        tokenizer_config_json: None,
        config_is_target_owned: true,
        observed_artifacts: vec![explicit_fp8_st, untagged_gguf],
        auxiliary_artifacts: Vec::new(),
    })
    .expect("mixed repo normalizes cleanly");
    assert_eq!(
        preserved.observed_artifacts[0].quant_id.as_deref(),
        Some("FP8")
    );
    assert_eq!(preserved.observed_artifacts[1].quant_id, None);

    // 4. Generic Safetensors with neither quantization_config nor torch_dtype stays UNKNOWN at scoring
    //    (never fabricating BF16) while still emitting projected quantization tiers.
    let bare_cfg = serde_json::json!({
        "model_type": "llama",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "max_position_embeddings": 131072,
        "vocab_size": 128256
    });
    let bare_geom = normalize_from_hf_config(NormalizeConfigRequest {
        source_ref: "org/bare-safetensors",
        display_name: "bare-safetensors",
        config_json: bare_cfg.to_string().as_bytes(),
        tokenizer_config_json: None,
        config_is_target_owned: true,
        observed_artifacts: single_st.observed,
        auxiliary_artifacts: Vec::new(),
    })
    .expect("bare config normalizes cleanly");
    assert_eq!(bare_geom.observed_artifacts[0].quant_id, None);
    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let mac = hosts.find("psychedervish").unwrap();
    let bare_variants = build_candidate_variants(&bare_geom, &catalog, mac, false);
    let bare_obs = bare_variants
        .iter()
        .find(|v| v.origin == RowOrigin::Observed)
        .expect("observed unknown-precision variant present");
    assert_eq!(bare_obs.quant.quant_id, "UNKNOWN");
    assert_eq!(bare_obs.display_label, "Unknown");
    assert!(
        bare_variants
            .iter()
            .any(|v| v.origin == RowOrigin::Projected),
        "unknown-precision Safetensors repo must still emit projected tiers"
    );
}

#[test]
/// Verifies Wave 6 `008d697017e1`: primary VLM checkpoints containing `"Vision"` stay primary while auxiliary vision encoders/projectors remain excluded (`V-IC-05`).
///
/// Accepts no arguments. Returns `()` after asserting `Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf`
/// and `Qwen2.5-VL-Vision-7B-Q4_K_M.gguf` remain in `grouped.observed` and are selectable by
/// `select_primary_gguf_shard_one`, while `mmproj-BF16.gguf`, `vision_tower.safetensors`,
/// `clip-vision-model.gguf`, `vision-encoder.gguf`, `vision-proj-f16.gguf`,
/// `visual_encoder.safetensors`, `clip_model.gguf`, and `mm_projector.safetensors` classify as
/// auxiliaries. Panics on mismatch.
fn rem_008d6970_vision_aux_filename_heuristic_keeps_primary_vlms() {
    use glassbox_calc::variants::select_primary_gguf_shard_one;

    let files = vec![
        RawFileEntry {
            filename: "Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf".to_string(),
            bytes: 6_500_000_000,
        },
        RawFileEntry {
            filename: "Qwen2.5-VL-Vision-7B-Q4_K_M.gguf".to_string(),
            bytes: 4_700_000_000,
        },
        RawFileEntry {
            filename: "mmproj-BF16.gguf".to_string(),
            bytes: 900_000_000,
        },
        RawFileEntry {
            filename: "vision_tower.safetensors".to_string(),
            bytes: 800_000_000,
        },
        RawFileEntry {
            filename: "clip-vision-model.gguf".to_string(),
            bytes: 600_000_000,
        },
        RawFileEntry {
            filename: "vision-encoder.gguf".to_string(),
            bytes: 500_000_000,
        },
        RawFileEntry {
            filename: "vision-proj-f16.gguf".to_string(),
            bytes: 400_000_000,
        },
        RawFileEntry {
            filename: "visual_encoder.safetensors".to_string(),
            bytes: 350_000_000,
        },
        RawFileEntry {
            filename: "clip_model.gguf".to_string(),
            bytes: 300_000_000,
        },
        RawFileEntry {
            filename: "mm_projector.safetensors".to_string(),
            bytes: 250_000_000,
        },
    ];

    let grouped = group_file_tree(&files, None);
    let obs_names: Vec<&str> = grouped
        .observed
        .iter()
        .flat_map(|a| a.filenames.iter().map(String::as_str))
        .collect();
    assert_eq!(
        obs_names,
        vec![
            "Qwen2.5-VL-Vision-7B-Q4_K_M.gguf",
            "Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf",
        ],
        "primary VLM checkpoints with 'Vision' in their names must remain primary observed rows"
    );

    let aux_names: Vec<&str> = grouped
        .auxiliaries
        .iter()
        .map(|a| a.filename.as_str())
        .collect();
    for expected_aux in [
        "mmproj-BF16.gguf",
        "vision_tower.safetensors",
        "clip-vision-model.gguf",
        "vision-encoder.gguf",
        "vision-proj-f16.gguf",
        "visual_encoder.safetensors",
        "clip_model.gguf",
        "mm_projector.safetensors",
    ] {
        assert!(
            aux_names.contains(&expected_aux),
            "auxiliary vision module '{expected_aux}' must remain classified as auxiliary"
        );
    }

    assert_eq!(
        select_primary_gguf_shard_one(&files).as_deref(),
        Some("Qwen2.5-VL-Vision-7B-Q4_K_M.gguf")
    );

    // Verify Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf is selected when it is the sole primary VLM.
    let llama_only: Vec<RawFileEntry> = files
        .into_iter()
        .filter(|f| f.filename != "Qwen2.5-VL-Vision-7B-Q4_K_M.gguf")
        .collect();
    assert_eq!(
        select_primary_gguf_shard_one(&llama_only).as_deref(),
        Some("Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf")
    );
}

#[test]
/// Verifies Wave 6 `0e3533ba42f2`: every active discrete pool is checked against its own tight-margin threshold (`V-IC-04`, `V-IC-05`).
///
/// Accepts no arguments. Returns `()` after reproducing the exact Wave 6 discrete TP2 + `--no-mmap`
/// scenario (two 29 GiB usable GPUs each with ~3.5 GiB free clearing their 2.32 GiB 8% margin,
/// plus a 53 GiB usable host RAM pool with ~4.0 GiB free missing its 4.24 GiB 8% margin),
/// asserting `Verdict::TightFit` bound to `host_ram`, and asserting `Verdict::Fits` once host RAM
/// also clears its own 8% reserve. Panics on mismatch.
fn rem_0e3533ba_discrete_pool_tight_margin_checked_on_every_active_pool() {
    let catalog = load_embedded_quant_catalog().unwrap();
    let q4 = catalog.find("Q4_K_M").unwrap();
    // 70B-class dense geometry where ~48 GiB weights have realistic ~1.4% embedding share.
    let mut dense = sample_dense_gqa_geometry();
    dense.total_params = 70_000_000_000;
    dense.embedding_params = Some(1_000_000_000);

    let make_host = |host_ram_usable_gib: u64| HardwareProfile {
        profile_id: "wave6-tp2-discrete".to_string(),
        display_name: "Wave 6 Dual 29G + Discrete Host RAM".to_string(),
        memory_topology: MemoryTopology::Discrete {
            gpu_ranks: vec![
                GpuRank {
                    rank_index: 0,
                    name: "GPU 0".to_string(),
                    vram_total_bytes: 32 * GIB,
                    vram_usable_bytes: 29 * GIB,
                    sustained_bw_gb_s: Some(1_000.0),
                    peak_bw_gb_s: Some(1_000.0),
                },
                GpuRank {
                    rank_index: 1,
                    name: "GPU 1".to_string(),
                    vram_total_bytes: 32 * GIB,
                    vram_usable_bytes: 29 * GIB,
                    sustained_bw_gb_s: Some(1_000.0),
                    peak_bw_gb_s: Some(1_000.0),
                },
            ],
            host_ram_total_bytes: 64 * GIB,
            host_ram_usable_bytes: host_ram_usable_gib * GIB,
            host_ram_bw_gb_s: Some(80.0),
            pcie_bw_gb_s: Some(32.0),
        },
        interconnect_bw_gb_s: Some(32.0),
        interconnect_latency_us: Some(5.0),
        nvme_read_gb_s: Some(5.0),
        compute_ceilings: ComputeCeilings::default(),
        supported_hw_quants: vec!["BF16".to_string(), "F16".to_string()],
        free_disk_bytes: Some(500 * GIB),
        probe_confidence: ProbeConfidence::Exact,
        notes: Vec::new(),
    };

    let wl = WorkloadSpec {
        target_ctx: 4_096,
        concurrency: 1,
        kv_quant: KvQuantFormat::Q8_0,
        mmap_duplication_case: true,
        ..WorkloadSpec::default()
    };

    // 48 GiB weights + 0.5 GiB largest tensor + 0.5 GiB host runtime = 49 GiB host RAM peak.
    // On 53 GiB usable host RAM -> 4.0 GiB free (< 4.24 GiB 8% margin).
    // On two 29 GiB usable GPUs -> ~3.3 GiB free each (>= 2.32 GiB 8% margin, and < 4.0 GiB raw host headroom).
    let tight_host = make_host(53);
    let plan = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &wl,
        host: &tight_host,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: 48 * GIB,
        aux_bytes: 0,
        disk_footprint_bytes: 48 * GIB,
        largest_tensor_bytes: Some(512 * 1024 * 1024),
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .expect("discrete TP2 placement evaluates cleanly");

    let gpu_margin = ((29 * GIB) * 8) / 100;
    let host_margin = ((53 * GIB) * 8) / 100;
    let ram = plan.host_ram.as_ref().expect("host_ram pool modeled");

    // Confirm we reproduced the exact Wave 6 cross-pool inversion: GPUs have fewer raw free bytes
    // than host RAM yet clear their own 8% reserve, while host RAM misses its own 8% reserve.
    for gpu in &plan.gpu_pools {
        assert!(
            gpu.headroom_bytes >= gpu_margin as i64,
            "GPU {} headroom ({}) should clear its own 8% margin ({gpu_margin})",
            gpu.pool_id,
            gpu.headroom_bytes
        );
        assert!(
            gpu.headroom_bytes < ram.headroom_bytes,
            "GPU {} headroom ({}) should be lower in raw bytes than host RAM headroom ({})",
            gpu.pool_id,
            gpu.headroom_bytes,
            ram.headroom_bytes
        );
    }
    assert!(ram.headroom_bytes >= 0);
    assert!(
        (ram.headroom_bytes as u64) < host_margin,
        "host RAM headroom ({}) should miss its own 8% margin ({host_margin})",
        ram.headroom_bytes
    );

    assert_eq!(plan.verdict, Verdict::TightFit);
    assert_eq!(plan.binding_pool_id, "host_ram");
    assert_eq!(plan.headroom_bytes, ram.headroom_bytes);
    assert_eq!(plan.tight_margin_bytes, host_margin);

    // Control: once host RAM also clears its own 8% reserve (54 GiB usable -> 5.0 GiB free >= 4.32 GiB),
    // every active discrete pool clears its own reserve and the verdict becomes `Fits`.
    let roomy_host = make_host(54);
    let roomy_plan = evaluate_placement(&PlacementInput {
        geometry: &dense,
        quant: q4,
        workload: &wl,
        host: &roomy_host,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: 48 * GIB,
        aux_bytes: 0,
        disk_footprint_bytes: 48 * GIB,
        largest_tensor_bytes: Some(512 * 1024 * 1024),
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .expect("roomy discrete TP2 placement evaluates cleanly");
    assert_eq!(roomy_plan.verdict, Verdict::Fits);
}

#[test]
/// Verifies Wave 7 `641d8a31608f`: borrowed base-model `config.json` never copies quantization onto target Safetensors, and target-owned root `config.json` scopes hints strictly to root-level Safetensors (`V-IC-05`).
///
/// Accepts no arguments. Returns `()` after asserting that `config_is_target_owned: false` leaves
/// root Safetensors `quant_id` as `None` (ignoring both `quantization_config` and `torch_dtype`),
/// while `config_is_target_owned: true` tags root `model.safetensors` with `FP8` and leaves nested
/// `alt/model.safetensors`, `sub/model-00001-of-00002.safetensors`, and `alt\model.safetensors`
/// untagged (`quant_id == None`). Panics on mismatch.
fn rem_641d8a31_target_owned_config_provenance_and_root_scoping() {
    let fp8_cfg = serde_json::json!({
        "model_type": "llama",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "max_position_embeddings": 131072,
        "vocab_size": 128256,
        "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "fp8"
        }
    });
    let f16_cfg = serde_json::json!({
        "model_type": "llama",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "max_position_embeddings": 131072,
        "vocab_size": 128256,
        "torch_dtype": "float16"
    });

    let root_grouped = group_file_tree(
        &[RawFileEntry {
            filename: "model.safetensors".to_string(),
            bytes: 8_000_000_000,
        }],
        None,
    );
    assert_eq!(root_grouped.observed.len(), 1);
    assert_eq!(root_grouped.observed[0].quant_id, None);

    // 1. Borrowed base-model FP8 config.json (`config_is_target_owned: false`) MUST NOT apply FP8
    //    (or torch_dtype F16) onto the target repo's observed `model.safetensors`.
    for cfg in [&fp8_cfg, &f16_cfg] {
        let borrowed = normalize_from_hf_config(NormalizeConfigRequest {
            source_ref: "org/target-repo",
            display_name: "target-repo",
            config_json: cfg.to_string().as_bytes(),
            tokenizer_config_json: None,
            config_is_target_owned: false,
            observed_artifacts: root_grouped.observed.clone(),
            auxiliary_artifacts: Vec::new(),
        })
        .expect("borrowed base config normalizes cleanly");
        assert_eq!(borrowed.observed_artifacts.len(), 1);
        assert_eq!(
            borrowed.observed_artifacts[0].quant_id, None,
            "borrowed config.json must never overwrite target Safetensors quant_id"
        );
        assert_eq!(
            borrowed.observed_artifacts[0].display_label,
            "model.safetensors"
        );
    }

    // 2. Target-owned root FP8 config.json (`config_is_target_owned: true`) applies FP8 ONLY to
    //    root-level Safetensors (`model.safetensors`) and leaves nested subdirectory variants
    //    (`alt/model.safetensors`, `sub/model-00001-of-00002.safetensors`, `win\model.safetensors`)
    //    untagged (`quant_id == None`).
    let mixed_grouped = group_file_tree(
        &[
            RawFileEntry {
                filename: "model.safetensors".to_string(),
                bytes: 8_000_000_000,
            },
            RawFileEntry {
                filename: "alt/model.safetensors".to_string(),
                bytes: 16_000_000_000,
            },
            RawFileEntry {
                filename: "sub/model-00001-of-00002.safetensors".to_string(),
                bytes: 8_100_000_000,
            },
            RawFileEntry {
                filename: "sub/model-00002-of-00002.safetensors".to_string(),
                bytes: 8_100_000_000,
            },
            RawFileEntry {
                filename: r"win\model.safetensors".to_string(),
                bytes: 16_500_000_000,
            },
        ],
        None,
    );
    assert_eq!(mixed_grouped.observed.len(), 4);

    let owned = normalize_from_hf_config(NormalizeConfigRequest {
        source_ref: "org/target-fp8-with-nested-alt",
        display_name: "target-fp8-with-nested-alt",
        config_json: fp8_cfg.to_string().as_bytes(),
        tokenizer_config_json: None,
        config_is_target_owned: true,
        observed_artifacts: mixed_grouped.observed,
        auxiliary_artifacts: Vec::new(),
    })
    .expect("target-owned FP8 config normalizes cleanly");

    let root_art = owned
        .observed_artifacts
        .iter()
        .find(|a| a.filenames == vec!["model.safetensors".to_string()])
        .expect("root model.safetensors present");
    assert_eq!(root_art.quant_id.as_deref(), Some("FP8"));
    assert_eq!(root_art.display_label, "FP8");

    for nested_path in [
        "alt/model.safetensors",
        "sub/model-00001-of-00002.safetensors",
        r"win\model.safetensors",
    ] {
        let nested_art = owned
            .observed_artifacts
            .iter()
            .find(|a| a.filenames.iter().any(|f| f == nested_path))
            .unwrap_or_else(|| panic!("nested artifact '{nested_path}' present"));
        assert_eq!(
            nested_art.quant_id, None,
            "nested Safetensors artifact '{nested_path}' must NOT inherit root config.json FP8 hint"
        );
    }
}

#[test]
/// Verifies Wave 7 `651914f7ed2d`: standalone vision/visual/clip sidecars classify as auxiliaries without suppressing projected tiers, while primary VLM checkpoints remain primary (`V-IC-05`).
///
/// Accepts no arguments. Returns `()` after asserting `vision.gguf`, `vision-f16.gguf`,
/// `vision_q8_0.gguf`, `vision.safetensors`, `clip.gguf`, `clip-f16.gguf`, `subdir/vision.gguf`,
/// `vision_tower/model.safetensors`, and `Llama-3.2-11B-Vision-Instruct-mmproj-f16.gguf` separate
/// into `auxiliaries`, that a BF16 Safetensors repo plus `vision.gguf` still emits projected tiers,
/// and that `Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf`,
/// `Qwen2.5-VL-7B-Vision-Instruct-Q4_K_M.gguf`, `InternVL2-8B-Vision-Q4_K_M.gguf`, and
/// `Vision-7B-Instruct-Q4_K_M.gguf` stay primary observed rows. Panics on mismatch.
fn rem_651914f7_standalone_vision_sidecars_auxiliary_without_suppressing_projected_tiers() {
    use glassbox_calc::variants::select_primary_gguf_shard_one;

    let files = vec![
        // Primary VLM checkpoints that MUST stay primary observed rows.
        RawFileEntry {
            filename: "Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf".to_string(),
            bytes: 6_500_000_000,
        },
        RawFileEntry {
            filename: "Qwen2.5-VL-7B-Vision-Instruct-Q4_K_M.gguf".to_string(),
            bytes: 4_700_000_000,
        },
        RawFileEntry {
            filename: "InternVL2-8B-Vision-Q4_K_M.gguf".to_string(),
            bytes: 5_100_000_000,
        },
        RawFileEntry {
            filename: "Vision-7B-Instruct-Q4_K_M.gguf".to_string(),
            bytes: 4_400_000_000,
        },
        // Standalone vision/visual/clip sidecars and mmproj that MUST classify as auxiliaries.
        RawFileEntry {
            filename: "vision.gguf".to_string(),
            bytes: 900_000_000,
        },
        RawFileEntry {
            filename: "vision-f16.gguf".to_string(),
            bytes: 850_000_000,
        },
        RawFileEntry {
            filename: "vision_q8_0.gguf".to_string(),
            bytes: 480_000_000,
        },
        RawFileEntry {
            filename: "vision.safetensors".to_string(),
            bytes: 820_000_000,
        },
        RawFileEntry {
            filename: "clip.gguf".to_string(),
            bytes: 600_000_000,
        },
        RawFileEntry {
            filename: "clip-f16.gguf".to_string(),
            bytes: 620_000_000,
        },
        RawFileEntry {
            filename: "subdir/vision.gguf".to_string(),
            bytes: 610_000_000,
        },
        RawFileEntry {
            filename: "vision_tower/model.safetensors".to_string(),
            bytes: 790_000_000,
        },
        RawFileEntry {
            filename: "Llama-3.2-11B-Vision-Instruct-mmproj-f16.gguf".to_string(),
            bytes: 950_000_000,
        },
    ];

    let grouped = group_file_tree(&files, None);
    let obs_names: Vec<&str> = grouped
        .observed
        .iter()
        .flat_map(|a| a.filenames.iter().map(String::as_str))
        .collect();
    assert_eq!(
        obs_names,
        vec![
            "Vision-7B-Instruct-Q4_K_M.gguf",
            "Qwen2.5-VL-7B-Vision-Instruct-Q4_K_M.gguf",
            "InternVL2-8B-Vision-Q4_K_M.gguf",
            "Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf",
        ],
        "primary VLM checkpoints must remain primary observed rows"
    );

    for (expected_aux, expected_kind) in [
        ("vision.gguf", "vision_tower"),
        ("vision-f16.gguf", "vision_tower"),
        ("vision_q8_0.gguf", "vision_tower"),
        ("vision.safetensors", "vision_tower"),
        ("clip.gguf", "vision_tower"),
        ("clip-f16.gguf", "vision_tower"),
        ("subdir/vision.gguf", "vision_tower"),
        ("vision_tower/model.safetensors", "vision_tower"),
        ("Llama-3.2-11B-Vision-Instruct-mmproj-f16.gguf", "mmproj"),
    ] {
        let aux = grouped
            .auxiliaries
            .iter()
            .find(|a| a.filename == expected_aux)
            .unwrap_or_else(|| panic!("expected auxiliary '{expected_aux}' missing"));
        assert_eq!(
            aux.kind, expected_kind,
            "auxiliary '{expected_aux}' should classify as '{expected_kind}'"
        );
    }

    assert_eq!(
        select_primary_gguf_shard_one(&files).as_deref(),
        Some("Vision-7B-Instruct-Q4_K_M.gguf")
    );

    // BF16 Safetensors repo + standalone `vision.gguf`: `vision.gguf` must be excluded from primary
    // observed rows so projected GGUF tiers are NOT suppressed.
    let bf16_plus_vision = group_file_tree(
        &[
            RawFileEntry {
                filename: "model-00001-of-00002.safetensors".to_string(),
                bytes: 8_000_000_000,
            },
            RawFileEntry {
                filename: "model-00002-of-00002.safetensors".to_string(),
                bytes: 8_000_000_000,
            },
            RawFileEntry {
                filename: "vision.gguf".to_string(),
                bytes: 900_000_000,
            },
        ],
        None,
    );
    assert_eq!(bf16_plus_vision.observed.len(), 1);
    assert_eq!(
        bf16_plus_vision.observed[0].format,
        ArtifactFormat::Safetensors
    );
    assert_eq!(bf16_plus_vision.auxiliaries.len(), 1);
    assert_eq!(bf16_plus_vision.auxiliaries[0].filename, "vision.gguf");
    assert_eq!(bf16_plus_vision.auxiliaries[0].kind, "vision_tower");

    let mut geom = sample_dense_gqa_geometry();
    geom.observed_artifacts = bf16_plus_vision.observed;
    geom.auxiliary_artifacts = bf16_plus_vision.auxiliaries;

    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let gb1 = hosts.find("glytchbot-1").unwrap();
    let variants = build_candidate_variants(&geom, &catalog, gb1, false);
    assert!(
        variants.iter().any(|v| v.origin == RowOrigin::Projected),
        "standalone vision.gguf sidecar must NOT suppress projected tiers for BF16 Safetensors repo"
    );
    assert!(variants.iter().any(|v| v.row_id == "projected:q4_k_m"));
}

#[test]
/// Verifies Wave 7 helper `variants::parse_gguf_shard_ordinal` extracts 1-based `(index, count)` strictly for canonical `.gguf` shards (`V-IC-05`, `V-IC-09`).
///
/// Accepts no arguments. Returns `()` after asserting canonical multi-shard `.gguf` paths return
/// `Some((index, count))` and unsharded GGUFs, non-GGUF shards, and invalid ordinals return `None`.
/// Panics on mismatch.
fn wave7_parse_gguf_shard_ordinal_contract() {
    use glassbox_calc::variants::parse_gguf_shard_ordinal;

    assert_eq!(
        parse_gguf_shard_ordinal("model-00001-of-00002.gguf"),
        Some((1, 2))
    );
    assert_eq!(
        parse_gguf_shard_ordinal("model-00002-of-00002.gguf"),
        Some((2, 2))
    );
    assert_eq!(
        parse_gguf_shard_ordinal("sub/dir/model-Q4_K_M-00003-of-00004.GGUF"),
        Some((3, 4))
    );
    assert_eq!(parse_gguf_shard_ordinal("model.gguf"), None);
    assert_eq!(
        parse_gguf_shard_ordinal("model-00001-of-00002.safetensors"),
        None
    );
    assert_eq!(parse_gguf_shard_ordinal("model-00001-of-00001.gguf"), None);
    assert_eq!(parse_gguf_shard_ordinal("model-00000-of-00002.gguf"), None);
    assert_eq!(parse_gguf_shard_ordinal("model-00003-of-00002.gguf"), None);
}

#[test]
/// Verifies Wave 9 `306cdcfd168a`: Nemotron `hybrid_override_pattern` preserves `'-'` and `'E'` feed-forward-only blocks as `AttentionKind::None` with exact KV sizing (`V-IC-04`, `V-IC-05`, `V-IC-06`).
///
/// Accepts no arguments. Returns `()` after asserting exact attention/recurrent/none layer counts,
/// JSON serialization `{"kind":"none"}`, exact KV cache bytes for pinned Nemotron-3-Nano-30B-A3B
/// (128K F16 = `0.75 GiB`) and Nemotron-H-56B-Base-8K (8K F16), and clean handling of an
/// all-`AttentionKind::None` model. Panics on mismatch.
fn wave9_nemotron_hybrid_override_pattern_preserves_feed_forward_only_blocks() {
    let hosts = load_embedded_hardware_profiles().unwrap();
    let mac = hosts.find("psychedervish").unwrap();
    let catalog = load_embedded_quant_catalog().unwrap();
    let q4 = catalog.find("Q4_K_M").unwrap();

    // 1. Pinned NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 config (52 layers: 6 '*', 23 'M', 23 'E').
    let nano_cfg = serde_json::json!({
        "architectures": ["NemotronHForCausalLM"],
        "model_type": "nemotron_h",
        "hidden_size": 2688,
        "head_dim": 128,
        "intermediate_size": 1856,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "num_hidden_layers": 52,
        "max_position_embeddings": 262144,
        "vocab_size": 131072,
        "hybrid_override_pattern": "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
        "mamba_num_heads": 64,
        "mamba_head_dim": 64,
        "ssm_state_size": 128,
        "n_groups": 8,
        "conv_kernel": 4,
        "n_routed_experts": 128,
        "num_experts_per_tok": 6,
        "n_shared_experts": 1,
        "moe_intermediate_size": 1856,
        "moe_shared_expert_intermediate_size": 3712,
        "torch_dtype": "bfloat16"
    });
    let nano = normalize_from_hf_config(NormalizeConfigRequest {
        source_ref: "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        display_name: "Nemotron-3-Nano-30B-A3B",
        config_json: nano_cfg.to_string().as_bytes(),
        tokenizer_config_json: None,
        config_is_target_owned: true,
        observed_artifacts: Vec::new(),
        auxiliary_artifacts: Vec::new(),
    })
    .expect("Nemotron-3-Nano normalizes cleanly");

    assert_eq!(nano.num_layers(), 52);
    assert_eq!(nano.full_attention_layers(), 6);
    assert_eq!(nano.recurrent_ssm_layers(), 23);
    assert_eq!(nano.feed_forward_only_layers(), 23);
    assert_eq!(nano.architecture_kind(), ArchitectureKind::HybridSsm);
    assert_eq!(
        nano.layers
            .iter()
            .filter(|l| matches!(l.ffn, FfnKind::MoE { .. }))
            .count(),
        23,
        "only the 23 'E' blocks should carry MoE FFN layers"
    );
    assert_eq!(
        serde_json::to_value(&AttentionKind::None).unwrap(),
        serde_json::json!({ "kind": "none" })
    );

    let nano_wl = WorkloadSpec {
        target_ctx: 131_072,
        concurrency: 1,
        kv_quant: KvQuantFormat::F16,
        ..WorkloadSpec::default()
    };
    let nano_place = evaluate_placement(&PlacementInput {
        geometry: &nano,
        quant: q4,
        workload: &nano_wl,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: 18 * GIB,
        aux_bytes: 0,
        disk_footprint_bytes: 18 * GIB,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .expect("Nano placement succeeds");
    let expected_nano_kv = 6_u64 * 2 * 128 * 2 * 2 * 131_072; // 805_306_368 = 0.75 GiB
    assert_eq!(expected_nano_kv, 805_306_368);
    assert_eq!(
        nano_place.unified_pool.as_ref().unwrap().kv_cache_bytes,
        expected_nano_kv
    );

    // 2. Pinned Nemotron-H-56B-Base-8K config (118 layers: 10 '*', 54 'M', 54 '-').
    let n56b_cfg = serde_json::json!({
        "architectures": ["NemotronHForCausalLM"],
        "model_type": "nemotron_h",
        "hidden_size": 8192,
        "attention_head_dim": 128,
        "intermediate_size": 32768,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "num_hidden_layers": 118,
        "max_position_embeddings": 8192,
        "vocab_size": 131072,
        "hybrid_override_pattern": "M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M-",
        "mamba_num_heads": 256,
        "mamba_head_dim": 64,
        "ssm_state_size": 256,
        "n_groups": 8,
        "conv_kernel": 4,
        "torch_dtype": "bfloat16"
    });
    let n56b = normalize_from_hf_config(NormalizeConfigRequest {
        source_ref: "nvidia/Nemotron-H-56B-Base-8K",
        display_name: "Nemotron-H-56B",
        config_json: n56b_cfg.to_string().as_bytes(),
        tokenizer_config_json: None,
        config_is_target_owned: true,
        observed_artifacts: Vec::new(),
        auxiliary_artifacts: Vec::new(),
    })
    .expect("Nemotron-H-56B normalizes cleanly");

    assert_eq!(n56b.num_layers(), 118);
    assert_eq!(n56b.full_attention_layers(), 10);
    assert_eq!(n56b.recurrent_ssm_layers(), 54);
    assert_eq!(n56b.feed_forward_only_layers(), 54);
    assert_eq!(n56b.architecture_kind(), ArchitectureKind::HybridSsm);
    assert!(!n56b.is_moe());

    let n56b_wl = WorkloadSpec {
        target_ctx: 8_192,
        concurrency: 1,
        kv_quant: KvQuantFormat::F16,
        ..WorkloadSpec::default()
    };
    let n56b_place = evaluate_placement(&PlacementInput {
        geometry: &n56b,
        quant: q4,
        workload: &n56b_wl,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: 34 * GIB,
        aux_bytes: 0,
        disk_footprint_bytes: 34 * GIB,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .expect("56B placement succeeds");
    let expected_56b_kv = 10_u64 * 8 * 128 * 2 * 2 * 8_192;
    assert_eq!(
        n56b_place.unified_pool.as_ref().unwrap().kv_cache_bytes,
        expected_56b_kv
    );

    // 3. All-feed-forward-only (`AttentionKind::None`) model handles placement & forecasting cleanly.
    let all_none_cfg = serde_json::json!({
        "model_type": "nemotron_h",
        "hidden_size": 1024,
        "intermediate_size": 2048,
        "num_hidden_layers": 4,
        "max_position_embeddings": 8192,
        "vocab_size": 32000,
        "hybrid_override_pattern": "----"
    });
    let all_none = normalize_from_hf_config(NormalizeConfigRequest {
        source_ref: "test/all-ffn",
        display_name: "all-ffn",
        config_json: all_none_cfg.to_string().as_bytes(),
        tokenizer_config_json: None,
        config_is_target_owned: true,
        observed_artifacts: Vec::new(),
        auxiliary_artifacts: Vec::new(),
    })
    .expect("all-none model normalizes cleanly");
    assert_eq!(all_none.feed_forward_only_layers(), 4);
    assert_eq!(all_none.full_attention_layers(), 0);
    assert_eq!(all_none.recurrent_ssm_layers(), 0);

    let all_none_place = evaluate_placement(&PlacementInput {
        geometry: &all_none,
        quant: q4,
        workload: &n56b_wl,
        host: mac,
        allocator: AllocatorModel::LlamaCppUnified,
        resident_weight_bytes: 256 * 1024 * 1024,
        aux_bytes: 0,
        disk_footprint_bytes: 256 * 1024 * 1024,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .expect("all-none placement succeeds");
    assert_eq!(
        all_none_place.unified_pool.as_ref().unwrap().kv_cache_bytes,
        0
    );
    assert_eq!(all_none_place.recurrent_state_per_seq_bytes, 0);
    assert_eq!(all_none_place.max_single_request_ctx, 8_192);
    let all_none_fc = forecast_speed(&ForecastInput {
        geometry: &all_none,
        quant: q4,
        workload: &n56b_wl,
        host: mac,
        placement: &all_none_place,
        receipts: &CalibrationReceiptRegistry {
            schema_version: 1,
            receipts: Vec::new(),
        },
        resident_weight_bytes: 256 * 1024 * 1024,
    });
    assert!(
        all_none_fc
            .theoretical_per_seq_tok_s
            .is_some_and(|v| v > 0.0)
    );
}

#[test]
/// Verifies Wave 9 `8f25967a6423` & `b068494355a5`: TP2 KV-head replication/sharding forecast scaling and unknown multi-GPU interconnect omission (`V-IC-06`).
///
/// Accepts no arguments. Returns `()` after asserting:
/// - `tp2-unknown-link` (`ranks == 2`, `interconnect_bw_gb_s == None`) emits
///   `EvidenceSource::UnknownBandwidth` with `theoretical_per_seq_tok_s == None`, while `tp1` and
///   `tp2-known-link` remain numeric;
/// - under KV-dominated 128K F16 `VllmPaged`, `num_key_value_heads == 1` yields
///   `tp2_fast / tp1 ≈ 1.0` (within `0.05`) and `num_key_value_heads == 4` yields
///   `tp2_fast / tp1 ≈ 2.0` (within `0.05`);
/// - MLA replicated KV read on TP2 is likewise not divided by `2`.
///
/// Panics on mismatch.
fn wave9_tp2_replicated_vs_sharded_kv_and_unknown_interconnect_gate() {
    let hosts = load_embedded_hardware_profiles().unwrap();
    let tp2_base = hosts.find("glytchbot-tp2").unwrap();
    let catalog = load_embedded_quant_catalog().unwrap();
    let bf16 = catalog.find("BF16").unwrap();
    let empty_receipts = CalibrationReceiptRegistry {
        schema_version: 1,
        receipts: Vec::new(),
    };

    let make_profile = |id: &str, ranks: usize, bw: Option<f64>, lat: Option<f64>| {
        let mut p = tp2_base.clone();
        p.profile_id = id.to_string();
        if let MemoryTopology::Discrete {
            ref mut gpu_ranks, ..
        } = p.memory_topology
        {
            gpu_ranks.truncate(ranks);
        }
        p.interconnect_bw_gb_s = bw;
        p.interconnect_latency_us = lat;
        p
    };

    let tp1 = make_profile("tp1", 1, None, None);
    let tp2_unknown = make_profile("tp2-unknown-link", 2, None, None);
    let tp2_known = make_profile("tp2-known-link", 2, Some(14.81), Some(8.0));
    let tp2_fast = make_profile("tp2-fast-link", 2, Some(1_000_000_000.0), Some(1e-9));

    let wl = WorkloadSpec {
        target_ctx: 131_072,
        concurrency: 1,
        kv_quant: KvQuantFormat::F16,
        ..WorkloadSpec::default()
    };

    for heads in [1_u32, 4_u32] {
        let cfg = serde_json::json!({
            "model_type": "llama",
            "num_hidden_layers": 16,
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_attention_heads": 4,
            "num_key_value_heads": heads,
            "head_dim": 128,
            "max_position_embeddings": 196_608,
            "vocab_size": 32_000
        });
        let geom = normalize_from_hf_config(NormalizeConfigRequest {
            source_ref: "test/kv-heads",
            display_name: "kv-heads",
            config_json: cfg.to_string().as_bytes(),
            tokenizer_config_json: None,
            config_is_target_owned: true,
            observed_artifacts: Vec::new(),
            auxiliary_artifacts: Vec::new(),
        })
        .unwrap();
        let tiny_weights = 64 * 1024 * 1024;

        let eval = |host: &HardwareProfile| {
            let place = evaluate_placement(&PlacementInput {
                geometry: &geom,
                quant: bf16,
                workload: &wl,
                host,
                allocator: AllocatorModel::VllmPaged,
                resident_weight_bytes: tiny_weights,
                aux_bytes: 0,
                disk_footprint_bytes: tiny_weights,
                largest_tensor_bytes: None,
                largest_tensor_is_lower_bound: false,
                uninspected_max_shard_bytes: None,
            })
            .unwrap();
            let fc = forecast_speed(&ForecastInput {
                geometry: &geom,
                quant: bf16,
                workload: &wl,
                host,
                placement: &place,
                receipts: &empty_receipts,
                resident_weight_bytes: tiny_weights,
            });
            (place, fc)
        };

        let (_, fc_tp1) = eval(&tp1);
        let (_, fc_unknown) = eval(&tp2_unknown);
        let (_, fc_known) = eval(&tp2_known);
        let (_, fc_fast) = eval(&tp2_fast);

        assert_eq!(fc_unknown.evidence_source, EvidenceSource::UnknownBandwidth);
        assert!(
            fc_unknown.theoretical_per_seq_tok_s.is_none(),
            "tp2-unknown-link must omit numeric theoretical ceiling"
        );
        assert!(fc_unknown.estimated_per_seq_tok_s.is_none());
        assert!(fc_unknown.unknown_reason.is_some());

        let c_tp1 = fc_tp1
            .theoretical_per_seq_tok_s
            .expect("tp1 must produce numeric ceiling");
        assert!(
            fc_known.theoretical_per_seq_tok_s.is_some(),
            "tp2-known-link must produce numeric ceiling"
        );
        let c_fast = fc_fast
            .theoretical_per_seq_tok_s
            .expect("tp2-fast-link must produce numeric ceiling");

        let ratio = c_fast / c_tp1;
        let expected_ratio = if heads == 1 { 1.0 } else { 2.0 };
        assert!(
            (ratio - expected_ratio).abs() < 0.05,
            "heads={heads}: expected TP2/TP1 ratio ~{expected_ratio}, observed {ratio:.4} (tp1={c_tp1:.2}, tp2_fast={c_fast:.2})"
        );
    }

    // MLA compressed KV is replicated per rank on TP2 -> KV-dominated fast-link ratio ~1.0.
    let mla_cfg = serde_json::json!({
        "model_type": "deepseek_v3",
        "num_hidden_layers": 16,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_attention_heads": 4,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "qk_nope_head_dim": 128,
        "v_head_dim": 128,
        "max_position_embeddings": 196_608,
        "vocab_size": 32_000
    });
    let mla = normalize_from_hf_config(NormalizeConfigRequest {
        source_ref: "test/mla-tp2",
        display_name: "mla-tp2",
        config_json: mla_cfg.to_string().as_bytes(),
        tokenizer_config_json: None,
        config_is_target_owned: true,
        observed_artifacts: Vec::new(),
        auxiliary_artifacts: Vec::new(),
    })
    .unwrap();
    let tiny_weights = 64 * 1024 * 1024;
    let mla_place_1 = evaluate_placement(&PlacementInput {
        geometry: &mla,
        quant: bf16,
        workload: &wl,
        host: &tp1,
        allocator: AllocatorModel::VllmPaged,
        resident_weight_bytes: tiny_weights,
        aux_bytes: 0,
        disk_footprint_bytes: tiny_weights,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let mla_place_2 = evaluate_placement(&PlacementInput {
        geometry: &mla,
        quant: bf16,
        workload: &wl,
        host: &tp2_fast,
        allocator: AllocatorModel::VllmPaged,
        resident_weight_bytes: tiny_weights,
        aux_bytes: 0,
        disk_footprint_bytes: tiny_weights,
        largest_tensor_bytes: None,
        largest_tensor_is_lower_bound: false,
        uninspected_max_shard_bytes: None,
    })
    .unwrap();
    let mla_c1 = forecast_speed(&ForecastInput {
        geometry: &mla,
        quant: bf16,
        workload: &wl,
        host: &tp1,
        placement: &mla_place_1,
        receipts: &empty_receipts,
        resident_weight_bytes: tiny_weights,
    })
    .theoretical_per_seq_tok_s
    .unwrap();
    let mla_c2 = forecast_speed(&ForecastInput {
        geometry: &mla,
        quant: bf16,
        workload: &wl,
        host: &tp2_fast,
        placement: &mla_place_2,
        receipts: &empty_receipts,
        resident_weight_bytes: tiny_weights,
    })
    .theoretical_per_seq_tok_s
    .unwrap();
    let mla_ratio = mla_c2 / mla_c1;
    assert!(
        (mla_ratio - 1.0).abs() < 0.05,
        "MLA KV-dominated TP2/TP1 ratio must stay ~1.0 (replicated latent KV), got {mla_ratio:.4}"
    );
}

#[test]
/// Verifies Wave 9 `3096a22d1cb1`: exact-receipt TTFT only applies when receipt `prompt_tokens` matches the reference task prompt length (`V-IC-06`).
///
/// Accepts no arguments. Returns `()` after asserting that under `TaskProfile::StandardChat`
/// (`ref_input = 8192`), a 32K receipt (`ttft_ms = 65548.5`) does NOT leak into `speed.ttft_ms`
/// at `--ctx 32768`, whereas an 8K receipt (`ttft_ms = 16548.5`) DOES preserve `16548.5` at
/// `--ctx 8192`. Panics on mismatch.
fn wave9_receipt_ttft_requires_exact_prompt_length_match() {
    let hosts = load_embedded_hardware_profiles().unwrap();
    let mac = hosts.find("psychedervish").unwrap();
    let catalog = load_embedded_quant_catalog().unwrap();
    let q4 = catalog.find("Q4_K_M").unwrap();
    let llama = sample_dense_gqa_geometry();
    let w_bytes = 5 * GIB;

    let make_case = |ctx: u64, prompt: u64, ttft_ms: f64| {
        let wl = WorkloadSpec {
            target_ctx: ctx,
            concurrency: 1,
            kv_quant: KvQuantFormat::Q8_0,
            task_profile: TaskProfile::StandardChat,
            ..WorkloadSpec::default()
        };
        let place = evaluate_placement(&PlacementInput {
            geometry: &llama,
            quant: q4,
            workload: &wl,
            host: mac,
            allocator: AllocatorModel::LlamaCppUnified,
            resident_weight_bytes: w_bytes,
            aux_bytes: 0,
            disk_footprint_bytes: w_bytes,
            largest_tensor_bytes: None,
            largest_tensor_is_lower_bound: false,
            uninspected_max_shard_bytes: None,
        })
        .unwrap();
        let receipts = CalibrationReceiptRegistry {
            schema_version: 1,
            receipts: vec![CalibrationReceipt {
                receipt_id: format!("rcpt-{prompt}"),
                source_ref: "bench/latency-replay.json".to_string(),
                run_id: format!("run-{prompt}"),
                pp_run_id: None,
                tg_run_id: None,
                host_profile_id: "psychedervish".to_string(),
                engine: "llamacpp".to_string(),
                engine_version: "b5000".to_string(),
                model_family: "llama".to_string(),
                architecture_kind: ArchitectureKind::FullAttention,
                quant: "Q4_K_M".to_string(),
                effective_flags: vec![
                    "--kv-unified".to_string(),
                    "--cache-type-k q8_0".to_string(),
                    "--cache-type-v q8_0".to_string(),
                ],
                prompt_tokens: prompt,
                gen_tokens: 512,
                concurrency: 1,
                cache_state: CacheState::Cold,
                metric_definitions: ReceiptMetricDefinitions {
                    decode_scope: DecodeScope::PerSequence,
                    ttft_definition: "prompt_eval_ms + first_decode_ms".to_string(),
                    ttvt_definition: None,
                },
                pp_tok_s: 500.0,
                tg_tok_s: 80.0,
                ttft_ms: Some(ttft_ms),
                ttvt_ms: None,
                startup_peak_mib: None,
                serving_peak_mib: None,
            }],
        };
        forecast_speed(&ForecastInput {
            geometry: &llama,
            quant: q4,
            workload: &wl,
            host: mac,
            placement: &place,
            receipts: &receipts,
            resident_weight_bytes: w_bytes,
        })
    };

    // 32K receipt at --ctx 32768 with --task chat (8192 reference prompt): must NOT reuse 65548.5 ms.
    let fc_32k = make_case(32_768, 32_768, 65_548.5);
    assert_eq!(fc_32k.evidence_source, EvidenceSource::MeasuredMatch);
    let ttft_32k = fc_32k.ttft_ms.expect("derived ttft_ms present");
    assert!(
        (ttft_32k - 65_548.5).abs() > 10_000.0,
        "32K receipt TTFT (65548.5 ms) must not leak into 8K chat TTFT; got {ttft_32k:.2}"
    );
    assert!(
        (ttft_32k - 16_400.0).abs() < 2_000.0,
        "derived 8K chat TTFT at ~500 tok/s prefill should be ~16.4 s, got {ttft_32k:.2}"
    );

    // 8K receipt at --ctx 8192 with --task chat (8192 reference prompt): MUST preserve 16548.5 ms.
    let fc_8k = make_case(8_192, 8_192, 16_548.5);
    assert_eq!(fc_8k.evidence_source, EvidenceSource::MeasuredMatch);
    assert_eq!(fc_8k.ttft_ms, Some(16_548.5));
}

#[test]
/// Verifies Wave 9 `d0859eeeb50f`: receipt validation rejects mixed `pp_run_id`/`tg_run_id` provenance and `ttvt_ms` without `ttvt_definition` (`V-IC-07`).
///
/// Accepts no arguments. Returns `()` after asserting mixed-run JSON and Rust structs fail with
/// `InvalidReceiptMetric`, undefined `ttvt_ms` fails with `MissingReceiptField`, and consistent
/// single-run provenance passes validation. Panics on mismatch.
fn wave9_receipt_validation_rejects_mixed_provenance_and_undefined_ttvt() {
    use glassbox_calc::registry::{parse_calibration_receipts_json, validate_receipt_registry};

    let base_json = serde_json::json!({
        "schema_version": 1,
        "receipts": [{
            "receipt_id": "rcpt-base",
            "source_ref": "bench/run-1.json",
            "run_id": "run-1",
            "host_profile_id": "psychedervish",
            "engine": "llamacpp",
            "engine_version": "b5000",
            "model_family": "llama",
            "architecture_kind": "full_attention",
            "quant": "Q4_K_M",
            "effective_flags": [],
            "prompt_tokens": 8192,
            "gen_tokens": 512,
            "concurrency": 1,
            "cache_state": "cold",
            "metric_definitions": {
                "decode_scope": "per_sequence",
                "ttft_definition": "prompt_eval_ms + first_decode_ms",
                "ttvt_definition": null
            },
            "pp_tok_s": 500.0,
            "tg_tok_s": 80.0,
            "ttft_ms": 16548.5,
            "ttvt_ms": null,
            "startup_peak_mib": null,
            "serving_peak_mib": null
        }]
    });
    assert!(parse_calibration_receipts_json(&base_json.to_string()).is_ok());

    // 1. Mixed provenance: pp_run_id == run_id, tg_run_id == "other-run" -> rejected.
    let mut mixed_tg = base_json.clone();
    mixed_tg["receipts"][0]["pp_run_id"] = serde_json::json!("run-1");
    mixed_tg["receipts"][0]["tg_run_id"] = serde_json::json!("other-run");
    assert!(matches!(
        parse_calibration_receipts_json(&mixed_tg.to_string()),
        Err(CalcError::InvalidReceiptMetric {
            field: "tg_run_id",
            ..
        })
    ));

    // 2. Mismatched pp_run_id -> rejected.
    let mut mixed_pp = base_json.clone();
    mixed_pp["receipts"][0]["pp_run_id"] = serde_json::json!("other-run");
    assert!(matches!(
        parse_calibration_receipts_json(&mixed_pp.to_string()),
        Err(CalcError::InvalidReceiptMetric {
            field: "pp_run_id",
            ..
        })
    ));

    // 3. Blank pp_run_id -> rejected.
    let mut blank_pp = base_json.clone();
    blank_pp["receipts"][0]["pp_run_id"] = serde_json::json!("   ");
    assert!(matches!(
        parse_calibration_receipts_json(&blank_pp.to_string()),
        Err(CalcError::InvalidReceiptMetric {
            field: "pp_run_id",
            ..
        })
    ));

    // 4. Matching pp_run_id & tg_run_id equal to run_id -> accepted.
    let mut matching = base_json.clone();
    matching["receipts"][0]["pp_run_id"] = serde_json::json!("run-1");
    matching["receipts"][0]["tg_run_id"] = serde_json::json!("run-1");
    let parsed_match = parse_calibration_receipts_json(&matching.to_string())
        .expect("matching single-run provenance passes");
    assert!(validate_receipt_registry(&parsed_match).is_ok());

    // 5. Populated ttvt_ms with null ttvt_definition -> rejected.
    let mut missing_ttvt_def = base_json.clone();
    missing_ttvt_def["receipts"][0]["ttvt_ms"] = serde_json::json!(20000.0);
    assert!(matches!(
        parse_calibration_receipts_json(&missing_ttvt_def.to_string()),
        Err(CalcError::MissingReceiptField {
            field: "metric_definitions.ttvt_definition",
            ..
        })
    ));

    // 6. Populated ttvt_ms with blank ttvt_definition -> rejected.
    let mut blank_ttvt_def = base_json.clone();
    blank_ttvt_def["receipts"][0]["ttvt_ms"] = serde_json::json!(20000.0);
    blank_ttvt_def["receipts"][0]["metric_definitions"]["ttvt_definition"] =
        serde_json::json!("   ");
    assert!(matches!(
        parse_calibration_receipts_json(&blank_ttvt_def.to_string()),
        Err(CalcError::MissingReceiptField {
            field: "metric_definitions.ttvt_definition",
            ..
        })
    ));

    // 7. Populated ttvt_ms with non-empty ttvt_definition -> accepted.
    let mut valid_ttvt = base_json;
    valid_ttvt["receipts"][0]["ttvt_ms"] = serde_json::json!(20000.0);
    valid_ttvt["receipts"][0]["metric_definitions"]["ttvt_definition"] =
        serde_json::json!("ttft_ms + thinking_ms");
    assert!(parse_calibration_receipts_json(&valid_ttvt.to_string()).is_ok());
}

#[test]
/// Verifies Wave 9 `792d2573d3ed`, `8ca2aba661fd`, and `borrowed-precision`: nested vision primaries stay primary, mixed Safetensors indexes split auxiliaries, and borrowed untagged Safetensors keep `UNKNOWN` precision (`V-IC-05`).
///
/// Accepts no arguments. Returns `()` after asserting all three invariants and confirming projected
/// tiers are preserved for unknown-precision Safetensors. Panics on mismatch.
fn wave9_nested_vision_primary_mixed_index_and_unknown_safetensors_precision() {
    // 1. `vision/Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf` stays primary; `vision.gguf` stays auxiliary.
    let nested_files = vec![
        RawFileEntry {
            filename: "vision/Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf".to_string(),
            bytes: 6_500_000_000,
        },
        RawFileEntry {
            filename: "visual/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf".to_string(),
            bytes: 4_700_000_000,
        },
        RawFileEntry {
            filename: "vision.gguf".to_string(),
            bytes: 900_000_000,
        },
        RawFileEntry {
            filename: "subdir/vision.gguf".to_string(),
            bytes: 850_000_000,
        },
        RawFileEntry {
            filename: "vision_tower/weights.safetensors".to_string(),
            bytes: 800_000_000,
        },
    ];
    let nested_grouped = group_file_tree(&nested_files, None);
    let primary_paths: Vec<&str> = nested_grouped
        .observed
        .iter()
        .flat_map(|a| a.filenames.iter().map(String::as_str))
        .collect();
    assert_eq!(
        primary_paths,
        vec![
            "visual/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
            "vision/Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf",
        ]
    );
    let aux_paths: Vec<&str> = nested_grouped
        .auxiliaries
        .iter()
        .map(|a| a.filename.as_str())
        .collect();
    assert_eq!(
        aux_paths,
        vec![
            "subdir/vision.gguf",
            "vision.gguf",
            "vision_tower/weights.safetensors",
        ]
    );

    // 2. Mixed Safetensors index separates `vision.safetensors` and `mmproj.safetensors` into auxiliaries.
    let mixed_members = vec![
        RawFileEntry {
            filename: "model-00001-of-00002.safetensors".to_string(),
            bytes: 4_000_000_000,
        },
        RawFileEntry {
            filename: "model-00002-of-00002.safetensors".to_string(),
            bytes: 3_500_000_000,
        },
        RawFileEntry {
            filename: "vision.safetensors".to_string(),
            bytes: 900_000_000,
        },
        RawFileEntry {
            filename: "mmproj.safetensors".to_string(),
            bytes: 400_000_000,
        },
    ];
    let mixed_grouped = group_file_tree(&mixed_members, Some(&mixed_members));
    assert_eq!(mixed_grouped.observed.len(), 1);
    assert_eq!(
        mixed_grouped.observed[0].filenames,
        vec![
            "model-00001-of-00002.safetensors".to_string(),
            "model-00002-of-00002.safetensors".to_string(),
        ]
    );
    assert_eq!(mixed_grouped.observed[0].exact_bytes, 7_500_000_000);
    assert_eq!(mixed_grouped.observed[0].shard_count, 2);
    assert_eq!(mixed_grouped.auxiliaries.len(), 2);
    assert_eq!(mixed_grouped.auxiliaries[0].filename, "mmproj.safetensors");
    assert_eq!(mixed_grouped.auxiliaries[0].kind, "mmproj");
    assert_eq!(mixed_grouped.auxiliaries[1].filename, "vision.safetensors");
    assert_eq!(mixed_grouped.auxiliaries[1].kind, "vision_tower");

    // 3. Borrowed config + untagged Safetensors keeps `quant_id: None` on artifact and `"UNKNOWN"` on row.
    let borrowed_cfg = serde_json::json!({
        "model_type": "llama",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "max_position_embeddings": 131072,
        "vocab_size": 128256,
        "torch_dtype": "bfloat16",
        "quantization_config": { "quant_method": "fp8" }
    });
    let st_tree = group_file_tree(
        &[RawFileEntry {
            filename: "model.safetensors".to_string(),
            bytes: 8_000_000_000,
        }],
        None,
    );
    let borrowed_geom = normalize_from_hf_config(NormalizeConfigRequest {
        source_ref: "org/borrowed-quant-target",
        display_name: "borrowed-quant-target",
        config_json: borrowed_cfg.to_string().as_bytes(),
        tokenizer_config_json: None,
        config_is_target_owned: false,
        observed_artifacts: st_tree.observed,
        auxiliary_artifacts: Vec::new(),
    })
    .unwrap();
    assert_eq!(borrowed_geom.observed_artifacts[0].quant_id, None);

    let catalog = load_embedded_quant_catalog().unwrap();
    let hosts = load_embedded_hardware_profiles().unwrap();
    let mac = hosts.find("psychedervish").unwrap();
    let variants = build_candidate_variants(&borrowed_geom, &catalog, mac, false);
    let obs = variants
        .iter()
        .find(|v| v.origin == RowOrigin::Observed)
        .expect("observed row present");
    assert_eq!(obs.quant.quant_id, "UNKNOWN");
    assert_ne!(obs.quant.quant_id, "BF16");
    assert_ne!(obs.quant.quant_id, "FP8");
    assert_eq!(obs.display_label, "Unknown");
    assert!(
        variants.iter().any(|v| v.origin == RowOrigin::Projected),
        "unknown-precision Safetensors must preserve projected tiers"
    );

    // Local unknown-precision Safetensors also preserves projected tiers.
    let local_variants = build_candidate_variants(&borrowed_geom, &catalog, mac, true);
    assert!(
        local_variants
            .iter()
            .any(|v| v.origin == RowOrigin::Projected),
        "local unknown-precision Safetensors must preserve projected tiers"
    );
}
