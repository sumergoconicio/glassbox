//! Module: glassbox-calc model geometry normalization.
//! File: normalize.rs.
//! Responsibility: Normalize Hugging Face config JSON and GGUF metadata into authoritative per-layer ModelGeometry.

use crate::error::CalcError;
use crate::types::{
    AttentionKind, AuxiliaryArtifact, FfnKind, GeometryCompleteness, LayerGeometry, ModelGeometry,
    ObservedArtifact,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;

/// Hard upper bound on normalized layer count to prevent unbounded OOM allocation from untrusted headers.
pub const MAX_NORMALIZED_LAYERS: u32 = 4_096;

/// Default maximum context length used when a model config omits explicit context limits.
const DEFAULT_FALLBACK_MAX_CONTEXT: u64 = 4_096;

/// Default short-convolution kernel width for GDN and Mamba-2 recurrent layers when omitted.
const DEFAULT_RECURRENT_CONV_KERNEL: u32 = 4;

/// Default byte width per recurrent/SSM state element (`FP32`).
const DEFAULT_RECURRENT_STATE_DTYPE_BYTES: u32 = 4;

/// Standalone GGUF architectural metadata bundle decoupled from `glassbox-inspect`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RawGgufInput {
    /// Normalized GGUF `general.architecture` string (for example, `"llama"`, `"qwen3"`).
    pub architecture: Option<String>,
    /// Human-readable `general.name` string, if present.
    pub name: Option<String>,
    /// GGUF `general.file_type` quantization enum code, if present.
    pub file_type: Option<u32>,
    /// Vocabulary size from `tokenizer.ggml.tokens` header length, if observed.
    pub vocab_size: Option<u64>,
    /// True when the GGUF chat template contains explicit reasoning/thinking markers.
    pub chat_template_has_thinking: bool,
    /// Transformer or hybrid block count (`<arch>.block_count`).
    pub block_count: Option<u64>,
    /// Hidden dimension size (`<arch>.embedding_length`).
    pub embedding_length: Option<u64>,
    /// Maximum supported context length (`<arch>.context_length`).
    pub context_length: Option<u64>,
    /// Dense feed-forward intermediate width (`<arch>.feed_forward_length`).
    pub feed_forward_length: Option<u64>,
    /// Total routed MoE experts (`<arch>.expert_count`).
    pub expert_count: Option<u64>,
    /// Routed experts activated per token (`<arch>.expert_used_count`).
    pub expert_used_count: Option<u64>,
    /// Always-active shared MoE experts (`<arch>.expert_shared_count`).
    pub expert_shared_count: Option<u64>,
    /// Routed expert FFN intermediate width (`<arch>.expert_feed_forward_length`).
    pub expert_feed_forward_length: Option<u64>,
    /// Shared expert FFN intermediate width (`<arch>.expert_shared_feed_forward_length`).
    pub expert_shared_feed_forward_length: Option<u64>,
    /// Query attention head count (`<arch>.attention.head_count`).
    pub attention_head_count: Option<u64>,
    /// Key/value attention head count (`<arch>.attention.head_count_kv`).
    pub attention_head_count_kv: Option<u64>,
    /// Optional per-layer KV head counts (`0` denotes non-attention/recurrent layers).
    pub attention_head_count_kv_per_layer: Option<Vec<u64>>,
    /// Explicit attention key head dimension (`<arch>.attention.key_length`).
    pub attention_key_length: Option<u64>,
    /// Explicit attention value head dimension (`<arch>.attention.value_length`).
    pub attention_value_length: Option<u64>,
    /// Sliding-window attention token span (`<arch>.attention.sliding_window`).
    pub attention_sliding_window: Option<u64>,
    /// Optional per-layer sliding-window flags (`!= 0` enables sliding window).
    pub attention_sliding_window_pattern: Option<Vec<u64>>,
    /// DeepSeek MLA compressed KV latent rank (`<arch>.attention.kv_lora_rank`).
    pub attention_kv_lora_rank: Option<u64>,
    /// DeepSeek MLA key head dimension (`<arch>.attention.key_length_mla`).
    pub attention_key_length_mla: Option<u64>,
    /// DeepSeek MLA value head dimension (`<arch>.attention.value_length_mla`).
    pub attention_value_length_mla: Option<u64>,
    /// RoPE rotary dimension count (`<arch>.rope.dimension_count`).
    pub rope_dimension_count: Option<u64>,
    /// Pre-scaling original RoPE context length (`<arch>.rope.scaling.original_context_length`).
    pub rope_original_context_length: Option<u64>,
    /// SSM/Mamba inner projection dimension (`<arch>.ssm.inner_size`).
    pub ssm_inner_size: Option<u64>,
    /// SSM/Mamba recurrent state dimension (`<arch>.ssm.state_size`).
    pub ssm_state_size: Option<u64>,
    /// SSM/Mamba short-convolution kernel width (`<arch>.ssm.conv_kernel`).
    pub ssm_conv_kernel: Option<u64>,
    /// SSM/Mamba state group count (`<arch>.ssm.group_count`).
    pub ssm_group_count: Option<u64>,
    /// SSM/Mamba time-step rank (`<arch>.ssm.time_step_rank`).
    pub ssm_time_step_rank: Option<u64>,
    /// Optional per-layer SSM/recurrent pattern (`!= 0` marks a recurrent layer).
    pub ssm_layer_pattern: Option<Vec<u64>>,
    /// Interval at which full-attention layers recur in hybrid models.
    pub full_attention_interval: Option<u64>,
    /// Exact total logical tensor elements across the checkpoint, when scanned.
    pub total_elements: Option<u64>,
    /// Exact total unpadded tensor payload bytes across the checkpoint, when scanned.
    pub total_unpadded_bytes: Option<u64>,
    /// Largest single tensor payload size in bytes, when scanned.
    pub largest_tensor_bytes: Option<u64>,
}

/// Request payload for normalizing a Hugging Face `config.json` into [`ModelGeometry`].
#[derive(Debug, Clone)]
pub struct NormalizeConfigRequest<'a> {
    /// Repository ID (`org/repo`) or local filesystem path.
    pub source_ref: &'a str,
    /// Human-readable display name for headers and reports.
    pub display_name: &'a str,
    /// Raw UTF-8 bytes of `config.json`.
    pub config_json: &'a [u8],
    /// Optional raw UTF-8 bytes of `tokenizer_config.json` for reasoning marker inspection.
    pub tokenizer_config_json: Option<&'a [u8]>,
    /// Observed primary model weight artifacts.
    pub observed_artifacts: Vec<ObservedArtifact>,
    /// Observed auxiliary artifacts separated from primary LLM variants.
    pub auxiliary_artifacts: Vec<AuxiliaryArtifact>,
}

/// Internal unified architectural descriptor shared by HF config and GGUF normalization paths.
struct LayerBuildSpec {
    num_layers: u32,
    hidden_size: u64,
    vocab_size: Option<u64>,
    tie_word_embeddings: bool,
    intermediate_size: Option<u64>,
    num_q_heads: Option<u32>,
    num_kv_heads: Option<u32>,
    global_num_kv_heads: Option<u32>,
    kv_heads_per_layer: Option<Vec<u64>>,
    head_dim_k: Option<u32>,
    head_dim_v: Option<u32>,
    global_head_dim_k: Option<u32>,
    global_head_dim_v: Option<u32>,
    sliding_window: Option<u64>,
    sliding_window_interval: Option<u64>,
    sliding_window_flags: Option<Vec<bool>>,
    full_attention_interval: Option<u64>,
    layer_types: Option<Vec<String>>,
    ssm_flags: Option<Vec<bool>>,
    ssm_inner_size: Option<u64>,
    ssm_state_size: Option<u64>,
    ssm_conv_kernel: Option<u32>,
    mla: Option<MlaDims>,
    recurrent: Option<RecurrentDims>,
    moe: Option<MoeDims>,
    observed_total_params: Option<u64>,
}

/// Normalized DeepSeek-style MLA dimensions extracted from config or GGUF metadata.
#[derive(Debug, Clone, Copy)]
struct MlaDims {
    kv_lora_rank: u32,
    qk_rope_head_dim: u32,
    qk_nope_head_dim: u32,
    v_head_dim: u32,
    pad_bytes: u32,
    q_lora_rank: Option<u32>,
}

/// Normalized recurrent/SSM layer state dimensions (GDN or Mamba-2/Jamba/Nemotron-H).
#[derive(Debug, Clone, Copy)]
struct RecurrentDims {
    conv_channels: u64,
    conv_kernel: u32,
    state_elements: u64,
    state_dtype_bytes: u32,
}

/// Normalized Mixture-of-Experts configuration across layers.
#[derive(Debug, Clone)]
struct MoeDims {
    num_experts: u32,
    top_k: u32,
    shared_experts: u32,
    moe_intermediate_size: Option<u64>,
    shared_intermediate_size: Option<u64>,
    first_k_dense_replace: u32,
    decoder_sparse_step: u32,
    mlp_only_layers: BTreeSet<u32>,
}

/// Output of the shared per-layer geometry and analytical parameter builder.
struct BuiltLayers {
    layers: Vec<LayerGeometry>,
    total_params: u64,
    active_params: Option<u64>,
    embedding_params: Option<u64>,
    fit_completeness: GeometryCompleteness,
    speed_completeness: GeometryCompleteness,
    assumptions: Vec<String>,
}

/// Normalizes a Hugging Face `config.json` (and optional `tokenizer_config.json`) into [`ModelGeometry`].
///
/// Accepts a [`NormalizeConfigRequest`] containing raw config bytes and observed artifacts.
/// Unwraps `text_config` ahead of top-level keys for VLM configs, builds per-layer attention,
/// sliding-window, MLA, recurrent/GDN/Mamba-2, and MoE schedules, derives analytical parameter
/// counts when unobserved, and checks explicit reasoning markers without using filename heuristics.
/// Returns a normalized [`ModelGeometry`] or [`CalcError::InsufficientGeometry`] if JSON is
/// malformed or required dimensions (`num_hidden_layers`, `hidden_size`, attention/SSM geometry)
/// are missing or invalid.
pub fn normalize_from_hf_config(
    req: NormalizeConfigRequest<'_>,
) -> Result<ModelGeometry, CalcError> {
    let root: Value =
        serde_json::from_slice(req.config_json).map_err(|err| CalcError::InsufficientGeometry {
            detail: format!("failed to parse config.json: {err}"),
        })?;
    if !root.is_object() {
        return Err(CalcError::InsufficientGeometry {
            detail: "config.json root must be a JSON object".to_string(),
        });
    }

    let text_cfg = root.get("text_config").filter(|v| v.is_object());
    let mut assumptions = Vec::new();
    let mut fit_completeness = GeometryCompleteness::Exact;
    let mut speed_completeness = GeometryCompleteness::Exact;

    let architecture_family = extract_architecture_family(text_cfg, &root);
    let num_layers_u64 = get_u64(
        text_cfg,
        &root,
        &["num_hidden_layers", "n_layer", "num_layers"],
    )
    .ok_or_else(|| CalcError::InsufficientGeometry {
        detail: "missing required num_hidden_layers in config.json".to_string(),
    })?;
    if num_layers_u64 == 0 || num_layers_u64 > u64::from(MAX_NORMALIZED_LAYERS) {
        return Err(CalcError::InsufficientGeometry {
            detail: format!(
                "num_hidden_layers ({num_layers_u64}) must be in 1..={MAX_NORMALIZED_LAYERS}"
            ),
        });
    }
    let num_layers =
        u32::try_from(num_layers_u64).map_err(|_| CalcError::InsufficientGeometry {
            detail: format!("num_hidden_layers ({num_layers_u64}) exceeds u32 range"),
        })?;

    let hidden_size =
        get_u64(text_cfg, &root, &["hidden_size", "d_model", "n_embd"]).ok_or_else(|| {
            CalcError::InsufficientGeometry {
                detail: "missing required hidden_size in config.json".to_string(),
            }
        })?;
    if hidden_size == 0 {
        return Err(CalcError::InsufficientGeometry {
            detail: "hidden_size must be greater than zero".to_string(),
        });
    }

    let max_position_embeddings =
        extract_hf_max_context(text_cfg, &root, &mut fit_completeness, &mut assumptions)?;

    let vocab_size = get_u64(text_cfg, &root, &["vocab_size", "padded_vocab_size"]);
    let tie_word_embeddings = get_bool(text_cfg, &root, &["tie_word_embeddings"]).unwrap_or(false);
    let intermediate_size = get_u64(
        text_cfg,
        &root,
        &["intermediate_size", "ffn_dim", "n_inner", "d_ff"],
    );

    let num_q_heads = get_u32(
        text_cfg,
        &root,
        &["num_attention_heads", "n_head", "num_heads"],
    );
    let num_kv_heads = extract_hf_kv_heads(text_cfg, &root);
    let global_num_kv_heads =
        get_u32(text_cfg, &root, &["num_global_key_value_heads"]).filter(|&v| v > 0);
    let explicit_head_dim = get_u32(text_cfg, &root, &["head_dim", "qk_head_dim"]);
    let explicit_v_head_dim = get_u32(text_cfg, &root, &["v_head_dim", "value_head_dim"]);
    let global_head_dim = get_u32(text_cfg, &root, &["global_head_dim"]);

    let use_sliding = get_bool(text_cfg, &root, &["use_sliding_window"]);
    let sliding_window = if use_sliding == Some(false) {
        None
    } else {
        get_u64(text_cfg, &root, &["sliding_window"]).filter(|&w| w > 0)
    };
    let (sliding_window_interval, sliding_window_flags) =
        extract_hf_sliding_pattern(text_cfg, &root)?;
    let full_attention_interval = get_u64(
        text_cfg,
        &root,
        &["full_attention_interval", "attn_layer_period"],
    )
    .filter(|&v| v > 0);
    let layer_types = extract_hf_layer_types(text_cfg, &root)?;
    let mla = extract_hf_mla(text_cfg, &root);
    let recurrent = extract_hf_recurrent(text_cfg, &root, hidden_size)?;
    let moe = extract_hf_moe(text_cfg, &root)?;

    let (is_reasoning_model, reasoning_evidence) =
        detect_hf_reasoning_markers(text_cfg, &root, req.tokenizer_config_json);

    let has_vision_config = root.get("vision_config").is_some_and(Value::is_object);
    let vision_or_aux_bytes = sum_required_aux_bytes(&req.auxiliary_artifacts)?;
    if has_vision_config && vision_or_aux_bytes == 0 {
        assumptions.push(
            "VLM vision_config detected; text_config geometry normalized with vision tower weights included in checkpoint footprint."
                .to_string(),
        );
    }

    let spec = LayerBuildSpec {
        num_layers,
        hidden_size,
        vocab_size,
        tie_word_embeddings,
        intermediate_size,
        num_q_heads,
        num_kv_heads,
        global_num_kv_heads,
        kv_heads_per_layer: None,
        head_dim_k: explicit_head_dim,
        head_dim_v: explicit_v_head_dim.or(explicit_head_dim),
        global_head_dim_k: global_head_dim,
        global_head_dim_v: global_head_dim,
        sliding_window,
        sliding_window_interval,
        sliding_window_flags,
        full_attention_interval,
        layer_types,
        ssm_flags: None,
        ssm_inner_size: get_u64(text_cfg, &root, &["ssm_inner_size", "mamba_d_inner"]),
        ssm_state_size: get_u64(text_cfg, &root, &["ssm_state_size", "mamba_d_state"]),
        ssm_conv_kernel: get_u32(text_cfg, &root, &["ssm_conv_kernel", "mamba_d_conv"]),
        mla,
        recurrent,
        moe,
        observed_total_params: None,
    };

    let built = build_layers_and_params(&spec)?;
    fit_completeness = worst_completeness(fit_completeness, built.fit_completeness);
    speed_completeness = worst_completeness(speed_completeness, built.speed_completeness);
    assumptions.extend(built.assumptions);

    Ok(ModelGeometry {
        display_name: req.display_name.to_string(),
        source_ref: req.source_ref.to_string(),
        architecture_family,
        is_reasoning_model,
        reasoning_evidence,
        total_params: built.total_params,
        active_params: built.active_params,
        embedding_params: built.embedding_params,
        hidden_size,
        vocab_size,
        vision_or_aux_bytes,
        layers: built.layers,
        max_position_embeddings,
        fit_completeness,
        speed_completeness,
        assumptions,
        observed_artifacts: req.observed_artifacts,
        auxiliary_artifacts: req.auxiliary_artifacts,
    })
}

/// Normalizes GGUF architectural metadata into an authoritative per-layer [`ModelGeometry`].
///
/// Accepts `source_ref`, `display_name`, a [`RawGgufInput`] bundle, observed weight artifacts, and
/// auxiliary artifacts. Reuses the shared per-layer builder to construct GQA, sliding-window, MLA,
/// recurrent/SSM, and MoE layers and uses `gguf.total_elements` directly for `total_params` when
/// observed. Returns [`ModelGeometry`] or [`CalcError::InsufficientGeometry`] when mandatory block,
/// hidden-size, or attention/SSM dimensions are absent.
pub fn normalize_from_gguf(
    source_ref: &str,
    display_name: &str,
    gguf: &RawGgufInput,
    observed: Vec<ObservedArtifact>,
    auxiliaries: Vec<AuxiliaryArtifact>,
) -> Result<ModelGeometry, CalcError> {
    let mut assumptions = Vec::new();
    let mut fit_completeness = GeometryCompleteness::Exact;
    let mut speed_completeness = GeometryCompleteness::Exact;

    let block_count = gguf
        .block_count
        .ok_or_else(|| CalcError::InsufficientGeometry {
            detail: "missing required GGUF block_count".to_string(),
        })?;
    if block_count == 0 || block_count > u64::from(MAX_NORMALIZED_LAYERS) {
        return Err(CalcError::InsufficientGeometry {
            detail: format!(
                "GGUF block_count ({block_count}) must be in 1..={MAX_NORMALIZED_LAYERS}"
            ),
        });
    }
    let num_layers = u32::try_from(block_count).map_err(|_| CalcError::InsufficientGeometry {
        detail: format!("GGUF block_count ({block_count}) exceeds u32 range"),
    })?;

    if let Some(per_layer) = &gguf.attention_head_count_kv_per_layer
        && per_layer.len() > MAX_NORMALIZED_LAYERS as usize
    {
        return Err(CalcError::InsufficientGeometry {
            detail: format!(
                "GGUF attention_head_count_kv_per_layer length ({}) exceeds maximum ({MAX_NORMALIZED_LAYERS})",
                per_layer.len()
            ),
        });
    }
    if let Some(pattern) = &gguf.attention_sliding_window_pattern
        && pattern.len() > MAX_NORMALIZED_LAYERS as usize
    {
        return Err(CalcError::InsufficientGeometry {
            detail: format!(
                "GGUF attention_sliding_window_pattern length ({}) exceeds maximum ({MAX_NORMALIZED_LAYERS})",
                pattern.len()
            ),
        });
    }
    if let Some(pattern) = &gguf.ssm_layer_pattern
        && pattern.len() > MAX_NORMALIZED_LAYERS as usize
    {
        return Err(CalcError::InsufficientGeometry {
            detail: format!(
                "GGUF ssm_layer_pattern length ({}) exceeds maximum ({MAX_NORMALIZED_LAYERS})",
                pattern.len()
            ),
        });
    }

    let hidden_size = gguf
        .embedding_length
        .ok_or_else(|| CalcError::InsufficientGeometry {
            detail: "missing required GGUF embedding_length".to_string(),
        })?;
    if hidden_size == 0 {
        return Err(CalcError::InsufficientGeometry {
            detail: "GGUF embedding_length must be greater than zero".to_string(),
        });
    }

    let max_position_embeddings = match gguf.context_length.or(gguf.rope_original_context_length) {
        Some(ctx) if ctx > 0 => ctx,
        Some(_) => {
            return Err(CalcError::InsufficientGeometry {
                detail: "GGUF context_length must be greater than zero".to_string(),
            });
        }
        None => {
            fit_completeness = GeometryCompleteness::PartialWithAssumptions;
            assumptions.push(format!(
                "GGUF context_length missing; assumed {DEFAULT_FALLBACK_MAX_CONTEXT} tokens."
            ));
            DEFAULT_FALLBACK_MAX_CONTEXT
        }
    };

    let architecture_family = gguf
        .architecture
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| "unknown".to_string());

    let num_q_heads = gguf
        .attention_head_count
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0);
    let num_kv_heads = gguf
        .attention_head_count_kv
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0);

    let head_dim_k = gguf
        .attention_key_length
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0);
    let head_dim_v = gguf
        .attention_value_length
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .or(head_dim_k);

    let mla = gguf
        .attention_kv_lora_rank
        .filter(|&r| r > 0)
        .and_then(|rank| {
            let kv_lora_rank = u32::try_from(rank).ok()?;
            let qk_rope_head_dim = gguf
                .rope_dimension_count
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v > 0)
                .unwrap_or(64);
            let qk_nope_head_dim = gguf
                .attention_key_length_mla
                .and_then(|v| u32::try_from(v).ok())
                .map(|total| total.saturating_sub(qk_rope_head_dim))
                .or(head_dim_k)
                .unwrap_or(128);
            let v_head_dim = gguf
                .attention_value_length_mla
                .and_then(|v| u32::try_from(v).ok())
                .or(head_dim_v)
                .unwrap_or(128);
            Some(MlaDims {
                kv_lora_rank,
                qk_rope_head_dim,
                qk_nope_head_dim,
                v_head_dim,
                pad_bytes: 0,
                q_lora_rank: None,
            })
        });

    let recurrent = extract_gguf_recurrent(gguf)?;
    let moe = extract_gguf_moe(gguf);

    let sliding_window_flags = gguf
        .attention_sliding_window_pattern
        .as_ref()
        .map(|flags| flags.iter().map(|&v| v != 0).collect());
    let ssm_flags = gguf
        .ssm_layer_pattern
        .as_ref()
        .map(|flags| flags.iter().map(|&v| v != 0).collect());

    let (is_reasoning_model, reasoning_evidence) = if gguf.chat_template_has_thinking {
        (
            Some(true),
            Some("GGUF tokenizer.chat_template contains explicit thinking markers".to_string()),
        )
    } else {
        (None, None)
    };

    let vision_or_aux_bytes = sum_required_aux_bytes(&auxiliaries)?;

    let spec = LayerBuildSpec {
        num_layers,
        hidden_size,
        vocab_size: gguf.vocab_size,
        tie_word_embeddings: false,
        intermediate_size: gguf.feed_forward_length,
        num_q_heads,
        num_kv_heads,
        global_num_kv_heads: None,
        kv_heads_per_layer: gguf.attention_head_count_kv_per_layer.clone(),
        head_dim_k,
        head_dim_v,
        global_head_dim_k: None,
        global_head_dim_v: None,
        sliding_window: gguf.attention_sliding_window.filter(|&w| w > 0),
        sliding_window_interval: None,
        sliding_window_flags,
        full_attention_interval: gguf.full_attention_interval.filter(|&v| v > 0),
        layer_types: None,
        ssm_flags,
        ssm_inner_size: gguf.ssm_inner_size.filter(|&v| v > 0),
        ssm_state_size: gguf.ssm_state_size.filter(|&v| v > 0),
        ssm_conv_kernel: gguf
            .ssm_conv_kernel
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0),
        mla,
        recurrent,
        moe,
        observed_total_params: gguf.total_elements.filter(|&e| e > 0),
    };

    let built = build_layers_and_params(&spec)?;
    fit_completeness = worst_completeness(fit_completeness, built.fit_completeness);
    speed_completeness = worst_completeness(speed_completeness, built.speed_completeness);
    assumptions.extend(built.assumptions);

    Ok(ModelGeometry {
        display_name: display_name.to_string(),
        source_ref: source_ref.to_string(),
        architecture_family,
        is_reasoning_model,
        reasoning_evidence,
        total_params: built.total_params,
        active_params: built.active_params,
        embedding_params: built.embedding_params,
        hidden_size,
        vocab_size: gguf.vocab_size,
        vision_or_aux_bytes,
        layers: built.layers,
        max_position_embeddings,
        fit_completeness,
        speed_completeness,
        assumptions,
        observed_artifacts: observed,
        auxiliary_artifacts: auxiliaries,
    })
}

/// Builds the authoritative `Vec<LayerGeometry>` and analytical parameter totals from a [`LayerBuildSpec`].
///
/// Accepts `spec: &LayerBuildSpec`. Resolves per-layer attention/recurrent kinds, MoE expert
/// schedules, analytical total/active/embedding parameters, and independent fit vs. speed
/// completeness grades. Returns [`BuiltLayers`] or [`CalcError`] on missing mandatory dimensions or
/// checked integer overflow.
fn build_layers_and_params(spec: &LayerBuildSpec) -> Result<BuiltLayers, CalcError> {
    if spec.num_layers == 0 || spec.num_layers > MAX_NORMALIZED_LAYERS {
        return Err(CalcError::InsufficientGeometry {
            detail: format!(
                "layer count ({}) must be in 1..={MAX_NORMALIZED_LAYERS}",
                spec.num_layers
            ),
        });
    }
    let max_len = MAX_NORMALIZED_LAYERS as usize;
    if let Some(types) = &spec.layer_types
        && types.len() > max_len
    {
        return Err(CalcError::InsufficientGeometry {
            detail: format!(
                "layer_types length ({}) exceeds maximum ({MAX_NORMALIZED_LAYERS})",
                types.len()
            ),
        });
    }
    if let Some(per_layer) = &spec.kv_heads_per_layer
        && per_layer.len() > max_len
    {
        return Err(CalcError::InsufficientGeometry {
            detail: format!(
                "kv_heads_per_layer length ({}) exceeds maximum ({MAX_NORMALIZED_LAYERS})",
                per_layer.len()
            ),
        });
    }
    if let Some(flags) = &spec.sliding_window_flags
        && flags.len() > max_len
    {
        return Err(CalcError::InsufficientGeometry {
            detail: format!(
                "sliding_window_flags length ({}) exceeds maximum ({MAX_NORMALIZED_LAYERS})",
                flags.len()
            ),
        });
    }
    if let Some(flags) = &spec.ssm_flags
        && flags.len() > max_len
    {
        return Err(CalcError::InsufficientGeometry {
            detail: format!(
                "ssm_flags length ({}) exceeds maximum ({MAX_NORMALIZED_LAYERS})",
                flags.len()
            ),
        });
    }

    let mut assumptions = Vec::new();
    let mut fit_completeness = GeometryCompleteness::Exact;
    let mut speed_completeness = GeometryCompleteness::Exact;

    let resolved_head_dim_k = resolve_head_dim(
        spec.head_dim_k,
        spec.hidden_size,
        spec.num_q_heads,
        &mut fit_completeness,
        &mut assumptions,
    );
    let resolved_head_dim_v = spec.head_dim_v.or(resolved_head_dim_k);
    let resolved_global_k = spec.global_head_dim_k.or(resolved_head_dim_k);
    let resolved_global_v = spec.global_head_dim_v.or(resolved_head_dim_v);

    let has_per_layer_kv = spec
        .kv_heads_per_layer
        .as_ref()
        .is_some_and(|per_layer| !per_layer.is_empty());

    let default_kv_heads = match (spec.num_kv_heads, spec.num_q_heads) {
        (Some(kv), _) => Some(kv),
        (None, Some(q)) if !has_per_layer_kv => {
            if spec.mla.is_none() {
                fit_completeness = worst_completeness(
                    fit_completeness,
                    GeometryCompleteness::PartialWithAssumptions,
                );
                assumptions.push(format!(
                    "num_key_value_heads omitted; assumed MHA with {q} KV heads."
                ));
            }
            Some(q)
        }
        _ => None,
    };

    let mut layers = Vec::with_capacity(spec.num_layers as usize);
    for layer_idx in 0..spec.num_layers {
        let attention = resolve_layer_attention(
            spec,
            layer_idx,
            default_kv_heads,
            resolved_head_dim_k,
            resolved_head_dim_v,
            resolved_global_k,
            resolved_global_v,
        )?;
        let ffn = resolve_layer_ffn(spec, layer_idx, &mut speed_completeness, &mut assumptions)?;
        layers.push(LayerGeometry {
            layer_index: layer_idx,
            attention,
            ffn,
        });
    }

    let (analytical_total, active_opt, embedding_params) = estimate_model_parameters(
        spec,
        &layers,
        resolved_head_dim_k,
        resolved_head_dim_v,
        &mut fit_completeness,
        &mut speed_completeness,
        &mut assumptions,
    )?;

    let total_params = if let Some(obs) = spec.observed_total_params {
        obs
    } else {
        analytical_total
    };

    let active_params = active_opt.map(|active| active.min(total_params));

    Ok(BuiltLayers {
        layers,
        total_params,
        active_params,
        embedding_params,
        fit_completeness,
        speed_completeness,
        assumptions,
    })
}

/// Resolves the [`AttentionKind`] for one layer index using explicit schedules or family rules.
///
/// Accepts `spec`, zero-based `layer_idx`, default KV head count, and resolved local/global head
/// dimensions. Returns [`AttentionKind`] or [`CalcError::InsufficientGeometry`] when required
/// attention or recurrent dimensions are absent for that layer.
fn resolve_layer_attention(
    spec: &LayerBuildSpec,
    layer_idx: u32,
    default_kv_heads: Option<u32>,
    head_dim_k: Option<u32>,
    head_dim_v: Option<u32>,
    global_head_dim_k: Option<u32>,
    global_head_dim_v: Option<u32>,
) -> Result<AttentionKind, CalcError> {
    let idx = layer_idx as usize;

    // 1. Explicit per-layer `layer_types` array takes highest precedence.
    if let Some(types) = &spec.layer_types
        && let Some(kind_str) = types.get(idx)
    {
        let lower = kind_str.trim().to_ascii_lowercase();
        if lower.contains("linear")
            || lower.contains("gdn")
            || lower.contains("deltanet")
            || lower.contains("mamba")
            || lower.contains("ssm")
            || lower.contains("recurrent")
            || lower.contains("conv")
        {
            return make_recurrent_kind(spec.recurrent, layer_idx);
        }
        if lower.contains("sliding") || lower.contains("local") {
            let window = spec
                .sliding_window
                .ok_or_else(|| CalcError::InsufficientGeometry {
                    detail: format!(
                        "layer {layer_idx} declared as '{kind_str}' without sliding_window size"
                    ),
                })?;
            return make_sliding_kind(spec, idx, default_kv_heads, head_dim_k, head_dim_v, window);
        }
        if let Some(mla) = spec.mla {
            return Ok(make_mla_kind(mla));
        }
        return make_full_gqa_kind(
            spec,
            idx,
            default_kv_heads,
            global_head_dim_k,
            global_head_dim_v,
        );
    }

    // 2. Explicit SSM layer pattern or GGUF per-layer kv_heads == 0 with SSM dimensions.
    if let Some(flags) = &spec.ssm_flags
        && let Some(&is_ssm) = flags.get(idx)
    {
        if is_ssm {
            return make_recurrent_kind(spec.recurrent, layer_idx);
        }
        if let Some(mla) = spec.mla {
            return Ok(make_mla_kind(mla));
        }
        return make_full_gqa_kind(
            spec,
            idx,
            default_kv_heads,
            global_head_dim_k,
            global_head_dim_v,
        );
    }
    if let Some(per_layer_kv) = &spec.kv_heads_per_layer
        && let Some(&kv_count) = per_layer_kv.get(idx)
        && kv_count == 0
    {
        return if spec.recurrent.is_some() {
            make_recurrent_kind(spec.recurrent, layer_idx)
        } else {
            make_conv_or_ssm_fallback_kind(spec)
        };
    }

    // 3. Explicit MLA configuration across attention layers.
    if let Some(mla) = spec.mla {
        return Ok(make_mla_kind(mla));
    }

    // 4. Hybrid full-attention interval (`full_attention_interval` in Qwen GDN / Jamba / Gemma).
    if let Some(interval) = spec.full_attention_interval {
        let is_full = (u64::from(layer_idx) + 1).is_multiple_of(interval);
        if is_full {
            return make_full_gqa_kind(
                spec,
                idx,
                default_kv_heads,
                global_head_dim_k,
                global_head_dim_v,
            );
        }
        if spec.recurrent.is_some() {
            return make_recurrent_kind(spec.recurrent, layer_idx);
        }
        if let Some(window) = spec.sliding_window {
            return make_sliding_kind(spec, idx, default_kv_heads, head_dim_k, head_dim_v, window);
        }
    }

    // 5. Pure recurrent/SSM model when recurrent dims exist without attention heads.
    if spec.recurrent.is_some() && default_kv_heads.is_none() && spec.kv_heads_per_layer.is_none() {
        return make_recurrent_kind(spec.recurrent, layer_idx);
    }

    // 6. Sliding-window pattern (boolean flag vector or integer period like Gemma 3).
    if let Some(window) = spec.sliding_window {
        if let Some(flags) = &spec.sliding_window_flags
            && !flags.is_empty()
        {
            let is_sliding = flags[idx % flags.len()];
            return if is_sliding {
                make_sliding_kind(spec, idx, default_kv_heads, head_dim_k, head_dim_v, window)
            } else {
                make_full_gqa_kind(
                    spec,
                    idx,
                    default_kv_heads,
                    global_head_dim_k,
                    global_head_dim_v,
                )
            };
        }
        if let Some(period) = spec.sliding_window_interval
            && period > 1
        {
            let is_full = (u64::from(layer_idx) + 1).is_multiple_of(period);
            return if is_full {
                make_full_gqa_kind(
                    spec,
                    idx,
                    default_kv_heads,
                    global_head_dim_k,
                    global_head_dim_v,
                )
            } else {
                make_sliding_kind(spec, idx, default_kv_heads, head_dim_k, head_dim_v, window)
            };
        }
        return make_sliding_kind(spec, idx, default_kv_heads, head_dim_k, head_dim_v, window);
    }

    // 7. Standard full GQA / MHA layer.
    make_full_gqa_kind(
        spec,
        idx,
        default_kv_heads,
        global_head_dim_k,
        global_head_dim_v,
    )
}

/// Constructs a [`AttentionKind::FullGqa`] variant for one layer index.
///
/// Accepts `spec`, layer `idx`, default KV head count, and resolved key/value head dims.
/// Returns [`AttentionKind::FullGqa`] or [`CalcError::InsufficientGeometry`] if head counts or
/// dimensions are absent.
fn make_full_gqa_kind(
    spec: &LayerBuildSpec,
    idx: usize,
    default_kv_heads: Option<u32>,
    head_dim_k: Option<u32>,
    head_dim_v: Option<u32>,
) -> Result<AttentionKind, CalcError> {
    let kv_heads =
        resolve_layer_kv_heads(spec, idx, spec.global_num_kv_heads.or(default_kv_heads))?;
    let d_k = head_dim_k.ok_or_else(|| CalcError::InsufficientGeometry {
        detail:
            "missing attention head_dim and cannot derive from hidden_size / num_attention_heads"
                .to_string(),
    })?;
    let d_v = head_dim_v.unwrap_or(d_k);
    Ok(AttentionKind::FullGqa {
        num_kv_heads: kv_heads,
        head_dim_k: d_k,
        head_dim_v: d_v,
    })
}

/// Constructs an [`AttentionKind::SlidingWindow`] variant for one layer index.
///
/// Accepts `spec`, layer `idx`, default KV head count, key/value head dims, and `window_size`.
/// Returns [`AttentionKind::SlidingWindow`] or [`CalcError::InsufficientGeometry`] if required
/// attention dimensions are missing.
fn make_sliding_kind(
    spec: &LayerBuildSpec,
    idx: usize,
    default_kv_heads: Option<u32>,
    head_dim_k: Option<u32>,
    head_dim_v: Option<u32>,
    window_size: u64,
) -> Result<AttentionKind, CalcError> {
    let kv_heads = resolve_layer_kv_heads(spec, idx, default_kv_heads)?;
    let d_k = head_dim_k.ok_or_else(|| CalcError::InsufficientGeometry {
        detail: "missing sliding-window attention head_dim".to_string(),
    })?;
    let d_v = head_dim_v.unwrap_or(d_k);
    Ok(AttentionKind::SlidingWindow {
        num_kv_heads: kv_heads,
        head_dim_k: d_k,
        head_dim_v: d_v,
        window_size,
    })
}

/// Constructs an [`AttentionKind::Mla`] variant from extracted [`MlaDims`].
///
/// Accepts `mla: MlaDims`. Returns [`AttentionKind::Mla`]. Cannot fail.
fn make_mla_kind(mla: MlaDims) -> AttentionKind {
    AttentionKind::Mla {
        kv_lora_rank: mla.kv_lora_rank,
        qk_rope_head_dim: mla.qk_rope_head_dim,
        qk_nope_head_dim: mla.qk_nope_head_dim,
        v_head_dim: mla.v_head_dim,
        pad_bytes: mla.pad_bytes,
    }
}

/// Constructs an [`AttentionKind::Recurrent`] variant from optional [`RecurrentDims`].
///
/// Accepts `recurrent: Option<RecurrentDims>` and `layer_idx: u32`. Returns
/// [`AttentionKind::Recurrent`] or [`CalcError::InsufficientGeometry`] if recurrent state dimensions
/// were not provided for a recurrent layer.
fn make_recurrent_kind(
    recurrent: Option<RecurrentDims>,
    layer_idx: u32,
) -> Result<AttentionKind, CalcError> {
    let dims = recurrent.ok_or_else(|| CalcError::InsufficientGeometry {
        detail: format!(
            "layer {layer_idx} requires recurrent/SSM state dimensions that are missing"
        ),
    })?;
    Ok(AttentionKind::Recurrent {
        conv_channels: dims.conv_channels,
        conv_kernel: dims.conv_kernel,
        state_elements: dims.state_elements,
        state_dtype_bytes: dims.state_dtype_bytes,
    })
}

/// Constructs a fallback [`AttentionKind::Recurrent`] variant for non-attention layers (`kv_heads == 0`).
///
/// Accepts `spec: &LayerBuildSpec`. Uses `ssm_inner_size.unwrap_or(hidden_size)` for `conv_channels`,
/// `ssm_conv_kernel.unwrap_or(4)` for `conv_kernel`, `ssm_inner_size * ssm_state_size` (0 when absent)
/// for `state_elements`, and `4` bytes per state element. Returns [`AttentionKind::Recurrent`] or
/// [`CalcError::ArithmeticOverflow`].
fn make_conv_or_ssm_fallback_kind(spec: &LayerBuildSpec) -> Result<AttentionKind, CalcError> {
    let conv_channels = spec.ssm_inner_size.unwrap_or(spec.hidden_size);
    let conv_kernel = spec
        .ssm_conv_kernel
        .unwrap_or(DEFAULT_RECURRENT_CONV_KERNEL);
    let state_elements = spec
        .ssm_inner_size
        .unwrap_or(0)
        .checked_mul(spec.ssm_state_size.unwrap_or(0))
        .ok_or(CalcError::ArithmeticOverflow {
            context: "fallback_recurrent_state_elements",
        })?;
    Ok(AttentionKind::Recurrent {
        conv_channels,
        conv_kernel,
        state_elements,
        state_dtype_bytes: DEFAULT_RECURRENT_STATE_DTYPE_BYTES,
    })
}

/// Resolves the positive KV head count for a specific layer index.
///
/// Accepts `spec`, layer `idx`, and `default_kv_heads`. Returns `u32` KV head count or
/// [`CalcError::InsufficientGeometry`] when absent or zero.
fn resolve_layer_kv_heads(
    spec: &LayerBuildSpec,
    idx: usize,
    default_kv_heads: Option<u32>,
) -> Result<u32, CalcError> {
    if let Some(per_layer) = &spec.kv_heads_per_layer
        && let Some(&count) = per_layer.get(idx)
        && count > 0
    {
        return u32::try_from(count).map_err(|_| CalcError::InsufficientGeometry {
            detail: format!("per-layer KV head count ({count}) exceeds u32 range"),
        });
    }
    default_kv_heads
        .filter(|&v| v > 0)
        .ok_or_else(|| CalcError::InsufficientGeometry {
            detail: "missing attention head_count / num_key_value_heads".to_string(),
        })
}

/// Resolves the [`FfnKind`] for one layer index, handling dense replacement and sparse MoE steps.
///
/// Accepts `spec`, `layer_idx`, mutable `speed_completeness`, and `assumptions`. Returns
/// [`FfnKind::Dense`] or [`FfnKind::MoE`], or [`CalcError::ArithmeticOverflow`] if expert parameter
/// multiplication overflows `u64`.
fn resolve_layer_ffn(
    spec: &LayerBuildSpec,
    layer_idx: u32,
    speed_completeness: &mut GeometryCompleteness,
    assumptions: &mut Vec<String>,
) -> Result<FfnKind, CalcError> {
    let Some(moe) = &spec.moe else {
        return Ok(FfnKind::Dense);
    };
    if layer_idx < moe.first_k_dense_replace || moe.mlp_only_layers.contains(&layer_idx) {
        return Ok(FfnKind::Dense);
    }
    if moe.decoder_sparse_step > 1 && !(layer_idx + 1).is_multiple_of(moe.decoder_sparse_step) {
        return Ok(FfnKind::Dense);
    }

    let resolved_routed_inter = moe
        .moe_intermediate_size
        .filter(|&v| v > 0)
        .or_else(|| spec.intermediate_size.filter(|&v| v > 0));

    let params_per_routed = match resolved_routed_inter {
        Some(inter) => Some(checked_swiglu_params(spec.hidden_size, inter)?),
        None => {
            if *speed_completeness == GeometryCompleteness::Exact {
                *speed_completeness = GeometryCompleteness::PartialWithAssumptions;
                assumptions.push(
                    "MoE moe_intermediate_size missing; per-expert parameter split approximated."
                        .to_string(),
                );
            }
            None
        }
    };

    let params_per_shared = if moe.shared_experts > 0 {
        match moe
            .shared_intermediate_size
            .filter(|&v| v > 0)
            .or(resolved_routed_inter)
        {
            Some(inter) => Some(checked_swiglu_params(spec.hidden_size, inter)?),
            None => None,
        }
    } else {
        None
    };

    Ok(FfnKind::MoE {
        num_experts: moe.num_experts,
        top_k: moe.top_k.min(moe.num_experts).max(1),
        shared_experts: moe.shared_experts,
        params_per_routed_expert: params_per_routed,
        params_per_shared_expert: params_per_shared,
    })
}

/// Analytically computes total, active (for MoE), and embedding parameter counts from layer geometry.
///
/// Accepts `spec`, built `layers`, resolved key/value head dims, and completeness/assumption sinks.
/// Returns `(total_params, active_params, embedding_params)` or [`CalcError::ArithmeticOverflow`].
fn estimate_model_parameters(
    spec: &LayerBuildSpec,
    layers: &[LayerGeometry],
    head_dim_k: Option<u32>,
    head_dim_v: Option<u32>,
    fit_completeness: &mut GeometryCompleteness,
    speed_completeness: &mut GeometryCompleteness,
    assumptions: &mut Vec<String>,
) -> Result<(u64, Option<u64>, Option<u64>), CalcError> {
    let h = spec.hidden_size;
    let embedding_params = if let Some(vocab) = spec.vocab_size {
        let one = vocab.checked_mul(h).ok_or(CalcError::ArithmeticOverflow {
            context: "embedding_params",
        })?;
        if spec.tie_word_embeddings {
            Some(one)
        } else {
            Some(one.checked_mul(2).ok_or(CalcError::ArithmeticOverflow {
                context: "untied_embedding_params",
            })?)
        }
    } else {
        None
    };

    let dense_inter = match spec.intermediate_size {
        Some(inter) if inter > 0 => inter,
        _ => {
            if layers.iter().any(|l| matches!(l.ffn, FfnKind::Dense))
                && spec.observed_total_params.is_none()
            {
                *fit_completeness = worst_completeness(
                    *fit_completeness,
                    GeometryCompleteness::PartialWithAssumptions,
                );
                *speed_completeness = worst_completeness(
                    *speed_completeness,
                    GeometryCompleteness::PartialWithAssumptions,
                );
                assumptions.push(
                    "intermediate_size omitted; estimated dense FFN width as 4 * hidden_size."
                        .to_string(),
                );
            }
            h.checked_mul(4).ok_or(CalcError::ArithmeticOverflow {
                context: "fallback_intermediate_size",
            })?
        }
    };

    let mut total_params = embedding_params.unwrap_or(0);
    let mut active_params = embedding_params.unwrap_or(0);
    let mut has_moe = false;
    let num_q_heads = u64::from(spec.num_q_heads.unwrap_or(0));

    for layer in layers {
        let attn_params = estimate_layer_attention_params(
            h,
            num_q_heads,
            &layer.attention,
            spec.mla,
            head_dim_k,
            head_dim_v,
        )?;
        let (ffn_total, ffn_active) = match &layer.ffn {
            FfnKind::Dense => {
                let p = checked_swiglu_params(h, dense_inter)?;
                (p, p)
            }
            FfnKind::MoE {
                num_experts,
                top_k,
                shared_experts,
                params_per_routed_expert,
                params_per_shared_expert,
            } => {
                has_moe = true;
                let routed_one = params_per_routed_expert
                    .unwrap_or(checked_swiglu_params(h, dense_inter / 2).unwrap_or(0));
                let shared_one = params_per_shared_expert.unwrap_or(routed_one);
                let router = h.checked_mul(u64::from(*num_experts)).ok_or(
                    CalcError::ArithmeticOverflow {
                        context: "moe_router_params",
                    },
                )?;
                let all_routed = routed_one.checked_mul(u64::from(*num_experts)).ok_or(
                    CalcError::ArithmeticOverflow {
                        context: "moe_all_routed_params",
                    },
                )?;
                let act_routed = routed_one.checked_mul(u64::from(*top_k)).ok_or(
                    CalcError::ArithmeticOverflow {
                        context: "moe_active_routed_params",
                    },
                )?;
                let all_shared = shared_one.checked_mul(u64::from(*shared_experts)).ok_or(
                    CalcError::ArithmeticOverflow {
                        context: "moe_shared_params",
                    },
                )?;
                let tot = all_routed
                    .checked_add(all_shared)
                    .and_then(|v| v.checked_add(router))
                    .ok_or(CalcError::ArithmeticOverflow {
                        context: "moe_layer_total_params",
                    })?;
                let act = act_routed
                    .checked_add(all_shared)
                    .and_then(|v| v.checked_add(router))
                    .ok_or(CalcError::ArithmeticOverflow {
                        context: "moe_layer_active_params",
                    })?;
                (tot, act)
            }
        };

        // Include two RMSNorm / LayerNorm vectors (`2 * hidden_size`) per block.
        let norms = h.checked_mul(2).ok_or(CalcError::ArithmeticOverflow {
            context: "layer_norm_params",
        })?;
        let layer_tot = attn_params
            .checked_add(ffn_total)
            .and_then(|v| v.checked_add(norms))
            .ok_or(CalcError::ArithmeticOverflow {
                context: "layer_total_params",
            })?;
        let layer_act = attn_params
            .checked_add(ffn_active)
            .and_then(|v| v.checked_add(norms))
            .ok_or(CalcError::ArithmeticOverflow {
                context: "layer_active_params",
            })?;
        total_params =
            total_params
                .checked_add(layer_tot)
                .ok_or(CalcError::ArithmeticOverflow {
                    context: "model_total_params",
                })?;
        active_params =
            active_params
                .checked_add(layer_act)
                .ok_or(CalcError::ArithmeticOverflow {
                    context: "model_active_params",
                })?;
    }

    Ok((
        total_params,
        if has_moe { Some(active_params) } else { None },
        embedding_params,
    ))
}

/// Estimates analytical attention or recurrent projection parameters for one transformer block.
///
/// Accepts `hidden_size`, `num_q_heads`, layer `attention`, optional `mla`, and fallback head dims.
/// Returns estimated parameter count or [`CalcError::ArithmeticOverflow`].
fn estimate_layer_attention_params(
    hidden_size: u64,
    num_q_heads: u64,
    attention: &AttentionKind,
    mla: Option<MlaDims>,
    head_dim_k: Option<u32>,
    head_dim_v: Option<u32>,
) -> Result<u64, CalcError> {
    match attention {
        AttentionKind::FullGqa {
            num_kv_heads,
            head_dim_k: dk,
            head_dim_v: dv,
        }
        | AttentionKind::SlidingWindow {
            num_kv_heads,
            head_dim_k: dk,
            head_dim_v: dv,
            ..
        } => {
            let q_heads = if num_q_heads > 0 {
                num_q_heads
            } else {
                u64::from(*num_kv_heads)
            };
            let q_proj = hidden_size
                .checked_mul(q_heads)
                .and_then(|v| v.checked_mul(u64::from(*dk)))
                .ok_or(CalcError::ArithmeticOverflow {
                    context: "attn_q_proj",
                })?;
            let k_proj = hidden_size
                .checked_mul(u64::from(*num_kv_heads))
                .and_then(|v| v.checked_mul(u64::from(*dk)))
                .ok_or(CalcError::ArithmeticOverflow {
                    context: "attn_k_proj",
                })?;
            let v_proj = hidden_size
                .checked_mul(u64::from(*num_kv_heads))
                .and_then(|v| v.checked_mul(u64::from(*dv)))
                .ok_or(CalcError::ArithmeticOverflow {
                    context: "attn_v_proj",
                })?;
            let o_proj = q_heads
                .checked_mul(u64::from(*dv))
                .and_then(|v| v.checked_mul(hidden_size))
                .ok_or(CalcError::ArithmeticOverflow {
                    context: "attn_o_proj",
                })?;
            q_proj
                .checked_add(k_proj)
                .and_then(|v| v.checked_add(v_proj))
                .and_then(|v| v.checked_add(o_proj))
                .ok_or(CalcError::ArithmeticOverflow {
                    context: "attn_total_params",
                })
        }
        AttentionKind::Mla {
            kv_lora_rank,
            qk_rope_head_dim,
            qk_nope_head_dim,
            v_head_dim,
            ..
        } => {
            let q_heads = num_q_heads.max(1);
            let q_dim = u64::from(*qk_nope_head_dim) + u64::from(*qk_rope_head_dim);
            let q_proj = if let Some(q_rank) = mla.and_then(|m| m.q_lora_rank) {
                let down = hidden_size.checked_mul(u64::from(q_rank));
                let up = u64::from(q_rank)
                    .checked_mul(q_heads)
                    .and_then(|v| v.checked_mul(q_dim));
                down.and_then(|d| up.and_then(|u| d.checked_add(u))).ok_or(
                    CalcError::ArithmeticOverflow {
                        context: "mla_q_lora",
                    },
                )?
            } else {
                hidden_size
                    .checked_mul(q_heads)
                    .and_then(|v| v.checked_mul(q_dim))
                    .ok_or(CalcError::ArithmeticOverflow {
                        context: "mla_q_proj",
                    })?
            };
            let kv_down = hidden_size
                .checked_mul(u64::from(*kv_lora_rank) + u64::from(*qk_rope_head_dim))
                .ok_or(CalcError::ArithmeticOverflow {
                    context: "mla_kv_down",
                })?;
            let kv_up = u64::from(*kv_lora_rank)
                .checked_mul(q_heads)
                .and_then(|v| v.checked_mul(u64::from(*qk_nope_head_dim) + u64::from(*v_head_dim)))
                .ok_or(CalcError::ArithmeticOverflow {
                    context: "mla_kv_up",
                })?;
            let o_proj = q_heads
                .checked_mul(u64::from(*v_head_dim))
                .and_then(|v| v.checked_mul(hidden_size))
                .ok_or(CalcError::ArithmeticOverflow {
                    context: "mla_o_proj",
                })?;
            q_proj
                .checked_add(kv_down)
                .and_then(|v| v.checked_add(kv_up))
                .and_then(|v| v.checked_add(o_proj))
                .ok_or(CalcError::ArithmeticOverflow {
                    context: "mla_total_params",
                })
        }
        AttentionKind::Recurrent {
            conv_channels,
            conv_kernel,
            ..
        } => {
            let _ = (head_dim_k, head_dim_v);
            // Input projection + output projection + depthwise conv weights.
            let proj = hidden_size
                .checked_mul(*conv_channels)
                .and_then(|v| v.checked_mul(2))
                .ok_or(CalcError::ArithmeticOverflow {
                    context: "recurrent_proj_params",
                })?;
            let conv = conv_channels.checked_mul(u64::from(*conv_kernel)).ok_or(
                CalcError::ArithmeticOverflow {
                    context: "recurrent_conv_params",
                },
            )?;
            proj.checked_add(conv).ok_or(CalcError::ArithmeticOverflow {
                context: "recurrent_total_params",
            })
        }
    }
}

/// Computes SwiGLU feed-forward parameters (`3 * hidden_size * intermediate_size`) with checked math.
///
/// Accepts `hidden_size: u64` and `intermediate_size: u64`. Returns the parameter count as `u64`
/// or [`CalcError::ArithmeticOverflow`] on overflow.
fn checked_swiglu_params(hidden_size: u64, intermediate_size: u64) -> Result<u64, CalcError> {
    hidden_size
        .checked_mul(intermediate_size)
        .and_then(|v| v.checked_mul(3))
        .ok_or(CalcError::ArithmeticOverflow {
            context: "swiglu_params",
        })
}

/// Resolves head dimension from explicit `head_dim` or exact `hidden_size / num_attention_heads`.
///
/// Accepts `explicit`, `hidden_size`, `num_q_heads`, and completeness/assumption sinks. Returns
/// `Some(head_dim)` when explicitly supplied or cleanly divisible, else `None`.
fn resolve_head_dim(
    explicit: Option<u32>,
    hidden_size: u64,
    num_q_heads: Option<u32>,
    fit_completeness: &mut GeometryCompleteness,
    assumptions: &mut Vec<String>,
) -> Option<u32> {
    if let Some(d) = explicit.filter(|&v| v > 0) {
        return Some(d);
    }
    let heads = u64::from(num_q_heads.filter(|&v| v > 0)?);
    if !hidden_size.is_multiple_of(heads) {
        *fit_completeness = worst_completeness(
            *fit_completeness,
            GeometryCompleteness::PartialWithAssumptions,
        );
        assumptions.push(format!(
            "hidden_size ({hidden_size}) not evenly divisible by num_attention_heads ({heads}); head_dim truncated."
        ));
    }
    u32::try_from(hidden_size / heads).ok().filter(|&v| v > 0)
}

/// Extracts normalized architecture family from HF `text_config` or root `config.json`.
///
/// Accepts optional `text_cfg` and `root`. Returns lowercase architecture identifier (for example,
/// `"llama"`, `"qwen3"`, `"gemma3"`). Cannot fail.
fn extract_architecture_family(text_cfg: Option<&Value>, root: &Value) -> String {
    if let Some(mt) = get_str(text_cfg, root, &["model_type"]) {
        return mt.trim().to_ascii_lowercase();
    }
    if let Some(arch) = root
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(Value::as_str)
    {
        return arch.trim().to_ascii_lowercase();
    }
    "unknown".to_string()
}

/// Extracts `max_position_embeddings` from HF config or falls back cleanly with an assumption.
///
/// Accepts `text_cfg`, `root`, and completeness/assumption sinks. Returns positive context length
/// or [`CalcError::InsufficientGeometry`] if an explicit context field is zero.
fn extract_hf_max_context(
    text_cfg: Option<&Value>,
    root: &Value,
    fit_completeness: &mut GeometryCompleteness,
    assumptions: &mut Vec<String>,
) -> Result<u64, CalcError> {
    if let Some(ctx) = get_u64(
        text_cfg,
        root,
        &[
            "max_position_embeddings",
            "n_positions",
            "seq_length",
            "max_seq_len",
            "model_max_length",
        ],
    ) {
        if ctx == 0 {
            return Err(CalcError::InsufficientGeometry {
                detail: "max_position_embeddings must be greater than zero".to_string(),
            });
        }
        return Ok(ctx);
    }

    if let Some(rope) = get_value(text_cfg, root, &["rope_scaling"]).filter(|v| v.is_object())
        && let Some(orig) = rope
            .get("original_max_position_embeddings")
            .and_then(Value::as_u64)
            .filter(|&v| v > 0)
    {
        let factor = rope
            .get("factor")
            .and_then(Value::as_f64)
            .filter(|f| f.is_finite() && *f >= 1.0)
            .unwrap_or(1.0);
        let scaled = ((orig as f64) * factor).round() as u64;
        if scaled > 0 {
            return Ok(scaled);
        }
    }

    *fit_completeness = worst_completeness(
        *fit_completeness,
        GeometryCompleteness::PartialWithAssumptions,
    );
    assumptions.push(format!(
        "max_position_embeddings missing in config.json; assumed {DEFAULT_FALLBACK_MAX_CONTEXT} tokens."
    ));
    Ok(DEFAULT_FALLBACK_MAX_CONTEXT)
}

/// Extracts KV attention head count from HF config (supporting `multi_query: true` -> `1`).
///
/// Accepts `text_cfg` and `root`. Returns `Some(kv_heads)` when explicitly specified, else `None`.
fn extract_hf_kv_heads(text_cfg: Option<&Value>, root: &Value) -> Option<u32> {
    if let Some(kv) = get_u32(
        text_cfg,
        root,
        &["num_key_value_heads", "num_kv_heads", "n_head_kv"],
    ) {
        return Some(kv);
    }
    if get_bool(text_cfg, root, &["multi_query"]) == Some(true) {
        return Some(1);
    }
    None
}

/// Extracts `sliding_window_pattern` as either an integer period or explicit boolean flag vector.
///
/// Accepts `text_cfg` and `root`. Returns `Ok((Option<u64>, Option<Vec<bool>>))` or
/// [`CalcError::InsufficientGeometry`] if an explicit flag array exceeds [`MAX_NORMALIZED_LAYERS`].
fn extract_hf_sliding_pattern(
    text_cfg: Option<&Value>,
    root: &Value,
) -> Result<(Option<u64>, Option<Vec<bool>>), CalcError> {
    let Some(val) = get_value(text_cfg, root, &["sliding_window_pattern"]) else {
        return Ok((None, None));
    };
    if let Some(period) = val.as_u64().filter(|&p| p > 0) {
        return Ok((Some(period), None));
    }
    if let Some(arr) = val.as_array() {
        if arr.len() > MAX_NORMALIZED_LAYERS as usize {
            return Err(CalcError::InsufficientGeometry {
                detail: format!(
                    "sliding_window_pattern length ({}) exceeds maximum ({MAX_NORMALIZED_LAYERS})",
                    arr.len()
                ),
            });
        }
        let flags: Vec<bool> = arr
            .iter()
            .filter_map(|item| item.as_bool().or_else(|| item.as_u64().map(|n| n != 0)))
            .collect();
        if !flags.is_empty() {
            return Ok((None, Some(flags)));
        }
    }
    Ok((None, None))
}

/// Extracts explicit per-layer schedule strings from `layer_types` or `hybrid_override_pattern`.
///
/// Accepts `text_cfg` and `root`. Returns `Ok(Some(Vec<String>))` when declared, `Ok(None)` when
/// absent, or [`CalcError::InsufficientGeometry`] if the declared schedule exceeds
/// [`MAX_NORMALIZED_LAYERS`].
fn extract_hf_layer_types(
    text_cfg: Option<&Value>,
    root: &Value,
) -> Result<Option<Vec<String>>, CalcError> {
    if let Some(arr) = get_value(text_cfg, root, &["layer_types"]).and_then(Value::as_array) {
        if arr.len() > MAX_NORMALIZED_LAYERS as usize {
            return Err(CalcError::InsufficientGeometry {
                detail: format!(
                    "layer_types length ({}) exceeds maximum ({MAX_NORMALIZED_LAYERS})",
                    arr.len()
                ),
            });
        }
        let items: Vec<String> = arr
            .iter()
            .filter_map(Value::as_str)
            .map(ToString::to_string)
            .collect();
        if !items.is_empty() {
            return Ok(Some(items));
        }
    }
    if let Some(pattern) = get_str(text_cfg, root, &["hybrid_override_pattern"]) {
        if pattern.len() > MAX_NORMALIZED_LAYERS as usize {
            return Err(CalcError::InsufficientGeometry {
                detail: format!(
                    "hybrid_override_pattern length ({}) exceeds maximum ({MAX_NORMALIZED_LAYERS})",
                    pattern.len()
                ),
            });
        }
        let items: Vec<String> = pattern
            .chars()
            .filter_map(|ch| match ch {
                'M' | 'm' => Some("mamba".to_string()),
                '*' | 'A' | 'a' => Some("full_attention".to_string()),
                _ => None,
            })
            .collect();
        if !items.is_empty() {
            return Ok(Some(items));
        }
    }
    Ok(None)
}

/// Extracts DeepSeek MLA compressed KV cache dimensions when `kv_lora_rank` is present.
///
/// Accepts `text_cfg` and `root`. Returns `Some(MlaDims)` when `kv_lora_rank > 0`, else `None`.
fn extract_hf_mla(text_cfg: Option<&Value>, root: &Value) -> Option<MlaDims> {
    let kv_lora_rank = get_u32(text_cfg, root, &["kv_lora_rank"]).filter(|&v| v > 0)?;
    let qk_rope_head_dim = get_u32(text_cfg, root, &["qk_rope_head_dim"]).unwrap_or(64);
    let qk_nope_head_dim = get_u32(text_cfg, root, &["qk_nope_head_dim"]).unwrap_or(128);
    let v_head_dim = get_u32(text_cfg, root, &["v_head_dim"]).unwrap_or(128);
    let pad_bytes = get_u32(text_cfg, root, &["mla_pad_bytes"]).unwrap_or(0);
    let q_lora_rank = get_u32(text_cfg, root, &["q_lora_rank"]).filter(|&v| v > 0);
    Some(MlaDims {
        kv_lora_rank,
        qk_rope_head_dim,
        qk_nope_head_dim,
        v_head_dim,
        pad_bytes,
        q_lora_rank,
    })
}

/// Extracts recurrent/SSM state dimensions for Qwen hybrid GDN or Mamba-2/Jamba/Nemotron-H configs.
///
/// Accepts `text_cfg`, `root`, and `hidden_size`. Computes `conv_channels = 2*Hk*Dk + Hv*Dv` and
/// `state_elements = Hv*Dk*Dv` for GDN, or `conv_channels = I + 2*G*S` and `state_elements = I*S`
/// for Mamba-2/SSM. Returns `Ok(Some(RecurrentDims))`, `Ok(None)`, or [`CalcError::ArithmeticOverflow`].
fn extract_hf_recurrent(
    text_cfg: Option<&Value>,
    root: &Value,
    hidden_size: u64,
) -> Result<Option<RecurrentDims>, CalcError> {
    // Qwen hybrid Gated DeltaNet (GDN) keys.
    if let (Some(hk), Some(hv), Some(dk), Some(dv)) = (
        get_u64(text_cfg, root, &["linear_num_key_heads"]),
        get_u64(text_cfg, root, &["linear_num_value_heads"]),
        get_u64(text_cfg, root, &["linear_key_head_dim"]),
        get_u64(text_cfg, root, &["linear_value_head_dim"]),
    ) && hk > 0
        && hv > 0
        && dk > 0
        && dv > 0
    {
        let conv_kernel = get_u32(text_cfg, root, &["linear_conv_kernel_dim"])
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_RECURRENT_CONV_KERNEL);
        let qk_part = hk.checked_mul(dk).and_then(|v| v.checked_mul(2)).ok_or(
            CalcError::ArithmeticOverflow {
                context: "gdn_conv_qk",
            },
        )?;
        let v_part = hv.checked_mul(dv).ok_or(CalcError::ArithmeticOverflow {
            context: "gdn_conv_v",
        })?;
        let conv_channels = qk_part
            .checked_add(v_part)
            .ok_or(CalcError::ArithmeticOverflow {
                context: "gdn_conv_channels",
            })?;
        let state_elements = hv.checked_mul(dk).and_then(|v| v.checked_mul(dv)).ok_or(
            CalcError::ArithmeticOverflow {
                context: "gdn_state_elements",
            },
        )?;
        return Ok(Some(RecurrentDims {
            conv_channels,
            conv_kernel,
            state_elements,
            state_dtype_bytes: DEFAULT_RECURRENT_STATE_DTYPE_BYTES,
        }));
    }

    // Mamba-2 / Jamba / Nemotron-H / LFM SSM keys (nested under `ssm_cfg` or top-level).
    let ssm_cfg = get_value(text_cfg, root, &["ssm_cfg"]).filter(|v| v.is_object());
    let state_size = ssm_cfg
        .and_then(|c| get_u64(Some(c), root, &["d_state", "state_size"]))
        .or_else(|| {
            get_u64(
                text_cfg,
                root,
                &["ssm_state_size", "mamba_d_state", "state_size"],
            )
        })
        .filter(|&v| v > 0);
    let Some(s) = state_size else {
        return Ok(None);
    };

    let inner_size = ssm_cfg
        .and_then(|c| get_u64(Some(c), root, &["d_inner", "inner_size"]))
        .or_else(|| {
            get_u64(
                text_cfg,
                root,
                &["ssm_inner_size", "mamba_d_inner", "d_inner"],
            )
        })
        .or_else(|| {
            let heads = get_u64(text_cfg, root, &["mamba_n_heads", "mamba_num_heads"])?;
            let head_dim = get_u64(text_cfg, root, &["mamba_d_head", "mamba_head_dim"])?;
            heads.checked_mul(head_dim)
        })
        .or_else(|| {
            let expand = ssm_cfg
                .and_then(|c| get_u64(Some(c), root, &["expand"]))
                .or_else(|| get_u64(text_cfg, root, &["mamba_expand"]))?;
            hidden_size.checked_mul(expand)
        })
        .filter(|&v| v > 0);

    let Some(inner) = inner_size else {
        return Ok(None);
    };

    let groups = ssm_cfg
        .and_then(|c| get_u64(Some(c), root, &["ngroups", "n_groups", "group_count"]))
        .or_else(|| {
            get_u64(
                text_cfg,
                root,
                &["ssm_group_count", "mamba_n_groups", "n_groups"],
            )
        })
        .filter(|&v| v > 0)
        .unwrap_or(1);
    let conv_kernel = ssm_cfg
        .and_then(|c| get_u32(Some(c), root, &["d_conv", "conv_kernel"]))
        .or_else(|| {
            get_u32(
                text_cfg,
                root,
                &["ssm_conv_kernel", "mamba_d_conv", "d_conv"],
            )
        })
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_RECURRENT_CONV_KERNEL);

    let bc_channels = groups.checked_mul(s).and_then(|v| v.checked_mul(2)).ok_or(
        CalcError::ArithmeticOverflow {
            context: "ssm_bc_channels",
        },
    )?;
    let conv_channels = inner
        .checked_add(bc_channels)
        .ok_or(CalcError::ArithmeticOverflow {
            context: "ssm_conv_channels",
        })?;
    let state_elements = inner.checked_mul(s).ok_or(CalcError::ArithmeticOverflow {
        context: "ssm_state_elements",
    })?;

    Ok(Some(RecurrentDims {
        conv_channels,
        conv_kernel,
        state_elements,
        state_dtype_bytes: DEFAULT_RECURRENT_STATE_DTYPE_BYTES,
    }))
}

/// Extracts recurrent/SSM state dimensions from [`RawGgufInput`] metadata.
///
/// Accepts `gguf: &RawGgufInput`. Computes Mamba-2/SSM `conv_channels = I + 2*G*S` and
/// `state_elements = I*S` with checked arithmetic. Returns `Ok(Some(RecurrentDims))`, `Ok(None)`,
/// or [`CalcError::ArithmeticOverflow`].
fn extract_gguf_recurrent(gguf: &RawGgufInput) -> Result<Option<RecurrentDims>, CalcError> {
    let (Some(inner), Some(state)) = (
        gguf.ssm_inner_size.filter(|&v| v > 0),
        gguf.ssm_state_size.filter(|&v| v > 0),
    ) else {
        return Ok(None);
    };
    let groups = gguf.ssm_group_count.filter(|&v| v > 0).unwrap_or(1);
    let conv_kernel = gguf
        .ssm_conv_kernel
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_RECURRENT_CONV_KERNEL);

    let bc_channels = groups
        .checked_mul(state)
        .and_then(|v| v.checked_mul(2))
        .ok_or(CalcError::ArithmeticOverflow {
            context: "gguf_ssm_bc_channels",
        })?;
    let conv_channels = inner
        .checked_add(bc_channels)
        .ok_or(CalcError::ArithmeticOverflow {
            context: "gguf_ssm_conv_channels",
        })?;
    let state_elements = inner
        .checked_mul(state)
        .ok_or(CalcError::ArithmeticOverflow {
            context: "gguf_ssm_state_elements",
        })?;

    Ok(Some(RecurrentDims {
        conv_channels,
        conv_kernel,
        state_elements,
        state_dtype_bytes: DEFAULT_RECURRENT_STATE_DTYPE_BYTES,
    }))
}

/// Extracts MoE expert counts, routing top-k, shared experts, and dense-layer overrides from HF JSON.
///
/// Accepts `text_cfg` and `root`. Returns `Ok(Some(MoeDims))` when more than one routed expert is
/// declared, `Ok(None)` for dense models, or [`CalcError::InsufficientGeometry`] if
/// `mlp_only_layers` exceeds [`MAX_NORMALIZED_LAYERS`].
fn extract_hf_moe(text_cfg: Option<&Value>, root: &Value) -> Result<Option<MoeDims>, CalcError> {
    let Some(num_experts) = get_u32(
        text_cfg,
        root,
        &[
            "num_experts",
            "num_local_experts",
            "n_routed_experts",
            "num_routed_experts",
        ],
    )
    .filter(|&v| v > 1) else {
        return Ok(None);
    };

    let top_k = get_u32(
        text_cfg,
        root,
        &[
            "num_experts_per_tok",
            "num_selected_experts",
            "top_k",
            "router_top_k",
        ],
    )
    .filter(|&v| v > 0)
    .unwrap_or(1);

    let shared_intermediate_size = get_u64(
        text_cfg,
        root,
        &[
            "shared_expert_intermediate_size",
            "moe_shared_expert_intermediate_size",
        ],
    )
    .filter(|&v| v > 0);
    let shared_experts = get_u32(text_cfg, root, &["n_shared_experts", "num_shared_experts"])
        .unwrap_or(if shared_intermediate_size.is_some() {
            1
        } else {
            0
        });

    let moe_intermediate_size = get_u64(
        text_cfg,
        root,
        &["moe_intermediate_size", "expert_intermediate_size"],
    )
    .filter(|&v| v > 0);

    let first_k_dense_replace = get_u32(text_cfg, root, &["first_k_dense_replace"]).unwrap_or(0);
    let decoder_sparse_step = get_u32(text_cfg, root, &["decoder_sparse_step"])
        .filter(|&v| v > 0)
        .unwrap_or(1);

    let mut mlp_only_layers = BTreeSet::new();
    if let Some(arr) = get_value(text_cfg, root, &["mlp_only_layers"]).and_then(Value::as_array) {
        if arr.len() > MAX_NORMALIZED_LAYERS as usize {
            return Err(CalcError::InsufficientGeometry {
                detail: format!(
                    "mlp_only_layers length ({}) exceeds maximum ({MAX_NORMALIZED_LAYERS})",
                    arr.len()
                ),
            });
        }
        for item in arr {
            if let Some(idx) = item.as_u64().and_then(|v| u32::try_from(v).ok()) {
                mlp_only_layers.insert(idx);
            }
        }
    }

    Ok(Some(MoeDims {
        num_experts,
        top_k,
        shared_experts,
        moe_intermediate_size,
        shared_intermediate_size,
        first_k_dense_replace,
        decoder_sparse_step,
        mlp_only_layers,
    }))
}

/// Extracts MoE configuration from [`RawGgufInput`].
///
/// Accepts `gguf: &RawGgufInput`. Returns `Some(MoeDims)` when `expert_count > 1`, else `None`.
fn extract_gguf_moe(gguf: &RawGgufInput) -> Option<MoeDims> {
    let num_experts = gguf
        .expert_count
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 1)?;
    let top_k = gguf
        .expert_used_count
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or(1);
    let shared_experts = gguf
        .expert_shared_count
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(0);

    Some(MoeDims {
        num_experts,
        top_k,
        shared_experts,
        moe_intermediate_size: gguf.expert_feed_forward_length.filter(|&v| v > 0),
        shared_intermediate_size: gguf.expert_shared_feed_forward_length.filter(|&v| v > 0),
        first_k_dense_replace: 0,
        decoder_sparse_step: 1,
        mlp_only_layers: BTreeSet::new(),
    })
}

/// Detects explicit reasoning/thinking capability markers from config and tokenizer metadata only.
///
/// Accepts `text_cfg`, `root`, and optional `tokenizer_config_json` bytes. Never inspects model
/// names or filenames. Returns `(Some(true), Some(evidence))` when an explicit marker is present,
/// or `(None, None)` otherwise. Cannot fail.
fn detect_hf_reasoning_markers(
    text_cfg: Option<&Value>,
    root: &Value,
    tokenizer_config_json: Option<&[u8]>,
) -> (Option<bool>, Option<String>) {
    if get_bool(text_cfg, root, &["enable_thinking", "is_reasoning_model"]) == Some(true) {
        return (
            Some(true),
            Some("config.json explicitly enables thinking/reasoning mode".to_string()),
        );
    }
    if let Some(parser) = get_str(text_cfg, root, &["reasoning_parser"])
        && !parser.trim().is_empty()
    {
        return (
            Some(true),
            Some(format!("config.json declares reasoning_parser '{parser}'")),
        );
    }
    if get_u64(
        text_cfg,
        root,
        &[
            "think_start_token_id",
            "think_end_token_id",
            "thinking_budget",
        ],
    )
    .is_some()
    {
        return (
            Some(true),
            Some("config.json declares explicit thinking token or budget metadata".to_string()),
        );
    }

    if let Some(tok_bytes) = tokenizer_config_json
        && let Ok(tok_val) = serde_json::from_slice::<Value>(tok_bytes)
    {
        if let Some(template) = tok_val.get("chat_template").and_then(Value::as_str)
            && contains_thinking_marker(template)
        {
            return (
                Some(true),
                Some(
                    "tokenizer_config.json chat_template contains explicit thinking markers"
                        .to_string(),
                ),
            );
        }
        if let Some(decoder) = tok_val
            .get("added_tokens_decoder")
            .and_then(Value::as_object)
        {
            for entry in decoder.values() {
                if let Some(content) = entry.get("content").and_then(Value::as_str)
                    && contains_thinking_marker(content)
                {
                    return (
                        Some(true),
                        Some(format!(
                            "tokenizer_config.json defines explicit thinking token '{content}'"
                        )),
                    );
                }
            }
        }
        if let Some(specials) = tok_val
            .get("additional_special_tokens")
            .and_then(Value::as_array)
        {
            for tok in specials {
                if let Some(content) = tok.as_str()
                    && contains_thinking_marker(content)
                {
                    return (
                        Some(true),
                        Some(format!(
                            "tokenizer_config.json defines explicit thinking special token '{content}'"
                        )),
                    );
                }
            }
        }
    }

    (None, None)
}

/// Checks whether a chat template or special-token string contains explicit reasoning tags.
///
/// Accepts `text: &str`. Returns `true` when known thinking delimiters or controls appear, else
/// `false`. Cannot fail.
fn contains_thinking_marker(text: &str) -> bool {
    text.contains("<think>")
        || text.contains("</think>")
        || text.contains("enable_thinking")
        || text.contains("<|thought|>")
        || text.contains("<thought>")
        || text.contains("<|think|>")
}

/// Sums byte sizes of auxiliary artifacts marked `required_for_workload == true` using checked math.
///
/// Accepts `auxiliaries: &[AuxiliaryArtifact]`. Returns total required auxiliary bytes or
/// [`CalcError::ArithmeticOverflow`].
fn sum_required_aux_bytes(auxiliaries: &[AuxiliaryArtifact]) -> Result<u64, CalcError> {
    let mut total = 0_u64;
    for aux in auxiliaries {
        if aux.required_for_workload {
            total = total
                .checked_add(aux.bytes)
                .ok_or(CalcError::ArithmeticOverflow {
                    context: "vision_or_aux_bytes",
                })?;
        }
    }
    Ok(total)
}

/// Combines two [`GeometryCompleteness`] grades, returning the stricter (less complete) grade.
///
/// Accepts `a` and `b`. Returns `Insufficient` over `PartialWithAssumptions` over `Exact`.
/// Cannot fail.
fn worst_completeness(a: GeometryCompleteness, b: GeometryCompleteness) -> GeometryCompleteness {
    match (a, b) {
        (GeometryCompleteness::Insufficient, _) | (_, GeometryCompleteness::Insufficient) => {
            GeometryCompleteness::Insufficient
        }
        (GeometryCompleteness::PartialWithAssumptions, _)
        | (_, GeometryCompleteness::PartialWithAssumptions) => {
            GeometryCompleteness::PartialWithAssumptions
        }
        (GeometryCompleteness::Exact, GeometryCompleteness::Exact) => GeometryCompleteness::Exact,
    }
}

/// Looks up the first matching key in `text_cfg` ahead of `root`.
///
/// Accepts optional `text_cfg`, `root`, and candidate `keys`. Returns `Some(&Value)` when found
/// and non-null, else `None`. Cannot fail.
fn get_value<'a>(text_cfg: Option<&'a Value>, root: &'a Value, keys: &[&str]) -> Option<&'a Value> {
    for key in keys {
        if let Some(tc) = text_cfg
            && let Some(val) = tc.get(*key)
            && !val.is_null()
        {
            return Some(val);
        }
        if let Some(val) = root.get(*key)
            && !val.is_null()
        {
            return Some(val);
        }
    }
    None
}

/// Extracts an unsigned 64-bit integer from `text_cfg` ahead of `root`.
///
/// Accepts optional `text_cfg`, `root`, and candidate `keys`. Returns `Some(u64)` if present and
/// non-negative integer, else `None`. Cannot fail.
fn get_u64(text_cfg: Option<&Value>, root: &Value, keys: &[&str]) -> Option<u64> {
    get_value(text_cfg, root, keys)?.as_u64()
}

/// Extracts an unsigned 32-bit integer from `text_cfg` ahead of `root`.
///
/// Accepts optional `text_cfg`, `root`, and candidate `keys`. Returns `Some(u32)` if present and
/// within `u32` bounds, else `None`. Cannot fail.
fn get_u32(text_cfg: Option<&Value>, root: &Value, keys: &[&str]) -> Option<u32> {
    u32::try_from(get_u64(text_cfg, root, keys)?).ok()
}

/// Extracts a boolean flag from `text_cfg` ahead of `root`.
///
/// Accepts optional `text_cfg`, `root`, and candidate `keys`. Returns `Some(bool)` if present and
/// boolean, else `None`. Cannot fail.
fn get_bool(text_cfg: Option<&Value>, root: &Value, keys: &[&str]) -> Option<bool> {
    get_value(text_cfg, root, keys)?.as_bool()
}

/// Extracts a string slice from `text_cfg` ahead of `root`.
///
/// Accepts optional `text_cfg`, `root`, and candidate `keys`. Returns `Some(&str)` if present and
/// string, else `None`. Cannot fail.
fn get_str<'a>(text_cfg: Option<&'a Value>, root: &'a Value, keys: &[&str]) -> Option<&'a str> {
    get_value(text_cfg, root, keys)?.as_str()
}
